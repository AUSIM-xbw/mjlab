"""Read sorted runs of compact timelines into reusable pinned host buffers."""

from concurrent.futures import ThreadPoolExecutor
from time import monotonic

import numpy as np
import torch
from benchmark_v1.common import checked, load, read, save, sha
from p01.dataset import hash_array
from p01b.sampling import shuffle

from .cache import BASE, gather, source
from .core import BC, ENDS, OUT, SSD, TT
from .sampling import BOUND, ROOT, keyname, mapping


def masks(ids, types):
  ordinary = ids < BOUND
  compressed = types[np.minimum(ids // BASE, len(types) - 1)] & ordinary
  return np.where(ordinary, compressed, 2).astype("u1")


def online(g, r):
  dest = TT / "online" / g / f"round{r}"
  conf = read(dest / "index.json")
  n = conf["samples"]
  if n == 0:
    raise ValueError(f"{g}-R{r} empty")
  f = SSD / f"{g}-R{r}.npy"
  check = f.with_suffix(".json")
  if not check.exists():
    data = np.lib.format.open_memmap(f, mode="w+", dtype="f4", shape=(n, 638))
    i = 0
    for m in conf["cases"]:
      x = load(checked(dest / (m["id"] + ".samples.npz"), m["features_hash"]))["x"]
      data[i : i + len(x)] = x
      i += len(x)
    assert i == n
    data.flush()
    save(check, dict(cache=sha(f), source=sha(dest / "index.json")))
  stamp = read(check)
  checked(dest / "index.json", stamp["source"])
  ids = shuffle(n, 8192 * (1280 if r == 1 else 768), (4, r))
  h = dict(
    source=stamp["source"],
    samples=n,
    order=hash_array(ids),
    seed=[42, 4, r],
    cache=stamp["cache"],
  )
  np.save(dest / "order.npy", ids)
  gpu = torch.from_numpy(np.load(checked(f, stamp["cache"]), mmap_mode="c")).cuda()
  return gpu, torch.as_tensor(ids, device="cuda", dtype=torch.long), h


class Feed:
  def __init__(self, trainer, stop, chunk=1024):
    g, arm = trainer.g, trainer.arm
    self.chunk = chunk
    self.arm = arm
    self.start = 0 if arm == "BC" else BC
    key = keyname(g) + "-" + arm
    info = read(OUT / "preflight/orders.json")
    self.order = np.load(
      checked(mapping(g, arm), info["files"][key]["sha256"]), mmap_mode="r"
    )
    self.src = source()
    kinds = np.load(ROOT / "kinds.npy")
    self.types = kinds == info["names"].index("D4/G1/compressed")
    self.pool = {}
    if arm == "DA":
      for r in range(1, 3 if stop > ENDS[0] else 2):
        data, ids, meta = online(g, r)
        assert trainer.online.setdefault(str(r), meta) == meta
        self.pool[r] = (data, ids)
    self.shape = (chunk, self.order.shape[1], 638)
    self.host = [torch.empty(self.shape, pin_memory=True) for _ in range(2)]
    self.copy = torch.cuda.Stream()
    self.reusable = [torch.cuda.Event() for _ in range(2)]
    self.counter = 0

  def fetch(self, buf, lo, hi):
    begin = monotonic()
    ids = self.order[lo - self.start : hi - self.start]
    dest = self.host[buf][: hi - lo]
    flat = ids.reshape(-1)
    slots = np.argsort(flat, kind="stable").astype("i4")
    self.reusable[buf].synchronize()
    gather(self.src, flat[slots], dest.numpy(), slots, nt=16)
    part = masks(ids, self.types)
    counts = np.bincount(part.reshape(-1), minlength=5)
    identities = hash_array(ids)
    return buf, lo, hi, part, counts, identities, monotonic() - begin

  def device(self, row):
    buf, lo, hi, part, counts, h, io = row
    n = hi - lo
    with torch.cuda.stream(self.copy):
      b = self.host[buf][:n].to(device="cuda", non_blocking=True)
      self.reusable[buf].record(self.copy)
      if self.arm == "DA":
        r2 = lo >= ENDS[0]
        per = 256 if r2 else 1024
        start = (lo - BC) * 1024 if not r2 else 8192 * 1024 + (lo - ENDS[0]) * 256
        x, ids = self.pool[1]
        pieces = [b, x.index_select(0, ids[start : start + n * per]).view(n, per, 638)]
        part = np.pad(part, ((0, 0), (0, 1024)), constant_values=3)
        counts[3] = n * per
        if r2:
          start = (lo - ENDS[0]) * 768
          x, ids = self.pool[2]
          pieces.append(
            x.index_select(0, ids[start : start + n * 768]).view(n, 768, 638)
          )
          part[:, 1280:] = 4
          counts[4] = n * 768
        b = torch.cat(pieces, dim=1)
      assert counts.sum() == n * 2048
      flags = torch.from_numpy(
        (part[:, None] == np.arange(5)[None, :, None]).astype("f4")
      ).to("cuda", non_blocking=True)
      done = torch.cuda.Event()
      done.record(self.copy)
    return (
      b,
      flags,
      done,
      dict(start=lo + 1, step=hi, read_s=io, base_plan=h, counts=counts.tolist()),
    )

  def batches(self, lo, hi):
    # Double-buffer disk/CPU work. Submit the next copy before dispatching
    # the current graph when its host data are already ready.
    self.copy.wait_stream(torch.cuda.current_stream())

    def submit(i):
      buf = self.counter % 2
      self.counter += 1
      return thread.submit(self.fetch, buf, i, min(i + self.chunk, hi))

    with ThreadPoolExecutor(1) as thread:
      job = submit(lo)
      for i in range(lo, hi, self.chunk):
        start = monotonic()
        b, p, event, meta = self.device(job.result())
        if i + self.chunk < hi:
          job = submit(i + self.chunk)
        event.synchronize()
        meta["wait_s"] = monotonic() - start
        yield b, p, meta
