"""Counted steps, recoverable named states and diagnostics outside the update graph."""

import resource
import shutil
import sys
from time import monotonic

import numpy as np
import torch
from benchmark_v1.common import checked, load, read, rows, save, sha, table
from p01.model import weights
from p01.train import randomness, restore
from p01b.learning import Terms, adam_steps, select, setup

from .core import BC, ENDS, OUT, SSD, STEPS, TT, checkpoint, name
from .engine import FIELDS, PARTS, PREF, SUMS, Trainer, rate
from .feed import Feed
from .offline import fixed, fixed_data

SEGMENT = 4096
TRAIN = OUT / "train"


def gradients(net, b, p, tag, stage):
  params = list(net.parameters())

  def grad(s):
    return torch.cat(
      [x.flatten() for x in torch.autograd.grad(s, params, retain_graph=True)]
    )

  out = []
  for j, (x, partition) in enumerate(zip(b, p, strict=True)):
    terms = Terms(net, net(x[:, :514]), x)
    total = grad(select(terms.mean(), "L1"))
    assert torch.isfinite(total).all()
    for group, mask in zip(PARTS, partition, strict=True):
      if not mask.any():
        continue
      local = terms.mean(mask, whole=True)
      cost = select(local, "L1")
      part = grad(cost)
      other = total - part
      cosine = torch.nn.functional.cosine_similarity(part, other, dim=0)
      a = part.norm().item()
      d = other.norm().item()
      t = total.norm().item()
      out.append(
        dict(
          endpoint=tag,
          probe=stage,
          batch=j,
          part=group,
          n=int(mask.sum()),
          axes=int(terms.count[0]),
          left=int(terms.count[1]),
          right=int(terms.count[2]),
          L0=local[0].item(),
          geometry=(cost - local[0]).item(),
          loss=cost.item(),
          norm=a,
          rest=d,
          cosine=cosine.item() if a and d else None,
          total=t,
          clip=t > 1,
          part_over_one=a > 1,
          rest_over_one=d > 1,
        )
      )
  return out


def destination(g, arm):
  return TT / "curves" / g / arm


def recover(g, arm, stop):
  options = []
  for t in STEPS if arm == "BC" else ENDS:
    path = checkpoint(g, arm, t)
    if t <= stop and path.with_suffix(".json").exists():
      options.append((t, path))
  for file in (TT / "resume" / g / arm).glob("*.json"):
    m = read(file)
    if m["step"] <= stop and sha(file.with_suffix(".pt")) == m["sha256"]:
      options.append((m["step"], file.with_suffix(".pt")))
  if options:
    return max(options, key=lambda x: x[0])[1]
  return checkpoint(g, "BC", 0 if arm == "BC" else BC)


def record(g, arm, t, values, rates):
  root = destination(g, arm)
  root.mkdir(exist_ok=True, parents=True)
  with (root / f"{t}.tmp").open("wb") as f:
    np.savez_compressed(f, updates=values, rates=rates)
  (root / f"{t}.tmp").replace(root / f"{t}.npz")
  return root / f"{t}.npz"


def stats(meta, log):
  d = dict(meta)
  d.update({field: log[:, i].mean(dtype="f8") for i, field in enumerate(FIELDS[:5])})
  d.update(clipped=int((log[:, 4] > 1).sum()), max_norm=log[:, 4].max())
  for j, k in enumerate(PARTS):
    chunk = log[:, 8 + j * 8 : 16 + j * 8].astype("f8")
    d.update({k + "_" + z: v for z, v in zip(SUMS, chunk.sum(0), strict=True)})
    action = chunk[:, 3] / log[:, 5]
    geo = (
      (chunk[:, 4:8].reshape(-1, 2, 2) / np.maximum(1, log[:, 6:8, None])).sum((1, 2))
      * 0.0375
      / np.maximum(1, (log[:, 6:8] > 0).sum(1))
    )
    d.update({k + "_action_share": action.mean(), k + "_geom_share": geo.mean()})
  total = sum(v for k, v in d.items() if k.endswith("_share"))
  np.testing.assert_allclose(total, d["total"], rtol=1e-4, atol=2e-7)
  return d


def validate(model, b, stage):
  rng = randomness()
  model.eval()
  metrics = fixed(model, b, stage)
  table(TT / "validation/periodic" / (stage + ".csv"), metrics)
  model.train()
  restore(rng)
  return metrics[-1]["total"]


def publish(g, arm, t, trainer):
  if t in (*STEPS, *ENDS):
    f = checkpoint(g, arm, t)
    assert not f.with_suffix(".json").exists()
    trainer.save(f)
    m = read(f.with_suffix(".json"))
    save(TRAIN / "states" / (name(g, arm, t) + ".json"), m)
    print("ENDPOINT", m["id"], m["weights"], m["sha256"])
  else:
    root = TT / "resume" / g / arm
    trainer.save(root / f"slot-{(t // SEGMENT) % 3}.pt")


def train(g, arm, stop):
  setup()
  tic = monotonic()
  assert read(PREF / "ready.json")["formal"] == sha(PREF / "formal.json")
  if g != "B" or arm != "BC" or stop > 8192:
    assert read(PREF / "B-8192.json")["checked"]
  f = recover(g, arm, stop)
  trainer = Trainer(g, arm, f)
  print("RESTORE", f, trainer.t, stop)
  if trainer.t == stop:
    return
  assert trainer.t % SEGMENT == 0 and trainer.t < stop
  if arm != "BC":
    checked(checkpoint(g, "BC", BC), trainer.parent)
  data = Feed(trainer, stop)
  val = fixed_data()
  run = trainer.start()
  orig = trainer.t
  root = destination(g, arm)
  start = monotonic()
  current = []
  probe = None
  print("READY", g, arm, orig, round(start - tic, 2))
  for b, p, meta in data.batches(orig, stop):
    lo = trainer.t
    hi = meta["step"]
    assert lo == meta["start"] - 1 and hi - lo == len(b)
    if (
      (arm == "BC" and lo == 0)
      or (arm == "DA" and lo == orig)
      or (arm == "BCplus" and lo == BC)
    ):
      probe = b[:8].clone(), p[:8].clone()
      key = name(g, arm, lo)
      if lo == 0:
        validate(trainer.net, val, key)
      table(
        TRAIN / "gradients" / (key + "-pre.csv"),
        gradients(trainer.net, *probe, key, "incoming"),
      )
    if arm == "BC" and probe is None and lo > 0:
      idx = data.order[:8]
      from .cache import gather
      from .feed import masks

      x = (
        torch.from_numpy(gather(data.src, idx.ravel(), nt=8)).cuda().view(8, 2048, 638)
      )
      mask = masks(idx, data.types)
      flags = torch.from_numpy(
        (mask[:, None] == np.arange(5)[None, :, None]).astype("f4")
      ).cuda()
      probe = x, flags
    tr = monotonic()
    lr, log = run.train(lo, b, p)
    elapsed = monotonic() - tr
    assert np.array_equal(
      log[:, 5:8], log[:, 8:].reshape(len(log), len(PARTS), 8)[:, :, :3].sum(1)
    )
    axes = np.sum(log[:, 8:].reshape(len(log), len(PARTS), 8)[:, :, 0], axis=0)
    np.testing.assert_array_equal(axes[:3], np.array(meta["counts"][:3]) * 16)
    assert np.all(axes[3:] <= np.array(meta["counts"][3:]) * 16)
    trainer.t = hi
    meta.update(
      train_s=elapsed,
      sps=len(log) / elapsed,
      group=g,
      arm=arm,
      lr=lr[-1],
      origin=orig,
      elapsed=monotonic() - tic,
      gpu_bytes=torch.cuda.max_memory_reserved(),
      peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
      disk_free=shutil.disk_usage(SSD).free,
    )
    current.append((lr, log, stats(meta, log)))
    if hi % SEGMENT == 0:
      assert adam_steps(trainer.opt) == hi
      stage = name(g, arm, hi)
      balanced = validate(trainer.net, val, stage)
      if (arm == "BC" and hi in [8192, 65536, BC]) or (arm != "BC" and hi in ENDS):
        if probe is None:
          probe = b[:8].clone(), p[:8].clone()
        table(
          TRAIN / "gradients" / (stage + "-post.csv"),
          gradients(trainer.net, *probe, stage, "fixed" if arm == "BC" else "outgoing"),
        )
      path = record(
        g,
        arm,
        hi,
        np.concatenate([x[1] for x in current]),
        np.concatenate([x[0] for x in current]),
      )
      save(
        root / f"{hi}.json",
        dict(
          blocks=[x[2] for x in current],
          sha256=sha(path),
          balance=balanced,
          seconds=monotonic() - start,
        ),
      )
      publish(g, arm, hi, trainer)
      print(
        "TRAIN",
        g,
        arm,
        hi,
        "loss",
        round(current[-1][2]["total"], 6),
        "probe",
        round(balanced, 6),
        "wait",
        round(sum(x[2]["wait_s"] for x in current), 2),
        "seconds",
        round(monotonic() - start, 2),
        "wall",
        round(monotonic() - tic, 2),
      )
      current.clear()
      start = monotonic()
    del b, p
  assert trainer.t == stop
  if trainer.parent:
    checked(checkpoint(g, "BC", BC), trainer.parent)


def first():
  tag = name("B", "BC", 8192)
  ep = read(OUT / "benchmark" / tag / "endpoint.json")
  m = read(checkpoint("B", "BC", 8192).with_suffix(".json"))
  assert (
    ep["weights"]
    == m["weights"]
    != read(checkpoint("B", "BC", 0).with_suffix(".json"))["weights"]
  )
  assert ep["calibration"] == 8 and ep["tests"] == 16 and ep["teacher_calls"] == 0
  tr = Trainer("B", "BC", checkpoint("B", "BC", 8192))
  assert tr.t == adam_steps(tr.opt) == 8192
  root = destination("B", "BC")
  durations = []
  counts = np.zeros(5, dtype="i8")
  for t in (4096, 8192):
    a = read(root / f"{t}.json")
    x = load(checked(root / f"{t}.npz", a["sha256"]))
    assert np.isfinite(x["updates"]).all()
    np.testing.assert_array_equal([rate(i) for i in range(t - 4095, t + 1)], x["rates"])
    for v in a["blocks"]:
      counts += v["counts"]
      durations.append(v["train_s"] + v["wait_s"])
  assert counts.sum() == 8192 * 2048 and not counts[2:].any()
  assert len(rows(OUT / "benchmark" / tag / "runs.csv")) == 24
  assert read(OUT / "benchmark" / tag / "scored.json")["counts"]["support"] == 32
  save(
    PREF / "B-8192.json",
    dict(
      checked=True,
      consumed=counts,
      train_wait_s=sum(durations),
      throughput=8192 / sum(durations),
      next=rate(8193),
      checkpoint=m["sha256"],
      weights=weights(tr.net),
      tau=ep["tau_ms"],
    ),
  )


if __name__ == "__main__":
  if sys.argv[1] == "audit":
    first()
  else:
    train(sys.argv[1], sys.argv[2], int(sys.argv[3]))
