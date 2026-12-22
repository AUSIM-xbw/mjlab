"""Fixed-budget updates. Collection and evaluation run in other processes."""

import argparse
from time import monotonic

import numpy as np
import torch
from benchmark_v1.common import checked, load, read, save, sha, table
from p01.base import N, roster
from p01.dataset import hash_array

from .common import CACHE, GROUPS, OFFLINE, PB, REPORT, ckpt, name
from .learning import Trainer, gpu_data, rate, setup, update
from .probes import diagnostics, fixed
from .sampling import shuffle

# First three whole-batch objective components, followed by raw sufficient statistics.
HEADER = ["L0", "LJp", "LJw", "total", "norm", "axes", "left", "right"]
PARTS = ["regular", "compressed", "D4_030", "demo", "round1", "round2"]
COMPONENTS = ["axes", "left", "right", "action", "L_p", "L_w", "R_p", "R_w"]
COLUMNS = HEADER + [f"{g}_{k}" for g in PARTS for k in COMPONENTS]


class Pools:
  def __init__(self):
    audit = read(REPORT / "preflight/data.json")["splits"]["Train"]
    assert sha(CACHE / "Train.npz") == audit["tags"]
    self.tags = load(CACHE / "Train.npz")
    self.train = gpu_data("Train")
    self.order = np.load(
      checked(CACHE / "order.npy", read(REPORT / "preflight/sampler.json")["order"])
    )
    self.seq = torch.as_tensor(self.order.astype("int64"), device="cuda")
    self.compressed = torch.tensor(
      [r["kind"] == "compressed" for r in roster()], device="cuda"
    )
    self.focus = torch.tensor([r["id"] == "D4_030" for r in roster()], device="cuda")
    self.ids = torch.as_tensor(self.tags["id"], device="cuda")
    self.rounds = {}

  def online(self, group, r):
    path = PB / "online" / group / f"round{r}"
    meta = read(path / "index.json")
    assert (
      meta["frozen"]
      == read(
        ckpt(group, "BC" if r == 1 else "DA", 8192 if r == 1 else 8704).with_suffix(
          ".json"
        )
      )["weights"]
    )
    ix = np.load(checked(path / "ids.npy", meta["ids"]))
    x = np.load(checked(path / "data.npy", meta["data"]))
    assert len(x) == len(ix) == meta["samples"] and len(ix) > 0
    plan = shuffle(
      len(x), 512 * (1024 + 256 if r == 1 else 768), (4, GROUPS.index(group), r)
    )
    np.save(path / "order.npy", plan)
    self.rounds[r] = [
      torch.tensor(x, device="cuda"),
      torch.tensor(ix, device="cuda"),
      torch.tensor(plan, dtype=torch.long, device="cuda"),
      dict(
        frozen=meta["frozen"],
        data=meta["data"],
        ids=meta["ids"],
        order=hash_array(plan),
        size=len(ix),
      ),
    ]

  def batch(self, t, arm):
    u = t - 8193
    half = arm == "DA"
    order = self.seq[t - 1, : 1024 if half else 2048]
    samples = [self.train.index_select(0, order)]
    token = [self.ids[order]]
    origins = [torch.zeros_like(order)]
    if half:
      picks = (
        [(1, u * 1024, 1024)]
        if u < 512
        else [(2, (u - 512) * 768, 768), (1, 512 * 1024 + (u - 512) * 256, 256)]
      )
      for r, start, n in picks:
        data, ids, seq, _ = self.rounds[r]
        ix = seq[start : start + n]
        samples.append(data.index_select(0, ix))
        token.append(ids[ix])
        origins.append(torch.full_like(ix, r))
    ids = torch.cat(token)
    sources = torch.cat(origins)
    compressed = self.compressed[ids // N]
    special = self.focus[ids // N]
    partitions = torch.stack(
      [~compressed, compressed, special, sources == 0, sources == 1, sources == 2]
    )
    return torch.cat(samples), partitions, ids, sources


def execute(pool, group, arm, goal):
  folder = PB / "models" / group / arm
  folder.mkdir(parents=True, exist_ok=True)
  latest = folder / "latest.pt"
  checkpoints = [
    ckpt(group, arm, j)
    for j in (*OFFLINE, 8704, 9216)
    if j <= goal and ckpt(group, arm, j).exists()
  ]
  start = (
    (PB / "models" / (group[:2] + "-seed42.pt"))
    if arm == "BC"
    else ckpt(group, "BC", 8192)
  )
  if latest.exists():
    checkpoints.append(latest)
  path = max(checkpoints, key=lambda f: f.stat().st_mtime_ns) if checkpoints else start
  if arm == "BC" and path == start:
    h = read(REPORT / "preflight/ready.json")["init"][int(group[1])]["initial_file"]
    checked(path, h)
  trainer = Trainer(group, arm, path)
  print(group, arm, "loaded", path, trainer.t, trainer.origin)
  if trainer.t >= goal:
    return
  if arm == "DA":
    pool.rounds = {}
    for r in range(1, 2 + int(goal > 8704)):
      pool.online(group, r)
      proof = pool.rounds[r][-1]
      assert trainer.pool.setdefault(r, proof) == proof
  t0 = monotonic()
  begin = trainer.t
  start_time = t0
  curves = REPORT / "train"
  diag = curves / "actual_probes"
  timers = 0.0
  for step in range(begin + 1, goal + 1):
    b, parts, ids, sources = pool.batch(step, arm)
    if step % 512 == 0 or step in (1, 8193, 8705):
      label = name(group, arm, step)
      values = diagnostics(
        trainer.net,
        b,
        label,
        f"pre_update_{step}",
        strata={"compressed": parts[1], "regular": parts[0]},
      )
      if arm == "DA":
        values += diagnostics(
          trainer.net,
          b,
          label,
          f"focus_{step}",
          strata={
            "online_D4_030": parts[2] & ~parts[3],
            "others": ~(parts[2] & ~parts[3]),
          },
        )
      table(diag / (label + ".csv"), values)
    vals = update(trainer.net, trainer.opt, b, group[2:], step, parts)
    trainer.t = step
    data = vals.cpu().numpy()
    if not np.isfinite(data).all() or data[5] < 1:
      raise ValueError((group, arm, step, data))
    trainer.logs.append(
      dict(
        group=group,
        arm=arm,
        step=step,
        lr=rate(step),
        batch=hash_array(torch.stack([ids, sources]).cpu().numpy()),
        bc_index=hash_array(pool.order[step - 1, : 1024 if arm == "DA" else 2048]),
        **dict(zip(COLUMNS, map(float, data), strict=True)),
      )
    )
    if step % 256 == 0:
      now = monotonic()
      timers += now - start_time
      print(
        group,
        arm,
        step,
        "s",
        round(now - t0, 2),
        "norm",
        round(float(data[4]), 5),
        "loss",
        round(float(data[3]), 6),
      )
      endpoint = step in (*OFFLINE, 8704, 9216)
      p = ckpt(group, arm, step) if endpoint else latest
      w = trainer.save(p)
      if endpoint:
        tag = p.stem
        meta = dict(
          id=tag,
          group=group,
          arm=arm,
          step=step,
          adam=step,
          weights=w,
          origin=trainer.origin,
          lr=rate(step),
          path=p,
          sha256=sha(p),
          bytes=p.stat().st_size,
          interval_updates=step - begin,
          elapsed_sec=now - t0,
          training_sec=timers,
          source=sha(start),
          peak_gpu=torch.cuda.max_memory_allocated(),
        )
        table(
          curves / "updates" / (tag + ".csv"),
          trainer.logs[
            -min(
              step,
              step - trainer.logs[0]["step"] + 1,
              step - (max([q for q in (*OFFLINE, 8704, 9216) if q < step], default=0)),
            ) :
          ],
        )
        if step in (1024, 8192, 9216):
          table(
            curves / "probes" / (tag + ".csv"),
            fixed(trainer.net, pool.train, pool.tags, tag),
          )
        save(p.with_suffix(".json"), meta)
        save(curves / "endpoints" / (tag + ".json"), meta)
      start_time = monotonic()
  table(PB / "logs" / (group + "-" + arm + ".csv"), trainer.logs)


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("arm", choices=["BC", "DA", "BCplus"])
  parser.add_argument("groups", nargs="*", default=GROUPS)
  parser.add_argument("--until", type=int, choices=(8704, 9216))
  args = parser.parse_args()
  setup()
  gate = read(REPORT / "preflight/ready.json")
  checked(REPORT / "config/formal.json", gate["config"])
  if args.arm != "BC":
    assert all(ckpt(g, "BC", 8192).with_suffix(".json").exists() for g in GROUPS)
  pools = Pools()
  for g in args.groups:
    assert g in GROUPS
    execute(pools, g, args.arm, 8192 if args.arm == "BC" else args.until or 9216)
  print("TRAIN COMPLETE", args.arm, args.groups)


if __name__ == "__main__":
  main()
