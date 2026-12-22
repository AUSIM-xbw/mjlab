"""Shared BC and two independent forks. One optimizer step is one unit of progress."""

import argparse
import copy
import random
import tempfile
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from benchmark_v1.common import checked, digest, read, save, sha, table
from benchmark_v1.runtime import configure
from pilot06.base import ROOT

from .base import LOCK, OUT, REVIEW, N, manifest, roster
from .dataset import dataset, hash_array
from .model import LAMBDA, SEED, init, update, weights
from .runner import run

MIX = [[2048, 0, 0], [1024, 1024, 0], [1024, 768, 256]]
GROUPS = ["N0L0", "N0L1", "N1L0", "N1L1"]


def randomness():
  return (
    random.getstate(),
    np.random.get_state(),
    torch.get_rng_state(),
    torch.cuda.get_rng_state_all(),
  )


def restore(rng):
  random.setstate(rng[0])
  np.random.set_state(rng[1])
  torch.set_rng_state(rng[2])
  torch.cuda.set_rng_state_all(rng[3])


def signatures(sampler):
  rng = randomness()
  return digest(
    [
      str(rng[0]),
      str(rng[1][2:]),
      hash_array(rng[1][1]),
      hash_array(rng[2]),
      hash_array(rng[3][0]),
      hash_array(sampler.get_state()),
    ]
  )


def plan(args, group, ids):
  return dict(
    group=group,
    seed=args.seed,
    lr=args.lr,
    lambda_j=args.lambda_j,
    base=2 if args.mode == "smoke" else args.base_steps,
    segment=2 if args.mode == "smoke" else args.segment_steps,
    ticks=84 if args.mode == "smoke" else 4000,
    batch=2048,
    mix=MIX,
    optimizer="AdamW",
    weight_decay=0.01,
    schedule=args.schedule,
    fp32=True,
    sampler="CPU torch.randint replacement, BC / current / prior, manifest order then k",
    lock=LOCK,
    order=hash_array(ids),
    scale=sha(REVIEW / "scale.json"),
    samples=sha(REVIEW / "samples.csv"),
    roster=sha(REVIEW / "MZ2603_P01_roster.csv"),
  )


def gather(root, r, net, conf):
  folder = root / "DA" / f"round{r}"
  f = folder / "index.json"
  key = weights(net)
  if f.exists():
    meta = read(f)
    assert meta["frozen"] == key and meta["config"] == digest(conf)
    return meta
  rows = []
  batch = []
  ids = []
  snap = copy.deepcopy(net).eval().requires_grad_(False)
  picked: list[dict] = [
    dict(c, index=int(s["index"]))
    for c, s in zip(manifest(), roster(), strict=True)
    if s["r" + str(r)] == "1"
  ]
  assert len(picked) == 30
  if conf["ticks"] != 4000:
    picked = picked[:2]
  folder.mkdir(parents=True, exist_ok=True)
  t = monotonic()
  rng = randomness()
  for i in range(0, len(picked), 5):
    cases = picked[i : i + 5]
    lanes = run(ROOT, cases, snap, steps=conf["ticks"], label=True)
    for c, lane in zip(cases, lanes, strict=True):
      x, at = lane.samples()
      batch.append(x)
      ids.append(c["index"] * N + at)
      wave = folder / (c["id"] + ".npz")
      np.savez_compressed(wave, **lane.w)
      rows.append(
        dict(
          id=c["id"],
          ticks=len(lane.x),
          samples=len(at),
          termination=lane.reason or "complete",
          shadow_errors=lane.shadow.errors,
          unavailable=lane.shadow.unavailable,
          sha=sha(wave),
          frozen=key,
        )
      )
  restore(rng)
  assert weights(snap) == key == weights(net)
  cat = np.concatenate(batch)
  if not len(cat):
    raise ValueError(("No supervised interactions", rows))
  np.save(folder / "data.npy", cat)
  np.save(folder / "ids.npy", np.concatenate(ids))
  meta = dict(
    round=r,
    frozen=key,
    config=digest(conf),
    cases=rows,
    seconds=monotonic() - t,
    samples=len(cat),
    data=sha(folder / "data.npy"),
    ids=sha(folder / "ids.npy"),
  )
  save(f, meta)
  return meta


class Trainer:
  def __init__(self, conf, root, data, ids):
    self.conf = conf
    self.root = root
    self.sets = {0: (data, ids)}
    self.net = init(conf["group"][:2], conf["seed"])
    self.opt = torch.optim.AdamW(
      self.net.parameters(), lr=conf["lr"], weight_decay=conf["weight_decay"]
    )
    self.schedule = (
      torch.optim.lr_scheduler.CosineAnnealingLR(
        self.opt, conf["base"] + 2 * conf["segment"]
      )
      if conf["schedule"] == "cosine"
      else torch.optim.lr_scheduler.LambdaLR(self.opt, lambda _: 1.0)
    )
    self.sample = torch.Generator().manual_seed(conf["seed"] + 1)
    self.steps = 0
    self.arm = "base"
    self.caches = {}
    self.log = []

  def restore(self, p, arm):
    ck = torch.load(p, map_location="cpu", weights_only=False)
    assert ck["config"] == self.conf and ck["arm"] in ("base", arm)
    self.net.load_state_dict(ck["network"])
    self.opt.load_state_dict(ck["optimizer"])
    self.schedule.load_state_dict(ck["scheduler"])
    self.sample.set_state(ck["sampler"])
    self.steps = ck["steps"]
    self.caches = ck["caches"]
    self.arm = arm
    self.log = ck["log"]
    for r in self.caches:
      self.load(r)
    restore(ck["rng"])
    assert (
      self.steps == self.schedule.last_epoch
      and signatures(self.sample) == ck["random_signature"]
    )

  def checkpoint(self, p):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".part")
    torch.save(
      dict(
        config=self.conf,
        arm=self.arm,
        network=self.net.state_dict(),
        optimizer=self.opt.state_dict(),
        scheduler=self.schedule.state_dict(),
        steps=self.steps,
        sampler=self.sample.get_state(),
        rng=randomness(),
        random_signature=signatures(self.sample),
        caches=self.caches,
        log=self.log,
      ),
      tmp,
    )
    tmp.replace(p)

  def load(self, r):
    meta = self.caches[r]
    folder = self.root / "DA" / f"round{r}"
    assert read(folder / "index.json") == meta
    a = np.load(checked(folder / "data.npy", meta["data"]))
    ids = np.load(checked(folder / "ids.npy", meta["ids"]))
    self.sets[r] = torch.from_numpy(a).cuda(), ids

  def step(self, r):
    if r and self.arm == "DA" and r not in self.caches:
      self.caches[r] = gather(self.root, r, self.net, self.conf)
      self.load(r)
    chunks = []
    sources = []
    mix = MIX[r if self.arm == "DA" else 0]
    for n, j in zip(mix, [0, r, r - 1], strict=True):
      if n:
        data, ids = self.sets[j]
        idx = torch.randint(len(data), (n,), generator=self.sample)
        chunks.append(data[idx.cuda()])
        sources.append(hash_array(ids[idx.numpy()]))
    b = torch.cat(chunks)
    rate = self.opt.param_groups[0]["lr"]
    row = update(self.net, b, self.opt, self.conf["group"][2:], self.conf["lambda_j"])
    if row is None:
      return
    self.schedule.step()
    self.steps += 1
    self.log.append(
      dict(
        branch=self.arm,
        segment=r,
        step=self.steps,
        mix="/".join(map(str, mix)),
        lr=rate,
        batch=digest(sources),
        **row,
      )
    )

  def until(self, n, period=0):
    base = self.conf["base"]
    while self.steps < n:
      r = 0 if self.steps < base else 1 + (self.steps - base) // self.conf["segment"]
      self.step(r)
      if period and self.steps % period == 0:
        self.checkpoint(self.root / self.arm / "latest.pt")
        print(self.arm, self.log[-1], flush=True)


def validate(a, b):
  assert a.log == b.log and weights(a.net) == weights(b.net)
  assert signatures(a.sample) == signatures(b.sample)
  assert a.schedule.state_dict() == b.schedule.state_dict()
  for p, q in zip(a.net.parameters(), b.net.parameters(), strict=True):
    for k, v in a.opt.state[p].items():
      assert torch.equal(v, b.opt.state[q][k]), k
    assert a.opt.state[p]["step"].item() == a.steps


def experiment(root, conf, x, ids, mode, arm):
  root.mkdir(exist_ok=True, parents=True)
  cfg = root / "config.json"
  if cfg.exists():
    assert read(cfg) == conf
  else:
    save(cfg, conf)
  base, seg = conf["base"], conf["segment"]
  smoke = mode == "smoke"
  fork = root / "base/end.pt"

  def trainer():
    return Trainer(conf, root, x, ids)

  if not fork.exists():
    bc = trainer()
    latest = root / "base/latest.pt"
    if latest.exists():
      bc.restore(latest, "base")
    bc.until(base, 0 if smoke else 128)
    bc.checkpoint(fork)
  if arm == "base":
    return
  origin = sha(fork)
  rows = []
  proof = []
  for name in ["BC", "DA"] if arm == "both" else [arm]:
    branch = trainer()
    last = root / name / "latest.pt"
    path = last if last.exists() else fork
    branch.restore(path, name)
    initial = weights(branch.net)
    rng = signatures(branch.sample)
    for r in [1, 2]:
      end = base + r * seg
      if branch.steps >= end:
        continue
      branch.until(end, 0 if smoke else 128)
      branch.checkpoint(root / name / f"segment{r}.pt")
      branch.checkpoint(last)
      if smoke:
        trial = trainer()
        trial.restore(fork if r == 1 else root / name / "segment1.pt", name)
        trial.until(end - 1)
        before = signatures(trial.sample)
        trial.checkpoint(root / name / "stopped.pt")
        resumed = trainer()
        resumed.restore(root / name / "stopped.pt", name)
        assert before == signatures(resumed.sample)
        resumed.until(end)
        validate(branch, resumed)
        proof.append(
          dict(
            branch=name,
            segment=r,
            step=end,
            resume=end - 1,
            initial=initial,
            fork_rng=rng,
            state=weights(branch.net),
            sampler=before,
            next_batch=branch.log[-1]["batch"],
            lr=branch.log[-1]["lr"],
            exact=True,
            adam_steps=end,
            checkpoint_bytes=last.stat().st_size,
          )
        )
    assert sha(fork) == origin
    rows += branch.log
    table(root / name / "updates.csv", branch.log)
    if smoke and name == "DA":
      meta = list(branch.caches.values())
      assert meta[0]["frozen"] == initial and meta[1]["frozen"] != initial
      save(REVIEW / "collection.json", meta)
  if smoke:
    assert (
      proof[0]["initial"] == proof[2]["initial"]
      and proof[0]["fork_rng"] == proof[2]["fork_rng"]
    )
    assert proof[1]["state"] != proof[3]["state"]
    assert proof[2]["state"] == meta[1]["frozen"]
    table(REVIEW / "resume.csv", proof)
    table(REVIEW / "branches.csv", rows)


def main():
  p = argparse.ArgumentParser()
  p.add_argument("mode", choices=["smoke", "formal", "resume"])
  p.add_argument("--group", choices=[*GROUPS, "all"], default="all")
  p.add_argument("--arm", choices=["base", "BC", "DA", "both"], default="both")
  p.add_argument("--seed", type=int, default=SEED)
  p.add_argument("--base-steps", type=int, default=8192)
  p.add_argument("--segment-steps", type=int, default=512)
  p.add_argument("--lr", type=float, default=0.0003)
  p.add_argument("--lambda-j", type=float, default=LAMBDA)
  p.add_argument("--schedule", choices=["cosine", "constant"], default="cosine")
  args = p.parse_args()
  configure()
  torch.use_deterministic_algorithms(True)
  t = monotonic()
  train, tags = dataset("Train", False)
  ids = tags["id"]
  for group in (
    ["N0L1"]
    if args.mode == "smoke"
    else GROUPS
    if args.group == "all"
    else [args.group]
  ):
    random.seed(args.seed)
    np.random.seed(args.seed)
    conf = plan(args, group, ids)
    if args.mode == "smoke":
      with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        experiment(Path(tmp), conf, train, ids, args.mode, "both")
        size = sum(p.stat().st_size for p in Path(tmp).rglob("*") if p.is_file())
      save(
        REVIEW / "smoke.json",
        dict(
          config=conf,
          seconds=monotonic() - t,
          peak_bytes=torch.cuda.max_memory_allocated(),
          scratch_bytes=size,
          discarded=not Path(tmp).exists(),
        ),
      )
    else:
      folder = OUT / "formal" / group
      if args.mode == "resume" and not (folder / "config.json").is_file():
        raise FileNotFoundError(folder)
      experiment(folder, conf, train, ids, args.mode, args.arm)


if __name__ == "__main__":
  main()
