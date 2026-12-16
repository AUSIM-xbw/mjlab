"""Whole-Train behavioral cloning. Record every sampled native decision."""

import argparse
from pathlib import Path

import numpy as np
import torch
import yaml

from mjlab.tasks.mz2603_distillation.unified.pure_mlp.model import load
from mjlab.tasks.mz2603_distillation.unified.pure_mlp.packed import load_compact
from mjlab.tasks.mz2603_distillation.unified.pure_mlp.response import estimate
from mjlab.tasks.mz2603_distillation.unified.pure_mlp.training import train_bc, verify
from mjlab.tasks.mz2603_distillation.unified.timed.corpus import dump, read, sha


def draw(folder, data, rows, seed, updates, batch):
  rng = np.random.default_rng(seed)
  valid = ((data[:, 568:570].amax(1) > 0) & (data[:, 565] == 0)).cpu().numpy()
  if int(valid.sum()) != sum(r["eligible"] for r in rows):
    raise ValueError("Unexpected eligibility after packing")
  available = np.flatnonzero(valid).astype(np.int32)
  file = folder / "indices.npy"
  picks = np.lib.format.open_memmap(
    file, mode="w+", dtype=np.int32, shape=(updates, batch)
  )
  flat = picks.reshape(-1)
  for start in range(0, len(flat), len(available)):
    rng.shuffle(available)
    count = min(len(available), len(flat) - start)
    flat[start : start + count] = available[:count]
  picks.flush()
  hits = np.bincount(flat, minlength=len(data))
  sizes = np.array([e["ticks"] for e in rows])
  ends = np.cumsum(sizes)
  exposure = []
  for e, i, j in zip(rows, ends - sizes, ends, strict=True):
    count = hits[i:j]
    exposure.append(
      dict(
        id=e["id"],
        start=int(i),
        ticks=int(j - i),
        examples=int(count.sum()),
        eligible=e["eligible"],
        unique=int((count > 0).sum()),
        max_count=int(np.max(count)),
        source_sha256=e["source_sha256"],
        sha256=e["compact_sha256"],
      )
    )
  dump(folder / "training_exposure.json", exposure)
  report = dict(
    path=str(file),
    sha256=sha(file),
    distinct=int((hits > 0).sum()),
    eligible=int(valid.sum()),
    draws=int(hits.sum()),
    max_repeat=int(np.max(hits)),
    records=len(rows),
    exposure_sha256=sha(folder / "training_exposure.json"),
  )
  print("exposure", report)
  return picks, report


def main():
  p = argparse.ArgumentParser()
  p.add_argument("root", type=Path)
  p.add_argument("stage", type=Path)
  p.add_argument("name")
  p.add_argument("parent", type=Path)
  p.add_argument("--data", default="old")
  p.add_argument("--steps", type=int, default=32768)
  p.add_argument("--batch", type=int, default=2048)
  p.add_argument("--lr", type=float, default=0.00024)
  p.add_argument("--weight", type=float, default=0.055)
  p.add_argument("--pairs", type=int, default=1152)
  p.add_argument("--seed", type=int, default=26121224)
  p.add_argument("--coherent", action="store_true")
  p.add_argument("--spatial-lr", type=float, default=0.25)
  p.add_argument("--probe", action="store_true")
  p.add_argument("--separate", action="store_true")
  p.add_argument("--projection", type=float, default=0.0)
  args = p.parse_args()
  root = args.root
  plan = yaml.safe_load((root / "freeze/plan.yaml").read_text())
  folder = root / "training" / args.name
  folder.mkdir()
  manifest = root / "freeze" / f"compact_{args.data}.json"
  rows = read(manifest)
  if args.probe:
    rows = rows[:5]
  verify(rows, root)
  torch.manual_seed(args.seed)
  torch.backends.cuda.matmul.allow_tf32 = False
  model, scale = load(args.parent, "cuda")
  assert model.policy.layout.dim == 384
  data = load_compact(rows, args.stage)
  indices, report = draw(folder, data, rows, args.seed, args.steps, args.batch)
  source = root / "freeze/perturbations.npz"
  response = (
    dict(
      **estimate(source),
      sha256=sha(source),
      weight=args.weight,
      pairs=args.pairs,
      separate=args.separate,
      projection=args.projection,
    )
    if args.weight
    else None
  )
  config = dict(
    seed=args.seed,
    parent=str(args.parent),
    parent_sha256=sha(args.parent),
    manifest=sha(manifest),
    sampling=report,
    layout=[384, model.policy.layout.width],
    parameters=model.policy.layout.size,
    optimizer=dict(
      updates=args.steps,
      batch_size=args.batch,
      lr=args.lr,
      clip=1.0,
      spatial_lr_multiplier=args.spatial_lr,
      warmup=min(640, args.steps // 10),
    ),
    objective=plan["objective"],
    response=response,
    coherent=args.coherent,
  )
  train_bc(
    model,
    scale,
    data,
    indices,
    folder,
    config,
    save_steps=[args.steps * i // 4 for i in range(1, 4)],
  )


if __name__ == "__main__":
  main()
