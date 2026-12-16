"""Refit a single pure MLP on fresh visits plus original demonstrations."""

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


def main():
  p = argparse.ArgumentParser()
  p.add_argument("root", type=Path)
  p.add_argument("stage", type=Path)
  p.add_argument("name")
  p.add_argument("parent", type=Path)
  p.add_argument("--data", default="old")
  p.add_argument("--visits", nargs="*", default=[])
  p.add_argument("--counts", nargs="*", type=int, default=[])
  p.add_argument("--base", type=int, default=240)
  p.add_argument("--steps", type=int, default=12288)
  p.add_argument("--lr", type=float, default=0.00014)
  p.add_argument("--weight", type=float, default=0.19)
  p.add_argument("--scale", type=float, default=1.0)
  p.add_argument("--seed", type=int, default=26121236)
  p.add_argument("--local", action="store_true")
  p.add_argument("--separate", action="store_true")
  p.add_argument("--projection", type=float, default=0.0)
  p.add_argument("--near-reference", action="store_true")
  p.add_argument("--steady", type=float, default=0.0)
  p.add_argument("--recovery", type=float, default=0.0)
  p.add_argument("--recovery-steps", type=int, default=32)
  p.add_argument("--clearance", type=float, default=0.0)
  p.add_argument("--hands", type=float, default=0.0)
  p.add_argument("--nearby", type=float, default=0.0)
  args = p.parse_args()
  assert len(args.visits) == len(args.counts)
  root = args.root
  plan = yaml.safe_load((root / "freeze/plan.yaml").read_text())
  folder = root / "training" / args.name
  folder.mkdir()
  torch.manual_seed(args.seed)
  rng = np.random.default_rng(args.seed)
  torch.backends.cuda.matmul.allow_tf32 = False
  model, scale = load(args.parent, "cuda")
  records = []
  groups = [args.data, *args.visits]
  batch = 2048
  counts = [batch - sum(args.counts), *args.counts]
  if min(counts) <= 0:
    raise ValueError("Invalid batch mixture")
  sizes = []
  for i, g in enumerate(groups):
    pool = read(root / "freeze" / f"compact_{g}.json")
    if i == 0 and args.base < len(pool):
      keep = rng.choice(len(pool), args.base, replace=False)
      pool = [pool[j] for j in sorted(keep)]
    verify(pool, root)
    sizes.append(sum(e["ticks"] for e in pool))
    records.append(pool)
  offset = 0
  data = torch.empty((sum(sizes), 580), device="cuda", dtype=torch.float16)
  path = folder / "indices.npy"
  indices = np.lib.format.open_memmap(
    path, mode="w+", dtype=np.int32, shape=(args.steps, batch)
  )
  col = 0
  exposure = []
  for i, (g, rows, num) in enumerate(zip(groups, records, counts, strict=True)):
    section = load_compact(rows, args.stage / g if i else args.stage)
    start = offset
    offset += len(section)
    data[start:offset].copy_(section)
    valid = ((section[:, 568:570].amax(1) > 0) & (section[:, 565] == 0)).cpu().numpy()
    if i and args.near_reference:
      # This policy has no IK output. Only use close Teacher preview starts.
      # This is a proximity check, not a proof of the same IK branch.
      scale_q = torch.tensor([0.005] * 2 + [0.025] * 14, device="cuda")
      cap = torch.tensor([0.060] * 2 + [0.180] * 14, device="cuda")
      close = (section[:, 420:436].float().abs() * scale_q < cap).all(1)
      close &= (section[:, 572:574] == 255).all(1) & (section[:, 568:570] == 255).all(1)
      print(g, "eligible before proximity filter", int(valid.sum()))
      valid &= close.cpu().numpy()
      np.save(folder / (g + "_eligible.npy"), valid)
    valid_indices = np.flatnonzero(valid).astype(np.int32)
    keys = rng.choice(valid_indices, size=(args.steps, num))
    indices[:, col : col + num] = keys + start
    col += num
    hits = np.bincount(keys.flatten(), minlength=len(section))
    bounds = np.cumsum([r["ticks"] for r in rows])
    print(
      g, len(rows), "valid", len(valid_indices), "unique sampled", int((hits > 0).sum())
    )
    for row, x, y in zip(rows, np.r_[0, bounds[:-1]], bounds, strict=True):
      exposure.append(
        dict(
          group=g,
          id=row["id"],
          start=int(x + start),
          ticks=row["ticks"],
          distinct=int((hits[x:y] > 0).sum()),
          total=int(hits[x:y].sum()),
          source_sha256=row["source_sha256"],
          compact_sha256=row["compact_sha256"],
        )
      )
    del section
  indices.flush()
  dump(folder / "training_exposure.json", exposure)
  source = root / "freeze/perturbations.npz"
  pairs = min(counts[0] // 3 * 3, 1152)
  config = dict(
    seed=args.seed,
    near_reference=(
      {g: sha(folder / (g + "_eligible.npy")) for g in args.visits}
      if args.near_reference
      else {}
    ),
    coherent=not args.local,
    parent=str(args.parent),
    parent_sha256=sha(args.parent),
    sampling=dict(
      sources=groups,
      counts=counts,
      indices=sha(path),
      exposure=sha(folder / "training_exposure.json"),
    ),
    layout=[384, model.policy.layout.width],
    parameters=model.policy.layout.size,
    optimizer=dict(
      updates=args.steps,
      batch_size=batch,
      lr=args.lr,
      clip=1.0,
      spatial_lr_multiplier=0.4,
      warmup=min(360, args.steps // 10),
    ),
    objective=plan["objective"],
    response=dict(
      **estimate(source),
      sha256=sha(source),
      weight=args.weight,
      pairs=pairs,
      motion=min(768, counts[0]),
      coherent_scale=args.scale,
      separate=args.separate,
      projection=args.projection,
      recovery=args.recovery,
      recovery_steps=args.recovery_steps,
    ),
  )
  steady = None
  if args.steady:
    source = root / "freeze/steady.npz"
    desc = read(source.with_suffix(".json"))
    assert sha(source) == desc["sha256"]
    with np.load(source) as f:
      allowed = np.flatnonzero(~f["reserved"] & f["valid"].all(1)).astype(np.int32)
      selected = rng.choice(allowed, size=(args.steps, 512))
      anchors = torch.tensor(
        np.column_stack((f["x"], f["labels"])), dtype=torch.float32, device="cuda"
      )
    file = folder / "steady_indices.npy"
    np.save(file, selected)
    config["steady"] = dict(
      sha256=desc["sha256"],
      weight=args.steady,
      draws=int(selected.size),
      distinct=len(np.unique(selected)),
      indices=sha(file),
      origin=desc["source"],
    )
    steady = (anchors, torch.from_numpy(selected).cuda())
  clearance = {}
  for label, weight in (
    ("clearance", args.clearance),
    ("hands", args.hands),
    ("nearby", args.nearby),
  ):
    if not weight:
      continue
    source = root / "freeze" / f"{label}.npz"
    desc = read(source.with_suffix(".json"))
    assert sha(source) == desc["sha256"]
    assert sha(root / "freeze/compact_all.json") == desc["train_manifest"]
    if model.policy.layout.dim != 384 or weight < 0:
      raise ValueError("Clearance anchors require 384 inputs and a positive weight")
    with np.load(source) as f:
      selected = rng.integers(desc["examples"], size=(args.steps, 256), dtype=np.int32)
      anchors = torch.as_tensor(
        np.column_stack((f["x"], f["action"], f["direction"], f["rate"])),
        dtype=torch.float32,
        device="cuda",
      )
    file = folder / f"{label}_indices.npy"
    np.save(file, selected)
    config[label] = dict(
      sha256=desc["sha256"],
      weight=weight,
      draws=int(selected.size),
      distinct=len(np.unique(selected)),
      indices=sha(file),
      origin=desc["source"],
    )
    clearance[label] = (anchors, torch.from_numpy(selected).cuda())
  train_bc(
    model,
    scale,
    data,
    indices,
    folder,
    config,
    save_steps=(args.steps // 2,),
    steady=steady,
    clearance=clearance,
  )


if __name__ == "__main__":
  main()
