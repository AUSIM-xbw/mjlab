"""Run paired input/capacity experiments on a fixed Train recording subset."""

import argparse
from pathlib import Path

import numpy as np
import torch
import yaml

from mjlab.tasks.mz2603_distillation.unified.pure_mlp.features import stats
from mjlab.tasks.mz2603_distillation.unified.pure_mlp.model import Layout, TrainingModel
from mjlab.tasks.mz2603_distillation.unified.pure_mlp.training import (
  eligible,
  ingest,
  train_bc,
  verify,
)
from mjlab.tasks.mz2603_distillation.unified.timed.corpus import dump, read, sha


def design(root, folder, rows, data, ends, plan):
  cfg = plan["screen"]
  seed = plan["seed"]
  rng = np.random.default_rng(seed)
  blocks = np.array([e["id"] >= 100000 for e in rows])
  hold = np.zeros(len(rows), bool)
  for i, k in enumerate(cfg["offline_calibration_train"]):
    hold[rng.choice(np.flatnonzero(blocks == i), k, replace=False)] = True
  valid = eligible(data).cpu().numpy()
  sizes = np.diff(np.r_[0, ends])
  calibration = np.repeat(hold, sizes)
  check = np.flatnonzero(valid & calibration)
  train = np.flatnonzero(valid & ~calibration)
  shape = (cfg["updates"], cfg["batch_size"])
  indices = rng.choice(train, size=shape, replace=True).astype(np.int32)
  hits = np.bincount(indices.ravel(), minlength=len(valid))
  onset = ends - sizes
  assert not hits[calibration].any()
  exposure = [
    dict(
      id=e["id"],
      sha256=e["cache_sha256"],
      start=int(begin),
      ticks=e["ticks"],
      calibration=bool(h),
      examples=int(hits[begin:end].sum()),
      distinct=int((hits[begin:end] > 0).sum()),
    )
    for e, begin, end, h in zip(rows, onset, ends, hold, strict=True)
  ]
  exposure_file = folder / "training_exposure.json"
  file = folder / "indices.npy"
  if file.exists():
    if not np.array_equal(indices, np.load(file)) or read(exposure_file) != exposure:
      raise ValueError("Paired sample set changed")
  else:
    np.save(file, indices)
    dump(exposure_file, exposure)
  print(
    "samples",
    indices.shape,
    "Train",
    len(train),
    "calibration",
    len(check),
    "unique",
    int((hits > 0).sum()),
  )
  return (
    indices,
    torch.as_tensor(check, device="cuda"),
    dict(
      indices=str(file),
      sha256=sha(file),
      exposure=sha(exposure_file),
      cache=sha(root / "freeze/cache_first.json"),
    ),
  )


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("root", type=Path)
  parser.add_argument("--groups", nargs="+")
  parser.add_argument("--probe", action="store_true")
  args = parser.parse_args()
  root = args.root
  plan = yaml.safe_load((root / "freeze/plan.yaml").read_text())
  cfg = plan["screen"]
  folder = root / "training" / ("probe" if args.probe else "screen")
  folder.mkdir(exist_ok=True)
  rows = read(root / "freeze/cache_first.json")
  verify(rows, root)
  if args.probe:
    rows = rows[:10] + rows[-6:]
    cfg["updates"] = 96
    cfg["offline_calibration_train"] = [1, 1]
  torch.backends.cuda.matmul.allow_tf32 = False
  data, ends = ingest(rows)
  indices, check, files = design(root, folder, rows, data, ends, plan)
  parent = read(root / "freeze/protocol.json")["parent"]
  scale = stats(root)
  for tag in args.groups or list(cfg["layouts"]):
    run = folder / tag
    if (run / "result.json").exists():
      continue
    run.mkdir()
    torch.manual_seed(plan["seed"])
    layout = Layout(*cfg["layouts"][tag])
    model = TrainingModel(layout)
    model.policy.initialize(parent)
    model.cuda()
    print("model", tag, layout, layout.size, flush=True)
    config = dict(
      seed=plan["seed"],
      tag=tag,
      optimizer={k: v for k, v in cfg.items() if k not in ("layouts", "ranking")},
      layout=cfg["layouts"][tag],
      parameters=layout.size,
      objective=plan["objective"],
      parent=parent["sha256"],
      sampling=files,
    )
    train_bc(
      model,
      scale,
      data,
      indices,
      run,
      config,
      check=check,
      save_steps=(cfg["updates"] // 4, cfg["updates"] // 2),
    )
    del model


if __name__ == "__main__":
  main()
