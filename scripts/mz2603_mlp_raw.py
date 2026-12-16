"""Make the separate no-resampling Validation check from frozen input bytes."""

import argparse
from pathlib import Path

import numpy as np
from mz2603_mlp_collect import length
from mz2603_mlp_run import validation

from mjlab.tasks.mz2603_distillation.dataset import read_episode
from mjlab.tasks.mz2603_distillation.unified.timed.corpus import dump, read, sha


def raw(root, row):
  if sha(row["input"]) != row["input_sha256"]:
    raise ValueError("Validation input changed")
  with np.load(row["input"]) as f:
    arrays = dict(f)
  for k in ("target_stamp_ns", "target_available_ns", "poses", "target_valid"):
    arrays[k] = arrays["original_" + k]
  path = root / "raw" / f"{row['id']}.npz"
  if not path.exists():
    np.savez(path, **arrays)
  ep = read_episode(path)
  assert len(ep.poses) == len(arrays["original_poses"])
  with np.load(path) as f:
    for k, a in arrays.items():
      np.testing.assert_array_equal(f[k], a)
  return dict(
    row,
    canonical_sha256=row["input_sha256"],
    input=str(path),
    input_sha256=sha(path),
    ticks=length(ep),
    original_events=len(ep.poses),
  )


def main():
  p = argparse.ArgumentParser()
  p.add_argument("root", type=Path)
  args = p.parse_args()
  root = args.root
  (root / "raw").mkdir(exist_ok=True)
  records = [raw(root, row) for group in validation(root).values() for row in group]
  assert len(records) == 60
  desc = root / "freeze/raw.json"
  if desc.exists() and read(desc) != records:
    raise ValueError("Changed raw protocol")
  dump(desc, records)
  print("original events", sum(r["original_events"] for r in records))


if __name__ == "__main__":
  main()
