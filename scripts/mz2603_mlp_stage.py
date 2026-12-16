"""Stage compact, regenerable training arrays on a fast local device."""

import argparse
from pathlib import Path

import numpy as np

from mjlab.tasks.mz2603_distillation.unified.pure_mlp.observer_build import (
  BUFFER_VERSION,
  check_feature_cache,
)
from mjlab.tasks.mz2603_distillation.unified.pure_mlp.packed import compress
from mjlab.tasks.mz2603_distillation.unified.timed.corpus import dump, read, sha


def stage(row, folder):
  check_feature_cache([row])
  path = folder / f"{row['id']}.npy"
  proof = path.with_suffix(".json")
  if proof.exists() and path.exists():
    result = read(proof)
    if (
      result.get("target_pose_buffer") == BUFFER_VERSION
      and row["cache_sha256"] == result["cache_sha256"]
      and sha(path) == result["compact_sha256"]
    ):
      return result
  if sha(row["file"]) != row["cache_sha256"]:
    raise ValueError(f"Changed file {row['id']}")
  full = np.load(row["file"])
  encoded = compress(full)
  assert encoded.shape == (len(full), 580) and encoded.dtype == np.float16
  np.save(path, encoded)
  result = dict(row, compact_sha256=sha(path))
  dump(proof, result)
  return result


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("root", type=Path)
  parser.add_argument("folder", type=Path)
  parser.add_argument("name")
  parser.add_argument("source", type=Path, nargs="+")
  args = parser.parse_args()
  args.folder.mkdir(parents=True, exist_ok=True)
  rows = [r for path in args.source for r in read(path)]
  assert len(rows) == len({r["id"] for r in rows})
  result = []
  for row in rows:
    result.append(stage(row, args.folder))
    if len(result) % 100 == 0:
      print(len(result), "/", len(rows))
  dump(args.root / "freeze" / f"compact_{args.name}.json", result)


if __name__ == "__main__":
  main()
