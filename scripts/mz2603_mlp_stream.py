"""Build and verify the remaining training cache as independent rollouts finish."""

import argparse
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import sleep

from mz2603_mlp_cache import one
from mz2603_mlp_stage import stage

from mjlab.tasks.mz2603_distillation.unified.pure_mlp.features import stats
from mjlab.tasks.mz2603_distillation.unified.timed.corpus import dump, read


def handle(args):
  root, folder, row, scale = args
  if "error" in row:
    return row
  return stage(one((root, row, scale, root / "cache")), folder)


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("root", type=Path)
  parser.add_argument("folder", type=Path)
  parser.add_argument("--workers", type=int, default=2)
  args = parser.parse_args()
  root = args.root
  scale = stats(root)
  eligible = {
    r["id"]: r for r in read(root / "prepared/selection.json") if "input" in r
  }
  seen = {}
  with ProcessPoolExecutor(
    max_workers=args.workers, mp_context=multiprocessing.get_context("fork")
  ) as pool:
    while len(seen) < len(eligible):
      new = []
      for path in (root / "demos").glob("*.json"):
        k = int(path.stem)
        if k in seen:
          continue
        row = read(path)
        assert (
          row["id"] == k
          and row["source_sha256"] == eligible[k]["source_sha256"]
          and row["input_sha256"] == eligible[k]["input_sha256"]
        )
        new.append(row)
      if not new:
        sleep(20)
        continue
      for item in pool.map(
        handle,
        [(root, args.folder, r, scale) for r in sorted(new, key=lambda e: e["id"])],
      ):
        seen[item["id"]] = item
        if len(seen) % 100 == 0:
          print("staged", len(seen))
      dump(
        root / "freeze/compact_pending.json", [seen[i] for i in eligible if i in seen]
      )
  valid = [seen[i] for i in eligible if "error" not in seen[i]]
  all_rows = read(root / "freeze/compact_old.json") + valid
  dump(root / "freeze/compact_all.json", all_rows)
  dump(root / "freeze/new_errors.json", [r for r in seen.values() if "error" in r])
  print(
    "admitted",
    len(all_rows),
    "new rejected",
    len(seen) - len(valid),
    "total ticks",
    sum(r["ticks"] for r in all_rows),
    "eligible",
    sum(r["eligible"] for r in all_rows),
  )


if __name__ == "__main__":
  main()
