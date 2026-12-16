"""Pack on-policy visits, retaining the executed Student history and oracle labels."""

import argparse
from pathlib import Path

import numpy as np
from mz2603_mlp_cache import one
from mz2603_mlp_stage import stage

from mjlab.tasks.mz2603_distillation.unified.pure_mlp.features import stats
from mjlab.tasks.mz2603_distillation.unified.pure_mlp.training import verify
from mjlab.tasks.mz2603_distillation.unified.timed.corpus import dump, read, sha


def main():
  p = argparse.ArgumentParser()
  p.add_argument("root", type=Path)
  p.add_argument("stage", type=Path)
  p.add_argument("name")
  args = p.parse_args()
  root = args.root
  folder = root / "runs" / args.name
  recipe = read(folder / "recipe.json")
  assert recipe["dagger"] and len(recipe["models"]) == 1
  verify(recipe["rows"], root)
  tag = next(iter(recipe["models"]))
  tmp = folder / "cache"
  tmp.mkdir(exist_ok=True)
  scratch = args.stage / args.name
  scratch.mkdir(exist_ok=True)
  scale = stats(root)
  results: list[dict] = []
  for src in recipe["rows"]:
    meta = read(folder / tag / f"{src['id']}.json")
    assert (
      meta["model_sha256"] == recipe["models"][tag]["sha256"]
      and meta["dagger"]
      and not meta["failure"]
    )
    assert meta["input_sha256"] == src["input_sha256"]
    assert sha(meta["pack"]) == meta["sha256"]
    with np.load(meta["pack"]) as f:
      y = f["teacher"]
      previous = f["receipt"][:-1]
      for j, k in enumerate((0, 1, 3)):
        np.testing.assert_array_equal(
          y[1:, 16 * (j + 1) : 16 * (j + 2)], previous[:, k].astype(np.float32)
        )
      valid = (y[:, 64:80] == 1) & (f["host"][:, 3:4] == 0)
      diff = abs(f["raw_acceleration"] - y[:, :16])[valid]
    packed = one((root, meta, scale, tmp))
    with np.load(meta["pack"]) as f:
      matrix = np.load(packed["file"], mmap_mode="r")
      np.testing.assert_array_equal(matrix[:, 789], f["host"][:, 3])
      np.testing.assert_array_equal(matrix[:, 788], f["host"][:, 2])
    info = stage(packed, scratch)
    results.append(dict(info, visited_mae=float(diff.mean()) if len(diff) else None))
  dump(root / "freeze" / f"compact_{args.name}.json", results)
  print(
    "audited",
    len(results),
    "ticks",
    sum(e["ticks"] for e in results),
    "labels",
    sum(e["eligible"] for e in results),
    "MAE",
    np.mean([r["visited_mae"] for r in results if r["visited_mae"] is not None]),
  )


if __name__ == "__main__":
  main()
