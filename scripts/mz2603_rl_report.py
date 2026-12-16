"""Tabulate held-out outcomes, every recording, and paired comparisons."""

import argparse
import csv
import shutil
from pathlib import Path

from mjlab.tasks.mz2603_distillation.unified.timed.corpus import read


def write(dest, rows):
  keys = list(dict.fromkeys(key for row in rows for key in row))
  with dest.open("w", encoding="utf-8-sig", newline="") as f:
    w = csv.DictWriter(f, fieldnames=keys)
    w.writeheader()
    w.writerows(rows)


def tables(root, out):
  out.mkdir(parents=True, exist_ok=True)
  audit = read(root / "wave_audit.json")
  selection = read(root / "selection.json")
  summaries = []
  episodes = []
  pairs = []
  for g in ("fixed", "new"):
    score = read(root / "runs/e3/scores" / (g + ".json"))
    for tag, metric in score["metrics"].items():
      summaries.append(
        dict(
          cohort=g,
          name=tag,
          hand="both",
          **{
            **metric["both"],
            **metric["health"],
            **audit["details"][g].get(tag, {}),
          },
        )
      )
      for h, r in metric["hands"].items():
        summaries.append(dict(cohort=g, name=tag, hand=h, **r))
    for row in score["records"]:
      for tag in score["metrics"]:
        for h, info in row[tag]["hands"].items():
          episodes.append(
            dict(cohort=g, id=row["id"], name=tag, hand=h, **info, **row[tag]["health"])
          )
    for effect, comp in selection["comparisons"][g].items():
      for metric, stats in comp.items():
        low, high = stats["paired_ci95"]
        pairs.append(
          dict(
            cohort=g,
            comparison=effect,
            metric=metric,
            ci95_low=low,
            ci95_high=high,
            **{k: v for k, v in stats.items() if k != "paired_ci95"},
          )
        )
  write(out / "metrics.csv", summaries)
  write(out / "recordings.csv", episodes)
  write(out / "paired.csv", pairs)
  screens = []
  for s in [
    "PPO_screen",
    "P3_basis/screen",
    "P3_gain/screen",
    *[f"P3/gen{g}/screen" for g in range(3)],
    "finalists/screen",
  ]:
    for tag, result in read(root / s / "scores.json").items():
      screens.append(dict(stage=s, actor=tag, **result["summary"]))
  write(out / "train_screen.csv", screens)
  for p in (
    "plan.json",
    "audit.json",
    "finalists/freeze.json",
    "selection.json",
    "release/contract.json",
    "host_check/check.json",
    "host_check/reload.json",
  ):
    shutil.copy2(root / p, out / Path(p).name)
  for s in ("P1", "P1stable", "P2"):
    if (root / s).exists():
      d = out / s
      d.mkdir(exist_ok=True)
      for artifact in ("metrics.jsonl", "config.json", "result.json", "initial.json"):
        shutil.copy2(root / s / artifact, d / artifact)
  print(selection["selected"], len(summaries), len(episodes), len(pairs), len(screens))


if __name__ == "__main__":
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("root", type=Path)
  p.add_argument("output", type=Path)
  args = p.parse_args()
  tables(args.root, args.output)
