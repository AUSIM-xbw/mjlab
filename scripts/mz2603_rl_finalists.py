"""Freeze finalists on a separate Train panel before opening either E3 cohort."""

import argparse
import json
from pathlib import Path

from mz2603_rl_cem import loss
from mz2603_rl_pairs import paired, panel
from mz2603_rl_search import generate

from mjlab.tasks.mz2603_distillation.unified.timed.corpus import dump, read, sha


def finalists(root, h50):
  dest = root / "finalists"
  parent = root / "P2/step-0032.pt"
  specs = {}
  for g in range(3):
    folder = root / f"P3/gen{g}"
    result = read(folder / "result.json")
    pop = read(folder / "weights/population.json")["specs"]
    for i in result["elite"][:2]:
      if pop[f"c{i:02}"] not in specs.values():
        specs[f"G{g}C{i}"] = pop[f"c{i:02}"]
    specs[f"G{g}mean"] = dict(zip(result["keys"], result["mean"], strict=True))
  # Include two simple reference directions from the gain / history ablation.
  specs["balanced"] = dict(gain=1.53, rgain=1.45, history=0.79)
  specs["fast"] = dict(gain=1.70, rgain=1.54, history=0.83)
  specs["gentle"] = dict(gain=1.44, rgain=1.37, history=0.77)
  specs["three"] = dict(gain=1.6, rgain=1.48, history=0.81)
  block = set(read(root / "P2/initial.json")["train_ids"])
  for line in (root / "P2/metrics.jsonl").read_text().splitlines():
    block.update(x[2] for x in json.loads(line)["resets"])
  for seed in range(87204, 87209):
    block.update(row["id"] for row in read(root / f"panel-{seed}.json")["rows"])
  rows = panel(root / "panel-87209.json", 64, 1200, 87209, block)
  if any(row["id"] in block for row in rows):
    raise ValueError("The final screen must be disjoint from PPO and search")
  models = {"H50": None, "PPO": parent, **generate(dest / "weights", parent, specs)}
  paired(dest / "screen", models, rows, 1200)
  stats = {k: v["summary"] for k, v in read(dest / "screen/scores.json").items()}
  b = stats["H50"]
  ok = [
    k
    for k in specs
    if not stats[k]["failures"]
    and all(
      stats[k][m] < b[m]
      for m in (
        "position_mm",
        "angle_deg",
        "p95_position_mm",
        "p99_position_mm",
        "delay_ms",
      )
    )
  ]
  if not ok:
    raise RuntimeError("Stop. No candidate beats H50 on Train")
  order = sorted(ok, key=lambda k: loss(stats[k], b))
  picks = []
  for idx in (0.965, 1.0, 1.04):
    eligible = [k for k in ok if stats[k]["aligned_mm"] <= b["aligned_mm"] * idx]
    if eligible:
      key = min(eligible, key=lambda k: stats[k]["position_mm"])
      if key not in picks:
        picks.append(key)
  for k in order:
    if len(picks) >= 4:
      break
    if k not in picks:
      picks.append(k)
  chosen = {k: specs[k] for k in picks}
  other = generate(dest / "ablation", h50, {"noPPO_" + k: specs[k] for k in picks})
  files = {"H50": h50, "PPO": parent, **{k: models[k] for k in picks}, **other}
  dump(
    dest / "freeze.json",
    dict(
      rows=[r["id"] for r in rows],
      losses={k: loss(stats[k], b) for k in specs},
      finalists=chosen,
      models={k: dict(path=str(path), sha256=sha(path)) for k, path in files.items()},
      policy="PPO, CEM and matching noPPO controls are compared by the same frozen plan.",
      plan_sha256=sha(root / "plan.json"),
    ),
  )
  print("Frozen before E3", picks, flush=True)


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("root", type=Path)
  parser.add_argument("h50", type=Path)
  args = parser.parse_args()
  finalists(args.root.resolve(), args.h50.resolve())
