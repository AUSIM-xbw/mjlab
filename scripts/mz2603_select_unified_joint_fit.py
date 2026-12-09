"""Freeze matched whole Train recordings for protective Joint screening."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from mz2603_prepare_corpus import write_json
from mz2603_train_unified_policy import sha256


def select(args):
  data = json.loads(args.packs.read_text())
  audit = json.loads(args.coverage.read_text())
  if (
    not data["finalized"]
    or data["frozen_split"] != "train"
    or not audit["finalized"]
    or sha256(args.packs) != audit["pack_manifest_sha256"]
    or len(data["episodes"]) != data["expected_episodes"]
  ):
    raise ValueError("Joint subset requires audited, fully frozen Train packs")
  coverage = {row["id"]: row for row in audit["per_source"]}
  episodes = [
    row
    for row in sorted(data["episodes"], key=lambda row: row["id"])
    if row["status"] == "accepted"
  ]
  q1, q2 = np.quantile(
    [coverage[row["id"]]["arm_speed_p95_rad_s"] for row in episodes], [1 / 3, 2 / 3]
  )
  groups = defaultdict(list)
  for row in episodes:
    stats = coverage[row["id"]]
    if (row["source_sha256"], row["sha256"], row["audit"]["ticks"]) != (
      stats["source_sha256"],
      stats["pack_sha256"],
      stats["physical_ticks"],
    ):
      raise ValueError(f"Mismatch between Train coverage and pack at {row['id']}")
    date = args.recording_dates[str(row["id"])]
    speed = int(np.searchsorted([q1, q2], stats["arm_speed_p95_rad_s"]))
    waist = max(stats["waist_range_rad"]) >= 0.25
    dropout = bool(
      stats["original_gaps_gt_40ms"] or stats["original_both_hands_missing"]
    )
    groups[(date, speed, waist, dropout)].append(row)
  rng = np.random.default_rng(args.seed)
  selected, group_stats = [], []
  for (date, speed, waist, dropout), rows in sorted(groups.items()):
    order = rng.permutation(len(rows))
    ticks = np.asarray([rows[i]["audit"]["ticks"] for i in order])
    cumulative = np.cumsum(ticks)
    count = int(np.argmin(np.abs(cumulative - args.fraction * ticks.sum()))) + 1
    kept = [rows[i] for i in order[:count]]
    selected.extend(kept)
    group_stats.append(
      {
        "date": date,
        "speed_tertile": speed,
        "waist_span_ge_0_25rad": waist,
        "dropout": dropout,
        "full_sessions": len(rows),
        "selected_sessions": len(kept),
        "full_ticks": int(ticks.sum()),
        "selected_ticks": int(cumulative[count - 1]),
        "selected_ids": [row["id"] for row in kept],
      }
    )
  fields = [
    {
      "source_sha256": row["source_sha256"],
      "pack_sha256": row["sha256"],
      "decisions": row["audit"]["ticks"],
    }
    for row in episodes
  ]
  selected_ticks = sum(row["audit"]["ticks"] for row in selected)
  fraction = selected_ticks / sum(row["decisions"] for row in fields)
  if not 0.1 <= fraction <= 0.25:
    raise ValueError(f"Whole-episode Joint screening exposure would be {fraction:.1%}")
  if args.out.exists():
    raise FileExistsError(args.out)
  write_json(
    args.out,
    {
      "train_manifest_sha256": sha256(args.packs),
      "coverage_sha256": sha256(args.coverage),
      "raw_inventory_sha256": sha256(args.inventory),
      "seed": args.seed,
      "budget_basis": "actual_5ms_physical_decisions_in_full_recordings",
      "train_scope_fraction": fraction,
      "selected_ticks": selected_ticks,
      "full_train": fields,
      "strata": group_stats,
      "optimizer_source_sha256": [row["source_sha256"] for row in selected],
    },
  )


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--packs", type=Path, required=True)
  parser.add_argument("--coverage", type=Path, required=True)
  parser.add_argument("--frozen", type=Path, required=True)
  parser.add_argument("--inventory", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument("--fraction", type=float, default=0.15)
  parser.add_argument("--seed", type=int, default=26031219)
  args = parser.parse_args()
  if not 0.1 <= args.fraction <= 0.25:
    parser.error("The initial Joint screening budget is between 0.1 and 0.25 Epoch")
  frozen = json.loads(args.frozen.read_text())
  packs = json.loads(args.packs.read_text())
  if packs["frozen_sha256"] != sha256(args.frozen) or frozen[
    "inventory_sha256"
  ] != sha256(args.inventory):
    raise ValueError(
      "Joint stratification requires the original frozen source inventory"
    )
  inventory = json.loads(args.inventory.read_text())
  args.recording_dates = {
    str(row["id"]): Path(row["session"]).parts[0]
    for row in inventory["recordings"]
    if row["use"] == "train"
  }
  select(args)


if __name__ == "__main__":
  main()
