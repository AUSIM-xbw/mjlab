"""Freeze a representative first-round draw and prepare its original stimuli."""

import argparse
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from mz2603_collect import digest
from mz2603_collect_unified_policy import prepare_input
from mz2603_freeze_unified_dagger import SEED
from mz2603_prepare_corpus import write_json


def stratified_take(groups, seconds, rng):
  pools = [list(rng.permutation(rows)) for _, rows in sorted(groups.items())]
  duration = 0
  selected = []
  while duration < seconds * 1e9 and any(pools):
    for pool in pools:
      if pool:
        row = pool.pop()
        selected.append(row)
        duration += row["source_duration_ns"]
        if duration >= seconds * 1e9:
          return selected
  raise ValueError("The eligible strata contain insufficient recorded time")


def prepare_one(row, *, out, inputs):
  try:
    prepared = prepare_input(row, out, inputs)
    with np.load(out / prepared["input"], allow_pickle=False) as payload:
      clock = payload["target_stamp_ns"]
      original = payload["original_poses"]
      original_clock = payload["original_target_stamp_ns"]
      valid = payload["original_target_valid"]
      delta_s = np.diff(original_clock) / 1e9
      adj = valid[1:, :2] & valid[:-1, :2] & (delta_s[:, None] <= 0.04)
      speed = np.linalg.norm(np.diff(original[:, :2, :3], axis=0), axis=-1)
      speed = speed[adj] / np.broadcast_to(delta_s[:, None], adj.shape)[adj]
      prepared["input_audit"] = {
        "target_events": len(original_clock),
        "resampled_events": len(clock),
        "synthetic_period_ns": 5_000_000,
        "measured_initial_present": "q0" in payload,
        "position_speed_p95_m_s": float(np.quantile(speed, 0.95))
        if len(speed)
        else None,
        "missing_hands": (~valid[:, :2]).sum(0).tolist(),
        "original_gaps_gt_40ms": int((delta_s > 0.04).sum()),
        "waist_orientation_present_ticks": int(valid[:, 2].sum()),
      }
    return prepared
  except (OSError, ValueError, RuntimeError) as exc:
    return row | {"input_failure": str(exc)}


def run(args):
  source = json.loads(args.frozen.read_text())["episodes"]
  previous = json.loads(args.old_coverage.read_text())["per_source"]
  coverage = {row["id"]: row for row in previous if row.get("pack_sha256")}
  old, new = defaultdict(list), defaultdict(list)
  for row in source:
    if row["split"] != "train" or not 8e9 <= row["source_duration_ns"] <= 180e9:
      continue
    if "device" in row:
      hours = row["capture"][:8]
      duration = int(np.searchsorted([20, 45, 90], row["source_duration_ns"] / 1e9))
      new[row["device"], hours, duration].append(row)
    elif row["id"] in coverage:
      stats = coverage[row["id"]]
      speed = int(np.searchsorted([0.5, 1.5, 3.0], stats["arm_speed_p95_rad_s"]))
      waist = max(stats["waist_range_rad"]) >= 0.25
      missing = bool(
        stats["original_gaps_gt_40ms"] or stats["original_both_hands_missing"]
      )
      old[Path(row["source"]).name[:8], speed, waist, missing].append(row)
  rng = np.random.default_rng(args.seed)
  selected = stratified_take(old, 0.25 * args.seconds, rng)
  selected += stratified_take(new, 0.75 * args.seconds, rng)
  rng.shuffle(selected)
  out = args.out.resolve()
  out.mkdir(parents=True, exist_ok=False)
  inputs = out / "inputs" / "train"
  inputs.mkdir(parents=True)
  write_json(
    out / "draw.json",
    {
      "seed": args.seed,
      "frozen_sha256": digest(args.frozen),
      "old_coverage_sha256": digest(args.old_coverage),
      "requested_raw_seconds": args.seconds,
      "selected": selected,
    },
  )
  with ProcessPoolExecutor(max_workers=args.workers) as workers:
    rows = list(workers.map(partial(prepare_one, out=out, inputs=inputs), selected))
  write_json(out / "selection.json", rows)
  print(
    json.dumps(
      {
        "selected": len(rows),
        "prepared": sum("input" in row for row in rows),
        "original_hours_prepared": sum(
          row["source_duration_ns"] for row in rows if "input" in row
        )
        / 3.6e12,
      }
    )
  )


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  for key in ("frozen", "old-coverage", "out"):
    parser.add_argument(f"--{key}", type=Path, required=True)
  parser.add_argument("--seed", type=int, default=SEED)
  parser.add_argument("--workers", type=int, default=8)
  parser.add_argument("--seconds", type=int, default=2_880)
  run(parser.parse_args())


if __name__ == "__main__":
  main()
