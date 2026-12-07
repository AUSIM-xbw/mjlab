"""Rescore the frozen Stage 2 Validation physical waveforms without new rollouts."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from mjlab.tasks.mz2603_distillation.commands import AXES, JOINT_NAMES
from mjlab.tasks.mz2603_distillation.root_cause_metrics import (
  aggregate,
  paired_endpoints,
)

R8_SHA = "dba86ec25f61ee73c80387383088a549062731f7b69eb1da411f4a9f2a3f3f95"
FIXED = (809, 106, 940, 716, 796, 595, 200, 204)
STAGE = Path("artifacts/mz2603_distillation/stage2")
PHYSICS_KEYS = ("severe_ticks", "severe_axis_ticks", "physical_hard_violation_ticks")


def summarize_physics(rows):
  ticks = sum(r["ticks"] for r in rows)
  out = {"ticks": ticks}
  for role in ("teacher", "student"):
    severe = sum(r["physics"][role]["severe_ticks"] for r in rows)
    contact = sum(r["contact"][role]["positive_ticks"] for r in rows)
    out[role] = {
      "severe_ticks": severe,
      "severe_tick_fraction": severe / ticks,
      "contact_ticks": contact,
      "contact_tick_fraction": contact / ticks,
      "hard_violation_ticks": sum(
        r["physics"][role]["physical_hard_violation_ticks"] for r in rows
      ),
    }
  return out


def validation_inputs(
  directory=STAGE / "evaluation/final_validation",
  fixed_directory=STAGE / "evaluation/round8",
):
  original = json.loads((directory / "metrics.json").read_text())
  if original["suite"] != "validation" or original["checkpoint_sha256"] != R8_SHA:
    raise ValueError("Expected frozen R8 Validation metrics")
  rows = {r["recording_id"]: r for r in original["e3"]["recordings"]}
  results = {}
  reports = sorted(directory.glob("E3_*.json")) + sorted(
    fixed_directory.glob("E3_*.json")
  )
  for report in reports:
    part = json.loads(report.read_text())
    if part["split"] != "validation" or part["checkpoint_sha256"] != R8_SHA:
      raise ValueError(f"Unexpected physical cohort in {report.name}")
    for recording, parent, summary in zip(
      part["recording_ids"],
      part["recording_directories"],
      part["episodes"],
      strict=True,
    ):
      if report.parent == fixed_directory and (
        recording not in rows or recording in results
      ):
        continue
      row = rows[recording]
      if (
        recording in results
        or not summary["complete"]
        or summary["ticks"] != row["ticks"]
      ):
        raise ValueError(f"Invalid closed-loop run for recording {recording}")
      results[recording] = {
        "episode": Path(parent),
        "waveform": Path(summary["waveform"]),
        "score": row,
      }
  if results.keys() != rows.keys() or len(results) != 31:
    raise ValueError("Expected the complete frozen 31-recording Validation cohort")
  return results


def read_baseline(directory, fixed_directory):
  results = {}
  for recording, source in validation_inputs(directory, fixed_directory).items():
    row = source["score"]
    with np.load(source["waveform"], allow_pickle=False) as data:
      clock = data["clock_ns"]
      branches = {
        role: (clock, data[f"{role}_state"][:, 38:].reshape(-1, 3, 7))
        for role in ("teacher", "student")
      }
      endpoints = paired_endpoints(data["target_stamp"], data["raw_target"], branches)
      teacher_speed = np.linalg.norm(data["teacher_state"][:, 19 + AXES], axis=1)
      low_rate = float(np.mean(teacher_speed < 0.10))
      p50_speed = float(np.median(teacher_speed))
    results[recording] = {
      "recording_id": recording,
      "ticks": row["ticks"],
      "endpoints": endpoints,
      "physics": {
        role: {k: row["physics"][role][k] for k in PHYSICS_KEYS}
        for role in ("teacher", "student")
      },
      "contact": row["contact"],
      "teacher_joint_velocity_norm_p50_rad_s": p50_speed,
      "teacher_near_stationary_fraction": low_rate,
    }
  return results


def select_supplement(results):
  extras = [r for i, r in results.items() if i not in FIXED]
  selected = {}

  def append(name, options, rank):
    choices = [r for r in options if r["recording_id"] not in selected.values()]
    if choices:
      selected[name] = max(choices, key=rank)["recording_id"]

  for joint in ("Larm4_Joint", "Rarm4_Joint", "Waist1_Joint", "Waist2_Joint"):
    axis = JOINT_NAMES.index(joint)

    def count(row, axis=axis):
      return row["physics"]["student"]["severe_axis_ticks"][axis]

    candidates = [
      r for r in extras if count(r) and r["recording_id"] not in selected.values()
    ]
    if not candidates and joint == "Waist2_Joint":
      # The fixed eight already contain the Pitch case. Retain that case
      # even when a supplementary recording has no Pitch event of its own.
      candidates = [
        r for r in results.values() if r["recording_id"] in FIXED and count(r)
      ]
    append(joint, candidates, count)

  def own_orientation(row):
    return max(
      (
        s["own_fit"]["orientation_mean_deg"]
        for s in row["endpoints"]["student"].values()
        if "own_fit" in s
      ),
      default=0,
    )

  append("large_orientation_error", extras, own_orientation)
  append("slow_or_stationary", extras, lambda r: r["teacher_near_stationary_fraction"])
  append(
    "continuous_no_severe",
    [r for r in extras if not r["physics"]["student"]["severe_ticks"]],
    lambda r: r["teacher_joint_velocity_norm_p50_rad_s"],
  )
  return selected


def score_slow_segments(source):
  """Check latency identifiability and fixed-alignment error on 0.5 s segments."""
  with np.load(source["waveform"], allow_pickle=False) as data:
    clock = data["clock_ns"]
    stamps, target = data["target_stamp"], data["raw_target"]
    branches = {
      role: (clock, data[f"{role}_state"][:, 38:].reshape(-1, 3, 7))
      for role in ("teacher", "student")
    }
    pieces = []
    edges = np.arange(stamps[0], stamps[-1], 500_000_000)
    for a, b in zip(edges[:-1], edges[1:], strict=True):
      keep = (stamps >= a) & (stamps < b)
      if keep.any():
        pieces.append(
          {
            "start_s": float((a - clock[0]) / 1e9),
            "end_s": float((b - clock[0]) / 1e9),
            "endpoints": paired_endpoints(stamps[keep], target[keep], branches),
          }
        )
  return pieces


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
    "--validation", type=Path, default=STAGE / "evaluation/final_validation"
  )
  parser.add_argument("--fixed", type=Path, default=STAGE / "evaluation/round8")
  parser.add_argument(
    "--checkpoint", type=Path, default=STAGE / "training/round8/latest.pt"
  )
  parser.add_argument("--out", type=Path, default=STAGE / "root_cause/baseline.json")
  args = parser.parse_args()
  with args.checkpoint.open("rb") as checkpoint:
    digest = hashlib.file_digest(checkpoint, "sha256").hexdigest()
  if digest != R8_SHA:
    raise ValueError("R8 checkpoint differs from the immutable experiment baseline")
  results = read_baseline(args.validation, args.fixed)
  fixed = [results[i] for i in FIXED]
  selected = select_supplement(results)
  sources = validation_inputs(args.validation, args.fixed)
  all_rows = [results[i] for i in sorted(results)]
  result = {
    "checkpoint_sha256": digest,
    "fixed_8": list(FIXED),
    "supplementary_validation": selected,
    "protocol": {
      "tracking_errors": "arithmetic mean over common raw valid target samples per hand",
      "lag_statistics": "one equally weighted lag per identified recording and hand",
      "lag_grid_ms": [0, 300, 5],
      "excitation_q90_threshold_mm_deg": [5, 0.5],
      "flat_fit_tolerance_mm_deg": [0.05, 0.02],
      "max_near_optimal_width_ms": 30,
      "cohort": "Validation only",
    },
    "fixed_8_summary": aggregate(fixed),
    "fixed_8_physics": summarize_physics(fixed),
    "all_validation_summary": aggregate(all_rows),
    "all_validation_physics": summarize_physics(all_rows),
    "slow_recording_segments": {
      str(i): score_slow_segments(sources[i])
      for i in (selected["slow_or_stationary"], 788, 796, 204)
    },
    "recordings": all_rows,
  }
  args.out.parent.mkdir(parents=True, exist_ok=True)
  args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
  main()
