"""Attribute same-time E3 error changes to paired tracking and non-tracking samples."""

import argparse
from pathlib import Path

import numpy as np
from mz2603_audit_unified_e3_layers import pose_at
from mz2603_compare_unified_eval import HANDS, same_cohort
from mz2603_iterative_eval import indicators
from mz2603_prepare_corpus import write_json
from mz2603_select_corrected_d6 import position
from mz2603_teacher_acceptance import pose_valid

from mjlab.tasks.mz2603_distillation.unified.runtime import BODY_AXES

MODE_PAIRS = (
  "both_tracking",
  "only_baseline_nontracking",
  "only_candidate_nontracking",
  "both_nontracking",
)


def observed(wave, times, hand):
  clock = wave["body_state_ns"]
  measured = wave["body_state"][:, 2 * BODY_AXES :].reshape(-1, 3, 7)
  fk = pose_at(clock, measured[:, hand].astype(np.float64), times)
  mode = wave["mode"][np.searchsorted(clock[1:], times)]
  return fk[:, :3], mode != "tracking"


def diagnose(candidate, baseline, ids):
  reference, ref_score = indicators(baseline.parent, baseline.name, ids)
  trial, trial_score = indicators(candidate.parent, candidate.name, ids)
  same_cohort({"baseline": reference, "candidate": trial})
  totals = np.zeros((len(HANDS), len(MODE_PAIRS), 3))
  for episode, row in reference.episodes.items():
    if not (row["completed"] and trial.episodes[episode]["completed"]):
      raise ValueError(f"Physical feedback is incomplete for {episode}")
    name = Path(episode).stem
    with (
      np.load(baseline / name / "waveform.npz", allow_pickle=False) as old,
      np.load(candidate / name / "waveform.npz", allow_pickle=False) as new,
    ):
      stamps = old["original_target_stamp_ns"]
      target = old["original_target"]
      support = np.ones(len(stamps), dtype=bool)
      for wave in (old, new):
        clock = wave["body_state_ns"]
        support &= (stamps >= clock[0]) & (stamps <= clock[-1])
      for i in range(len(HANDS)):
        keep = support & pose_valid(target[:, i])
        # E3 uses at least two original targets in an episode-hand score.
        if keep.sum() < 2:
          continue
        old_xyz, old_off = observed(old, stamps[keep], i)
        new_xyz, new_off = observed(new, stamps[keep], i)
        xyz = target[keep, i, :3]
        errors_mm = (
          np.linalg.norm(old_xyz - xyz, axis=1) * 1000,
          np.linalg.norm(new_xyz - xyz, axis=1) * 1000,
        )
        mode_pair = old_off.astype(int) + 2 * new_off
        totals[i] += np.column_stack(
          [
            np.bincount(mode_pair, weights, len(MODE_PAIRS))
            for weights in (None, *errors_mm)
          ]
        )
  report = {}
  for i, hand in enumerate(HANDS):
    all_points = totals[i, :, 0].sum()
    report[hand] = {}
    for label, (points, old_error, new_error) in zip(
      MODE_PAIRS, totals[i], strict=True
    ):
      report[hand][label] = {
        "samples": int(points),
        "baseline_mae_mm": old_error / points if points else None,
        "candidate_mae_mm": new_error / points if points else None,
        "delta_contribution_mm": (new_error - old_error) / all_points,
      }
  overall = np.mean(totals.sum(axis=1)[:, 1:] / totals[:, :, 0].sum(1)[:, None], axis=0)
  if not np.allclose(
    overall, [position(ref_score), position(trial_score)], atol=1e-7, rtol=0
  ):
    raise ValueError("Mode attribution changed the independent E3 scoring support")
  return {
    "baseline": {
      "checkpoint": baseline.name,
      "metrics_sha256": reference.metrics_sha256,
    },
    "candidate": {"checkpoint": candidate.name, "metrics_sha256": trial.metrics_sha256},
    "episode_ids": list(ids),
    "clock": "original target timestamp and preceding physical integration interval",
    "position_equal_hand_mae_mm": {
      "baseline": overall[0],
      "candidate": overall[1],
      "candidate_minus_baseline": overall[1] - overall[0],
    },
    "hands": report,
  }


def main():
  cli = argparse.ArgumentParser(description=__doc__)
  for key in ("baseline", "candidate", "out"):
    cli.add_argument(f"--{key}", required=True, type=Path)
  cli.add_argument("--episode-ids", type=int, nargs="+", required=True)
  args = cli.parse_args()
  write_json(args.out, diagnose(args.candidate, args.baseline, tuple(args.episode_ids)))


if __name__ == "__main__":
  main()
