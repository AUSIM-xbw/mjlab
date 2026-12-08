"""Score full independent Student rollouts with frozen Teacher and R8 comparators."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from mz2603_root_cause_baseline import FIXED, validation_inputs
from mz2603_root_cause_training import R8_SHA256, STAGE, digest, read, write
from mz2603_stage2_evaluate import evaluate_job

from mjlab.tasks.mz2603_distillation.detachment import DetachmentRule
from mjlab.tasks.mz2603_distillation.root_cause_metrics import (
  HANDS,
  aggregate,
  paired_endpoints,
)
from mjlab.tasks.mz2603_distillation.stage2_evaluation import summarize_recording

MANIFEST = STAGE.parent / "stage1_stage2/training/frozen_training_split.json"
MANIFEST_SHA256 = "452fc983cc8df8ab4ec52fa7d2f5942e0abe9344437a6ebb597584574a21d126"


def frozen_reports(split):
  if split == "validation":
    return {k: v["waveform"] for k, v in validation_inputs().items()}
  result = {}
  for path in sorted((STAGE / "evaluation/final_test").glob("E3_*.json")):
    doc = read(path)
    if doc["checkpoint_sha256"] != R8_SHA256 or doc["split"] != "test":
      raise ValueError("Test baseline is not the frozen R8 physical evaluation")
    for recording, item in zip(doc["recording_ids"], doc["episodes"], strict=True):
      if recording in result or not item["complete"]:
        raise ValueError("Incomplete or duplicate frozen Test baseline recording")
      result[recording] = Path(item["waveform"])
  return result


def measure_waveform(recording, waveforms, r8, rule):
  with (
    np.load(r8, allow_pickle=False) as base,
    np.load(waveforms["waveform"], allow_pickle=False) as current,
  ):
    for key in (
      "clock_ns",
      "teacher_state",
      "teacher_cmd",
      "target_stamp",
      "raw_target",
    ):
      if not np.array_equal(base[key], current[key], equal_nan=True):
        raise ValueError(
          f"Frozen physical comparator changed on recording {recording}: {key}"
        )
    states = {
      role: (current["clock_ns"], current[f"{role}_state"][:, 38:].reshape(-1, 3, 7))
      for role in ("teacher", "student")
    }
    states["r8"] = (base["clock_ns"], base["student_state"][:, 38:].reshape(-1, 3, 7))
    endpoints = paired_endpoints(current["target_stamp"], current["raw_target"], states)
  return summarize_recording(waveforms, recording, rule) | {"endpoints": endpoints}


def paired_effect(records, candidate, baseline):
  """Paired recording bootstrap for each hand/metric, with matched target counts."""
  result = {}
  for hand in HANDS:
    pairs = []
    for row in records:
      left = row["endpoints"][candidate].get(hand, {})
      right = row["endpoints"][baseline].get(hand, {})
      if "own_fit" not in left or "own_fit" not in right:
        continue
      a, b = left["own_fit"], right["own_fit"]
      if a["samples"] != b["samples"]:
        raise ValueError("Candidates must have the same aligned target rows")
      pairs.append(
        [
          a["samples"],
          a["offset_ms"] - b["offset_ms"],
          a["position_mean_mm"] - b["position_mean_mm"],
          a["orientation_mean_deg"] - b["orientation_mean_deg"],
        ]
      )
    result[hand] = {}
    if not pairs:
      continue
    pairs = np.asarray(pairs)
    rng = np.random.default_rng(20261207)
    selections = rng.integers(0, len(pairs), (4000, len(pairs)))
    for j, name in enumerate(("lag_ms", "position_mm", "rotation_deg"), 1):
      values = pairs[:, j]
      weights = np.ones(len(pairs)) if j == 1 else pairs[:, 0]
      boot = np.average(values[selections], weights=weights[selections], axis=-1)
      result[hand][name] = {
        "delta": float(np.average(values, weights=weights)),
        "ci95": np.quantile(boot, [0.025, 0.975]).tolist(),
        "recordings": len(pairs),
        "lower": int((values < 0).sum()),
        "higher": int((values > 0).sum()),
      }
  return result


def physical_totals(records):
  result = {}
  ticks = sum(row["ticks"] for row in records)
  for role in ("teacher", "student"):
    observed = [row for row in records if row["ticks"] > 0]
    severe = [row["physics"][role]["severe_ticks"] for row in observed]
    recovery = (
      [
        value
        for row in observed
        for value in row["recovery"]["completed_recovery_times_s"]
      ]
      if role == "student"
      else []
    )
    result[role] = {
      "severe_ticks": sum(severe),
      "severe_recordings": sum(n > 0 for n in severe),
      "severe_fraction": sum(severe) / ticks if ticks else None,
      "contact_ticks": sum(row["contact"][role]["positive_ticks"] for row in observed),
      "hard_violation_ticks": sum(
        row["physics"][role]["physical_hard_violation_ticks"] for row in observed
      ),
      "saturation": {
        field: sum(row["saturation"][role][field] for row in observed)
        for field in ("velocity_axis_ticks", "acceleration_axis_ticks")
      },
      "recoveries_from_teacher_state_divergence": len(recovery),
      "recovery_median_s": float(np.median(recovery)) if recovery else None,
    }
  return result


def evaluate(checkpoint, cohort, directory, *, workers, selection=None):
  sha = digest(checkpoint)
  split = "test" if cohort == "test" else "validation"
  if digest(MANIFEST) != MANIFEST_SHA256:
    raise ValueError("The Stage 2 Train/Validation/Test split has changed")
  if split == "test":
    lock = read(selection) if selection is not None else {}
    if (
      lock.get("checkpoint_sha256") != sha
      or lock.get("manifest_sha256") != MANIFEST_SHA256
      or lock.get("validation_recordings")
      != len(read(MANIFEST)["groups"]["validation"])
    ):
      raise ValueError("Lock the selected Validation candidate before independent Test")
  all_ids = read(MANIFEST)["groups"][split]
  ids = list(FIXED) if cohort == "fixed" else all_ids
  frozen = frozen_reports(split)
  if set(frozen) != set(all_ids):
    raise ValueError("Frozen comparator coverage differs from the evaluation split")
  directory.mkdir(parents=True, exist_ok=True)
  run = directory / "physical.json"
  if run.exists():
    result = read(run)
    if (result["checkpoint_sha256"], result["cohort"]) != (sha, cohort):
      raise ValueError("Existing results belong to a different evaluation")
    return result

  def run_partition(item):
    i, part = item
    return evaluate_job(
      checkpoint, MANIFEST, split, "E3", part, directory, f"E3_{i:02}", 8, sha
    )

  partition = [ids[i : i + 8] for i in range(0, len(ids), 8)]
  records, failures = [], []
  rule = DetachmentRule.from_config()
  with ThreadPoolExecutor(max_workers=workers) as pool:
    for report in pool.map(run_partition, enumerate(partition)):
      if report["prefix_seconds"] is not None:
        raise ValueError("Stage 3 comparison requires full episode lengths")
      for rid, waveform in zip(
        report["recording_ids"], report["episodes"], strict=True
      ):
        if waveform["complete"] and waveform["ticks"] == waveform["expected_ticks"]:
          records.append(measure_waveform(rid, waveform, frozen[rid], rule))
        else:
          row = summarize_recording(waveform, rid, rule)
          records.append(row)
          failures.append(
            {
              "recording_id": rid,
              "ticks": row["ticks"],
              "expected_ticks": row["expected_ticks"],
              "error": waveform.get("error"),
            }
          )
  complete = [r for r in records if r["complete"]]
  total_ticks = sum(r["ticks"] for r in records)
  result = {
    "manifest_sha256": MANIFEST_SHA256,
    "checkpoint_sha256": sha,
    "cohort": cohort,
    "recording_ids": ids,
    "completed_recordings": len(complete),
    "executed_ticks": total_ticks,
    "expected_ticks": sum(r["expected_ticks"] for r in records),
    "failures": failures,
    "tracking": aggregate(complete) if complete else {},
    "paired_student_minus_r8": paired_effect(complete, "student", "r8"),
    "paired_student_minus_teacher": paired_effect(complete, "student", "teacher"),
    "physics": physical_totals(records),
    "records": records,
  }
  write(run, result)
  return result


def seal_selection(report_path, checkpoint, path, reason):
  report = read(report_path)
  if (
    report["checkpoint_sha256"] != digest(checkpoint)
    or report["manifest_sha256"] != MANIFEST_SHA256
    or report["cohort"] != "validation"
    or report["completed_recordings"] != len(read(MANIFEST)["groups"]["validation"])
  ):
    raise ValueError(
      "A final selection requires the matching complete Validation report"
    )
  if not reason.strip():
    raise ValueError("Record the Validation evidence used to select the checkpoint")
  if path.exists():
    raise FileExistsError(f"A final checkpoint is already locked in {path}")
  write(
    path,
    {
      "checkpoint_sha256": report["checkpoint_sha256"],
      "manifest_sha256": MANIFEST_SHA256,
      "validation_sha256": digest(report_path),
      "validation_recordings": report["completed_recordings"],
      "validation_ticks": report["executed_ticks"],
      "reason": reason,
    },
  )


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--checkpoint", type=Path, required=True)
  p.add_argument("--out", type=Path, required=True)
  p.add_argument("--cohort", choices=("fixed", "validation", "test"), default="fixed")
  p.add_argument("--workers", type=int, default=1)
  p.add_argument("--selection", type=Path)
  p.add_argument("--seal-test-selection", type=Path)
  p.add_argument("--selection-reason", default="")
  a = p.parse_args()
  report = evaluate(
    a.checkpoint, a.cohort, a.out, workers=a.workers, selection=a.selection
  )
  if a.seal_test_selection is not None:
    seal_selection(
      a.out / "physical.json", a.checkpoint, a.seal_test_selection, a.selection_reason
    )
  print(
    f"{a.cohort}: {report['completed_recordings']}/{len(report['recording_ids'])} full rollouts"
  )


if __name__ == "__main__":
  main()
