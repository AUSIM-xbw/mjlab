"""Export Stage 3 paired metrics, checkpoints and physical completion counts."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from mz2603_boundary_scores import score_frozen_boundary_cases
from mz2603_root_cause_baseline import validation_inputs
from mz2603_root_cause_training import R8_SHA256, STAGE, digest, read, write
from mz2603_stage3_evaluate import MANIFEST_SHA256
from mz2603_stage3_train import STUDY

from mjlab.tasks.mz2603_distillation.root_cause_metrics import HANDS
from mjlab.tasks.mz2603_distillation.sequence_dataset import TraceEpisode
from mjlab.tasks.mz2603_distillation.training import TrainingExposure


def boundary_rows(plan, waves, role):
  rows = []
  for recording, path in waves:
    if not any(case["recording_id"] == recording for case in plan["cases"]):
      continue
    with np.load(path, allow_pickle=False) as data:
      rows.extend(
        score_frozen_boundary_cases(
          plan, recording, data[f"{role}_cmd"], data[f"{role}_state"]
        )
      )
  return rows


def recovery_exposure(checkpoint):
  model = torch.load(checkpoint, map_location="cpu", weights_only=True)
  optimized = model["cursor"]["exposure"]["dagger_recovery"]
  ticks, labels, recordings = Counter(), Counter(), Counter()
  for directory, windows in optimized["ranges"].items():
    episode = TraceEpisode(directory)
    phases = set()
    for begin, end in TrainingExposure.intervals(windows):
      data = episode.read(begin, end, ("recovery_phase", "label_valid"))
      for raw in np.unique(data["recovery_phase"]):
        phase = str(raw)
        mask = data["recovery_phase"] == raw
        ticks[phase] += int(mask.sum())
        labels[phase] += int(data["label_valid"][mask].sum())
        phases.add(phase)
    recordings.update(phases)
  summary = TrainingExposure({"dagger_recovery": optimized}).summary()[
    "dagger_recovery"
  ]
  if sum(ticks.values()) != summary["unique_supervised_ticks"]:
    raise ValueError(
      "Recovery phase coverage differs from recorded optimization exposure"
    )
  return {
    "unique_ticks_by_phase": dict(ticks),
    "unique_axis_labels_by_phase": dict(labels),
    "unique_recordings_by_phase": dict(recordings),
  }


def physical_report(path, sha, plan):
  doc = read(path)
  if (doc["manifest_sha256"], doc["checkpoint_sha256"]) != (MANIFEST_SHA256, sha):
    raise ValueError(f"Unexpected physical evidence for {path.parent.name}")
  rows = [
    {
      "recording_id": row["recording_id"],
      "complete": row["complete"],
      "ticks": row["ticks"],
      "expected_ticks": row["expected_ticks"],
      "endpoints": row.get("endpoints", {}),
      "physics": row.get("physics", {}),
    }
    for row in doc["records"]
  ]
  result = {k: v for k, v in doc.items() if k != "records"} | {"records": rows}
  if doc["cohort"] != "test":
    waves = []
    for chunk_path in sorted(path.parent.glob("E3_*.json")):
      chunk = read(chunk_path)
      waves.extend(
        (recording, episode["waveform"])
        for recording, episode in zip(
          chunk["recording_ids"], chunk["episodes"], strict=True
        )
        if episode["complete"]
      )
    result["frozen_boundary_windows"] = boundary_rows(plan, waves, "student")
  return result


def fixed_objectives(summary):
  # Compare Student models only on cohorts with the full same-hand fit coverage.
  return tuple(
    value
    for hand in HANDS
    for value in (
      summary[hand]["lag_mean_ms"],
      summary[hand]["own_fit"]["position_mean_mm"],
      summary[hand]["own_fit"]["orientation_mean_deg"],
    )
  )


def pareto(points):
  return [
    label
    for label, point in points.items()
    if not any(
      all(a <= b for a, b in zip(other, point, strict=True)) and other != point
      for other in points.values()
    )
  ]


def summarize(study, selection):
  baseline = read(STAGE / "root_cause/baseline.json")
  if baseline["checkpoint_sha256"] != R8_SHA256:
    raise ValueError("The fixed R8 evidence has changed")
  r8 = baseline["fixed_8_summary"]["student"]
  plan = read(STAGE / "root_cause/boundary/plan.json")
  frozen = validation_inputs()
  r8_waves = [(recording, case["waveform"]) for recording, case in frozen.items()]
  groups = defaultdict(dict)
  candidates = defaultdict(lambda: {"S0": fixed_objectives(r8)})
  experimental_sha = None if selection is None else selection["checkpoint_sha256"]
  tests = 0
  for result in sorted(study.glob("seed_*/*/result.json")):
    train = read(result)
    model = result.parent
    sha = train["checkpoint_sha256"]
    group = train["group"]
    if group == "calibration" or (
      group == "S5" and "paired_recovery_updates" not in train
    ):
      continue
    if (
      digest(model / "latest.pt") != sha
      or train["initial_checkpoint_sha256"] != R8_SHA256
    ):
      raise ValueError(f"Checkpoint digest mismatch in {model.name}")
    diagnostics = read(model / "diagnostics.json")
    if diagnostics["checkpoint_sha256"] != sha:
      raise ValueError(f"Same-state evidence digest mismatch in {model.name}")
    physical = {}
    for name in ("fixed", "validation", "test"):
      path = model / name / "physical.json"
      if not path.is_file():
        continue
      if name == "test":
        if selection is None or experimental_sha != sha:
          raise ValueError(
            "Independent Test contains a checkpoint outside the final lock"
          )
        if digest(model / "validation/physical.json") != selection["validation_sha256"]:
          raise ValueError("Validation evidence has changed since model selection")
        tests += 1
      physical[name] = physical_report(path, sha, plan)
    fixed = physical["fixed"]
    row = fixed["tracking"]["student"]
    if fixed["completed_recordings"] == len(fixed["recording_ids"]) and all(
      row[hand].get("own_fit", {}).get("recordings") == len(fixed["recording_ids"])
      for hand in HANDS
    ):
      candidates[train["seed"]][model.name] = fixed_objectives(row)
    groups[train["seed"]][model.name] = {
      "training": train,
      "same_state": diagnostics,
      "physical": physical,
    }
    if group == "S5":
      groups[train["seed"]][model.name]["recovery_training_phases"] = recovery_exposure(
        model / "latest.pt"
      )
  if selection is not None and tests != 1:
    raise ValueError(
      "Exactly one independent Stage 3 Test is required for a final lock"
    )
  for arms in groups.values():
    comparators = {
      arms[name]["training"]["actual_sample_order_sha256"]
      for name in ("S1", "S2", "S3", "S4")
      if name in arms
    }
    if len(comparators) != 1:
      raise ValueError(
        "The controlled continuation groups do not share an update sequence"
      )
  test_r8 = {}
  if selection is not None:
    locked = read(STAGE / "evaluation/final_test/metrics.json")
    if locked["suite"] != "test" or locked["checkpoint_sha256"] != R8_SHA256:
      raise ValueError("Independent Test needs the original frozen R8 comparator")
    test_r8 = {"locked_test_physics": locked["e3"]["summary"]["physics"]["student"]}
  return {
    "manifest_sha256": MANIFEST_SHA256,
    "R8_sha256": R8_SHA256,
    "baseline": {
      key: baseline[key]
      for key in (
        "fixed_8_summary",
        "fixed_8_physics",
        "all_validation_summary",
        "all_validation_physics",
      )
    }
    | {
      "same_state": read(study / "baseline/R8/diagnostics.json"),
      "frozen_boundary_windows": {
        role: boundary_rows(plan, r8_waves, role) for role in ("student", "teacher")
      },
    }
    | test_r8,
    "recovery": read(study / "recovery/quality.json")["episodes"],
    "experiments_by_seed": groups,
    "fixed_8_pareto": {seed: pareto(points) for seed, points in candidates.items()},
    "selection": selection,
  }


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--study", type=Path, default=STUDY)
  parser.add_argument("--selection", type=Path)
  parser.add_argument("--output", type=Path, required=True)
  args = parser.parse_args()
  selection = None if args.selection is None else read(args.selection)
  write(args.output, summarize(args.study, selection))


if __name__ == "__main__":
  main()
