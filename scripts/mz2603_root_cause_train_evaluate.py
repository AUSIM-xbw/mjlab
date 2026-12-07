"""Evaluate each controlled continuation on the same Validation trajectories and R8 receipts."""

import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from mz2603_boundary_scores import score_frozen_boundary_cases
from mz2603_root_cause_baseline import summarize_physics
from mz2603_root_cause_training import ROOT, STAGE, STUDY, digest, read, write
from mz2603_stage2_evaluate import evaluate_job

from mjlab.tasks.mz2603_distillation.detachment import DetachmentRule
from mjlab.tasks.mz2603_distillation.evaluation_stats import pooled_rmse
from mjlab.tasks.mz2603_distillation.root_cause_metrics import (
  aggregate,
  paired_endpoints,
)
from mjlab.tasks.mz2603_distillation.stage2_evaluation import summarize_recording


def common_state(checkpoint, fixed, output):
  inputs = STAGE / "evaluation/round8"
  thresholds = read(STAGE / "diagnostics/motion_thresholds.json")[
    "speed_quartiles_rad_s"
  ]
  args = [
    sys.executable,
    str(ROOT / "scripts/mz2603_score_corrections.py"),
    "--e3",
    str(inputs / "E3_primary.json"),
    str(inputs / "E3_additional.json"),
    "--checkpoint",
    str(checkpoint),
    "--recording-ids",
    *map(str, fixed),
    "--speed-quartiles",
    *map(str, thresholds),
    "--out",
    str(output),
  ]
  with output.with_suffix(".log").open("w") as log:
    subprocess.run(args, check=True, stdout=log, stderr=subprocess.STDOUT)


def run(folder):
  checkpoint = folder / "latest.pt"
  sha = digest(checkpoint)
  result = read(folder / "result.json")
  assert result["checkpoint_sha256"] == sha
  directory = folder / "evaluation"
  directory.mkdir(exist_ok=True)
  manifest = STAGE.parent / "stage1_stage2/training/frozen_training_split.json"
  fixed = read(
    STAGE.parent / "stage1_stage2/evaluation/fixed_validation_effective.json"
  )["paired_final_E3"]
  extras = [140, 673, 625, 6, 862, 1114, 1028]
  all_ids = list(dict.fromkeys(fixed + extras))
  plan = read(STAGE / "root_cause/boundary/plan.json")
  boundary_ids = {c["recording_id"] for c in plan["cases"]}
  assert set(all_ids) >= boundary_ids and not set(all_ids) & set(
    read(manifest)["groups"]["test"]
  )

  def evaluate(level, ids):
    return evaluate_job(
      checkpoint, manifest, "validation", level, ids, directory, level, 15, sha
    )

  with ThreadPoolExecutor(max_workers=4) as pool:
    jobs = [
      pool.submit(evaluate, "E1", fixed),
      pool.submit(evaluate, "E2", fixed),
      pool.submit(common_state, checkpoint, fixed, directory / "common_state.json"),
    ]
    physical = evaluate("E3", all_ids)
    normal = jobs[0].result()
    integrated = jobs[1].result()
    jobs[2].result()
  visits = []
  boundary = {}
  rule = DetachmentRule.from_config()
  for recording, record in zip(
    physical["recording_ids"], physical["episodes"], strict=True
  ):
    scored = summarize_recording(record, recording, rule)
    assert scored["complete"]
    with np.load(record["waveform"]) as w:
      states = {
        role: (w["clock_ns"], w[f"{role}_state"][:, 38:].reshape(-1, 3, 7))
        for role in ["teacher", "student"]
      }
      endpoints = paired_endpoints(w["target_stamp"], w["raw_target"], states)
      if recording in boundary_ids:
        boundary[recording] = score_frozen_boundary_cases(
          plan, recording, w["student_cmd"], w["student_state"]
        )
    visits.append(
      {
        "recording_id": recording,
        "ticks": scored["ticks"],
        "endpoints": endpoints,
        "physics": scored["physics"],
        "contact": scored["contact"],
      }
    )
  groups = {}
  for name, ids in [
    ("fixed_8", fixed),
    ("additional", extras),
    ("boundary", sorted(boundary_ids)),
  ]:
    group = [v for v in visits if v["recording_id"] in ids]
    groups[name] = {
      "recording_ids": ids,
      "tracking": aggregate(group),
      "physical": summarize_physics(group),
    }
  shared = read(directory / "common_state.json")
  assert shared["scored_checkpoint_sha256"] == sha
  write(
    directory / "summary.json",
    {
      "checkpoint_sha256": sha,
      "common_state_r8_sha256": shared["acting_checkpoint_sha256"],
      "fixed_normal_action_rmse": pooled_rmse(normal["acceleration"]),
      "fixed_self_integrated_q_rmse": pooled_rmse(integrated["q_cmd"]),
      "identical_r8_state_action": shared["groups"],
      "frozen_boundary_cases": boundary,
      "groups": groups,
      "records": visits,
    },
  )


if __name__ == "__main__":
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--seed", type=int, default=26040801)
  p.add_argument("--study", type=Path, default=STUDY)
  p.add_argument("--groups", nargs="+", default=["E0", "E1", "E2", "E3"])
  p.add_argument("--wait", action="store_true")
  a = p.parse_args()
  os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
  for group in a.groups:
    folder = a.study / f"seed_{a.seed}" / group
    if a.wait:
      while not (folder / "result.json").is_file():
        time.sleep(10)
    if not (folder / "evaluation/summary.json").exists():
      run(folder)
