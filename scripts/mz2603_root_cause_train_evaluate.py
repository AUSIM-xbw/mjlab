"""Evaluate each controlled continuation on the same Validation trajectories and R8 receipts."""

import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from mz2603_boundary_scores import score_frozen_boundary_cases
from mz2603_oracle_action import action_moments, describe
from mz2603_root_cause_baseline import FIXED, summarize_physics
from mz2603_root_cause_train_replay import predict
from mz2603_root_cause_training import (
  R8_SHA256,
  ROOT,
  STAGE,
  STUDY,
  digest,
  read,
  write,
)
from mz2603_root_cause_training_audit import cache_window, correction_masks
from mz2603_stage2_evaluate import evaluate_job

from mjlab.tasks.mz2603_distillation.detachment import DetachmentRule
from mjlab.tasks.mz2603_distillation.evaluation_stats import pooled_rmse
from mjlab.tasks.mz2603_distillation.root_cause_metrics import (
  aggregate,
  paired_endpoints,
)
from mjlab.tasks.mz2603_distillation.sequence_dataset import TraceEpisode
from mjlab.tasks.mz2603_distillation.stage2_evaluation import summarize_recording
from mjlab.tasks.mz2603_distillation.training import load_policy


def stored_candidate(checkpoint, output, study):
  """Score raw controller proposals on B0's original native Teacher candidate labels."""
  oracle = STAGE / "root_cause/oracle"
  ids = list(FIXED)
  feature_dir = study / "stored_b0_features"
  feature_dir.mkdir(exist_ok=True)
  threshold_file = study / "correction_thresholds.json"
  thresholds = {
    k: np.asarray(v, dtype="f4") for k, v in read(threshold_file)["thresholds"].items()
  }
  rule = DetachmentRule.from_config()
  paths = [oracle / "B0" / str(i) for i in ids]
  episodes = [TraceEpisode(path) for path in paths]
  sha = digest(checkpoint)
  model = load_policy(checkpoint, "cpu")[0].eval()
  traces = [
    {"path": str(path), "start": 0, "end": ep.ticks}
    for path, ep in zip(paths, episodes, strict=True)
  ]
  proposals = predict(model, traces, "cpu")
  total, recorded, rows = {}, {}, []
  parity = [0.0, 0.0, 0]
  for i, ep, proposal in zip(ids, episodes, proposals, strict=True):
    data = ep.read(
      0,
      ep.ticks,
      ("decision_ns", "label_valid", "acceleration", "student_acceleration"),
    )
    assert ep.meta["provenance"]["checkpoint_sha256"] == R8_SHA256
    with np.load(
      oracle / "action_waveforms/R8" / f"{i}.npz", allow_pickle=False
    ) as native:
      assert np.array_equal(data["decision_ns"], native["decision_ns"])
      assert np.array_equal(data["label_valid"], native["tracking"])
      assert np.array_equal(
        data["acceleration"], native["teacher_candidate_a"], equal_nan=True
      )
      qgap = native["nominal_feedback_rms_rad"]
      tracking_gap = native["physical_teacher_rms_rad"]
      control = native["student_raw_a"]
    if sha == R8_SHA256:
      error = abs(proposal.astype(np.float64) - data["student_acceleration"])
      parity[0] = max(parity[0], float(error.max()))
      parity[1] += float(np.square(error).sum())
      parity[2] += error.size
      if parity[0] > 0.003:
        raise ValueError(f"R8 stored proposal parity failure on {i}: {parity[0]}")
    cache_window(
      {"id": i, "start": 0, "end": ep.ticks, "path": str(ep.directory)},
      feature_dir,
      rule,
    )
    with np.load(feature_dir / f"{i:04}.npz") as features:
      assert np.array_equal(
        features["a"], data["acceleration"].astype("f4"), equal_nan=True
      )
      _, hard = correction_masks(features, thresholds)
    cohorts = {
      "all": np.ones(ep.ticks, bool),
      "train_p90_corrective_axes": hard,
      "other_valid_axes": ~hard,
      "nominal_feedback_below_0p1rad": qgap < 0.1,
      "nominal_feedback_at_least_0p1rad": qgap >= 0.1,
      "physical_teacher_state_below_0p1rad": tracking_gap < 0.1,
      "physical_teacher_state_at_least_0p1rad": tracking_gap >= 0.1,
    }
    row = {}
    for name, selected in cohorts.items():
      keep = (selected[:, None] if selected.ndim == 1 else selected) & data[
        "label_valid"
      ]
      moments = action_moments(proposal, data["acceleration"], keep)
      control_moments = action_moments(control, data["acceleration"], keep)
      total[name] = total.get(name, 0.0) + moments
      recorded[name] = recorded.get(name, 0.0) + control_moments
      row[name] = describe(moments.sum(1))
    rows.append({"recording_id": i, "ticks": ep.ticks, "scores": row})
  write(
    output,
    {
      "checkpoint_sha256": sha,
      "acting_r8_b0_sha256": R8_SHA256,
      "frozen_training_threshold_sha256": digest(threshold_file),
      "recording_ids": ids,
      "source": "Raw pre-executor network acceleration on the original B0 observation and applied-action histories against B0's stored contemporaneous raw native acceleration per valid axis. All clocks, candidate values and masks are identical to oracle/action_waveforms/R8 and the Task A/B scoring functions.",
      "cohorts": {
        k: {"pooled": describe(v.sum(1)), "per_axis": describe(v)}
        for k, v in total.items()
      },
      "same_rows_r8_baseline": {k: describe(v.sum(1)) for k, v in recorded.items()},
      "original_r8_replay_parity": {
        "max_abs_rad_s2": parity[0],
        "rmse_rad_s2": (parity[1] / parity[2]) ** 0.5,
      }
      if parity[2]
      else None,
      "records": rows,
    },
  )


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
  p.add_argument("--stored-candidate", action="store_true")
  a = p.parse_args()
  os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
  if a.stored_candidate:
    torch.set_num_threads(1)
    control = a.study / "stored_b0_r8_control.json"
    if not control.exists() or "frozen_training_threshold_sha256" not in read(control):
      stored_candidate(STAGE / "training/round8/latest.pt", control, a.study)
  for group in a.groups:
    folder = a.study / f"seed_{a.seed}" / group
    if a.wait:
      while not (folder / "result.json").is_file():
        time.sleep(10)
    if a.stored_candidate:
      destination = folder / "evaluation"
      destination.mkdir(exist_ok=True)
      result = read(folder / "result.json")
      assert digest(folder / "latest.pt") == result["checkpoint_sha256"]
      out = destination / "stored_b0_candidate.json"
      if not out.exists() or "frozen_training_threshold_sha256" not in read(out):
        stored_candidate(folder / "latest.pt", out, a.study)
    elif not (folder / "evaluation/summary.json").exists():
      run(folder)
