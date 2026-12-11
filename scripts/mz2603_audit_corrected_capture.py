"""Audit effective same-state labels and real recovery on the frozen recordings."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from mz2603_prepare_corpus import write_json
from mz2603_prepare_corrected_d6 import read_capture

from mjlab.tasks.mz2603_distillation.unified.corrected_capture import CAPTURE_CONTRACT
from mjlab.tasks.mz2603_distillation.unified.observation import JOINT_NAMES, TICKS_NS, N


def moments(values):
  if not len(values):
    return {"count": 0}
  return {
    "count": len(values),
    "mean": float(np.mean(values)),
    "p95": float(np.quantile(values, 0.95)),
    "max": float(np.max(values)),
  }


def recoveries(actor, teacher):
  active = actor["owner"] == "teacher_recovery"
  edges = np.flatnonzero(np.diff(np.r_[False, active, False].astype(np.int8)))
  windows = []
  clock = actor["decision_ns"]
  for start, stop in edges.reshape(-1, 2):
    last = stop - 1
    next_reason = str(actor["ownership_trigger"][last])
    valid = actor["source_clock_task_valid"][last]
    pos = actor["source_clock_task_position_m"][last]
    rot = actor["source_clock_task_rotation_rad"][last]
    true_axes = teacher["executed_teacher_recovery_mask"][start:stop]
    windows.append(
      {
        "start_ns": int(clock[start]),
        "duration_s": (stop - start) * TICKS_NS / 1e9,
        "owner_ticks": int(stop - start),
        "teacher_executed_axes": int(true_axes.sum()),
        "teacher_fallback_ticks": int((~true_axes.any(1)).sum()),
        "handed_back": next_reason == "compatible_tracking_handback",
        "last_recovery_decision_target_position_mm": [
          float(x * 1000) if good else None for x, good in zip(pos, valid, strict=True)
        ],
        "last_recovery_decision_target_orientation_deg": [
          float(np.rad2deg(x)) if good else None
          for x, good in zip(rot, valid, strict=True)
        ],
      }
    )
  return windows


def audit(path, out):
  payload = path.read_bytes()
  data = json.loads(payload)
  if data["contract"] != CAPTURE_CONTRACT or data["split"] != "train":
    raise ValueError("Expected corrected Train capture")
  retained, entire = Counter(), Counter()
  captures = []
  differences, corrections = [], []
  action_axes, ik_axes = np.zeros(N, dtype=int), np.zeros(N, dtype=int)
  owners = Counter()
  for row in data["recordings"]:
    source = row["source"]
    traced = read_capture(path.parent, row)
    actor, teacher = (traced[key] for key in ("student", "teacher"))
    entire.update(row["counts"])
    record = {
      "source_id": source["id"],
      "family": source.get("family", source.get("device", "prior")),
      "failure": row["failure"],
      "complete_stimulus": row["complete_stimulus"],
      "retained_for_optimization": row.get("train_retained", False),
    }
    if row["executed_ticks"]:
      record["recovery_windows"] = recoveries(actor, teacher)
      if (
        sum(x["teacher_executed_axes"] for x in record["recovery_windows"])
        != row["counts"]["executed_recovery_axes"]
      ):
        raise ValueError(
          "Teacher ownership evidence differs from physical execution flags"
        )
    captures.append(record)
    if not record["retained_for_optimization"]:
      continue
    retained.update(row["counts"])
    owners.update(row["applied_ownership"])
    used = teacher["action_mask"]
    requested, executable = (
      teacher[key][used]
      for key in ("teacher_counterfactual_a", "teacher_action_preview_a")
    )
    differences.append(np.abs(requested - executable))
    corrections.append(teacher["teacher_action_improvement"][used])
    action_axes += used.sum(0)
    ik_axes += teacher["ik_mask"].sum(0)
    if np.any(
      (used.any(1) | teacher["ik_mask"].any(1)) & (actor["owner"] != "student")
    ):
      raise ValueError("A supervised label has Teacher rather than Student ownership")
  if not data["pilot"] and dict(retained) != data["retained"]:
    raise ValueError("Budget and actual retained supervision differ")
  delta = np.concatenate(differences) if differences else np.array([])
  gain = np.concatenate(corrections) if corrections else np.array([])
  write_json(
    out,
    {
      "capture_sha256": hashlib.sha256(payload).hexdigest(),
      "retained_recordings": sum(row["retained_for_optimization"] for row in captures),
      "recordings": captures,
      "physical_counts_all_recordings": entire,
      "retained_supervision_counts": retained,
      "retained_owner_ticks": dict(owners),
      "effective_minutes": retained["supervised_ticks"] * TICKS_NS / 60e9,
      "action_label_axes": dict(zip(JOINT_NAMES, action_axes.tolist(), strict=True)),
      "ik_label_axes": dict(zip(JOINT_NAMES, ik_axes.tolist(), strict=True)),
      "raw_to_executable_teacher_action_abs_delta_rad_s2": moments(delta),
      "actual_constrained_action_labels": int((delta > 1e-8).sum()),
      "positive_qv_cost_improvement_of_action_labels": moments(gain),
      "corrected_observation_source": "actual Student input saved before applying the receipt",
      "optimization_updates": 0,
    },
  )


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--capture", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args()
  audit(args.capture, args.out)


if __name__ == "__main__":
  main()
