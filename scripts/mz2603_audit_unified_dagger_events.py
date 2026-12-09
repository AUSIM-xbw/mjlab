"""Audit natural recovery triggers and sampled difficulties in pure Train DAgger."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import numpy as np
from mz2603_collect_unified_dagger import confirmed_manifest, resolve_train_sources
from mz2603_compare_unified_eval import require
from mz2603_train_unified_dagger import load_capture
from mz2603_unified_acceptance import fingerprint, record

from mjlab.tasks.mz2603_distillation.dataset import read_episode
from mjlab.tasks.mz2603_distillation.detachment import DetachmentRule
from mjlab.tasks.mz2603_distillation.unified.dagger_supervision import (
  COUNTERFACTUAL_CONTRACT,
)
from mjlab.tasks.mz2603_distillation.unified.dataset import TEACHER_COMMIT
from mjlab.tasks.mz2603_distillation.unified.export import CONTRACT
from mjlab.tasks.mz2603_distillation.unified.observation import JOINT_NAMES, TICKS_NS
from mjlab.tasks.mz2603_distillation.unified.recovery import (
  RecoveryConfig,
  RecoverySupervisor,
)
from mjlab.tasks.mz2603_distillation.unified.runtime import AXES, GAP_NS, StudentStep

# Match the assisted collector's default CLI, without running an assisted actor.
DEFAULT_RECOVERY = RecoveryConfig(
  reject_events=8, unhealthy_ticks=10, teacher_tracking_ticks=10, handback_ticks=10
)
TRACE_FIELDS = (
  "decision_ns",
  "body_state",
  "body_cmd",
  "penetration_mm",
  "mode",
  "feedback_fresh",
  "target_available",
  "target_index",
  "ik_admitted",
)


def first_trigger(student, rule):
  supervisor = RecoverySupervisor(DEFAULT_RECOVERY, rule)
  for i, ns in enumerate(student["decision_ns"]):
    cmd = student["body_cmd"][i]
    # The supervisor reads this subset of the archived StudentStep fields.
    step = cast(
      StudentStep,
      SimpleNamespace(
        receipt=SimpleNamespace(position=cmd[:, 0], velocity=cmd[:, 1]),
        frame=SimpleNamespace(
          event=True if student["target_available"][i] else None,
          feedback_fresh=bool(student["feedback_fresh"][i]),
        ),
        mode=str(student["mode"][i]),
        ik_admitted=bool(student["ik_admitted"][i]),
      ),
    )
    flags = supervisor.observe(
      int(ns),
      step,
      student["body_state"][i + 1],
      float(student["penetration_mm"][i]),
      teacher_tracking=False,
    )
    if flags["next_owner"] == "teacher_recovery":
      return {
        "reason": flags["transition_reason_after_tick"],
        "decision_row": i,
        "trigger_observed_after_decision_ns": int(ns),
        "first_possible_takeover_decision_ns": int(ns) + TICKS_NS,
        "takeover_decision_present_in_capture": i + 1 < len(student["decision_ns"]),
        "remaining_decisions_from_first_possible_takeover": (
          len(student["decision_ns"]) - i - 1
        ),
        "student_mode": step.mode,
        "valid_rejections": flags["valid_rejections"],
        "consecutive_contact_ticks": supervisor.contact_ticks,
        "consecutive_physical_limit_ticks": supervisor.physical_limit_ticks,
        "penetration_mm": float(student["penetration_mm"][i]),
        "severe_detachment_axes": [
          JOINT_NAMES[j] for j in np.flatnonzero(flags["severe_detachment_axes"])
        ],
        "physical_limit_axes": [
          JOINT_NAMES[j] for j in np.flatnonzero(flags["physical_limit_axes"])
        ],
      }
  return None


def index_visits(path, capture, sources, capture_hash):
  """Recover logged source/row identities, including repeated sample visits."""
  arm = path.parent
  audit_path = arm.parent / "audit.json"
  audit = json.loads(audit_path.read_text())
  provenance = audit["provenance"]
  evidence = (
    ("dagger_manifest_sha256", capture_hash),
    ("initial_checkpoint_sha256", capture["checkpoint_sha256"]),
    ("frozen_sources_sha256", capture["frozen_source_sha256"]),
    ("prepared_selection_sha256", capture["prepared_selection_sha256"]),
  )
  require(
    all(provenance[key] == value for key, value in evidence)
    and not audit["capture_is_engineering_smoke"]
    and audit["optimization_permitted_by_capture"]
    and not audit.get("kinematic_rejections", False),
    "Expected an action-eligible fit on this exact complete pure DAgger capture",
  )
  rehearsal = audit["rehearsal_sources"]
  recorded = audit["dagger_sources"]
  require(
    [row["id"] for row in recorded] == list(sources)
    and all(
      row["files"] == sources[row["id"]]["item"]["files"]
      and row["source_sha256"] == sources[row["id"]]["item"]["source_sha256"]
      for row in recorded
    ),
    "Fit capture source order or archive fingerprints differ",
  )
  names = [f"genuine:{row['id']}" for row in rehearsal]
  names.extend(f"dagger:{row['id']}" for row in recorded)
  counts = [np.zeros(row["rows"], dtype=np.int64) for row in rehearsal + recorded]
  exposure_path = arm / "training_exposure.json"
  exposure = json.loads(exposure_path.read_text())
  batch = exposure["configured_batch"]
  steps = 0
  with path.open() as stream:
    for steps, line in enumerate(stream, 1):
      batch_record = json.loads(line)
      indexes = np.asarray(batch_record["source_and_decision_indexes"])
      require(
        batch_record["step"] == steps
        and indexes.shape == (batch, 2)
        and np.issubdtype(indexes.dtype, np.integer)
        and (indexes >= 0).all()
        and (indexes[:, 0] < len(names)).all(),
        f"Invalid logged source/decision indexes in update {steps}",
      )
      for j in np.unique(indexes[:, 0]):
        take = indexes[indexes[:, 0] == j, 1]
        require((take < len(counts[j])).all(), f"Out-of-range decision in {names[j]}")
        np.add.at(counts[j], take, 1)
  require(
    steps == exposure["updates"] > 0
    and [row["source"] for row in exposure["sources"]] == names,
    "Training index length or source order differs from exposure",
  )
  for declared, visits in zip(exposure["sources"], counts, strict=True):
    require(
      int(visits.sum()) == declared["actual_rows"]
      and int(np.count_nonzero(visits)) == declared["unique_rows"],
      f"Logged visits differ from training exposure for {declared['source']}",
    )
  visit_map = {}
  for row, visits in zip(recorded, counts[len(rehearsal) :], strict=True):
    source = sources[row["id"]]
    eligible = source["labels"]["action_mask"].any(1)
    if audit.get("student_tracking_only"):
      eligible &= source["student"]["mode"] == "tracking"
    require(
      int(eligible.sum()) == row["eligible_rows"] and not np.any(visits[~eligible]),
      f"Logged samples violate fit eligibility for Train {row['id']}",
    )
    visit_map[row["id"]] = visits
  return visit_map, {
    "indices": fingerprint(path),
    "fit_audit": fingerprint(audit_path),
    "training_exposure": fingerprint(exposure_path),
    "updates": steps,
    "batch_size": batch,
    "total_visits": steps * batch,
    "captured_visits": sum(int(v.sum()) for v in visit_map.values()),
    "unique_captured_decisions": sum(
      int(np.count_nonzero(v)) for v in visit_map.values()
    ),
  }


def window_summary(mask, labels, visits):
  rows = mask.any(1) if mask.ndim == 2 else mask
  action_counts = labels["action_mask"].sum(1)
  ik_counts = labels["ik_mask"].sum(1)
  padded = np.pad(rows, 1, constant_values=False)
  starts = np.flatnonzero(~padded[:-1] & padded[1:])
  stops = np.flatnonzero(padded[:-1] & ~padded[1:])

  def sampled(keep):
    return {
      arm: {
        "visits": int(count[keep].sum()),
        "unique_decisions": int(np.count_nonzero(count[keep])),
        "native_action_axis_label_visits": int(count[keep] @ action_counts[keep]),
        "matched_native_ik_axis_label_visits": int(count[keep] @ ik_counts[keep]),
      }
      for arm, count in visits.items()
    }

  intervals = []
  for start, stop in zip(starts, stops, strict=True):
    begin, end = int(start), int(stop)
    take = slice(begin, end)
    intervals.append(
      {
        "rows_half_open": [begin, end],
        "decision_ns_half_open": [begin * TICKS_NS, end * TICKS_NS],
        "training_exposure": sampled(take),
      }
    )
  return {
    "decisions": int(rows.sum()),
    "flagged_axis_ticks": int(mask.sum()) if mask.ndim == 2 else None,
    "decisions_with_native_action_labels": int(np.count_nonzero(action_counts[rows])),
    "decisions_with_matched_native_ik": int(np.count_nonzero(ik_counts[rows])),
    "windows": intervals,
    "training_exposure": sampled(rows),
  }


def describe_source(source, rule, visits):
  student, labels = source["student"], source["labels"]
  measured = student["body_state"][1:, AXES]
  command = student["body_cmd"]
  near = np.minimum(measured - rule.lower, rule.upper - measured)
  detached = rule.sustained(rule.axis_mask(command[..., 0], command[..., 1], measured))
  recorded = source["item"]["physical_health"]["severe_detachment_axis_ticks"]
  require(detached.sum(0).tolist() == recorded, "Archived detachment disagrees")
  source_id = source["item"]["source_id"]
  return {
    "source_id": source_id,
    "source_sha256": source["item"]["source_sha256"],
    "input_sha256": source["item"]["input_sha256"],
    "executed_ticks": len(student["decision_ns"]),
    "complete_stimulus": source["item"]["complete_stimulus"],
    "first_default_recovery_trigger": first_trigger(student, rule),
    "windows": {
      name: window_summary(mask, labels, visits)
      for name, mask in (
        ("physical_near_limit", near <= rule.boundary_band_rad),
        ("confirmed_outward_detachment", detached),
        (
          "eligible_ik_rejection",
          student["feedback_fresh"]
          & student["target_available"]
          & ~student["ik_admitted"],
        ),
      )
    },
  }


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--capture", type=Path, required=True)
  parser.add_argument("--capture-sha256", required=True)
  parser.add_argument("--frozen", type=Path, required=True)
  parser.add_argument("--selection", type=Path, required=True)
  parser.add_argument("--training-indices", type=Path, action="append", default=[])
  parser.add_argument("--allow-smoke", action="store_true")
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args()
  require(not args.out.exists(), f"Output already exists: {args.out}")
  capture = confirmed_manifest(args.capture, args.capture_sha256)
  expected = {
    "data_contract": COUNTERFACTUAL_CONTRACT,
    "policy_contract": CONTRACT,
    "split": "train",
    "control_period_ns": TICKS_NS,
    "eligible_for_teacher_nominal_rollout": False,
    "actor_provenance": "independent_student_policy_native_executor",
    "label_provenance": "native_teacher_same_student_visited_state_counterfactual",
  }
  require(
    all(capture.get(key) == value for key, value in expected.items())
    and tuple(capture["joint_names"]) == JOINT_NAMES
    and capture["native_provenance"]["teacher_commit"] == TEACHER_COMMIT,
    "Expected a pure Student-owned frozen Train capture",
  )
  smoke = capture["engineering_smoke"]
  require(
    not smoke or (args.allow_smoke and not args.training_indices),
    "Smoke capture requires --allow-smoke and cannot have optimizer exposure",
  )
  items = {item["source_id"]: item for item in capture["episodes"]}
  require(items and len(items) == len(capture["episodes"]), "Invalid capture roster")
  args.ids = list(items)
  args.frozen_sha256 = capture["frozen_source_sha256"]
  args.selection_sha256 = capture["prepared_selection_sha256"]
  sources = {}
  for source, selection, path in resolve_train_sources(args):
    ident = source["id"]
    item = items[ident]
    require(
      smoke
      or (item["complete_stimulus"] and item["eligible_for_same_state_supervision"]),
      f"Incomplete pure capture for Train {ident}",
    )
    labels = load_capture(
      args.capture.parent,
      item,
      source,
      selection,
      read_episode(path),
      recovery=False,
      tracking_only=False,
    )
    trace_path = args.capture.parent / item["files"]["student_execution"]["path"]
    with np.load(trace_path, allow_pickle=False) as trace:
      student = {key: trace[key] for key in TRACE_FIELDS}
    require(
      np.array_equal(student["target_available"], student["target_index"] >= 0),
      f"Missing or inconsistent target admission for Train {ident}",
    )
    sources[ident] = {"item": item, "student": student, "labels": labels}

  visits, training = {}, {}
  for path in args.training_indices:
    arm = path.parent.name
    require(arm not in training, f"Duplicate training arm {arm}")
    visits[arm], training[arm] = index_visits(
      path, capture, sources, args.capture_sha256.lower()
    )
  rule = DetachmentRule.from_config()
  reports = [
    describe_source(source, rule, {k: v[ident] for k, v in visits.items()})
    for ident, source in sources.items()
  ]
  actionable = [
    {"source_id": report["source_id"], **trigger}
    for report in reports
    if (trigger := report["first_default_recovery_trigger"]) is not None
    and trigger["takeover_decision_present_in_capture"]
  ]
  selected = min(
    actionable,
    key=lambda event: (event["trigger_observed_after_decision_ns"], event["source_id"]),
    default=None,
  )
  args.out.parent.mkdir(parents=True, exist_ok=True)
  record(
    args.out,
    {
      "scope": "Offline pure Train DAgger from executed Student receipts",
      "engineering_smoke": smoke,
      "capture": fingerprint(args.capture),
      "frozen_sources": fingerprint(args.frozen),
      "prepared_selection": fingerprint(args.selection),
      "parent_checkpoint_sha256": capture["checkpoint_sha256"],
      "recovery_defaults": asdict(DEFAULT_RECOVERY),
      "rejection_gap_ns": GAP_NS,
      "detachment_rule": {
        "sustained_ticks": rule.sustained_ticks,
        "overshoot_rad": rule.overshoot_rad,
        "boundary_band_rad": rule.boundary_band_rad,
      },
      "window_contract": {
        "physical_near_limit": "Post-step measured q within the effective boundary band or beyond the same bound",
        "confirmed_outward_detachment": "Confirmed rows only; consecutive physical rule applied per axis",
        "eligible_ik_rejection": "Fresh feedback with eligible present target and host IK rejection",
        "labels": "Counts native labels across all axes on the affected decisions. Matched native IK does not imply Student-history admissibility.",
        "intervals": "Contiguous flagged rows, half-open relative decision clock; categories may overlap",
        "recovery": "Supervisor replay stops at first trigger. No assisted actions or health after hypothetical takeover are inferred.",
      },
      "earliest_actionable_trigger_by_source_relative_clock": selected,
      "training": training,
      "episodes": reports,
    },
    exclusive=True,
  )


if __name__ == "__main__":
  main()
