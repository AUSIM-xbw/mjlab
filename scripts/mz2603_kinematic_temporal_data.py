"""Assemble verified chronological Train lanes for matched Kinematic supervision."""

import hashlib
from argparse import Namespace

import numpy as np
import torch
from mz2603_audit_unified_kinematic_temporal import plan_capture, plan_rehearsal
from mz2603_collect import digest
from mz2603_collect_unified_dagger import confirmed_manifest
from mz2603_train_unified_dagger import gate_reports

from mjlab.tasks.mz2603_distillation.unified.export import load_policy
from mjlab.tasks.mz2603_distillation.unified.observation import SLICES, TICKS_NS, N
from mjlab.tasks.mz2603_distillation.unified.runtime import (
  ArrivalQueue,
  ObservationHistory,
)


def array_sha256(array):
  return hashlib.sha256(np.ascontiguousarray(array)).hexdigest()


def verified_plan(args):
  plan = confirmed_manifest(args.plan, args.plan_sha256)
  prior = confirmed_manifest(args.audit, args.audit_sha256)
  provenance = prior["provenance"]
  if (
    plan["schema"] != "mz2603_train_kinematic_temporal_plan_v1"
    or plan["split"] != "train"
    or plan["control_period_ns"] != TICKS_NS
    or plan["optimizer_updates"] != 0
    or plan["audit"]["sha256"] != args.audit_sha256.lower()
    or plan["provenance"] != provenance
    or digest(args.arm_angle_library) != provenance["arm_angles_sha256"]
  ):
    raise ValueError("Temporal plan, original audit or measured arm geometry differs")
  checked, _, _ = gate_reports(
    Namespace(
      capture=args.capture,
      checkpoint=args.checkpoint,
      frozen=args.frozen,
      selection=args.selection,
      genuine=args.genuine,
      recovery=None,
      source_kind="dagger",
      optimize=False,
      kinematic_rejections=True,
      student_tracking_only=False,
      rehearsal_ids=[row["id"] for row in prior["rehearsal_sources"]],
      capture_sha256=provenance["dagger_manifest_sha256"],
      selection_sha256=provenance["prepared_selection_sha256"],
      frozen_sha256=provenance["frozen_sources_sha256"],
      genuine_sha256=provenance["genuine_manifest_sha256"],
    )
  )
  if checked != prior or not checked["optimization_permitted_by_capture"]:
    raise ValueError("Complete original Train audit did not reproduce")
  policy = load_policy(args.checkpoint, "cpu")
  captures = [
    plan_capture(args.capture.parent, row, policy) for row in checked["dagger_sources"]
  ]
  rehearsals = [plan_rehearsal(row, policy) for row in checked["rehearsal_sources"]]
  if captures != plan["capture_sources"] or rehearsals != plan["rehearsal_sources"]:
    raise ValueError(
      "Temporal source order, original rows or Teacher edges did not reproduce"
    )
  return captures, rehearsals, provenance


def capture_reseeds(actor):
  observation = actor["observation_482"]
  feedback = actor["body_state"]
  now = actor["decision_ns"]
  # ArrivalQueue accepts the same recorded columns as the original Episode.
  events = ArrivalQueue(
    Namespace(
      stamp_ns=actor["received_target_stamp_ns"],
      available_ns=actor["received_target_available_ns"],
      poses=actor["received_targets"],
    )
  )
  history = ObservationHistory(feedback[0])
  checked_events = np.full((len(now), 3), -1, dtype=np.int64)
  reseed = np.empty(len(now), dtype=bool)
  fresh, reasons, recorded_reseed = (
    actor[k] for k in ("feedback_fresh", "guard_reason", "reseed")
  )
  for i, stamp in enumerate(now):
    frame = history.advance(int(stamp), feedback[i], events.advance(int(stamp)))
    if frame.event is not None:
      event = frame.event
      checked_events[i] = event.index, event.stamp_ns, event.available_ns
    reseed[i] = frame.reseed
    if (
      frame.feedback_fresh != fresh[i]
      or frame.guard_reason != reasons[i]
      or any(
        not np.array_equal(observation[i, SLICES[key]], getattr(frame, key).reshape(-1))
        for key in ("targets", "state_q", "state_v", "state_fk")
      )
    ):
      raise ValueError(f"Capture input scheduler replay differs at decision row {i}")
  expected_events = np.column_stack(
    tuple(
      actor[key] for key in ("target_index", "target_stamp_ns", "target_available_ns")
    )
  )
  if not np.array_equal(checked_events, expected_events) or np.any(
    reseed & ~recorded_reseed
  ):
    raise ValueError(
      "Capture selected event clocks or exogenous resets differ from replay"
    )
  return reseed, np.flatnonzero(recorded_reseed & ~reseed).tolist()


def capture_columns(root, source):
  files = {key: root / row["path"] for key, row in source["files"].items()}
  with (
    np.load(files["student_execution"], allow_pickle=False) as actor,
    np.load(files["teacher_counterfactual"], allow_pickle=False) as teacher,
  ):
    reseed, policy_reseeds = capture_reseeds(actor)
    point = np.zeros(len(reseed), dtype=bool)
    point[source["eligible_single_event_rows"]] = True
    columns = {
      "observation": actor["observation_482"],
      "now_ns": actor["decision_ns"],
      "source_ns": actor["target_stamp_ns"],
      "arrival_ns": actor["target_available_ns"],
      "event_present": actor["target_available"],
      "feedback_fresh": actor["feedback_fresh"],
      "reseed": reseed,
      "ik_q": teacher["teacher_ik_q"],
      "ik_mask": teacher["teacher_ik_mask"] & point[:, None],
      "ik_elbow": teacher["teacher_ik_elbow"],
      "elbow_mask": teacher["teacher_elbow_mask"] & point[:, None],
    }
  edges = [
    edge
    for chain in source["seedable_chains"]
    for edge in zip(chain["event_rows"][:-1], chain["event_rows"][1:], strict=True)
  ]
  evidence = {
    "capture_files": source["files"],
    "old_actor_only_reseed_rows": policy_reseeds,
  }
  return columns, edges, evidence


def rehearsal_columns(source):
  with np.load(source["pack"], allow_pickle=False) as pack:
    columns = {
      key: pack[key]
      for key in (
        "observation",
        "event_present",
        "feedback_fresh",
        "reseed",
        "ik_q",
        "ik_mask",
        "ik_elbow",
        "elbow_mask",
      )
    }
    origin = int(pack["target_origin_ns"])
    columns.update(
      now_ns=pack["decision_ns"],
      source_ns=np.where(columns["event_present"], pack["source_ns"] - origin, -1),
      arrival_ns=np.where(
        columns["event_present"], pack["target_arrival_ns"] - origin, -1
      ),
    )
  evidence = {"pack": source["pack"], "pack_sha256": source["pack_sha256"]}
  return columns, source["consecutive_teacher_edges"], evidence


def finish_lane(source, family, columns, edges, evidence, angle):
  event = columns["event_present"]
  now, stamp, arrival = (columns[key] for key in ("now_ns", "source_ns", "arrival_ns"))
  offset = -min(0, int(now.min()), int(stamp[event].min()), int(arrival[event].min()))
  pairs = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
  earlier, later = pairs.T
  edge_dt = np.zeros(len(now), dtype=np.float32)
  predecessor = np.full(len(now), -1, dtype=np.int64)
  predecessor[later] = earlier
  edge_dt[later] = (stamp[later] - stamp[earlier]).astype(np.float64) * 1e-9
  if np.any(edge_dt[later] <= 0) or not (event[earlier] & event[later]).all():
    raise ValueError(f"Invalid temporal edge clocks in Train {source['id']}")
  measured_q = columns["observation"][:, SLICES["state_q"]][:, -N:]
  columns.update(
    now_ns=now + offset,
    source_ns=np.where(event, stamp + offset, -1),
    arrival_ns=np.where(event, arrival + offset, -1),
    measured_elbow=np.stack([angle(q) for q in measured_q]),
    predecessor_tick=predecessor,
    edge_dt=edge_dt,
    active=np.ones(len(now), dtype=bool),
  )
  return columns, evidence | {
    "id": source["id"],
    "family": family,
    "length": len(now),
    "source_sha256": source["source_sha256"],
    "clock_offset_ns": offset,
    "exogenous_reseed_rows": np.flatnonzero(columns["reseed"]).tolist(),
    "edge_count": len(pairs),
    "edge_rows_sha256": array_sha256(pairs),
    "edge_dt_sha256": array_sha256(edge_dt),
    "point_ik_elements": int(columns["ik_mask"].sum()),
    "point_elbow_elements": int(columns["elbow_mask"].sum()),
    "point_ik_mask_sha256": array_sha256(columns["ik_mask"]),
    "point_elbow_mask_sha256": array_sha256(columns["elbow_mask"]),
  }


def load_temporal_episodes(args, angle, device):
  """Return padded lane tensors and the ordered input/evidence record."""
  captures, rehearsals, verified = verified_plan(args)
  lanes = [
    finish_lane(row, "capture", *capture_columns(args.capture.parent, row), angle)
    for row in captures
  ]
  lanes += [
    finish_lane(row, "rehearsal", *rehearsal_columns(row), angle) for row in rehearsals
  ]
  longest = max(record["length"] for _, record in lanes)
  sentinel = {"source_ns", "arrival_ns", "predecessor_tick"}
  batch = {}
  for key, value in lanes[0][0].items():
    array = np.full(
      (len(lanes), longest, *value.shape[1:]),
      -1 if key in sentinel else 0,
      dtype=value.dtype,
    )
    for i, (columns, record) in enumerate(lanes):
      array[i, : record["length"]] = columns[key]
    batch[key] = torch.from_numpy(array).to(device)
  provenance = {
    "split": "train",
    "control_period_ns": TICKS_NS,
    "plan_sha256": args.plan_sha256.lower(),
    "audit_sha256": args.audit_sha256.lower(),
    "verified_inputs": verified,
    "lanes": [entry for _, entry in lanes],
  }
  return batch, provenance
