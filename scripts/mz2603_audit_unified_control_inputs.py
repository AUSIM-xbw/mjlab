"""Replay Validation feedback and receipts to measure same-state Control input errors."""

import argparse
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from mz2603_collect import ASSET_URDF, SCENE
from mz2603_compare_unified_eval import read_evaluation, require, target_fingerprint
from mz2603_teacher_acceptance import CONFIG
from mz2603_unified_acceptance import (
  TEACHER_COMMIT,
  fingerprint,
  frozen_cohort,
  inputs_for,
  record,
)

from mjlab.tasks.mz2603_distillation.dataset import read_episode
from mjlab.tasks.mz2603_distillation.native import (
  ExecutionReceipt,
  NativeController,
  Status,
)
from mjlab.tasks.mz2603_distillation.unified.arm_angle import MeasuredArmAngles
from mjlab.tasks.mz2603_distillation.unified.export import load_policy
from mjlab.tasks.mz2603_distillation.unified.labels import reference_labels
from mjlab.tasks.mz2603_distillation.unified.observation import (
  IK_FRAMES,
  JOINT_NAMES,
  REF_NODES,
  SLICES,
  TICKS_NS,
  N,
)
from mjlab.tasks.mz2603_distillation.unified.oracle_diagnostic import (
  SameVisitedTeacher,
  admitted_ik,
)
from mjlab.tasks.mz2603_distillation.unified.runtime import (
  AXES,
  ArrivalQueue,
  StudentRunner,
  candidate_admissible,
)

REPLAY_ATOL = 1e-3  # Float32 inference on CPU, with the original E3 possibly on CUDA.


def graph_cases(source, obs, data, mode_gap, limit):
  """Sample across modes and input events without changing the replay clocks."""
  presence = obs[:, SLICES["targets"]][:, -2:].astype(bool)
  admitted = data["ik_admitted"]
  groups = {}
  for i, (mode, hands, reseed, accepted) in enumerate(
    zip(data["mode"], presence, data["reseed"], admitted, strict=True)
  ):
    key = (
      f"{mode}-L{int(hands[0])}R{int(hands[1])}"
      f"-reseed{int(reseed)}-accepted{int(accepted)}"
    )
    groups.setdefault(key, []).append(i)
  selected = sorted(
    (times[step], group)
    for group, times in groups.items()
    for step in np.linspace(0, len(times) - 1, min(limit, len(times)), dtype=np.int64)
  )
  index = np.array([i for i, _ in selected], dtype=np.int64)
  clocks = data["decision_ns"][index]
  groups_selected = np.array([group for _, group in selected])
  return {
    "observations": obs[index],
    "names": np.array(
      [
        f"{source.stem}:{int(t)}:{label}"
        for t, label in zip(clocks, groups_selected, strict=True)
      ]
    ),
    "groups": groups_selected,
    "decision_ns": clocks,
    "source": np.full(len(index), source.name),
    "ik_admitted": admitted[index],
    "mode": data["mode"][index],
    "static_to_host_action_max_abs_rad_s2": mode_gap[index],
  }


def write_graph_inputs(path, cases, checkpoint_sha256, metrics_sha256):
  arrays = {name: np.concatenate([case[name] for case in cases]) for name in cases[0]}
  path.parent.mkdir(parents=True, exist_ok=True)
  with NamedTemporaryFile(dir=path.parent) as tmp:
    np.savez_compressed(
      tmp,
      allow_pickle=False,
      **arrays,
      checkpoint_sha256=checkpoint_sha256,
      e3_metrics_sha256=metrics_sha256,
    )
    tmp.flush()
    os.fsync(tmp.fileno())
    os.link(tmp.name, path)
  return fingerprint(path) | {"cases": len(arrays["observations"])}


def replay_context(path, row, source, origin_ns, ticks):
  """Load the original targets and the exact executed decision rows."""
  with np.load(source, allow_pickle=False) as stimulus:
    targets = {
      "original_target_stamp_ns": stimulus["original_target_stamp_ns"] - origin_ns,
      "original_target_available_ns": stimulus["original_target_available_ns"]
      - origin_ns,
      "original_target": stimulus["original_poses"],
    }
  require(
    target_fingerprint(targets, source)
    == row["waveform_evidence"]["original_target_sha256"],
    f"{source}: original targets differ from the E3 waveform",
  )
  shapes = {
    "body_cmd": (N, 3),
    "applied_acceleration": (N,),
    "command_endpoint_ns": (N,),
    "raw_acceleration": (N,),
    "predicted_ik": (N,),
    "predicted_elbow": (4,),
    "reference_q": (REF_NODES, N),
    "reference_v": (REF_NODES, N),
    "reference_logits": (REF_NODES, N),
    "decision_ns": (),
    "mode": (),
    "reseed": (),
    "ik_admitted": (),
    "target_index": (),
    "target_stamp_ns": (),
    "target_available_ns": (),
  }
  with np.load(path, allow_pickle=False) as archive:
    data = {name: archive[name][:ticks] for name in shapes}
    data["body_state"] = archive["body_state"][:ticks]
  require(
    all(data[name].shape == (ticks, *shape) for name, shape in shapes.items()),
    f"{path}: missing or malformed execution, IK or arrival histories",
  )
  require(
    data["command_endpoint_ns"].dtype == np.int64
    and np.all(data["command_endpoint_ns"] == data["decision_ns"][:, None] + TICKS_NS)
    and all(data[name].dtype == np.bool_ for name in ("reseed", "ik_admitted"))
    and np.isin(data["mode"], ("tracking", "braking", "hold")).all()
    and all(
      np.isfinite(data[name]).all()
      for name in (
        "body_state",
        "body_cmd",
        "applied_acceleration",
        "raw_acceleration",
        "predicted_ik",
        "predicted_elbow",
        "reference_q",
        "reference_v",
        "reference_logits",
      )
    ),
    f"{path}: invalid archived Student decision or native execution receipt",
  )
  return data


def matched_native_axis(frame, label, axis):
  event = frame.event
  if event is None or (axis >= 2 and not event.raw_valid[int(axis >= 9)]):
    return np.nan
  return next(
    (
      picked.position[axis]
      for picked in label.ik_events
      if picked.event_id == event.index
      and picked.stamp_ns == event.stamp_ns
      and picked.admitted
      and picked.result in (1, 2)
      and np.isfinite(picked.position[axis])
    ),
    np.nan,
  )


def boundary_audit(policy, obs, data, raw_ik, raw_elbow, native_axis, window):
  """One-axis substitution on identical receipts; the replay trajectory is fixed."""
  axis, start, stop = window
  event = (data["target_index"] >= 0) & (data["decision_ns"] >= start)
  event &= data["decision_ns"] < stop
  rows = np.flatnonzero(event)
  accepted = data["ik_admitted"][rows]
  source_q = obs[rows, SLICES["ik_q"]].reshape(-1, IK_FRAMES, N)[:, -1]
  q, elbow = raw_ik[rows], raw_elbow[rows]
  minimum, maximum = policy.q_min[axis], policy.q_max[axis]

  def gate(candidate):
    return candidate_admissible(
      candidate,
      elbow,
      source_q,
      policy.q_min,
      policy.q_max,
      policy.v_max,
      obs[rows, SLICES["ik_dt"]][:, 0],
      initializing=obs[rows, SLICES["initializing"]].bool(),
    ).numpy()

  require(
    np.array_equal(gate(q), accepted), "Archived Student IK gate did not reproduce"
  )
  nearest = q.clone()
  nearest[:, axis] = q[:, axis].clamp(minimum, maximum)
  native = np.asarray(native_axis)[rows]
  has_native = np.isfinite(native)
  native_only = q.clone()
  native_only[has_native, axis] = torch.as_tensor(native[has_native], dtype=q.dtype)
  with_nearest = gate(nearest)
  with_native = gate(native_only)
  low = (q[:, axis] < minimum - 1e-6).numpy()
  high = (q[:, axis] > maximum + 1e-6).numpy()
  excess = (q[:, axis] - nearest[:, axis]).abs().numpy()
  minimum, maximum = float(minimum), float(maximum)

  def rounded(values):
    return {"count": len(values)} | (
      {
        "min": float(np.min(values)),
        "median": float(np.median(values)),
        "p95": float(np.percentile(values, 95)),
        "max": float(np.max(values)),
      }
      if len(values)
      else {}
    )

  return {
    "joint": JOINT_NAMES[axis],
    "window_ns": [start, stop],
    "bounds_rad": [minimum, maximum],
    "events": len(rows),
    "original_admitted": int(accepted.sum()),
    "raw_below_minimum": int(low.sum()),
    "raw_above_maximum": int(high.sum()),
    "rejected_with_axis_outside_bounds_rad": rounded(excess[(low | high) & ~accepted]),
    "recorded_measured_rad": rounded(data["body_state"][rows, AXES[axis]]),
    "held_student_ik_rad": rounded(source_q[:, axis].numpy()),
    "native_label_rad": rounded(native[has_native]),
    "native_labels_outside_policy_bounds": int(
      ((native < minimum - 1e-6) | (native > maximum + 1e-6)).sum()
    ),
    "native_labels_at_lower_bound_1e_5": int((np.abs(native - minimum) <= 1e-5).sum()),
    "admission_changes_on_fixed_original_history": {
      "nearest_bound_rescued": int((~accepted & with_nearest).sum()),
      "nearest_bound_lost": int((accepted & ~with_nearest).sum()),
      "native_axis_rescued": int((~accepted & with_native & has_native).sum()),
      "native_axis_lost": int((accepted & ~with_native & has_native).sum()),
    },
    "rows": [
      {
        "decision_ns": int(data["decision_ns"][tick]),
        "target_index": int(data["target_index"][tick]),
        "raw_rad": float(q[j, axis]),
        "held_rad": float(source_q[j, axis]),
        "measured_rad": float(data["body_state"][tick, AXES[axis]]),
        "native_rad": float(native[j]) if has_native[j] else None,
        "admitted": bool(accepted[j]),
        "bounded_axis_gate": bool(with_nearest[j]),
        "native_axis_gate": bool(with_native[j]) if has_native[j] else None,
      }
      for j, tick in enumerate(rows)
    ],
  }


def control_scores(data, variants, native, reference, score_rows):
  """Use identical aligned Student/native tracking samples for all substitutions."""
  common = native & (data["mode"] == "tracking")[:, None] & score_rows[:, None]
  require(common.any(), "No common valid tracking axes in the scoring window")
  expected, native_position, native_velocity, native_valid = reference
  use_ref = native_valid & common[:, None]
  squared_actions = {
    name: np.where(common, np.square(value - expected, dtype=np.float64), 0)
    .sum(0)
    .tolist()
    for name, value in variants.items()
  }
  mode_counts = {}
  for name in ("tracking", "braking", "hold"):
    rows = score_rows & (data["mode"] == name)
    mode_counts[name] = {
      "decision_rows": int(rows.sum()),
      "native_tracking_rows": int(native[rows].any(1).sum()),
      "native_tracking_axis_samples": int(native[rows].sum()),
    }
  return {
    "action_axis_samples": common.sum(0).tolist(),
    "action_squared_error_by_axis": squared_actions,
    "action_rmse_rad_s2": {
      name: float(np.sqrt(np.sum(values) / common.sum()))
      for name, values in squared_actions.items()
    },
    "available_native_tracking_by_student_mode": mode_counts,
    "native_reference_node_samples_by_axis": use_ref.sum((0, 1)).tolist(),
    "reference_squared_error_by_axis": {
      name: np.where(use_ref, np.square(student - target, dtype=np.float64), 0)
      .sum((0, 1))
      .tolist()
      for name, student, target in (
        ("q_rad", data["reference_q"], native_position),
        ("v_rad_s", data["reference_v"], native_velocity),
      )
    },
  }


def pool_control_scores(episodes):
  """Combine squared errors by exact sample exposure, without averaging RMSEs."""
  scores = [episode["control_scores"] for episode in episodes]
  action_counts = np.sum([row["action_axis_samples"] for row in scores], axis=0)
  node_counts = np.sum(
    [row["native_reference_node_samples_by_axis"] for row in scores], axis=0
  )

  def pooled(field, counts):
    totals = {
      name: np.sum([row[field][name] for row in scores], axis=0)
      for name in scores[0][field]
    }
    return {
      name: {
        "all_axes": float(np.sqrt(values.sum() / counts.sum())),
        "by_joint": {
          joint: float(np.sqrt(value / count)) if count else None
          for joint, value, count in zip(JOINT_NAMES, values, counts, strict=True)
        },
      }
      for name, values in totals.items()
    }

  modes = scores[0]["available_native_tracking_by_student_mode"]
  return {
    "action_axis_samples": int(action_counts.sum()),
    "action_axis_samples_by_joint": dict(
      zip(JOINT_NAMES, action_counts.tolist(), strict=True)
    ),
    "action_rmse_rad_s2": pooled("action_squared_error_by_axis", action_counts),
    "reference_node_samples": int(node_counts.sum()),
    "reference_rmse": pooled("reference_squared_error_by_axis", node_counts),
    "available_native_tracking_by_student_mode": {
      mode: {
        key: sum(
          row["available_native_tracking_by_student_mode"][mode][key] for row in scores
        )
        for key in values
      }
      for mode, values in modes.items()
    },
  }


@torch.inference_mode()
def audit_episode(policy, args, source, path, row):
  episode = read_episode(source)
  data = replay_context(path, row, source, episode.origin_ns, args.ticks)
  feedback = data["body_state"]
  queue = ArrivalQueue(episode)
  observations, ik, elbow, q_ref, v_ref, validity, tracking, teacher_a = (
    [],
    [],
    [],
    [],
    [],
    [],
    [],
    [],
  )
  boundary_window = getattr(args, "ik_boundary_window", None)
  native_axis = []
  native_ik_available = []
  with (
    NativeController(
      args.teacher_native,
      args.ik_config,
      args.controller_config,
      args.urdf,
      origin_ns=episode.origin_ns,
    ) as native,
    MeasuredArmAngles(args.arm_angles, args.ik_config) as measured,
  ):
    labeler = SameVisitedTeacher(native)
    # The runner builds observations only. It has no executor in this diagnostic.
    runner = StudentRunner(policy, None, measured, feedback[0])
    initial_q = feedback[0, AXES]
    for tick, now_value in enumerate(data["decision_ns"]):
      now = int(now_value)
      events = queue.advance(now)
      frame, observation, dt = runner.prepare(now, feedback[tick], events)
      event = frame.event
      event_key = (
        (event.index, event.stamp_ns, event.available_ns) if event else (-1,) * 3
      )
      require(
        frame.reseed == data["reseed"][tick]
        and event_key
        == tuple(
          data[name][tick]
          for name in (
            "target_index",
            "target_stamp_ns",
            "target_available_ns",
          )
        ),
        f"{path}: archived IK event or reseed differs at {now} ns",
      )
      label = labeler.observe(now, feedback[tick], events, initial_q)
      if boundary_window is not None:
        native_axis.append(matched_native_axis(frame, label, boundary_window[0]))
      admitted = bool(data["ik_admitted"][tick])
      fallback = (
        (data["predicted_ik"][tick], data["predicted_elbow"][tick])
        if admitted
        else None
      )
      teacher_ik, teacher_elbow, ik_present = admitted_ik(
        frame, label, runner.history, fallback=fallback
      )
      native_ik_available.append(ik_present)
      reference = reference_labels(
        [now],
        label.reference_stamp_ns[None],
        label.reference_count[None],
        label.reference_position[None],
        label.reference_velocity[None],
      )
      valid = reference.valid[0] & reference.supervise[0]
      observations.append(observation.numpy()[0])
      ik.append(teacher_ik)
      elbow.append(teacher_elbow)
      q_ref.append(reference.position[0])
      v_ref.append(reference.velocity[0])
      validity.append(valid)
      tracking.append((label.status == Status.TRACKING) & (valid.sum(0) >= 2))
      teacher_a.append(label.acceleration)
      if admitted:
        if event is None:
          raise ValueError(f"{path}: archived IK admitted without an event at {now} ns")
        runner.last_accepted_stamp = event.stamp_ns
        runner.last_accepted_arrival = event.available_ns
      runner.history = runner.history.advance(
        torch.from_numpy(data["predicted_ik"][tick])[None],
        torch.from_numpy(data["predicted_elbow"][tick])[None],
        torch.tensor([admitted]),
        torch.tensor([[dt]]),
      )
      q, v, effort = data["body_cmd"][tick].T
      receipt = ExecutionReceipt(
        label.sequence,
        q,
        v,
        effort,
        data["applied_acceleration"][tick],
        data["command_endpoint_ns"][tick],
      )
      labeler.commit(receipt)
      runner.q, runner.v, runner.a = (
        receipt.position,
        receipt.velocity,
        receipt.acceleration,
      )

  # Substitutions are evaluated after replay so they cannot affect later states.
  obs, teacher_ik, teacher_elbow, ref_q, ref_v, ref_valid = (
    torch.from_numpy(np.asarray(values, dtype=np.float32))
    for values in (observations, ik, elbow, q_ref, v_ref, validity)
  )
  raw_ik, raw_elbow, admitted = (
    torch.from_numpy(data[name])
    for name in ("predicted_ik", "predicted_elbow", "ik_admitted")
  )
  replay = policy.from_ik(obs, raw_ik, raw_elbow, admitted=admitted)
  original = data["raw_acceleration"]
  replay_error = float(np.max(np.abs(replay.acceleration.numpy() - original)))
  require(
    replay_error < REPLAY_ATOL,
    f"{path}: raw acceleration replay differs by {replay_error}",
  )
  reference_replay_gap = {
    name: float(np.max(np.abs(value.numpy() - data[name])))
    for name, value in (
      ("reference_q", replay.reference_position),
      ("reference_v", replay.reference_velocity),
      ("reference_logits", replay.reference_logits),
    )
  }
  require(
    max(reference_replay_gap.values()) < REPLAY_ATOL,
    f"{path}: archived reference failed FP32 replay: {reference_replay_gap}",
  )
  own_q, own_elbow, _ = policy.current_node(obs, raw_ik, raw_elbow, admitted)
  student_q, student_v, student_logits = (
    torch.from_numpy(data[name])
    for name in ("reference_q", "reference_v", "reference_logits")
  )
  native_q = torch.where(ref_valid.bool(), ref_q, student_q)
  native_v = torch.where(ref_valid.bool(), ref_v, student_v)
  student_probability = student_logits.sigmoid()
  clock = data["decision_ns"]
  first, last = getattr(args, "score_window_ns", None) or (0, args.ticks * TICKS_NS)
  score_rows = (first <= clock) & (clock < last)
  require(score_rows.any() and last <= args.ticks * TICKS_NS, "Invalid score window")
  actions = {
    "student": original,
    "native_reference_qv_only": policy.predict_control(
      obs, own_q, own_elbow, native_q, native_v, student_probability
    ).numpy(),
    "native_reference_validity_only": policy.predict_control(
      obs, own_q, own_elbow, student_q, student_v, ref_valid
    ).numpy(),
    "native_reference": policy.predict_control(
      obs, own_q, own_elbow, native_q, native_v, ref_valid
    ).numpy(),
    "native_current_ik_only": policy.predict_control(
      obs, teacher_ik, teacher_elbow, student_q, student_v, student_probability
    ).numpy(),
    "native_current_ik_and_reference": policy.predict_control(
      obs, teacher_ik, teacher_elbow, native_q, native_v, ref_valid
    ).numpy(),
  }
  scores = control_scores(
    data,
    actions,
    np.stack(tracking),
    (np.stack(teacher_a), ref_q.numpy(), ref_v.numpy(), ref_valid.bool().numpy()),
    score_rows,
  )
  errors = scores["action_rmse_rad_s2"]

  result = {
    "source": source.name,
    "ticks": args.ticks,
    "score_window_ns": [first, last],
    "native_current_ik_match_rows": int(
      (np.asarray(native_ik_available) & score_rows).sum()
    ),
    "common_tracking_valid_axis_samples": sum(scores["action_axis_samples"]),
    "student_raw_a_rmse_rad_s2": errors["student"],
    "same_control_with_teacher_reference_rmse_rad_s2": errors["native_reference"],
    "same_control_with_teacher_ik_and_reference_rmse_rad_s2": errors[
      "native_current_ik_and_reference"
    ],
    "student_reconstructed_raw_a_max_abs_error_rad_s2": replay_error,
    "student_reconstructed_reference_max_abs_error": reference_replay_gap,
    "control_scores": scores,
  }
  if boundary_window is not None:
    result["ik_boundary_audit"] = boundary_audit(
      policy, obs, data, raw_ik, raw_elbow, native_axis, boundary_window
    )
  cases = None
  if args.graph_inputs_out is not None:
    static = policy.from_ik(obs, raw_ik, raw_elbow).acceleration.numpy()
    difference = np.max(np.abs(static - replay.acceleration.numpy()), axis=1)
    rejected = obs[:, SLICES["targets"]][:, -2:].bool().any(-1) & ~admitted
    require(
      np.isfinite(difference).all() and not np.any(difference[~rejected.numpy()]),
      f"{path}: raw-presence path differs outside host IK rejection",
    )
    cases = graph_cases(source, obs.numpy(), data, difference, args.cases_per_group)
    result["static_graph_observation_audit"] = {
      "rejected_candidate_ticks_with_present_target": int(rejected.sum()),
      "static_to_host_action_max_abs_rad_s2": float(difference.max()),
      "archived_cases": len(cases["observations"]),
    }
  return result, cases


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
    "--run", required=True, type=Path, help="Existing autonomous E3 run"
  )
  parser.add_argument("--checkpoint", required=True, type=Path)
  parser.add_argument("--inputs", required=True, type=Path, nargs="+")
  parser.add_argument("--frozen", required=True, type=Path)
  parser.add_argument("--frozen-sha256", required=True)
  parser.add_argument("--full-bc", action="store_true", help="Use the expanded corpus")
  parser.add_argument("--selection", required=True, type=Path)
  parser.add_argument("--teacher-run", required=True, type=Path)
  parser.add_argument("--teacher-native", required=True, type=Path)
  parser.add_argument("--arm-angles", required=True, type=Path)
  parser.add_argument(
    "--ik-config", type=Path, default=CONFIG / "analytic_ik_service_node.yaml"
  )
  parser.add_argument(
    "--controller-config", type=Path, default=CONFIG / "controller.yaml"
  )
  parser.add_argument("--urdf", type=Path, default=ASSET_URDF)
  replay_length = parser.add_mutually_exclusive_group()
  replay_length.add_argument("--ticks", type=int, default=800)
  replay_length.add_argument(
    "--all-executed-ticks",
    action="store_true",
    help="Replay each full E3 waveform",
  )
  parser.add_argument(
    "--score-window-ns",
    type=int,
    nargs=2,
    metavar=("START_NS", "STOP_NS"),
    help="Score a half-open decision window after replaying from the initial receipt",
  )
  parser.add_argument(
    "--ik-boundary-window",
    nargs=3,
    metavar=("JOINT", "START_NS", "STOP_NS"),
    help="Audit only this joint's boundary on the given half-open decision window",
  )
  parser.add_argument("--out", required=True, type=Path, help="New JSON report path")
  parser.add_argument(
    "--graph-inputs-out", type=Path, help="New ONNX/RKNN case archive"
  )
  parser.add_argument("--cases-per-group", type=int, default=2)
  args = parser.parse_args()
  require(args.ticks > 0, "Replay ticks must be positive")
  if args.score_window_ns is not None:
    start, stop = args.score_window_ns
    if not 0 <= start < stop or (
      not args.all_executed_ticks and stop > args.ticks * TICKS_NS
    ):
      parser.error("Control score window must be within the replayed decision ticks")
  if args.ik_boundary_window is not None:
    name, first, last = args.ik_boundary_window
    try:
      axis, start, stop = JOINT_NAMES.index(name), int(first), int(last)
    except ValueError:
      parser.error("Boundary audit requires a valid joint name and integer clocks")
    if not 0 <= start < stop or (
      not args.all_executed_ticks and stop > args.ticks * TICKS_NS
    ):
      parser.error("Boundary audit window must be within the replayed decision ticks")
    args.ik_boundary_window = (axis, start, stop)
  require(not args.out.exists(), f"Output already exists at {args.out}")
  if args.graph_inputs_out is not None:
    require(
      args.graph_inputs_out.suffix == ".npz"
      and args.graph_inputs_out.resolve() != args.out.resolve()
      and not args.graph_inputs_out.exists()
      and args.cases_per_group > 0,
      "Expected a new, separate graph-input NPZ and positive cases per group",
    )
  require(
    len({path.name for path in args.inputs}) == len(args.inputs), "Duplicate stimulus"
  )

  cohort = frozen_cohort(args.frozen, args.frozen_sha256, full_bc=args.full_bc)
  if args.full_bc:
    inputs_for(args.selection, cohort, "validation", external_prepared=True)
  validation = {}
  for row in json.loads(args.selection.read_text()):
    if row["split"] != "validation":
      continue
    origin = cohort[row["id"]]
    name = Path(row["input"]).name
    require(
      all(row[key] == origin[key] for key in ("source", "source_sha256", "split"))
      and name == f"{row['id']:04d}_{Path(origin['source']).stem}.npz"
      and name not in validation,
      f"Prepared source does not match its frozen Validation identity: {name}",
    )
    validation[name] = row
  e3_metrics = args.run / "metrics.json"
  archived = json.loads(e3_metrics.read_text())
  require(
    all(source.name in validation for source in args.inputs)
    and all(
      row["input"] in validation
      and row["input_sha256"] == validation[row["input"]]["input_sha256"]
      for row in archived["episodes"]
    ),
    "Only frozen Validation sources may enter this diagnostic",
  )
  evaluation = read_evaluation(args.run, allow_smoke=False)
  checkpoint = fingerprint(args.checkpoint)
  require(
    evaluation.stage == "E3" and evaluation.checkpoint == checkpoint["sha256"],
    "Expected autonomous E3 with the supplied checkpoint fingerprint",
  )
  teacher_metrics = args.teacher_run / "metrics.json"
  teacher = json.loads(teacher_metrics.read_text())
  teacher_rows = {row["input"]: row for row in teacher["simulated"]}
  require(len(teacher_rows) == len(teacher["simulated"]), "Duplicate Teacher stimulus")

  config_assets = {
    "analytic_ik_service_node.yaml": args.ik_config,
    "controller.yaml": args.controller_config,
    next(name for name in evaluation.assets if name.endswith(".urdf")): args.urdf,
  }
  e3_assets = {
    **config_assets,
    "scene.xml": SCENE,
    "libmz2603_measured_arm_angles.so": args.arm_angles,
  }
  asset_proofs = {name: fingerprint(path) for name, path in e3_assets.items()}
  native = fingerprint(args.teacher_native)
  teacher_commit = teacher.get("teacher_commit")
  if teacher_commit is None:
    # The original Pilot report predates the Teacher commit field.
    acceptance = CONFIG / "validation/asset_and_waveform_sha256.json"
    accepted_library = json.loads(acceptance.read_text())["teacher_library"]
    require(
      native["sha256"] == accepted_library["sha256"],
      "Legacy Teacher report must use the accepted native library fingerprint",
    )
    teacher_commit_proof = fingerprint(acceptance)
  else:
    require(teacher_commit == TEACHER_COMMIT, "Wrong recorded Teacher commit")
    teacher_commit_proof = fingerprint(teacher_metrics)
  require(
    all(
      evaluation.assets[name] == item["sha256"] for name, item in asset_proofs.items()
    ),
    "Local assets do not match the E3 configuration or measured-arm library",
  )
  executor = "libmz2603_acceleration_executor.so"
  require(
    all(
      teacher["sha256"].get(name) == asset_proofs[name]["sha256"]
      for name in config_assets
    )
    and teacher["sha256"].get(executor) == evaluation.assets[executor]
    and teacher["sha256"].get("libmz2603_distillation_native.so") == native["sha256"],
    "Teacher native library or model configuration differs from the recorded baseline",
  )

  sources = []
  for source in args.inputs:
    name = source.name
    require(
      name in evaluation.episodes and name in teacher_rows,
      f"Missing matched E3 or Teacher recording for {source}",
    )
    item = fingerprint(source)
    row, baseline = evaluation.episodes[name], teacher_rows[name]
    ticks = row["executed_ticks"] if args.all_executed_ticks else args.ticks
    require(
      item["sha256"]
      == row["input_sha256"]
      == baseline["input_sha256"]
      == validation[name]["input_sha256"]
      and row["completed"]
      and row["teacher_completed"]
      and row["executed_ticks"] >= ticks > 0
      and baseline["failure"] is None
      and baseline["ticks"] == baseline["expected_ticks"],
      f"{source}: input fingerprint, completion or replay length mismatch",
    )
    require(
      (args.score_window_ns is None or args.score_window_ns[1] <= ticks * TICKS_NS)
      and (
        args.ik_boundary_window is None
        or args.ik_boundary_window[2] <= ticks * TICKS_NS
      ),
      f"{source}: requested diagnostic window exceeds the replay length",
    )
    sources.append((source, row, item, ticks))

  torch.set_num_threads(1)
  policy = load_policy(args.checkpoint, "cpu")
  results, cases = [], []
  for source, row, item, ticks in sources:
    waveform = args.run / source.stem / "waveform.npz"
    source_args = argparse.Namespace(**(vars(args) | {"ticks": ticks}))
    result, episode_cases = audit_episode(policy, source_args, source, waveform, row)
    if episode_cases is not None:
      cases.append(episode_cases)
    result.update(
      input=item,
      waveform=fingerprint(waveform),
      frozen_source_sha256=validation[source.name]["source_sha256"],
      original_target_sha256=row["waveform_evidence"]["original_target_sha256"],
    )
    results.append(result)
    print(
      f"{source.name}: matched {result['common_tracking_valid_axis_samples']} tracking axis samples",
      flush=True,
    )
  graph_inputs = (
    write_graph_inputs(
      args.graph_inputs_out, cases, checkpoint["sha256"], evaluation.metrics_sha256
    )
    if args.graph_inputs_out is not None
    else None
  )
  args.out.parent.mkdir(parents=True, exist_ok=True)
  record(
    args.out,
    {
      "scope": "Validation-only same-state replay of measured feedback and applied receipts",
      "substitution_scope": "Native reference q/v replaces only matched knots. Other q/v stay Student. Native current IK changes only matched current events. Original history, states and receipts stay fixed.",
      "checkpoint": checkpoint,
      "checkpoint_sha256": checkpoint["sha256"],
      "e3_metrics": {
        "path": str(e3_metrics.resolve()),
        "sha256": evaluation.metrics_sha256,
      },
      "teacher_metrics": fingerprint(teacher_metrics),
      "teacher_commit": TEACHER_COMMIT,
      "teacher_commit_evidence": teacher_commit_proof,
      "frozen_sources": fingerprint(args.frozen),
      "prepared_selection": fingerprint(args.selection),
      "native_library": native,
      "assets": asset_proofs,
      "episodes": results,
      "pooled_control_scores": pool_control_scores(results),
      "graph_inputs": graph_inputs,
    },
    exclusive=True,
  )
  print(args.out)


if __name__ == "__main__":
  main()
