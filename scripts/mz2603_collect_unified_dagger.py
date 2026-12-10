"""Collect Train-only same-visited Teacher labels while the Student acts."""

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict, dataclass, field
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch
from mz2603_collect import ASSET_URDF, digest, read_feedback
from mz2603_collect_unified_policy import library_paths, origins, tree_digest
from mz2603_evaluate_unified import ARTIFACTS, CONFIG, decision_row, physical_health
from mz2603_prepare_corpus import write_json
from mz2603_teacher_acceptance import TAIL_NS, initial_conditions
from scipy.spatial.transform import Rotation

from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.mz2603_distillation import make_mz2603_distillation_env_cfg
from mjlab.tasks.mz2603_distillation.actions import JointAcceleration
from mjlab.tasks.mz2603_distillation.dataset import read_episode
from mjlab.tasks.mz2603_distillation.detachment import DetachmentRule
from mjlab.tasks.mz2603_distillation.differentiable_executor import (
  DifferentiableExecutor,
)
from mjlab.tasks.mz2603_distillation.executor_native import NativeAccelerationExecutor
from mjlab.tasks.mz2603_distillation.native import (
  ExecutionReceipt,
  NativeController,
  Status,
)
from mjlab.tasks.mz2603_distillation.resampling import resample_pose_stream
from mjlab.tasks.mz2603_distillation.unified.arm_angle import MeasuredArmAngles
from mjlab.tasks.mz2603_distillation.unified.dataset import DATA_CONTRACT
from mjlab.tasks.mz2603_distillation.unified.export import CONTRACT, load_policy
from mjlab.tasks.mz2603_distillation.unified.labels import reference_labels
from mjlab.tasks.mz2603_distillation.unified.observation import JOINT_NAMES, TICKS_NS, N
from mjlab.tasks.mz2603_distillation.unified.oracle_diagnostic import SameVisitedTeacher
from mjlab.tasks.mz2603_distillation.unified.runtime import (
  AXES,
  BODY_AXES,
  ArrivalQueue,
  StudentRunner,
  step_students,
)

COUNTERFACTUAL_CONTRACT = "unified_dagger_same_visited_v1"


class RecordedStudent(StudentRunner):
  """Capture the input actually passed to the independent forward path."""

  observation: np.ndarray
  interval: float

  def prepare(self, now, feedback, events, *, feedback_stamp_ns=None):
    frame, obs, dt = super().prepare(
      now, feedback, events, feedback_stamp_ns=feedback_stamp_ns
    )
    self.observation = obs[0].detach().numpy().copy()
    self.interval = dt
    return frame, obs, dt


def confirmed_manifest(path, checksum):
  if digest(path) != checksum.lower():
    raise ValueError(f"Manifest differs from its frozen SHA-256 at {path}")
  return json.loads(path.read_text())


def resolve_train_sources(args):
  frozen = confirmed_manifest(args.frozen, args.frozen_sha256)
  prepared = confirmed_manifest(args.selection, args.selection_sha256)
  if (
    frozen["data_contract"] != DATA_CONTRACT
    or frozen["policy_contract"] != CONTRACT
    or not isinstance(prepared, list)
  ):
    raise ValueError("Expected frozen Unified Teacher source and preparation manifests")
  members = {r["id"]: r for r in frozen["episodes"]}
  rows = {r["id"]: r for r in prepared}
  if len(members) != len(frozen["episodes"]) or len(rows) != len(prepared):
    raise ValueError("The manifests must contain a single entry per source ID")
  for ident in args.ids:
    source, prepared_row = members.get(ident), rows.get(ident)
    if source is None or source["split"] != "train":
      raise ValueError(f"Source {ident} is outside the frozen Train split")
    if prepared_row is None or any(
      prepared_row.get(k) != source[k] for k in ("split", "source", "source_sha256")
    ):
      raise ValueError(f"Train source {ident} lacks a matching prepared stimulus")
    if tree_digest(Path(source["source"])) != source["source_sha256"]:
      raise ValueError(f"Raw source changed after freezing Train ID {ident}")
    path = Path(prepared_row["input"])
    if not path.is_file():
      path = args.selection.parent / path
    if path.suffix != ".npz" or digest(path) != prepared_row["input_sha256"]:
      raise ValueError(f"Prepared stimulus changed after freezing Train ID {ident}")
    yield source, prepared_row, path


def expert_labels(now, tick, student_step):
  labels = reference_labels(
    [now],
    tick.reference_stamp_ns[None],
    tick.reference_count[None],
    tick.reference_position[None],
    tick.reference_velocity[None],
  )
  event = student_step.frame.event
  q, elbow = np.zeros(N, np.float32), np.zeros(4, np.float32)
  q_valid, elbow_valid = np.zeros(N, bool), np.zeros(4, bool)
  if event is not None:
    for ik in tick.ik_events:
      if not (
        ik.event_id == event.index
        and ik.stamp_ns == event.stamp_ns
        and ik.admitted
        and ik.result in (1, 2)
      ):
        continue
      mask = event.raw_valid
      q_valid = (
        np.isfinite(ik.position) & np.r_[mask.any(), mask.any(), np.repeat(mask, 7)]
      )
      q[q_valid] = ik.position[q_valid]
      valid_sides = mask & np.isfinite(ik.elbow_angle)
      theta = ik.elbow_angle[valid_sides]
      elbow.reshape(2, 2)[valid_sides] = np.stack((np.sin(theta), np.cos(theta)), -1)
      elbow_valid = np.repeat(valid_sides, 2)
      break
  supervise = bool(labels.supervise[0] and student_step.frame.feedback_fresh)
  ref_mask = labels.valid[0] & supervise
  a_valid = (
    tick.command_valid
    & (tick.status == Status.TRACKING)
    & (tick.period_ns == TICKS_NS)
    & np.isfinite(tick.acceleration)
    & (ref_mask.sum(0) >= 2)
  )
  return {
    "decision_ns": now,
    "execution_sequence": tick.sequence,
    "teacher_counterfactual_a": tick.acceleration,
    "teacher_counterfactual_a_mask": a_valid,
    "teacher_nominal_start_q": tick.position_start,
    "teacher_nominal_start_v": tick.velocity_start,
    "teacher_previous_applied_a": tick.previous_acceleration,
    "teacher_integration_start_ns": tick.start_ns,
    "teacher_integration_period_ns": tick.period_ns,
    "teacher_reference_endpoint_ns": tick.endpoint_ns,
    "teacher_feedback_stamp_ns": tick.feedback_stamp_ns,
    "teacher_status": tick.status,
    "teacher_command_valid": tick.command_valid,
    "teacher_reference_q": labels.position[0],
    "teacher_reference_v": labels.velocity[0],
    "teacher_reference_mask": ref_mask,
    "teacher_reference_supervise": supervise,
    "teacher_reference_count": tick.reference_count,
    "teacher_reference_stamp_ns": tick.reference_stamp_ns,
    "teacher_raw_reference_q": tick.reference_position,
    "teacher_raw_reference_v": tick.reference_velocity,
    "teacher_declared_ref_nodes": labels.declared_nodes,
    "teacher_unmatched_ref_nodes": labels.unmatched_nodes,
    "teacher_nonfinite_ref_nodes": labels.nonfinite_nodes,
    "teacher_ik_q": q,
    "teacher_ik_elbow": elbow,
    "teacher_ik_mask": q_valid,
    "teacher_elbow_mask": elbow_valid,
    "genuinely_executed_teacher": False,
    "eligible_for_teacher_nominal_rollout": False,
  }


@dataclass
class CaptureLane:
  episode: object
  runner: RecordedStudent
  shadow: SameVisitedTeacher
  queue: ArrivalQueue
  states: list
  student: list = field(default_factory=list)
  expert: list = field(default_factory=list)
  events: list = field(default_factory=list)
  receipt: ExecutionReceipt | None = None
  failure: str | None = None

  @property
  def ticks(self):
    end = max(self.episode.available_ns[-1], self.episode.stamp_ns.max() + TAIL_NS)
    return int((end + TICKS_NS - 1) // TICKS_NS)


def query_teacher(lane, now, feedback, arrivals):
  try:
    return lane.shadow.observe(now, feedback, arrivals, lane.runner.q)
  except (ValueError, RuntimeError) as error:
    lane.failure = f"Decision {now} before physics: {error}"
    return None


@torch.inference_mode()
def collect_batch(args, episodes, policy, capabilities, bounds):
  ik_config, controller = (
    CONFIG / "analytic_ik_service_node.yaml",
    CONFIG / "controller.yaml",
  )
  teacher_library, executor_library = library_paths(args.native)
  q0, v0, _ = initial_conditions(episodes)
  with ExitStack() as stack:
    env = ManagerBasedRlEnv(
      make_mz2603_distillation_env_cfg(q0, v0), device=args.device
    )
    stack.callback(env.close)
    if not np.allclose((env.step_dt, env.physics_dt), (0.005, 0.001)):
      raise RuntimeError("Unexpected control and physics periods")
    angle = stack.enter_context(MeasuredArmAngles(args.arm_angles, ik_config))
    action = env.action_manager.get_term("joint_acceleration")
    if not isinstance(action, JointAcceleration):
      raise RuntimeError("Collection requires the native receipt action term")
    observation, _ = env.reset()
    feedback = read_feedback(observation)
    lanes = []
    for episode, measured in zip(episodes, feedback, strict=True):
      native = stack.enter_context(
        NativeController(
          teacher_library,
          ik_config,
          controller,
          ASSET_URDF,
          origin_ns=episode.origin_ns,
        )
      )
      executor = stack.enter_context(
        NativeAccelerationExecutor(executor_library, controller, ASSET_URDF)
      )
      lanes.append(
        CaptureLane(
          episode,
          RecordedStudent(policy, executor, angle, measured),
          SameVisitedTeacher(native),
          ArrivalQueue(episode),
          [measured],
        )
      )
    advance = map
    if args.teacher_workers > 1 and len(lanes) > 1:
      advance = stack.enter_context(
        ThreadPoolExecutor(max_workers=min(args.teacher_workers, len(lanes)))
      ).map
    limits = [min(lane.ticks, args.smoke_ticks or lane.ticks) for lane in lanes]
    for i in range(max(limits)):
      now = i * TICKS_NS
      active = [
        j for j, lane in enumerate(lanes) if i < limits[j] and lane.failure is None
      ]
      arrivals = [lanes[j].queue.advance(now) for j in active]
      teachers = list(
        advance(
          query_teacher,
          [lanes[j] for j in active],
          [now] * len(active),
          feedback[active],
          arrivals,
        )
      )
      valid = [
        (j, arrived, teacher)
        for j, arrived, teacher in zip(active, arrivals, teachers, strict=True)
        if teacher is not None
      ]
      if not valid:
        break
      active = [j for j, _, _ in valid]
      started = perf_counter_ns()
      steps = step_students(
        [lanes[j].runner for j in active],
        now,
        feedback[active],
        [arrivals for _, arrivals, _ in valid],
      )
      acting_wall_ns = perf_counter_ns() - started
      for j, step in zip(active, steps, strict=True):
        lanes[j].receipt = step.receipt
      for j, lane in enumerate(lanes):
        if lane.receipt is None:
          zero = np.zeros(N)
          lane.receipt = lane.runner.executor.integrate(
            zero, feedback[j, AXES], zero, now, sequence=1
          )
      receipts = [lane.receipt for lane in lanes]
      if not all(isinstance(receipt, ExecutionReceipt) for receipt in receipts):
        raise RuntimeError("Each physical lane needs a native execution receipt")
      action.queue_receipts(receipts)
      value = torch.as_tensor(
        np.stack([receipt.acceleration for receipt in receipts]), device=args.device
      )
      started = perf_counter_ns()
      observation, _, done, timeout, _ = env.step(value)
      feedback = read_feedback(observation)
      physics_wall_ns = perf_counter_ns() - started
      ended = (done | timeout).cpu().numpy()
      contact = env.scene["self_collision"].data.dist_history
      penetration = (-contact).clamp_min(0).flatten(1).amax(1).cpu().numpy() * 1000
      failed = []
      for (j, _, tick), step in zip(valid, steps, strict=True):
        lane = lanes[j]
        labels = expert_labels(now, tick, step)
        lane.states.append(feedback[j])
        row = decision_row(now, step, acting_wall_ns) | {
          "observation_482": lane.runner.observation,
          "student_ik_event_interval_s": lane.runner.interval,
          "execution_sequence": step.receipt.sequence,
          "feedback_fresh": step.frame.feedback_fresh,
          "penetration_mm": penetration[j],
          "physics_wall_ns": physics_wall_ns,
          "shadow_receipt_committed": False,
        }
        lane.student.append(row)
        lane.expert.append(labels)
        lane.events.extend({"decision_ns": now, **asdict(ik)} for ik in tick.ik_events)
        try:
          lane.shadow.commit(step.receipt)
          row["shadow_receipt_committed"] = True
        except (RuntimeError, ValueError) as error:
          lane.failure = f"Decision {now} after physics: {error}"
        if ended[j] or not np.isfinite(feedback[j]).all():
          lane.failure = f"Physical termination or nonfinite feedback on decision {now}"
          failed.append(j)
      if failed:
        env.reset(env_ids=torch.tensor(failed, device=args.device))
      if i and i % 1000 == 0:
        print(
          f"Collected batch tick {i}/{max(limits)} in {len(lanes)} worlds", flush=True
        )
    return [summarize_lane(lane, capabilities, bounds) for lane in lanes]


def summarize_lane(lane, capabilities, bounds):
  student, expert, ik_events, states = (
    lane.student,
    lane.expert,
    lane.events,
    lane.states,
  )
  failure, ticks, episode = lane.failure, lane.ticks, lane.episode
  solver = lane.shadow.teacher.solver_statistics()
  trace = (
    {key: np.stack([r[key] for r in student]) for key in student[0]} if student else {}
  )
  labels = (
    {key: np.stack([r[key] for r in expert]) for key in expert[0]} if expert else {}
  )
  raw_ik = (
    {key: np.stack([r[key] for r in ik_events]) for key in ik_events[0]}
    if ik_events
    else {}
  )
  state = np.stack(states)
  summary = {
    "expected_ticks": ticks,
    "executed_ticks": len(student),
    "complete_stimulus": len(student) == ticks and failure is None,
    "failure": failure,
    "shadow_teacher_solver": solver,
  }
  if student:
    # An uncommitted terminal transaction is retained as evidence and cannot
    # contribute labels to optimization.
    committed = trace["shadow_receipt_committed"]
    for name in (
      "teacher_counterfactual_a_mask",
      "teacher_reference_mask",
      "teacher_reference_supervise",
      "teacher_ik_mask",
      "teacher_elbow_mask",
    ):
      labels[name] &= committed.reshape(
        len(committed), *([1] * (labels[name].ndim - 1))
      )
    nonfinite = np.flatnonzero(~np.isfinite(state).all(1))
    count = int(nonfinite[0]) if len(nonfinite) else len(state)
    healthy = {key: value[: count - 1] for key, value in trace.items()}
    summary |= {
      "committed_ticks": int(committed.sum()),
      "student_modes": dict(Counter(trace["mode"].tolist())),
      "student_ik_admissions": int(trace["ik_admitted"].sum()),
      "student_reseeds": int(trace["reseed"].sum()),
      "teacher_eligible_action_axis_samples": labels["teacher_counterfactual_a_mask"]
      .sum(0)
      .tolist(),
      "teacher_eligible_reference_knots": int(labels["teacher_reference_mask"].sum()),
      "teacher_eligible_ik_axis_samples": int(labels["teacher_ik_mask"].sum()),
      "physical_health": physical_health(healthy, state[:count], bounds, capabilities),
    }
  trace["body_state"] = state
  trace["body_state_ns"] = np.arange(len(state), dtype=np.int64) * TICKS_NS
  trace["received_target_stamp_ns"] = episode.stamp_ns
  trace["received_target_available_ns"] = episode.available_ns
  trace["received_targets"] = episode.poses
  return trace, labels, raw_ik, summary


def source_clock_errors(student, origin_ns):
  """Score actual feedback on the original source clock, with no lag fit."""
  stamps = student["original_target_stamp_ns"]
  grid, _, target = resample_pose_stream(
    stamps, stamps, student["original_targets"], grid_origin_ns=origin_ns
  )
  clock = student["body_state_ns"][:-1] + origin_ns
  row = np.searchsorted(grid, clock)
  in_range = row < len(grid)
  in_range[in_range] &= grid[row[in_range]] == clock[in_range]
  expected = np.full((len(clock), 2, 7), np.nan)
  expected[in_range] = target[row[in_range], :2]
  measured = student["body_state"][:-1, 2 * BODY_AXES :].reshape(-1, 3, 7)[:, :2]
  valid = (
    np.isfinite(expected).all(-1)
    & (np.linalg.norm(expected[..., 3:], axis=-1) > 1e-8)
    & np.isfinite(measured).all(-1)
    & (np.linalg.norm(measured[..., 3:], axis=-1) > 1e-8)
  )
  position = np.full(valid.shape, np.nan, dtype=np.float32)
  rotation = np.full_like(position, np.nan)
  position[valid] = np.linalg.norm(measured[valid, :3] - expected[valid, :3], axis=-1)
  rotation[valid] = (
    (
      Rotation.from_quat(expected[valid, 3:]).inv()
      * Rotation.from_quat(measured[valid, 3:])
    ).magnitude()
    if valid.any()
    else []
  )
  return {
    "source_clock_task_position_m": position,
    "source_clock_task_rotation_rad": rotation,
    "source_clock_task_valid": valid,
    "source_clock_task_target": expected,
  }


def store_trajectory(out, source, preparation, path, episode, traces, *, smoke):
  directory = out / f"{source['id']:04d}_{path.stem}"
  directory.mkdir()
  student, teacher, ik, summary = traces
  with np.load(path, allow_pickle=False) as stimulus:
    student |= {
      "original_target_stamp_ns": stimulus["original_target_stamp_ns"],
      "original_target_available_ns": stimulus["original_target_available_ns"],
      "original_targets": stimulus["original_poses"],
    }
  student |= source_clock_errors(student, episode.origin_ns)
  summary["initial_state_source"] = episode.initial_state_source
  summary["source_clock_task_valid_by_hand"] = (
    student["source_clock_task_valid"].sum(0).tolist()
  )
  source_fields = {
    "data_contract": np.asarray(COUNTERFACTUAL_CONTRACT),
    "source_sha256": np.asarray(source["source_sha256"]),
    "input_sha256": np.asarray(preparation["input_sha256"]),
    "target_origin_ns": np.asarray(episode.origin_ns, dtype=np.int64),
    "joint_names": np.asarray(JOINT_NAMES),
    "split": np.asarray("train"),
  }
  files = {}
  for name, arrays in (
    ("student_execution", student),
    ("teacher_counterfactual", teacher),
    ("teacher_ik_events", ik),
  ):
    if not arrays:
      continue
    destination = directory / f"{name}.npz"
    with destination.open("xb") as handle:
      np.savez_compressed(handle, allow_pickle=False, **arrays, **source_fields)
    files[name] = {
      "path": str(destination.relative_to(out)),
      "sha256": digest(destination),
      "bytes": destination.stat().st_size,
    }
  return {
    "source_id": source["id"],
    "source_sha256": source["source_sha256"],
    "input_path": str(path.resolve()),
    "input_sha256": preparation["input_sha256"],
    "files": files,
    "eligible_for_teacher_nominal_rollout": False,
    "eligible_for_same_state_supervision": (
      not smoke
      and summary["complete_stimulus"]
      and any(
        teacher[key].any()
        for key in (
          "teacher_counterfactual_a_mask",
          "teacher_reference_mask",
          "teacher_ik_mask",
        )
      )
    ),
    **summary,
  }


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--frozen", type=Path, required=True)
  parser.add_argument("--frozen-sha256", required=True)
  parser.add_argument("--selection", type=Path, required=True)
  parser.add_argument("--selection-sha256", required=True)
  parser.add_argument("--ids", type=int, nargs="+", required=True)
  parser.add_argument("--checkpoint", type=Path, required=True)
  parser.add_argument("--native", type=Path, required=True)
  parser.add_argument(
    "--arm-angles",
    type=Path,
    default=ARTIFACTS / "arm-angle-build/libmz2603_measured_arm_angles.so",
  )
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--policy-device", default="cpu")
  parser.add_argument("--smoke-ticks", type=int)
  parser.add_argument("--batch-size", type=int, default=1)
  parser.add_argument("--teacher-workers", type=int, default=1)
  if_batch = "Batch and Teacher worker counts must be positive"
  args = parser.parse_args()
  if min(args.batch_size, args.teacher_workers) < 1:
    parser.error(if_batch)
  if args.smoke_ticks is not None and not 1 <= args.smoke_ticks <= 400:
    parser.error("The engineering smoke is limited to 1–400 decisions per trajectory")
  if len(set(args.ids)) != len(args.ids):
    parser.error("Use each frozen Train ID at most once")
  rows = list(resolve_train_sources(args))
  args.native = args.native.resolve()
  native_provenance = origins(args.native)
  arm_angle_hash = digest(args.arm_angles)
  checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
  stage = checkpoint.get("stage")
  if stage not in (
    "control",
    "joint_bc",
    "joint_rollout",
    "dagger_supervised",
    "recovery_supervised",
  ):
    parser.error("Use a complete Student checkpoint with a trained Control network")
  checkpoint_hash = digest(args.checkpoint)
  del checkpoint
  policy = load_policy(args.checkpoint, args.policy_device)
  bounds = DetachmentRule.from_config()
  capabilities = DifferentiableExecutor(CONFIG / "controller.yaml")
  report = {
    "collector_batch_size": args.batch_size,
    "teacher_workers": args.teacher_workers,
    "policy_device": args.policy_device,
    "physics_device": args.device,
    "data_contract": COUNTERFACTUAL_CONTRACT,
    "policy_contract": CONTRACT,
    "label_provenance": "native_teacher_same_student_visited_state_counterfactual",
    "actor_provenance": "independent_student_policy_native_executor",
    "split": "train",
    "engineering_smoke": args.smoke_ticks is not None,
    "smoke_ticks": args.smoke_ticks,
    "eligible_for_teacher_nominal_rollout": False,
    "checkpoint": str(args.checkpoint.resolve()),
    "checkpoint_stage": stage,
    "checkpoint_sha256": checkpoint_hash,
    "frozen_source_sha256": args.frozen_sha256.lower(),
    "prepared_selection_sha256": args.selection_sha256.lower(),
    "native_provenance": native_provenance,
    "arm_angles_sha256": arm_angle_hash,
    "control_period_ns": TICKS_NS,
    "joint_names": JOINT_NAMES,
    "episodes": [],
  }
  args.out.mkdir(parents=True, exist_ok=False)
  for offset in range(0, len(rows), args.batch_size):
    batch = rows[offset : offset + args.batch_size]
    episodes = [read_episode(path) for _, _, path in batch]
    captures = collect_batch(args, episodes, policy, capabilities, bounds)
    for (source, preparation, path), episode, traces in zip(
      batch, episodes, captures, strict=True
    ):
      item = store_trajectory(
        args.out,
        source,
        preparation,
        path,
        episode,
        traces,
        smoke=args.smoke_ticks is not None,
      )
      report["episodes"].append(item)
      print(
        f"Stored Train {source['id']}: {item['executed_ticks']} decisions", flush=True
      )
    write_json(args.out / "manifest.json", report)
  inputs_changed = (
    native_provenance != origins(args.native)
    or digest(args.arm_angles) != arm_angle_hash
    or digest(args.checkpoint) != checkpoint_hash
    or digest(args.frozen) != args.frozen_sha256.lower()
    or digest(args.selection) != args.selection_sha256.lower()
    or any(digest(path) != prepared["input_sha256"] for _, prepared, path in rows)
  )
  if inputs_changed:
    report["failure"] = "Native, checkpoint, source manifest or stimulus bytes changed"
    for row in report["episodes"]:
      row["eligible_for_same_state_supervision"] = False
    (args.out / "manifest.json").write_text(
      json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    raise RuntimeError(report["failure"])
  if any(row["failure"] for row in report["episodes"]):
    raise SystemExit("A collection episode stopped early. See manifest.json.")


if __name__ == "__main__":
  main()
