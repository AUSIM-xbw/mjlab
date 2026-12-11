"""Isolated physical counterfactuals with verified identical pre-intervention state."""

import argparse
import hashlib
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
from mz2603_collect import ASSET_URDF, digest, read_feedback
from mz2603_dagger_diagnosis_data import runs
from mz2603_dagger_diagnosis_parity import policy_and_stats
from mz2603_dagger_diagnosis_sweep import PRIOR, model_records, read, verify_assets
from mz2603_evaluate_unified import decision_row, score
from mz2603_prepare_corpus import write_json
from mz2603_teacher_acceptance import CONFIG, TAIL_NS, initial_conditions

from mjlab.asset_zoo.robots.mz2603.actuators import ParallelWaistActuator
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.mz2603_distillation import make_mz2603_distillation_env_cfg
from mjlab.tasks.mz2603_distillation.actions import JointAcceleration
from mjlab.tasks.mz2603_distillation.dataset import Episode, read_episode
from mjlab.tasks.mz2603_distillation.detachment import DetachmentRule
from mjlab.tasks.mz2603_distillation.executor_native import NativeAccelerationExecutor
from mjlab.tasks.mz2603_distillation.native import (
  ExecutionReceipt,
  NativeController,
  Status,
)
from mjlab.tasks.mz2603_distillation.unified.arm_angle import MeasuredArmAngles
from mjlab.tasks.mz2603_distillation.unified.dagger_supervision import archive
from mjlab.tasks.mz2603_distillation.unified.labels import reference_labels
from mjlab.tasks.mz2603_distillation.unified.observation import (
  DT,
  TICKS_NS,
  N,
)
from mjlab.tasks.mz2603_distillation.unified.oracle_diagnostic import (
  SameVisitedTeacher,
  admitted_ik,
)
from mjlab.tasks.mz2603_distillation.unified.recovery import (
  RecoveryConfig,
  RecoveryRouter,
  RecoverySupervisor,
)
from mjlab.tasks.mz2603_distillation.unified.runtime import (
  AXES,
  TIMEOUT_NS,
  ArrivalQueue,
  StudentRunner,
  candidate_admissible,
)

if TYPE_CHECKING:
  from _hashlib import HASH

BRANCHES = (
  "A-student",
  "B-teacher",
  "C-current-ik",
  "D-reference-qv",
  "E-nominal",
  "F-handback",
  "legacy-stop",
)
RECOVERY = RecoveryConfig(8, 10, 10, 10)


@dataclass
class Lane:
  ident: int
  path: Path
  episode: Episode
  queue: ArrivalQueue
  student: StudentRunner
  teacher: SameVisitedTeacher
  router: RecoveryRouter
  supervisor: RecoverySupervisor
  branch: str
  start: int | None
  end: int
  states: list = field(default_factory=list)
  rows: list = field(default_factory=list)
  receipt: ExecutionReceipt | None = None
  old_streak: np.ndarray = field(default_factory=lambda: np.zeros(N, dtype=np.int32))
  stop: int | None = None
  transfer: int | None = None
  prefix: str | None = None
  prefix_log: "HASH" = field(default_factory=hashlib.sha256)
  nominal_recovery_target: np.ndarray | None = None
  nominal_recovery_axes: np.ndarray | None = None
  nominal_recovered: int | None = None

  def intervening(self, tick):
    return self.start is not None and tick >= self.start


def input_fingerprints(values):
  score = hashlib.sha256()
  for value in values:
    a = np.ascontiguousarray(value)
    score.update(str(a.dtype).encode())
    score.update(str(a.shape).encode())
    score.update(a.view(np.uint8))
  return score.digest()


def full_drive_state(env, waist, feedback):
  data = env.sim.data
  return [
    feedback,
    *(
      getattr(data, name).detach().cpu().numpy()
      for name in ("qpos", "qvel", "qacc_warmstart", "ctrl", "history", "time")
    ),
    *(
      getattr(waist, name).detach().cpu().numpy()
      for name in ("held_ctrl", "ticks", "motor_feedforward", "invalid_command")
    ),
  ]


def teacher_query(lane, now, state, arrivals):
  return lane.teacher.observe(now, state, arrivals, lane.student.q)


class DiagnosticRouter(RecoveryRouter):
  """Recover only nominated axes through valid receipts; keep other axes intact."""

  correction = None

  def integrate(self, acceleration, position, velocity, now, *, sequence):
    fix = self.correction
    self.correction = None
    if fix is not None:
      mask, requested = fix
      acceleration = np.where(mask, requested, acceleration)
    receipt = super().integrate(
      acceleration, position, velocity, now, sequence=sequence
    )
    if fix is not None:
      self.applied_owner = "nominal_recovery"
    return receipt


def recover_nominal(lane, tick, bounds):
  """Move just the implicated command axes to the legal interior.

  The frozen Teacher rejects a discontinuous rebase at commit. A bounded
  inward transition retains the actual integral and Teacher continuity.
  """
  q, v = lane.student.q, lane.student.v
  if tick == lane.start:
    lower = (q < bounds.lower) | ((q < bounds.lower + 0.015) & (v < 0))
    upper = (q > bounds.upper) | ((q > bounds.upper - 0.015) & (v > 0))
    lane.nominal_recovery_axes = lower | upper
    lane.nominal_recovery_target = np.clip(
      q, bounds.lower + 0.012, bounds.upper - 0.012
    )
  mask = lane.nominal_recovery_axes
  if mask.any() and lane.nominal_recovered is None:
    error = lane.nominal_recovery_target - q
    if (np.abs(error[mask]) <= 0.002).all() and (np.abs(v[mask]) <= 0.025).all():
      lane.nominal_recovered = tick
    else:
      lane.router.correction = (mask, np.clip(144 * error - 24 * v, -12, 12))


def prepare(lane, now, feedback, arrivals, teacher):
  actor = lane.student
  previous_arrival = actor.last_accepted_arrival
  last_motion_arrival = actor.inputs.last_motion_arrival_ns
  old = np.stack((actor.q, actor.v, actor.a))
  integrated_start = np.stack((actor.q, actor.v, actor.a))
  frame, observation, dt = actor.prepare(now, feedback, arrivals)
  reset_reason = (
    "target_timeout"
    if frame.reseed
    and last_motion_arrival is not None
    and now - last_motion_arrival > TIMEOUT_NS
    else "accepted_timeout"
    if frame.reseed
    and previous_arrival is not None
    and now - previous_arrival > TIMEOUT_NS
    else "feedback_or_target_reset"
    if frame.reseed
    else ""
  )
  return frame, observation, dt, teacher, old, integrated_start, reset_reason


def network_steps(active, prepared, tick, policy, bounds):
  device = next(policy.parameters()).device
  frames, observations, periods, teachers, *_ = zip(*prepared, strict=True)
  obs = torch.cat(observations).to(device)
  predicted_q, predicted_elbow = policy.predict_ik(obs)
  ik, elbow = predicted_q.clone(), predicted_elbow.clone()
  accepted_ik = [lane.student.history.q[0, -1].numpy() for lane in active]
  oracle_qv, refs = {}, {}
  names = []
  for i, (lane, frame, teacher) in enumerate(
    zip(active, frames, teachers, strict=True)
  ):
    labels = reference_labels(
      [tick * TICKS_NS],
      teacher.reference_stamp_ns[None],
      teacher.reference_count[None],
      teacher.reference_position[None],
      teacher.reference_velocity[None],
    )
    refs[i] = labels
    names.append(lane.branch if lane.intervening(tick) else "A-student")
    if names[-1] == "C-current-ik":
      q, e, legal = admitted_ik(frame, teacher, lane.student.history)
      if legal:
        ik[i], elbow[i] = ik.new_tensor(q), elbow.new_tensor(e)
    if names[-1] == "D-reference-qv":
      oracle_qv[i] = labels
  previous = torch.as_tensor(np.stack(accepted_ik), device=device)
  dt = torch.tensor(periods, dtype=obs.dtype, device=device)
  init = torch.cat([lane.student.history.initializing for lane in active]).to(device)
  present = torch.tensor([frame.event is not None for frame in frames], device=device)
  admit = present & candidate_admissible(
    ik,
    elbow,
    previous,
    policy.q_min,
    policy.q_max,
    policy.v_max,
    dt,
    initializing=init,
  )
  out = policy.from_ik(obs, ik, elbow, admitted=admit)
  if oracle_qv:
    indices = list(oracle_qv)
    labels = [oracle_qv[i] for i in indices]
    sub = obs[indices]
    node, angle, _ = policy.current_node(
      sub, ik[indices], elbow[indices], admit[indices]
    )
    valid = torch.as_tensor(
      np.concatenate([r.valid & r.supervise[:, None, None] for r in labels]),
      device=device,
    )
    ref_q = torch.as_tensor(np.concatenate([r.position for r in labels]), device=device)
    ref_v = torch.as_tensor(np.concatenate([r.velocity for r in labels]), device=device)
    used_q = torch.where(valid, ref_q, out.reference_position[indices])
    used_v = torch.where(valid, ref_v, out.reference_velocity[indices])
    out.acceleration[indices] = policy.predict_control(
      sub, node, angle, used_q, used_v, out.reference_logits[indices].sigmoid()
    )
    out.reference_position[indices], out.reference_velocity[indices] = used_q, used_v
  raw_arrays = [value.cpu().numpy() for value in out]
  pred_q, pred_elbow = predicted_q.cpu().numpy(), predicted_elbow.cpu().numpy()
  qmin, qmax, v_max = (
    getattr(policy, name).cpu().numpy() for name in ("q_min", "q_max", "v_max")
  )
  init = init.cpu().numpy().ravel()
  admit = admit.cpu().numpy()
  rows, steps = [], []
  for i, (lane, info) in enumerate(zip(active, prepared, strict=True)):
    frame, observation, period, teacher, old, integrated_start, reset_reason = info
    branch = names[i]
    if branch in ("B-teacher", "F-handback") and lane.start == tick:
      lane.supervisor.owner = "teacher_recovery"
    owner = (
      "teacher_recovery"
      if branch == "B-teacher"
      else lane.supervisor.owner
      if branch == "F-handback"
      else "student"
    )
    raw = tuple(value[i] for value in raw_arrays)
    if branch == "E-nominal":
      recover_nominal(lane, tick, bounds)
    lane.router.prepare(owner, teacher)
    step = lane.student.commit_step(tick * TICKS_NS, frame, raw, period, admit[i])
    lane.receipt = step.receipt
    exact = [
      item
      for item in teacher.ik_events
      if frame.event is not None
      and item.event_id == frame.event.index
      and item.stamp_ns == frame.event.stamp_ns
    ]
    native_ik = exact[0] if exact else None
    candidate = raw[1]
    j = np.maximum(v_max * period, 0.60 if init[i] else 0.15)
    lower = candidate - (qmin - 1e-6)
    upper = (qmax + 1e-6) - candidate
    continuity = j - np.abs(candidate - accepted_ik[i])
    norm = np.square(raw[2].reshape(2, 2)).sum(-1)
    rejection = []
    if not frame.event:
      rejection.append("no_student_event")
    elif not step.ik_admitted:
      if (lower < 0).any() or (upper < 0).any() or not np.isfinite(candidate).all():
        rejection.append("position")
      if (continuity < 0).any():
        rejection.append("continuity")
      if (norm <= 1e-8).any() or not np.isfinite(raw[2]).all():
        rejection.append("elbow")
      if not np.isfinite(raw[0]).all():
        rejection.append("nonfinite_acceleration")
    label = refs[i]
    rows.append(
      decision_row(tick * TICKS_NS, step, 0)
      | {
        "observation_482": observation[0].numpy(),
        "student_unmodified_ik": pred_q[i],
        "student_unmodified_elbow": pred_elbow[i],
        "ik_previous_q": accepted_ik[i],
        "ik_lower_margin": lower,
        "ik_upper_margin": upper,
        "ik_continuity_margin": continuity,
        "ik_elbow_squared_norm": norm,
        "ik_rejection": "+".join(rejection),
        "ik_reset_reason": reset_reason,
        "teacher_status": teacher.status,
        "teacher_request_a": teacher.acceleration,
        "teacher_exec_axes": lane.router.teacher_axes.copy(),
        "teacher_tracking_axes": lane.router.tracking_axes.copy(),
        "teacher_command_valid": teacher.command_valid,
        "teacher_period_ns": teacher.period_ns,
        "teacher_ik_q": native_ik.position if native_ik else np.full(N, np.nan),
        "teacher_ik_elbow": native_ik.elbow_angle if native_ik else np.full(2, np.nan),
        "teacher_ik_result": native_ik.result if native_ik else -1,
        "teacher_ik_reason": native_ik.reason if native_ik else "",
        "teacher_ik_admitted": native_ik.admitted if native_ik else False,
        "teacher_reference_q": label.position[0],
        "teacher_reference_v": label.velocity[0],
        "teacher_reference_valid": label.valid[0],
        "teacher_reference_stamp_ns": teacher.reference_stamp_ns,
        "nominal_before_intervention": old,
        "nominal_executor_start": integrated_start,
        "actual_selected_acceleration": lane.router.selected.copy(),
        "applied_owner": lane.router.applied_owner,
        "owner": owner,
      }
    )
    steps.append(step)
  return rows, steps


@torch.inference_mode()
def simulate(
  specs,
  policy,
  library,
  executor,
  arm_angles,
  device,
  bounds,
  *,
  corrected_executor=None,
):
  ik, cfg = CONFIG / "analytic_ik_service_node.yaml", CONFIG / "controller.yaml"
  episodes = [read_episode(path) for _, path, _, _, _ in specs]
  q0, v0, _ = initial_conditions(episodes)
  with ExitStack() as stack:
    env = ManagerBasedRlEnv(make_mz2603_distillation_env_cfg(q0, v0), device=device)
    stack.callback(env.close)
    if (env.step_dt, env.physics_dt) != (0.005, 0.001):
      raise ValueError("Physical clock differs from the frozen profile")
    action = env.action_manager.get_term("joint_acceleration")
    if not isinstance(action, JointAcceleration):
      raise TypeError("Diagnostic must run through receipt actuation")
    waist = next(
      a for a in env.scene["robot"].actuators if isinstance(a, ParallelWaistActuator)
    )
    geom = stack.enter_context(MeasuredArmAngles(arm_angles, ik))
    observation, _ = env.reset()
    feedback = read_feedback(observation)
    lanes = []
    for i, ((ident, path, branch, start, end), ep) in enumerate(
      zip(specs, episodes, strict=True)
    ):
      if end is None:
        end = (
          max(ep.available_ns[-1], ep.stamp_ns.max() + TAIL_NS) + TICKS_NS - 1
        ) // TICKS_NS
      teacher = stack.enter_context(
        NativeController(library, ik, cfg, ASSET_URDF, origin_ns=ep.origin_ns)
      )
      integrated = stack.enter_context(
        NativeAccelerationExecutor(executor, cfg, ASSET_URDF)
      )
      router = DiagnosticRouter(integrated)
      student = StudentRunner(policy, router, geom, feedback[i])
      lanes.append(
        Lane(
          ident,
          path,
          ep,
          ArrivalQueue(ep),
          student,
          SameVisitedTeacher(teacher),
          router,
          RecoverySupervisor(RECOVERY, bounds),
          branch,
          start,
          int(end),
          states=[feedback[i]],
        )
      )
    recovery = None
    if corrected_executor is not None:
      recovery = stack.enter_context(
        NativeAccelerationExecutor(
          corrected_executor,
          cfg,
          ASSET_URDF,
          effective_limits=np.column_stack((bounds.lower, bounds.upper)),
        )
      )
    pool = stack.enter_context(ThreadPoolExecutor(max_workers=min(8, len(lanes))))
    for tick in range(max(lane.end for lane in lanes)):
      now = tick * TICKS_NS
      ids = [i for i, lane in enumerate(lanes) if tick < lane.end and lane.stop is None]
      if not ids:
        break
      active = [lanes[i] for i in ids]
      arrivals = [lane.queue.advance(now) for lane in active]
      teachers = list(
        pool.map(teacher_query, active, [now] * len(active), feedback[ids], arrivals)
      )
      prefix = [
        j
        for j, lane in enumerate(active)
        if lane.start is not None and tick <= lane.start
      ]
      if prefix:
        native_state = (
          full_drive_state(env, waist, feedback)
          if active[0].start == tick
          else [feedback]
        )
        for j in prefix:
          i, lane, teacher = ids[j], active[j], teachers[j]
          student = lane.student
          event = np.asarray(
            [(e.index, e.stamp_ns, e.available_ns) for e in arrivals[j]], dtype=np.int64
          )
          values = (
            *(physical[i] for physical in native_state),
            student.q,
            student.v,
            student.a,
            student.history.q.numpy(),
            student.history.valid.numpy(),
            student.history.elbow.numpy(),
            student.history.waist_v.numpy(),
            student.history.previous_dt.numpy(),
            student.history.initializing.numpy(),
            student.inputs.targets,
            student.inputs.q,
            student.inputs.v,
            student.inputs.trusted_hands,
            student.inputs.completion.anchor,
            [
              student.last_accepted_stamp or -1,
              student.last_accepted_arrival or -1,
              student.sequence,
              lane.queue.count,
              now,
            ],
            event,
            teacher.status,
            teacher.position_start,
            teacher.velocity_start,
            teacher.previous_acceleration,
            teacher.acceleration,
            teacher.reference_stamp_ns,
            teacher.reference_position,
            teacher.reference_velocity,
          )
          lane.prefix_log.update(input_fingerprints(values))
          if lane.start == tick:
            lane.prefix = lane.prefix_log.hexdigest()
        if active[0].start == tick and len({lane.prefix for lane in active}) != 1:
          raise RuntimeError("Counterfactual initial states were not bit-identical")
      for lane in active:
        if (
          recovery is not None
          and lane.branch == "I-stopping-recovery"
          and tick == lane.start
        ):
          lane.router.executor = recovery
      parsed = [
        prepare(lane, now, feedback[i], ev, teacher)
        for i, lane, ev, teacher in zip(ids, active, arrivals, teachers, strict=True)
      ]
      rows, steps = network_steps(active, parsed, tick, policy, bounds)
      receipts = [lane.receipt for lane in lanes if lane.receipt is not None]
      if len(receipts) != len(lanes):
        raise RuntimeError("Missing native decision receipt before physics")
      action.queue_receipts(receipts)
      observation, _, terminated, timeout, _ = env.step(
        torch.as_tensor(
          np.stack([receipt.acceleration for receipt in receipts]), device=device
        )
      )
      feedback = read_feedback(observation)
      failed = (terminated | timeout).cpu().numpy()
      penetration = (-env.scene["self_collision"].data.dist_history).clamp_min(0)
      collision = penetration.flatten(1).amax(1).cpu().numpy() * 1000
      waist_values = [
        x.cpu().numpy()
        for x in (
          waist.held_ctrl,
          waist.motor_feedforward,
          waist.invalid_command,
          waist.structural_motor_effort,
        )
      ]
      for i, lane, row, step in zip(ids, active, rows, steps, strict=True):
        receipt = lane.receipt
        assert receipt is not None
        lane.teacher.commit(receipt)
        lane.states.append(feedback[i])
        detached = bounds.axis_mask(
          receipt.position, receipt.velocity, feedback[i, AXES]
        )
        lane.old_streak = np.where(detached, lane.old_streak + 1, 0)
        if (
          lane.branch == "legacy-stop"
          and (lane.old_streak >= bounds.sustained_ticks).any()
        ):
          lane.stop = tick
        flags = (
          lane.supervisor.observe(
            now,
            step,
            feedback[i],
            float(collision[i]),
            bool(lane.router.tracking_axes.all()),
          )
          if lane.branch == "F-handback" and lane.intervening(tick)
          else {}
        )
        if (
          flags.get("transition_reason_after_tick") == "healthy_student_ready"
          and lane.transfer is None
        ):
          lane.transfer = tick + 1
        lane.rows.append(
          row
          | {
            "penetration_mm": collision[i],
            "waist_motor_ctrl": waist_values[0][i],
            "waist_motor_feedforward": waist_values[1][i],
            "waist_invalid_command": waist_values[2][i],
            "waist_structural_motor_effort": waist_values[3][i],
            "old_rule_axis_confirmed": lane.old_streak >= bounds.sustained_ticks,
            "handback_transition": flags.get("transition_reason_after_tick", ""),
          }
        )
        if recovery is not None:
          flags = lane.router.executor.last_constraint_flags
          lane.rows[-1]["native_constraint_flags"] = (
            flags.copy() if flags is not None else np.zeros(N, dtype=np.int32)
          )
        if failed[i] or not np.isfinite(feedback[i]).all():
          raise RuntimeError(f"{lane.ident}/{lane.branch} physics failed at {tick}")
      if tick and tick % 2000 == 0:
        print(f"Physical tick {tick}/{max(lane.end for lane in lanes)}", flush=True)
    solvers = [lane.teacher.teacher.solver_statistics() for lane in lanes]
  return lanes, solvers


def lifetime_case(lane, bounds, solver, target_dir):
  data = {name: np.stack([r[name] for r in lane.rows]) for name in lane.rows[0]}
  with np.load(lane.path, allow_pickle=False) as source:
    original_ns = source["original_target_stamp_ns"] - lane.episode.origin_ns
    original = source["original_poses"]
  states = np.stack(lane.states)
  clock = np.arange(len(states), dtype=np.int64) * TICKS_NS
  lower, upper = bounds.lower, bounds.upper
  q, v = data["body_cmd"][..., 0], data["body_cmd"][..., 1]
  excess = np.maximum(lower - q, q - upper).clip(0)
  outside = (excess > 0.001).any(1)
  reject = data["target_available"] & ~data["ik_admitted"]
  hold = data["mode"] == "hold"
  hold_segments = runs(hold)
  hold_lengths = np.diff(hold_segments, axis=1).ravel()
  long_hold = hold_segments[hold_lengths >= 200]
  braking = data["mode"] == "braking"
  tracking = data["mode"] == "tracking"
  teacher_a = data["teacher_request_a"]
  action_delta = np.abs(data["raw_acceleration"] - teacher_a)
  teacher_match = (data["teacher_status"] == Status.TRACKING) & data[
    "teacher_command_valid"
  ][:, None]
  start = lane.start or 0

  def to_clock(k):
    return np.flatnonzero(k).tolist()

  no_prefix = np.arange(len(q)) >= start
  before = data["nominal_executor_start"]
  a = data["applied_acceleration"]
  if not np.allclose(v, before[:, 1] + DT * a, atol=1e-10, rtol=0) or not np.allclose(
    q, before[:, 0] + DT * before[:, 1] + 0.5 * DT**2 * a, atol=1e-10, rtol=0
  ):
    raise ValueError("Recorded commands do not integrate the actual diagnostic q/v/a")
  range_mask = (original_ns >= clock[start]) & (original_ns <= clock[-1])
  path = target_dir / f"{lane.ident:04d}-{lane.branch}.npz"
  np.savez_compressed(
    path,
    allow_pickle=False,
    **data,
    body_state=states,
    body_state_ns=clock,
    original_target=original,
    original_target_stamp_ns=original_ns,
    received_target=lane.episode.poses,
    received_target_stamp_ns=lane.episode.stamp_ns,
    received_target_available_ns=lane.episode.available_ns,
    nominal_excess_rad=excess,
  )
  reset = np.flatnonzero(data["reseed"])
  attempted = reject | (data["target_available"] & (data["mode"] == "tracking"))
  stats = {
    "total_ticks": len(q),
    "waveform": path.name,
    "sha256": digest(path),
    "source": lane.path.name,
    "input_sha256": digest(lane.path),
    "start": lane.start,
    "prefix_sha256": lane.prefix,
    "end_tick_exclusive": len(q),
    "legacy_stop_after_tick": lane.stop,
    "handback_first_student_tick": lane.transfer,
    "nominal_recovery_completed_tick": lane.nominal_recovered,
    "nominal_recovery_axes": np.flatnonzero(lane.nominal_recovery_axes).tolist()
    if lane.nominal_recovery_axes is not None
    else [],
    "teacher_solver": solver,
    "post_perturbation_same_clock": score(
      original_ns[range_mask], original[range_mask], clock, states
    ),
    "post_perturbation_tracking_ticks": int((tracking & no_prefix).sum()),
    "post_perturbation_admissions": int((data["ik_admitted"] & no_prefix).sum()),
    "post_perturbation_event_ticks": int((data["target_available"] & no_prefix).sum()),
    "post_perturbation_nominal_excursion_ticks": int((outside & no_prefix).sum()),
    "post_perturbation_nominal_excursion_peak_rad": float(
      excess[no_prefix].max(initial=0)
    ),
    "post_perturbation_teacher_execution_axes": int(
      data["teacher_exec_axes"][no_prefix].sum()
    ),
    "post_perturbation_teacher_tracking_axes": int(
      data["teacher_tracking_axes"][no_prefix].sum()
    ),
    "first_accepted_ik_tick": next(iter(to_clock(data["ik_admitted"])), None),
    "first_student_rejection_tick": next(iter(to_clock(reject)), None),
    "first_student_brake_tick": next(iter(to_clock(braking)), None),
    "first_reference_or_action_error_tick": next(
      iter(to_clock((teacher_match & (action_delta > 3.0)).any(1) & tracking)), None
    ),
    "first_nominal_excursion_tick": next(iter(to_clock(outside)), None),
    "first_zero_speed_after_brake_tick": next(
      iter(to_clock((np.abs(v) <= 1e-9).all(1) & (np.cumsum(braking) > 0))), None
    ),
    "nominal_excursion_intervals": runs(outside).tolist(),
    "hold_intervals_at_least_one_second": long_hold.tolist(),
    "reseed_ticks": [
      {"tick": int(t), "reason": str(data["ik_reset_reason"][t])} for t in reset
    ],
    "subsequent_recovery_attempts": [
      {
        "tick": int(t),
        "outcome": str(data["ik_rejection"][t] or "admitted"),
        "teacher_ik": str(data["teacher_ik_reason"][t]),
      }
      for t in np.flatnonzero(attempted & (np.cumsum(outside | reject) > 0))
    ]
    if lane.start is None
    else [],
  }
  return stats


def points(trace, ident, out):
  group = trace[str(ident)]
  wave = archive(out / group["waveform"])
  rejected = wave["target_available"] & ~wave["ik_admitted"]
  event = next(
    iter(np.flatnonzero(rejected & (np.cumsum(wave["ik_admitted"]) > 0))), None
  )
  first = group["first_nominal_excursion_tick"]
  holds = group["hold_intervals_at_least_one_second"]
  if event is None or first is None or not holds:
    raise ValueError(f"No diagnosable rejection-limit-hold combination for {ident}")
  return {
    "before_first_limit": max(0, first - 1),
    "first_rejection_after_acceptance": int(event),
    "in_sustained_hold": holds[0][0] + 20,
  }


def parent_branch_points(wave, bounds, *, train):
  """Choose exact parent-case ticks without consulting any intervention outcome."""
  cmd = wave["body_cmd"][..., 0]
  outside = (np.maximum(bounds.lower - cmd, cmd - bounds.upper) > 0.001).any(1)
  limit = np.flatnonzero(outside)
  reject = wave["target_available"] & ~wave["ik_admitted"]
  after_accept = np.flatnonzero(reject & (np.cumsum(wave["ik_admitted"]) > 0))
  holds = runs(wave["mode"] == "hold")
  sustained = [
    (a, b) for a, b in holds if b - a >= (40 if train else 200) and reject[a:b].any()
  ]
  if train:
    if len(limit):
      return {"first_outside": int(limit[0]), "continued_outside": int(limit[0] + 30)}
    if sustained:
      return {"in_sustained_hold": int(sustained[0][0] + 10)}
    raise ValueError("Train case without a limit excursion or sustained live hold")
  if not (len(limit) and len(after_accept) and sustained):
    raise ValueError("Missing a frozen Validation branch-point category")
  return {
    "before_first_limit": max(0, int(limit[0]) - 1),
    "first_rejection_after_acceptance": int(after_accept[0]),
    "in_sustained_hold": int(sustained[0][0] + 20),
  }


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("stage", choices=("trace", "branch"))
  parser.add_argument("--prior", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument("--model", required=True)
  parser.add_argument("--ids", type=int, nargs="+", required=True)
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--trace", type=Path)
  parser.add_argument(
    "--scope", choices=("fixed-validation", "train"), default="fixed-validation"
  )
  parser.add_argument("--parent-waveforms", action="store_true")
  parser.add_argument("--branch-ticks", type=int, default=400)
  parser.add_argument("--corrected-executor", type=Path)
  args = parser.parse_args()
  recipe = read(args.prior / "recipe.json")
  prior_e3 = args.prior / "post-training/e3-fixed"
  frozen_audit = read(PRIOR / "TRAINING_AUDIT.json")
  plan = read(prior_e3 / "plan.json")
  native = Path(
    next(
      p
      for p in read(prior_e3 / "D0/metrics.json")["asset_sha256"]
      if p.endswith("/libmz2603_acceleration_executor.so")
    )
  ).parent
  executor = verify_assets(recipe, frozen_audit, plan, native)
  library = native / "libmz2603_distillation_native.so"
  norm = Path(read(args.prior / "bc/manifest.json")["normalization"])
  if digest(norm) != recipe["normalization_sha256"]:
    raise ValueError("Normalization changed")
  record = model_records(frozen_audit)[args.model]
  policy = policy_and_stats(record, read(norm), args.device)
  captures = args.prior / "capture"
  parent_capture = read(captures / "manifest.json")
  cap_index = {row["source_id"]: row for row in parent_capture["episodes"]}
  if args.scope == "train":
    source_manifest = read(args.prior / "sources/train_and_fixed_evaluation.json")
    train_ids = {
      row["id"] for row in source_manifest["episodes"] if row["split"] == "train"
    }
    cohort = {
      ident: {"input": record["input_path"], "sha256": record["input_sha256"]}
      for ident, record in cap_index.items()
      if ident in train_ids
    }
  else:
    cohort = {row["id"]: row for row in recipe["fixed_validation"]}
  for ident in args.ids:
    source = cohort[ident]
    if digest(Path(source["input"])) != source["sha256"]:
      raise ValueError(f"Frozen input changed for {ident}")
  bounds = DetachmentRule.from_config()
  args.out.mkdir(parents=True, exist_ok=False)
  arm_angles = Path(recipe["arm_angles"])
  result = {
    "assets": plan["assets"],
    "checkpoint": record,
    "optimizer_updates": 0,
    "ticks_ns": TICKS_NS,
    "scope": args.scope,
    "runs": {},
  }
  if args.corrected_executor is not None:
    if args.stage != "branch":
      parser.error("The corrected executor is a paired branch intervention")
    result["corrected_executor_sha256"] = digest(args.corrected_executor)
  if args.stage == "trace":
    specs = [
      (ident, Path(cohort[ident]["input"]), "A-student", None, None)
      for ident in args.ids
    ]
    lanes, solvers = simulate(
      specs, policy, library, executor, arm_angles, args.device, bounds
    )
    result["runs"] = {
      str(lane.ident): lifetime_case(lane, bounds, solver, args.out)
      for lane, solver in zip(lanes, solvers, strict=True)
    }
    write_json(args.out / "FIRST_FAILURE_TRACE.json", result)
  else:
    if args.trace is None and not args.parent_waveforms:
      parser.error("Provide the completed unassisted trace")
    if args.trace:
      trace = read(args.trace / "FIRST_FAILURE_TRACE.json")
      if trace["checkpoint"]["sha256"] != record["sha256"]:
        raise ValueError("Branch and trace checkpoints differ")
    result["branch_anchors"] = {}
    for ident in args.ids:
      source = Path(cohort[ident]["input"])
      if args.trace:
        starts = points(trace["runs"], ident, args.trace)
        result["branch_anchors"][str(ident)] = digest(
          args.trace / "FIRST_FAILURE_TRACE.json"
        )
      else:
        if args.scope == "train":
          if record["sha256"] != parent_capture["checkpoint_sha256"]:
            raise ValueError("Train branch points require the original frozen actor")
          saved = cap_index[ident]["files"]["student_execution"]
          parent_wave = captures / saved["path"]
          if digest(parent_wave) != saved["sha256"]:
            raise ValueError("Original capture changed")
        else:
          group = {"J0": "D0"}.get(args.model.split("-")[0], args.model.split("-")[0])
          parent = prior_e3 / group
          if read(parent / "metrics.json")["checkpoint_sha256"] != record["sha256"]:
            raise ValueError("Choose the same checkpoint as the parent physical run")
          parent_wave = parent / source.stem / "waveform.npz"
        starts = parent_branch_points(
          archive(parent_wave), bounds, train=args.scope == "train"
        )
        result["branch_anchors"][str(ident)] = digest(parent_wave)
      for label, start in starts.items():
        print(f"Branching {ident}/{label} at simulation tick {start}", flush=True)
        folder = args.out / f"{ident}-{label}"
        folder.mkdir()
        routes = (
          BRANCHES
          if args.corrected_executor is None
          else ("A-student", "I-stopping-recovery")
        )
        specs = [
          (ident, source, key, start, start + args.branch_ticks) for key in routes
        ]
        lanes, solvers = simulate(
          specs,
          policy,
          library,
          executor,
          arm_angles,
          args.device,
          bounds,
          corrected_executor=args.corrected_executor,
        )
        result["runs"][folder.name] = {
          lane.branch: lifetime_case(lane, bounds, solver, folder)
          for lane, solver in zip(lanes, solvers, strict=True)
        }
        write_json(args.out / "COUNTERFACTUAL_RECOVERY.json", result)


if __name__ == "__main__":
  main()
