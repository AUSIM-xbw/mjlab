"""Same-visited-state native labels and the opt-in Control oracle diagnostic."""

from dataclasses import dataclass, replace

import numpy as np
import torch

from ..commands import PoseEvent
from ..native import ExecutionReceipt, NativeController, Status, TeacherTick
from .labels import TEACHER_PLAYBACK_NS, reference_labels
from .observation import DT, TICKS_NS
from .runtime import BODY_AXES, StudentRunner, StudentStep


class SameVisitedTeacher:
  """Label a live Student world, then accept only its actual execution receipt.

  Labels are queries on the visited body state and previously executed nominal
  state. The caller chooses the action and is responsible for stepping physics
  before calling commit. This adapter never applies a command itself.
  """

  def __init__(self, teacher: NativeController):
    if teacher.reference_only or teacher.playback_delay_ns != TEACHER_PLAYBACK_NS:
      raise ValueError("Use the streaming Teacher with the fixed 25 ms source clock")
    self.teacher = teacher
    self.previous: ExecutionReceipt | None = None
    self.pending: tuple[int, TeacherTick] | None = None

  def observe(self, now, feedback, events, initial_q) -> TeacherTick:
    if self.pending is not None:
      raise RuntimeError("Commit the executed receipt before requesting another label")
    tick = self.teacher.teacher_tick(
      now,
      feedback[:BODY_AXES],
      feedback[BODY_AXES : 2 * BODY_AXES],
      tuple(PoseEvent(e.index, e.stamp_ns, e.available_ns, e.pose) for e in events),
    )
    begin = now - TEACHER_PLAYBACK_NS
    if not (
      tick.command_valid
      and (tick.status != Status.INVALID).all()
      and np.all(tick.start_ns == begin)
      and np.all(tick.endpoint_ns == begin + TICKS_NS)
    ):
      raise ValueError(f"Teacher receipt clocks or command invalid on decision {now}")
    receipt = self.previous
    if receipt is None:
      expected = (initial_q, np.zeros_like(initial_q), np.zeros_like(initial_q))
    else:
      expected = (receipt.position, receipt.velocity, receipt.acceleration)
    for name, actual, required in zip(
      ("position", "velocity", "previous acceleration"),
      (tick.position_start, tick.velocity_start, tick.previous_acceleration),
      expected,
      strict=True,
    ):
      if not np.allclose(actual, required, atol=1e-10, rtol=0):
        raise ValueError(f"Teacher lost executed nominal {name} on decision {now}")
    self.pending = (now, tick)
    return tick

  def commit(self, receipt: ExecutionReceipt):
    if self.pending is None:
      raise RuntimeError("No Teacher label is waiting for an execution receipt")
    now, tick = self.pending
    if receipt.sequence != tick.sequence or not np.all(
      receipt.endpoint_ns == now + TICKS_NS
    ):
      raise ValueError("Execution receipt does not match the Student decision clock")
    teacher_clock = replace(
      receipt, endpoint_ns=receipt.endpoint_ns - TEACHER_PLAYBACK_NS
    )
    self.teacher.commit(teacher_clock, independent_student=True)
    self.previous, self.pending = receipt, None


@dataclass(frozen=True)
class OracleDecision:
  step: StudentStep
  teacher: TeacherTick
  ik: np.ndarray
  elbow: np.ndarray
  q_ref: np.ndarray
  v_ref: np.ndarray
  ref_valid: np.ndarray
  control_axes: np.ndarray
  oracle_nodes_declared: int
  oracle_nodes_unmatched: int
  oracle_nodes_nonfinite: int


def admitted_ik(frame, tick, history, *, fallback=None):
  """Select the current event by source ID and original stamp, as pretraining does."""
  if fallback is None:
    fallback = (history.q[0, -1].numpy(), history.elbow[0].numpy())
  q, elbow = (value.copy() for value in fallback)
  event = frame.event
  if event is None:
    return q, elbow, False
  for picked in tick.ik_events:
    if picked.event_id != event.index or picked.stamp_ns != event.stamp_ns:
      continue
    if picked.admitted and picked.result in (1, 2):
      sides = event.raw_valid
      valid = (
        np.isfinite(picked.position)
        & np.r_[sides.any(), sides.any(), np.repeat(sides, 7)]
      )
      angle = picked.elbow_angle
      angle_valid = sides & np.isfinite(angle)
      angle = angle[angle_valid]
      q[valid] = picked.position[valid]
      elbow.reshape(2, 2)[angle_valid] = np.stack((np.sin(angle), np.cos(angle)), -1)
      return q, elbow, bool(valid.any())
  return q, elbow, False


@torch.inference_mode()
def oracle_control_step(
  runner: StudentRunner, oracle: SameVisitedTeacher, now, feedback, events
) -> OracleDecision:
  """Replace Kinematic and Reference only. Control and its receipt stay learned."""
  frame, obs, dt = runner.prepare(now, feedback, events)
  tick = oracle.observe(now, feedback, events, runner.q)
  ik, elbow, admitted = admitted_ik(frame, tick, runner.history)
  labels = reference_labels(
    [now],
    tick.reference_stamp_ns[None],
    tick.reference_count[None],
    tick.reference_position[None],
    tick.reference_velocity[None],
  )
  valid = labels.valid[0] & labels.supervise[0]
  q_ref = np.where(valid, labels.position[0], ik[None])
  v_ref = np.where(valid, labels.velocity[0], 0)
  policy = runner.policy
  device = next(policy.parameters()).device

  def tensor(x):
    return torch.as_tensor(x, dtype=obs.dtype, device=device)[None]

  action = (
    policy.predict_control(
      obs.to(device),
      tensor(ik),
      tensor(elbow),
      tensor(q_ref),
      tensor(v_ref),
      tensor(valid),
    )[0]
    .cpu()
    .numpy()
  )
  allowed = (tick.status == Status.TRACKING) & (valid.sum(0) >= 2)
  moving = np.any(np.abs(runner.v) > 1e-9)
  requested = np.where(allowed, action, -runner.v / DT if moving else 0)
  step = runner.execute(now, frame, (action,), requested, admitted)
  runner.history = runner.history.advance(
    tensor(ik).cpu(),
    tensor(elbow).cpu(),
    torch.tensor([step.ik_admitted]),
    torch.tensor([[dt]]),
  )
  control_axes = allowed & (step.mode == "tracking")
  if step.mode == "tracking" and not control_axes.any():
    step = replace(step, mode="braking" if moving else "hold")
  return OracleDecision(
    step,
    tick,
    ik,
    elbow,
    q_ref,
    v_ref,
    valid,
    control_axes,
    labels.declared_nodes,
    labels.unmatched_nodes,
    labels.nonfinite_nodes,
  )
