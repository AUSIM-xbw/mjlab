"""200 Hz Student host. The only actuation path is the native 5 ms integral."""

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np
import torch

from mjlab.asset_zoo.robots.mz2603 import PUBLIC_JOINT_NAMES

from ..observations import pose6d
from ..target_completion import CompletedPoseEvent, TargetPoseCompletion
from .observation import (
  DT,
  FEEDBACK_FRAMES,
  JOINT_NAMES,
  TARGET_FRAMES,
  TICKS_NS,
  IKHistory,
  N,
  pack_observation,
)

if TYPE_CHECKING:
  from ..native import ExecutionReceipt
  from .ik_constraints import IKProjectionGuard, RawIKEvents

BODY_AXES = len(PUBLIC_JOINT_NAMES)
AXES = np.array([PUBLIC_JOINT_NAMES.index(name) for name in JOINT_NAMES])
FEEDBACK_SIZE = 2 * BODY_AXES + 21
GAP_NS = 40_000_000
TIMEOUT_NS = 150_000_000
FEEDBACK_TIMEOUT_NS = 100_000_000
POSITION_JUMP_M = 0.09
ORIENTATION_JUMP_RAD = np.deg2rad(30)


def _feedback_parts(feedback):
  raw = np.asarray(feedback, dtype=np.float64)
  if raw.shape != (FEEDBACK_SIZE,):
    raise ValueError("Expected public-axis q/v followed by three FK poses")
  return (
    raw[AXES].astype(np.float32),
    raw[BODY_AXES + AXES].astype(np.float32),
    raw[2 * BODY_AXES : 2 * BODY_AXES + 14].reshape(2, 7),
  )


def _shift(history, value):
  return np.concatenate((history[1:], np.asarray(value)[None]))


@dataclass(frozen=True)
class ArrivedTarget:
  index: int
  stamp_ns: int
  available_ns: int
  pose: np.ndarray


class ArrivalQueue:
  """Release input packets by receipt time, with no reference-time cursor."""

  def __init__(self, episode):
    self.episode = episode
    self.count = 0

  def advance(self, now):
    ep = self.episode
    first = self.count
    self.count = int(np.searchsorted(ep.available_ns, now, side="right"))
    if self.count < first:
      raise ValueError("Pose receipt clock moved backwards")
    return tuple(
      ArrivedTarget(i, int(ep.stamp_ns[i]), int(ep.available_ns[i]), ep.poses[i])
      for i in range(first, self.count)
    )


@dataclass(frozen=True)
class InputFrame:
  targets: np.ndarray
  state_q: np.ndarray
  state_v: np.ndarray
  state_fk: np.ndarray
  event: CompletedPoseEvent | None
  reseed: bool
  feedback_fresh: bool
  guard_reason: str
  arrivals: int
  coalesced: int
  last_packet_index: int
  last_packet_stamp_ns: int
  last_packet_available_ns: int
  last_packet_hand_valid: np.ndarray

  def pack(self, command_q, command_v, previous_a, history, current_dt):
    def tensor(x):
      return torch.as_tensor(x, dtype=torch.float32, device=history.q.device)[None]

    return pack_observation(
      tensor(self.targets),
      tensor(self.state_q),
      tensor(self.state_v),
      tensor(self.state_fk),
      tensor(command_q).reshape(1, N),
      tensor(command_v).reshape(1, N),
      tensor(previous_a).reshape(1, N),
      history,
      tensor(current_dt).reshape(1, 1),
    )


class ObservationHistory:
  """Causal exogenous slots shared by dataset construction and execution.

  Consume the whole receive batch in arrival order. Encode only its latest
  admissible motion event in this decision's slot. Earlier admissible packets
  can update the jump reference, but cannot create extra policy state updates.
  """

  def __init__(self, initial_feedback):
    self.feedback = np.asarray(initial_feedback, dtype=np.float64).copy()
    q, v, hands = _feedback_parts(self.feedback)
    geometry, valid = pose6d(hands)
    if not valid.all() or not np.isfinite([q, v]).all():
      raise ValueError("A finite measured posture and both hand FKs are required")
    self.q = np.repeat(q[None], FEEDBACK_FRAMES, axis=0)
    self.v = np.repeat(v[None], FEEDBACK_FRAMES, axis=0)
    self.targets = np.repeat(
      np.concatenate((geometry.ravel(), np.zeros(2, dtype=np.float32)))[None],
      TARGET_FRAMES,
      axis=0,
    )
    self.completion = TargetPoseCompletion()
    self.trusted_hands = hands.copy()
    self.last_tick_ns: int | None = None
    self.last_feedback_ns: int | None = None
    self.last_arrival_ns: int | None = None
    self.last_source_ns: int | None = None
    self.last_motion_arrival_ns: int | None = None
    self.interrupted = False
    self.feedback_fault = False

  def advance(self, now_ns, feedback, events, *, feedback_stamp_ns=None):
    if self.last_tick_ns is not None and now_ns != self.last_tick_ns + TICKS_NS:
      raise ValueError("Expected consecutive 5 ms Student decisions")
    stamp = now_ns if feedback_stamp_ns is None else int(feedback_stamp_ns)
    if stamp > now_ns:
      raise ValueError("Future robot feedback is not available")
    events = tuple(events)
    arrival = self.last_arrival_ns
    for event in events:
      if (
        event.stamp_ns > event.available_ns
        or event.available_ns > now_ns
        or (arrival is not None and event.available_ns < arrival)
      ):
        raise ValueError("Expected arrived pose events in receipt order")
      arrival = event.available_ns

    q, v, hands = _feedback_parts(feedback)
    _, valid = pose6d(hands)
    valid_input = bool(valid.all() and np.isfinite([q, v]).all())
    if valid_input and (self.last_feedback_ns is None or stamp > self.last_feedback_ns):
      self.feedback = np.asarray(feedback, dtype=np.float64).copy()
      self.last_feedback_ns = stamp
      self.feedback_fault = False
    recent = (
      valid_input
      and self.last_feedback_ns is not None
      and now_ns - self.last_feedback_ns <= FEEDBACK_TIMEOUT_NS
    )
    if not recent:
      self.feedback_fault = True
    fresh = recent and not self.feedback_fault
    timed_out = (
      self.last_motion_arrival_ns is not None
      and now_ns - self.last_motion_arrival_ns > TIMEOUT_NS
    )
    reseed = False
    if not fresh or timed_out:
      self.interrupted = True
      self.last_motion_arrival_ns = None
    if fresh and self.interrupted:
      reseed = True
      self.interrupted = False
      self.completion = TargetPoseCompletion()
      self.trusted_hands = _feedback_parts(self.feedback)[2].copy()
      # Histories describe the new measured seed; padded target slots carry it.
      measured = pose6d(self.trusted_hands)[0].ravel()
      slot = np.concatenate((measured, np.zeros(2, dtype=np.float32)))
      self.targets = np.repeat(slot[None], TARGET_FRAMES, axis=0)

    q, v, hands = _feedback_parts(self.feedback)
    if reseed:
      self.q = np.repeat(q[None], FEEDBACK_FRAMES, axis=0)
      self.v = np.repeat(v[None], FEEDBACK_FRAMES, axis=0)
    else:
      self.q = _shift(self.q, q)
      self.v = _shift(self.v, v)
    state_fk = pose6d(hands)[0].ravel()
    latest = None
    reason = "no_event"
    n_admissible = 0
    held = self.targets[-1, :18].copy()
    for event in events:
      if self.last_source_ns is not None and event.stamp_ns <= self.last_source_ns:
        reason = "old_or_duplicate_source"
        continue
      self.last_source_ns = event.stamp_ns
      if not fresh or now_ns - event.stamp_ns > TIMEOUT_NS:
        reason = "stale_feedback" if not fresh else "stale_target"
        continue
      poses = np.asarray(event.pose)
      if poses.shape != (3, 7):
        raise ValueError("Expected a three-pose target event in base_link")
      _, valid_raw = pose6d(poses[:2])
      if np.isinf(poses[:2]).any() or np.any(
        np.isfinite(poses[:2]).all(axis=1) & ~valid_raw
      ):
        reason = "malformed_target"
        continue
      dp = np.linalg.norm(poses[:2, :3] - self.trusted_hands[:, :3], axis=1)
      qa = poses[:2, 3:][valid_raw].astype(np.float64)
      qb = self.trusted_hands[valid_raw, 3:]
      cosine = np.abs(np.einsum("ij,ij->i", qa, qb)) / (
        np.linalg.norm(qa, axis=1) * np.linalg.norm(qb, axis=1)
      )
      angle = 2 * np.arccos(np.clip(cosine, 0, 1))
      if (dp[valid_raw] > POSITION_JUMP_M).any() or (
        angle > ORIENTATION_JUMP_RAD
      ).any():
        reason = "target_jump"
        continue
      completed = self.completion.complete((event,), self.feedback)[0]
      encoded, valid = pose6d(completed.pose[:2])
      anchors, anchor_valid = pose6d(self.completion.anchor)
      fallback = np.where(anchor_valid[:, None], anchors, held.reshape(2, 9))
      held = np.where(valid[:, None], encoded, fallback).ravel()
      self.trusted_hands[~valid_raw] = hands[~valid_raw]
      self.trusted_hands[valid_raw] = poses[:2][valid_raw]
      latest = completed
      if valid_raw.any():
        reason = "admitted_target"
        n_admissible += 1
        self.last_motion_arrival_ns = event.available_ns
      else:
        reason = "all_hands_missing"
    if latest is not None and not latest.raw_valid.any():
      latest = None
    bits = latest.raw_valid if latest is not None else np.zeros(2, dtype=bool)
    self.targets = _shift(self.targets, np.concatenate((held, bits)).astype(np.float32))
    self.last_tick_ns, self.last_arrival_ns = now_ns, arrival
    last = events[-1] if events else None
    last_valid = (
      pose6d(last.pose[:2])[1] if last is not None else np.zeros(2, dtype=bool)
    )
    return InputFrame(
      self.targets,
      self.q,
      self.v,
      state_fk,
      latest,
      reseed,
      bool(fresh),
      reason,
      len(events),
      n_admissible - int(latest is not None),
      last.index if last is not None else -1,
      last.stamp_ns if last is not None else -1,
      last.available_ns if last is not None else -1,
      last_valid,
    )


def candidate_admissible(
  q, elbow, previous_q, q_min, q_max, v_max, dt, *, initializing
):
  """Return one Student-owned IK continuity/finite/bounds decision per lane.

  The 0.15 rad continuity floor permits small estimation jitter at 200 Hz.
  A measured reset can move by up to 0.60 rad before the first event; native
  integration still applies its independent speed and acceleration caps.
  """
  jump = torch.maximum(v_max * dt.reshape(-1, 1), q.new_tensor(0.15))
  jump = torch.where(initializing.reshape(-1, 1), jump.clamp_min(0.60), jump)
  position = ((q >= q_min - 1e-6) & (q <= q_max + 1e-6)).all(-1)
  continuity = ((q - previous_q).abs() <= jump).all(-1)
  elbow_ok = (elbow.reshape(-1, 2, 2).square().sum(-1) > 1e-8).all(-1)
  return position & continuity & elbow_ok & torch.isfinite(elbow).all(-1)


class StudentRunner:
  """A single lane with a measured seed and authoritative executed receipts."""

  def __init__(
    self,
    policy,
    executor,
    measured_elbow,
    initial_feedback,
    *,
    projection: "IKProjectionGuard | RawIKEvents | None" = None,
  ):
    self.policy = policy
    self.executor = executor
    self.measured_elbow = measured_elbow
    self.projection = projection
    self.raw_history = getattr(projection, "raw_history", False)
    self.current_input = None
    self.inputs = ObservationHistory(initial_feedback)
    self.q = _feedback_parts(initial_feedback)[0].astype(np.float64)
    self.v = np.zeros(N, dtype=np.float64)
    self.a = np.zeros_like(self.v)
    self.history = self._seed(self.q)
    self.last_accepted_stamp = None
    self.last_accepted_arrival = None
    self.sequence = 0

  def _seed(self, q):
    q32 = np.asarray(q, dtype=np.float32)
    angle = self.measured_elbow(q32)
    return IKHistory.reset(torch.from_numpy(q32)[None], torch.from_numpy(angle)[None])

  def prepare(self, now, feedback, events, *, feedback_stamp_ns=None):
    frame = self.inputs.advance(
      now, feedback, events, feedback_stamp_ns=feedback_stamp_ns
    )
    accepted_timeout = (
      self.last_accepted_arrival is not None
      and now - self.last_accepted_arrival > TIMEOUT_NS
    )
    if frame.feedback_fresh and (frame.reseed or accepted_timeout):
      self.history = self._seed(frame.state_q[-1])
      self.last_accepted_stamp = None
      self.last_accepted_arrival = None
      frame = replace(frame, reseed=True)
    event = frame.event
    dt = (
      (event.stamp_ns - self.last_accepted_stamp) / 1e9
      if event is not None and self.last_accepted_stamp is not None
      else DT
    )
    obs = frame.pack(self.q, self.v, self.a, self.history, dt)
    if self.raw_history:
      self.current_input = obs[0].numpy()
    return frame, obs, dt

  def execute(self, now, frame, raw, action, accepted):
    event = frame.event
    accepted = bool(accepted and event is not None and np.isfinite(action).all())
    if accepted:
      self.last_accepted_stamp = event.stamp_ns
      self.last_accepted_arrival = event.available_ns
    age = (
      None if self.last_accepted_arrival is None else now - self.last_accepted_arrival
    )
    risk = (
      not frame.feedback_fresh
      or event is not None
      and not accepted
      or frame.guard_reason in ("target_jump", "all_hands_missing", "malformed_target")
      or age is None
      or age > GAP_NS
      or not np.isfinite(action).all()
    )
    if risk:
      mode = "braking" if np.any(np.abs(self.v) > 1e-9) else "hold"
      selected = -self.v / DT if mode == "braking" else np.zeros_like(self.v)
    else:
      mode, selected = "tracking", action
    receipt = self.executor.integrate(
      selected, self.q, self.v, now, sequence=self.sequence + 1
    )
    self.q, self.v, self.a = receipt.position, receipt.velocity, receipt.acceleration
    self.sequence = receipt.sequence
    return StudentStep(
      receipt,
      mode,
      frame,
      accepted,
      raw,
      selected,
      constraint_flags=getattr(self.executor, "last_constraint_flags", None),
    )

  def commit_step(
    self, now, frame, raw, dt, admitted, *, projected=None, decision=None
  ):
    """Apply the host-selected action and advance only accepted IK history."""
    failed = self.raw_history and not all(np.isfinite(x).all() for x in raw)
    # A nonfinite auxiliary prediction also invalidates a finite action.
    action = np.full_like(raw[0], np.nan) if failed else raw[0]
    step = self.execute(now, frame, raw, action, bool(admitted) and not failed)
    candidate = raw[1] if self.raw_history or projected is None else projected
    used = None
    if self.raw_history or projected is not None:
      used = candidate if step.ik_admitted else self.history.q[0, -1].numpy()
    self.history = self.history.advance(
      torch.from_numpy(candidate)[None],
      torch.from_numpy(raw[2])[None],
      torch.tensor([step.ik_admitted]),
      torch.tensor([[dt]]),
    )
    return replace(
      step,
      observation=self.current_input,
      nonfinite_output=failed,
      projected_ik=None if self.raw_history else projected,
      used_ik=used.copy() if used is not None else None,
      projection_decision=None if self.raw_history else decision,
    )


@dataclass(frozen=True)
class StudentStep:
  receipt: "ExecutionReceipt"
  mode: str
  frame: InputFrame
  ik_admitted: bool
  raw: tuple[np.ndarray, ...]
  selected_acceleration: np.ndarray
  projected_ik: np.ndarray | None = None
  used_ik: np.ndarray | None = None
  projection_decision: int | None = None
  constraint_flags: np.ndarray | None = None
  observation: np.ndarray | None = None
  nonfinite_output: bool = False


@torch.inference_mode()
def step_students(runners, now, feedback, events):
  """Evaluate one batched decision with separate physical/native state per lane."""
  if not runners:
    return []
  policy = runners[0].policy
  if any(runner.policy is not policy for runner in runners):
    raise ValueError("A batch must use one shared Unified Policy instance")
  prepared = [
    runner.prepare(now, state, arrivals)
    for runner, state, arrivals in zip(runners, feedback, events, strict=True)
  ]
  device = next(policy.parameters()).device
  obs = torch.cat([entry[1] for entry in prepared]).to(device)
  q, elbow = policy.predict_ik(obs)
  previous = torch.cat([runner.history.q[:, -1] for runner in runners]).to(device)
  dt = torch.tensor([entry[2] for entry in prepared], device=device)
  initializing = torch.cat([runner.history.initializing for runner in runners]).to(
    device
  )
  incoming = torch.tensor(
    [entry[0].event is not None for entry in prepared], device=device
  )
  projection = runners[0].projection
  if any(runner.projection is not projection for runner in runners):
    raise ValueError("A Student batch must use one IK admission profile")
  bounds = (policy.q_min, policy.q_max, policy.v_max)
  if projection is None:
    projected, decisions = q, None
    admitted = incoming & candidate_admissible(
      q,
      elbow,
      previous,
      *bounds,
      dt,
      initializing=initializing,
    )
  else:
    result = projection.assess(
      q,
      elbow,
      previous,
      *bounds,
      dt,
      initializing=initializing,
      incoming=incoming,
    )
    projected, admitted = result.projected, result.admitted
    decisions = result.reason.cpu().numpy()
  output = policy.from_ik(obs, projected, elbow, admitted=admitted)
  arrays = tuple(value.cpu().numpy() for value in output)
  if decisions is not None:
    arrays = (arrays[0], q.cpu().numpy(), *arrays[2:])
  projected_axes = projected.cpu().numpy() if decisions is not None else None
  admitted = admitted.cpu().numpy()
  results = []
  for i, (runner, (frame, _, dt)) in enumerate(zip(runners, prepared, strict=True)):
    raw = tuple(value[i] for value in arrays)
    results.append(
      runner.commit_step(
        now,
        frame,
        raw,
        dt,
        admitted[i],
        projected=projected_axes[i] if projected_axes is not None else None,
        decision=int(decisions[i]) if decisions is not None else None,
      )
    )
  return results
