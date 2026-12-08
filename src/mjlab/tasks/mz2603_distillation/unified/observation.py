"""Physical-unit observation layout and explicit autoregressive IK state.

The caller owns clocks, admission, target completion and feedback freshness.
There is no playback cursor, hidden neural state or Teacher dependency here.
All temporal arrays are oldest first. Only the latest accepted IK is carried
into empty slots; validity distinguishes real updates from carried values.
"""

from dataclasses import dataclass

import torch

N = 16
DT = 0.005
TICKS_NS = 5_000_000
TARGET_FRAMES = 8
FEEDBACK_FRAMES = 4
IK_FRAMES = 7
REF_NODES = 4
OBS_DIM = 482
JOINT_NAMES = (
  "Waist1_Joint", "Waist2_Joint",
  *(f"Larm{i}_Joint" for i in range(1, 8)),
  *(f"Rarm{i}_Joint" for i in range(1, 8)),
)
# Each target frame: [left xyz/rotation6d, right xyz/rotation6d, raw valid L/R].
# Rotation6d = first two columns of the rotation matrix, column-major.
SLICES = {
  "targets": slice(0, 160),
  "state_q": slice(160, 224),
  "state_v": slice(224, 288),
  "state_fk": slice(288, 306),
  "command_q": slice(306, 322),
  "command_v": slice(322, 338),
  "previous_a": slice(338, 354),
  "ik_q": slice(354, 466),
  "ik_valid": slice(466, 473),
  "elbow": slice(473, 477),
  "waist_v": slice(477, 479),
  "ik_dt": slice(479, 481),
  "initializing": slice(481, 482),
}


@dataclass(frozen=True)
class IKHistory:
  q: torch.Tensor  # [B,7,16]; held values in non-admitted slots
  valid: torch.Tensor  # [B,7]; true only for actual admitted predictions
  elbow: torch.Tensor  # [B,4]; last accepted sin/cos
  waist_v: torch.Tensor  # [B,2]; last accepted IK velocity, not body velocity
  previous_dt: torch.Tensor  # [B,1]; seconds between accepted events
  initializing: torch.Tensor  # [B,1]; true until first accepted event after reset

  @classmethod
  def reset(cls, measured_q, measured_elbow):
    """Seed with actual feedback and caller-computed arm-angle representation."""
    b = measured_q.shape[0]
    if measured_q.shape != (b, N) or measured_elbow.shape != (b, 4):
      raise ValueError("Expected [B,16] q and [B,4] elbow at reset")
    return cls(
      measured_q[:, None, :].expand(-1, IK_FRAMES, -1).clone(),
      torch.zeros((b, IK_FRAMES), dtype=torch.bool, device=measured_q.device),
      measured_elbow,
      measured_q.new_zeros((b, 2)),
      measured_q.new_full((b, 1), DT),
      torch.ones((b, 1), dtype=torch.bool, device=measured_q.device),
    )

  def advance(self, q, elbow, accepted, elapsed, *, active=None, check=True):
    """One 5 ms slot. elapsed is time since last accepted event, in seconds.

    Admission is a Student-owned deterministic decision, not a Teacher label.
    Rejected predictions do not advance the waist or elbow state. Padding
    lanes do not advance at all. No in-place writes; gradients span chunks.
    """
    b = self.q.shape[0]
    if active is None:
      active = torch.ones(b, dtype=torch.bool, device=q.device)
    if q.shape != (b, N) or elbow.shape != (b, 4):
      raise ValueError("Unexpected IK prediction shape")
    accepted = accepted.reshape(b).bool() & active.reshape(b).bool()
    mask = accepted[:, None]
    active = active.reshape(b).bool()
    elapsed = elapsed.reshape(b, 1)
    # Do not divide by a padding/invalid interval, nor evaluate a masked NaN.
    if check and bool((mask & (~torch.isfinite(elapsed) | (elapsed <= 0))).any()):
      raise ValueError("Accepted IK events require a positive finite elapsed time")
    if check and bool((mask & (~torch.isfinite(q).all(-1, keepdim=True) |
                     ~torch.isfinite(elbow).all(-1, keepdim=True))).any()):
      raise ValueError("Accepted IK event is nonfinite")
    next_q = torch.where(mask, q, self.q[:, -1])
    next_elbow = torch.where(mask, elbow, self.elbow)
    safe_dt = torch.where(mask, elapsed, self.previous_dt)
    velocity = (next_q[:, :2] - self.q[:, -1, :2]) / safe_dt
    # Initial seed is not a prior accepted IK event.
    velocity = torch.where(self.initializing, torch.zeros_like(velocity), velocity)
    q_hist = torch.cat((self.q[:, 1:], next_q[:, None]), dim=1)
    valid_hist = torch.cat((self.valid[:, 1:], mask), dim=1)
    return IKHistory(
      torch.where(active[:, None, None], q_hist, self.q),
      torch.where(active[:, None], valid_hist, self.valid),
      next_elbow,
      torch.where(mask, velocity, self.waist_v),
      safe_dt,
      self.initializing & ~mask,
    )

  def detach(self):
    return IKHistory(*(x.detach() for x in (
      self.q, self.valid, self.elbow, self.waist_v,
      self.previous_dt, self.initializing,
    )))


def pack_observation(
  targets, state_q, state_v, state_fk, command_q, command_v, previous_a,
  history: IKHistory, current_dt,
):
  """Build [B,482] from finite physical-unit arrays.

  targets: [B,8,20], completed pose values + original validity bits. For a
  missing event the scheduler uses held values and zero raw-valid bits.
  state_q/v: [B,4,16]. state_fk: [B,18]. current_dt: [B,1] seconds.
  No source timestamps are converted into learned features.
  """
  b = command_q.shape[0]
  expected = (
    (targets, (b, 8, 20)), (state_q, (b, 4, N)),
    (state_v, (b, 4, N)), (state_fk, (b, 18)),
    (command_q, (b, N)), (command_v, (b, N)), (previous_a, (b, N)),
    (history.q, (b, 7, N)), (history.valid, (b, 7)),
    (history.elbow, (b, 4)), (history.waist_v, (b, 2)),
    (current_dt, (b, 1)), (history.previous_dt, (b, 1)),
    (history.initializing, (b, 1)),
  )
  if any(x.shape != shape for x, shape in expected):
    raise ValueError("Observation field shape differs from the frozen contract")
  result = torch.cat(
    tuple(x.reshape(b, -1).to(dtype=command_q.dtype) for x, _ in expected),
    dim=-1,
  )
  if not bool(torch.isfinite(result).all()):
    raise ValueError("Missing/stale inputs must be resolved by the scheduler")
  return result


def history_from_observation(obs):
  """Recover the explicit state at the beginning of a training chunk."""
  s = SLICES
  return IKHistory(
    obs[:, s["ik_q"]].reshape(-1, IK_FRAMES, N),
    obs[:, s["ik_valid"]].bool(),
    obs[:, s["elbow"]],
    obs[:, s["waist_v"]],
    obs[:, s["ik_dt"]][:, 1:2],
    obs[:, s["initializing"]].bool(),
  )


def replace_history(obs, history):
  """Functional update for BPTT; retain the current elapsed interval."""
  current_dt = obs[:, SLICES["ik_dt"]][:, :1]
  return torch.cat((
    obs[:, :SLICES["ik_q"].start],
    history.q.flatten(1), history.valid.to(obs.dtype),
    history.elbow, history.waist_v, current_dt, history.previous_dt,
    history.initializing.to(obs.dtype),
  ), dim=-1)


def replace_command(obs, q, v, a):
  """Replace integration state, leaving recorded exogenous feedback unchanged."""
  return torch.cat((
    obs[:, :SLICES["command_q"].start], q, v, a,
    obs[:, SLICES["previous_a"].stop:],
  ), dim=-1)
