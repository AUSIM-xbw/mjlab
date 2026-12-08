"""Three trainable Residual MLPs; no native controller in the forward graph."""

from typing import NamedTuple

import torch
from torch import nn

from .observation import DT, N, REF_NODES, SLICES as S

KIN_DIM = 95
REF_DIM = 300
CONTROL_DIM = 918
WIDTH = 512
PARAMETER_COUNT = 3_942_628


class PolicyOutput(NamedTuple):
  acceleration: torch.Tensor  # [B,16], absolute rad/s²
  ik_position: torch.Tensor  # [B,16], rad, candidate
  elbow: torch.Tensor  # [B,4], left sin/cos, right sin/cos
  reference_position: torch.Tensor  # [B,4,16], rad
  reference_velocity: torch.Tensor  # [B,4,16], rad/s
  reference_logits: torch.Tensor  # [B,4,16], before sigmoid


class ResidualBlock(nn.Module):
  def __init__(self, width):
    super().__init__()
    self.first = nn.Linear(width, width)
    self.second = nn.Linear(width, width)
    self.relu = nn.ReLU()

  def forward(self, x):
    return self.relu(x + self.second(self.relu(self.first(x))))


def network(input_dim, output_dim, width):
  return nn.Sequential(
    nn.Linear(input_dim, width), nn.ReLU(),
    ResidualBlock(width), ResidualBlock(width),
    nn.Linear(width, output_dim),
  )


def continuous_reference(parameters, q_mean, q_scale, v_scale):
  """Decode [B,16,8] into four C1-connected position and velocity knots.

  Per axis: normalized q0, v0, then (c,d) for each of three segments.
  S(s) = q + DT*v*s + DT*v_scale*(c*s² + d*s³), 0 <= s <= 1.
  Scale the coefficients by DT*v_scale before interpreting them as position
  coefficients; this avoids differentiating arbitrary radian outputs by 5 ms.
  """
  p = parameters.reshape(-1, N, 8)
  q = p[..., 0] * q_scale + q_mean
  v = p[..., 1] * v_scale
  qs, vs = [q], [v]
  for segment in range(3):
    c = p[..., 2 + 2 * segment] * v_scale
    d = p[..., 3 + 2 * segment] * v_scale
    q = q + DT * (v + c + d)
    v = v + 2 * c + 3 * d
    qs.append(q)
    vs.append(v)
  return torch.stack(qs, dim=1), torch.stack(vs, dim=1)


class UnifiedPolicy(nn.Module):
  """Static [B,482] -> PolicyOutput.

  Statistics and effective control bounds are explicit buffers in physical
  units, supplied by the caller from Train and the validated Teacher assets.
  No old policy normalization or limits are loaded implicitly.
  """
  def __init__(
    self, *, pose_mean, pose_scale, q_mean, q_scale, v_scale, a_scale,
    q_min, q_max, v_max, width=WIDTH,
  ):
    super().__init__()
    for name, value, size in (
      ("pose_mean", pose_mean, 18), ("pose_scale", pose_scale, 18),
      ("q_mean", q_mean, N), ("q_scale", q_scale, N),
      ("v_scale", v_scale, N), ("a_scale", a_scale, N),
      ("q_min", q_min, N), ("q_max", q_max, N), ("v_max", v_max, N),
    ):
      value = torch.as_tensor(value, dtype=torch.float32).detach().clone()
      if value.shape != (size,) or not bool(torch.isfinite(value).all()):
        raise ValueError(f"Invalid {name}: expected {size} finite values")
      if (name.endswith("_scale") or name == "v_max") and not bool((value > 0).all()):
        raise ValueError(f"{name} must be positive")
      self.register_buffer(name, value)
    if not bool((self.q_min < self.q_max).all()):
      raise ValueError("Effective position bounds must be ordered")
    self.kinematic = network(KIN_DIM, 20, width)
    self.reference = network(REF_DIM, 192, width)
    self.control = network(CONTROL_DIM, N, width)

  def _q(self, x):
    return (x - self.q_mean) / self.q_scale

  def _v(self, x):
    return x / self.v_scale

  def _targets(self, obs):
    frames = obs[:, S["targets"]].reshape(-1, 8, 20)
    # Missing hand anchors are physical poses, not zeroed placeholders.
    return torch.cat((
      (frames[..., :18] - self.pose_mean) / self.pose_scale,
      frames[..., 18:20],
    ), dim=-1)

  def _normalized_obs(self, obs):
    return torch.cat((
      self._targets(obs).flatten(1),
      self._q(obs[:, S["state_q"]].reshape(-1, 4, N)).flatten(1),
      self._v(obs[:, S["state_v"]].reshape(-1, 4, N)).flatten(1),
      (obs[:, S["state_fk"]] - self.pose_mean) / self.pose_scale,
      self._q(obs[:, S["command_q"]]),
      self._v(obs[:, S["command_v"]]),
      obs[:, S["previous_a"]] / self.a_scale,
      self._q(obs[:, S["ik_q"]].reshape(-1, 7, N)).flatten(1),
      obs[:, S["ik_valid"]], obs[:, S["elbow"]],
      obs[:, S["waist_v"]] / self.v_scale[:2],
      obs[:, S["ik_dt"]] / DT, obs[:, S["initializing"]],
    ), dim=-1)

  def predict_ik(self, obs):
    """Single current target and last accepted Markov state, 95 features."""
    z = torch.cat((
      self._targets(obs)[:, -1],
      self._q(obs[:, S["ik_q"]].reshape(-1, 7, N)[:, -1]),
      obs[:, S["elbow"]],
      obs[:, S["waist_v"]] / self.v_scale[:2],
      obs[:, S["ik_dt"]] / DT, obs[:, S["initializing"]],
      self._q(obs[:, S["state_q"]].reshape(-1, 4, N)[:, -1]),
      self._v(obs[:, S["state_v"]].reshape(-1, 4, N)[:, -1]),
      (obs[:, S["state_fk"]] - self.pose_mean) / self.pose_scale,
    ), dim=-1)
    y = self.kinematic(z)
    return y[:, :N] * self.q_scale + self.q_mean, y[:, N:]

  def current_node(self, obs, ik, elbow, admitted=None):
    """Candidate for an available one/both-hand event; otherwise hold history.

    The caller must perform independent safety/admission and timeout checks
    before execution. This tensor gate is not a safety controller.
    """
    valid = obs[:, S["targets"]].reshape(-1, 8, 20)[:, -1, 18:20]
    present = (valid[:, :1] + valid[:, 1:2]) > 0
    if admitted is not None:
      present = present & admitted.reshape(-1, 1).bool()
    last_q = obs[:, S["ik_q"]].reshape(-1, 7, N)[:, -1]
    return (
      torch.where(present, ik, last_q),
      torch.where(present, elbow, obs[:, S["elbow"]]),
      present.to(obs.dtype),
    )

  def predict_reference(self, obs, ik, elbow, valid):
    """Trainable reference module; no Teacher or online spline fitting."""
    q_hist = self._q(obs[:, S["ik_q"]].reshape(-1, 7, N))
    z = torch.cat((
      self._targets(obs).flatten(1),
      q_hist.flatten(1), self._q(ik),
      obs[:, S["ik_valid"]], valid,
      elbow,
    ), dim=-1)
    y = self.reference(z)
    q, v = continuous_reference(y[:, :128], self.q_mean, self.q_scale, self.v_scale)
    return q, v, y[:, 128:].reshape(-1, REF_NODES, N)

  def control_features(self, obs, ik, elbow, q_ref, v_ref, probability):
    """All derived errors/limits rebuilt on every call, including perturbations."""
    q = obs[:, S["command_q"]]
    v = obs[:, S["command_v"]]
    measured_q = obs[:, S["state_q"]].reshape(-1, 4, N)[:, -1]
    measured_v = obs[:, S["state_v"]].reshape(-1, 4, N)[:, -1]
    return torch.cat((
      self._normalized_obs(obs), self._q(ik), elbow,
      self._q(q_ref).flatten(1), self._v(v_ref).flatten(1),
      probability.flatten(1),
      ((q_ref - q[:, None]) / self.q_scale).flatten(1),
      ((v_ref - v[:, None]) / self.v_scale).flatten(1),
      (q - measured_q) / self.q_scale, (v - measured_v) / self.v_scale,
      (self.q_max - q) / self.q_scale, (q - self.q_min) / self.q_scale,
      (self.v_max - v) / self.v_scale, (v + self.v_max) / self.v_scale,
    ), dim=-1)

  def predict_control(self, obs, ik, elbow, q_ref, v_ref, probability):
    return self.control(
      self.control_features(obs, ik, elbow, q_ref, v_ref, probability)
    ) * self.a_scale

  def from_ik(self, obs, ik, elbow, *, admitted=None):
    """Continue after a Student-owned admission decision without recomputing IK.

    The normal fixed-shape graph assumes the event is admissible if present.
    A scheduler may call this method with its own admission mask on a rejected
    candidate. It must still enforce safety before sending any acceleration.
    """
    node, angle, valid = self.current_node(obs, ik, elbow, admitted)
    q_ref, v_ref, logits = self.predict_reference(obs, node, angle, valid)
    action = self.predict_control(obs, node, angle, q_ref, v_ref, logits.sigmoid())
    return PolicyOutput(action, ik, elbow, q_ref, v_ref, logits)

  def forward(self, obs):
    # Shape contract is checked by pack_observation or the export/runtime wrapper.
    return self.from_ik(obs, *self.predict_ik(obs))
