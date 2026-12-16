"""Timed single-graph control. All persistent state is explicit in the host."""

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Generic, NamedTuple, TypeVar

import torch
from torch import nn

from ..export import STAT_KEYS, load_policy
from ..model import UnifiedPolicy
from ..observation import DT, JOINT_NAMES, OBS_DIM
from .geometry import WristGeometry
from .reference import STATE_DIM, StreamingReference
from .response import AxisResponse, MotionResidual
from .window import CLOCK_DIM

CONTRACT = "mz2603_timed_25_15_v2"
INPUT_DIM = OBS_DIM + CLOCK_DIM + STATE_DIM
OUTPUTS = (
  "acceleration",
  "ik",
  "elbow",
  "q_ref",
  "v_ref",
  "probability",
  "next_reference",
  "ready",
)


@dataclass(frozen=True)
class Config:
  reference: str = "hybrid"
  increment: bool = True
  geometry: bool = True
  correction_gain: float = 1.0
  prior_weight: float = 0.55
  damping: float = 0.013
  delta_gain: float = 1.0
  reference_gain: float = 1.0
  response: float = 0.0
  direct_response: bool = False
  splice_only: bool = False
  motion: bool = False

  def __post_init__(self):
    if not 0 <= self.response <= 1 or (self.direct_response and self.response != 1):
      raise ValueError("Invalid control mixing weight")
    if self.motion and not self.direct_response:
      raise ValueError("Motion supervision requires a shared action head")
    if self.damping <= 0:
      raise ValueError("Geometry requires positive damping")


T = TypeVar("T")


class Output(NamedTuple, Generic[T]):
  acceleration: T
  ik: T
  elbow: T
  q_ref: T
  v_ref: T
  probability: T
  next_reference: T
  ready: T


def residual_net(features, hidden, width):
  head = nn.Linear(hidden, width)
  nn.init.zeros_(head.weight)
  nn.init.zeros_(head.bias)
  return nn.Sequential(
    nn.Linear(features, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(), head
  )


def timestamps(clock):
  return clock[:, :24].reshape(-1, 8, 3)


def temporal_features(obs, clock, ik, scale):
  # Absolute timestamps are not fed through float32. All intervals are in ticks.
  slots = timestamps(clock)
  motion = obs[:, :160].reshape(-1, 8, 20)
  poses = motion[:, :, :18]
  raw = clock[:, 24:].reshape(-1, 6, 22)
  packet_mask = raw[:, :, 20:21] >= 0
  offset = torch.where(packet_mask, (raw[:, :, :18] - poses[:, 7:8]) * 20, 0.0).clamp(
    -4, 4
  )
  packet = torch.cat((offset, raw[:, :, 18:20], raw[:, :, 20:].clamp(-1, 10) / 5), 2)
  knots = torch.cat((obs[:, 354:466].reshape(-1, 7, 16), ik[:, None]), 1)
  diff = (knots[:, 1:] - knots[:, :-1]) / (DT * scale)
  return torch.cat(
    (
      slots.clamp(-1, 12).flatten(1) / 5,
      packet.flatten(1),
      diff.clamp(-10, 10).flatten(1),
      ((poses[:, 7] - poses[:, 6]) * 50).clamp(-5, 5),
      ((poses[:, 7] - obs[:, 288:306]) * 10).clamp(-5, 5),
    ),
    1,
  )


class TimedPolicy(nn.Module):
  """One network call per 5 ms. The only external action is 16 absolute accelerations."""

  def __init__(self, base, config):
    super().__init__()
    self.base = base
    self.config = config
    if config.reference not in ("time", "spline", "hybrid"):
      raise ValueError("Unknown reference method")
    self.preview = StreamingReference()
    self.geometry = WristGeometry()
    self.axis = AxisResponse() if config.response > 0 else None
    self.motion = MotionResidual() if config.motion else None
    self.delta = residual_net(95 + 54 + 16, 256, 20)
    # 24 slot + 132 raw + 112 joint increments + 36 task delta.
    self.refinement = residual_net(304 + 64 + 64, 256, 192)
    self.register_buffer("step_scale", torch.tensor([0.0015, 0.0015] + [0.008] * 14))

  def kinematics(self, obs):
    b = self.base
    raw, e = b.predict_ik(obs)
    previous = obs[:, 450:466]
    if self.config.increment:
      target = b._targets(obs)
      curr = obs[:, 140:158]
      motion = (curr - obs[:, 120:138]) * 80
      measured = (curr - obs[:, 288:306]) * 15
      pose, rot = self.geometry(previous)
      prev_fk = torch.cat(
        (pose, rot.transpose(-1, -2)[:, :, :2].flatten(-2)), 2
      ).flatten(1)
      residual = (curr - prev_fk) * 80
      delta = raw - previous
      features = torch.cat(
        (
          target[:, -1],
          b._q(previous),
          obs[:, 473:477],
          obs[:, 477:479] / b.v_scale[:2],
          obs[:, 479:481] / DT,
          obs[:, 481:482],
          b._q(obs[:, 208:224]),
          b._v(obs[:, 272:288]),
          (obs[:, 288:306] - b.pose_mean) / b.pose_scale,
          motion,
          measured,
          residual,
          delta / self.step_scale,
        ),
        1,
      )
      correction = self.config.delta_gain * self.delta(features.clamp(-8, 8))
      init = obs[:, 481:482] > 0
      # Use a bounded residual around the pretrained absolute proposal. The
      # absolute term also makes long-held targets contract back to a prior.
      proposal = (
        previous
        + self.config.prior_weight * delta
        + self.step_scale * correction[:, :16]
      )
      raw = torch.where(init, raw, proposal)
      e = torch.where(init, e, e + 0.01 * correction[:, 16:])
    if self.config.geometry:
      corrected = self.geometry.correct(
        raw, curr_pose(obs), b.q_min, b.q_max, self.config.damping
      )
      raw = raw + self.config.correction_gain * (corrected - raw)
    if self.config.increment or self.config.geometry:
      raw = torch.maximum(torch.minimum(raw, b.q_max), b.q_min)
    return b.current_node(obs, raw, e)

  def reference(self, obs, clock, prev, ik, e, accepted):
    b = self.base
    age = timestamps(clock)[:, :, 0]
    use = torch.cat((obs[:, 466:473], accepted), dim=1) > 0
    age = torch.where(use, age, -1.0)
    knots = torch.cat((obs[:, 354:466].reshape(-1, 7, 16), ik[:, None]), 1)
    curve = self.preview(age, knots, prev, obs[:, 306:322], obs[:, 322:338])
    valid = curve[:, :4, 32:33].expand(-1, -1, 16)
    ready = valid[:, 1]
    q = torch.where(valid > 0, curve[:, :4, :16], ik[:, None, :])
    v = torch.where(valid > 0, curve[:, :4, 16:32], 0.0)
    prob = valid
    if self.config.reference != "spline":
      features = temporal_features(obs, clock, ik, b.v_scale)
      if self.config.reference == "time":
        q, v, logits = b.predict_reference(obs, ik, e, accepted)
      else:
        logits = (valid * 2 - 1) * 6
      z = torch.cat(
        (
          features,
          ((q - ik[:, None]) / (0.02 * b.v_scale)).flatten(1),
          (v / b.v_scale).flatten(1),
        ),
        1,
      )
      delta = self.config.reference_gain * self.refinement(z.clamp(-10, 10)).reshape(
        -1, 3, 4, 16
      )
      if self.config.splice_only:
        # A carried curve has already been corrected on the arrival tick.
        # Never add the same correction again during an empty control slot.
        arrived = (age[:, -1] >= 0) & (age[:, -1] < 3) & ((age >= 0).sum(1) >= 2)
        delta = torch.where(
          arrived[:, None, None, None] & (valid[:, None] > 0), delta, 0.0
        )
      # Position and tangent at the same knot parameterize adjacent Hermite
      # pieces. The issued boundary comes from our previous graph output.
      q = q + 0.012 * b.v_scale * delta[:, 0]
      v = v + 0.4 * b.v_scale * delta[:, 1]
      prob = torch.sigmoid(logits + delta[:, 2])
      if self.config.reference == "hybrid":
        # Reuse only our committed corrected boundary at the next splice.
        q = torch.cat((curve[:, :1, :16], q[:, 1:]), 1)
        v = torch.cat((curve[:, :1, 16:32], v[:, 1:]), 1)
        prob = torch.where(valid > 0, prob, 0.0)
        corrected = torch.cat((q, v, valid[:, :, :1]), dim=-1)
        curve = torch.cat((corrected, curve[:, 4:]), 1)
      else:
        ready = torch.ones_like(ready)
    return q, v, prob, curve[:, 1:], ready

  def after_ik(self, obs, clock, prev, ik, e, accepted):
    q, v, prob, next_state, ready = self.reference(obs, clock, prev, ik, e, accepted)
    if self.config.direct_response and self.axis is not None:
      a = self.axis(obs, q, v, prob, self.base.v_max)
      if self.motion is not None:
        a = self.motion(a, v, prob, self.axis.maximum)
    else:
      a = self.base.predict_control(obs, ik, e, q, v, prob)
      if self.axis is not None:
        shared = self.axis(obs, q, v, prob, self.base.v_max)
        a = a + (shared - a) * self.config.response
    return Output(a, ik, e, q, v, prob, next_state.flatten(1), ready)

  def forward(self, observation):
    obs = observation[:, :OBS_DIM]
    clock = observation[:, OBS_DIM : OBS_DIM + CLOCK_DIM]
    previous = observation[:, -STATE_DIM:].reshape(-1, 5, 33)
    return self.after_ik(obs, clock, previous, *self.kinematics(obs))


def curr_pose(obs):
  return obs[:, 140:158].reshape(-1, 2, 9)


def create(parent, config=None):
  if config is None:
    config = Config()
  return TimedPolicy(load_policy(Path(parent), test_only=False), config)


def save(model, path, **audit):
  torch.save(
    dict(
      contract=CONTRACT,
      configuration=asdict(model.config),
      policy=model.state_dict(),
      names=JOINT_NAMES,
      **audit,
    ),
    path,
  )


def load(path, device="cpu"):
  ckpt = torch.load(path, map_location="cpu", weights_only=True)
  if ckpt["contract"] != CONTRACT or tuple(ckpt["names"]) != JOINT_NAMES:
    raise ValueError("Mismatched time or joint order")
  state = ckpt["policy"]
  base = UnifiedPolicy(**{k: state["base." + k] for k in STAT_KEYS})
  model = TimedPolicy(base, Config(**ckpt["configuration"]))
  model.load_state_dict(state, strict=True)
  return model.eval().to(device)
