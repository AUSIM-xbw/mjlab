"""Training-only analytic version of the 5 ms R3 constrained command integral."""

from pathlib import Path

import torch
import yaml
from torch import nn

from ...detachment import DetachmentRule
from ..observation import DT, JOINT_NAMES


class ConstrainedStep(nn.Module):
  """The monotone discrete stopping inequalities are piecewise linear in v_next.

  The host continues to use the frozen double-precision native executable. A
  training window with an infeasible state is marked invalid, never clamped
  directly to a position boundary.
  """

  amax: torch.Tensor
  vmax: torch.Tensor
  lower: torch.Tensor
  upper: torch.Tensor

  def __init__(self, controller=None):
    super().__init__()
    path = controller or (
      Path(__file__).resolve().parents[6]
      / "configs/mz2603_teacher_20261208/controller.yaml"
    )
    params = yaml.safe_load(Path(path).read_text())["/**"]["ros__parameters"][
      "trajectory_mpc"
    ]
    limits = DetachmentRule.from_config()
    a = [
      params["common"]["joints"][j] | params["teleop"].get("joints", {}).get(j, {})
      for j in JOINT_NAMES
    ]
    for name, value in (
      ("amax", [r["max_acceleration"] for r in a]),
      ("vmax", [r["max_velocity"] for r in a]),
      ("lower", limits.lower),
      ("upper", limits.upper),
    ):
      self.register_buffer(name, torch.as_tensor(value, dtype=torch.float64))

  def face(self, headroom, v):
    # At k full braking intervals the next-speed bound is k*A*h and the
    # required distance including the first half-step is A*h²*k*(k+1)/2.
    gap = headroom + 1.0e-10 - 0.5 * DT * v
    k = torch.floor(
      torch.sqrt(0.25 + gap.clamp_min(0) * (2 / (DT * DT)) / self.amax) - 0.5
    )
    allowed = torch.where(
      gap >= 0, gap / (DT * (k + 1)) + 0.5 * k * self.amax * DT, 2 * gap / DT
    )
    return (allowed - v) / DT

  def forward(self, q, v, raw):
    q = q.double()
    v = v.double()
    raw = raw.double()
    lo = torch.maximum(-self.amax, (-self.vmax - v) / DT)
    hi = torch.minimum(self.amax, (self.vmax - v) / DT)
    upper = self.face(self.upper - q, v)
    lower = -self.face(q - self.lower, -v)
    # Native binary search moves active faces inward by 1e-7, stopping at
    # the other bound if the safe interval is narrower.
    a_min = torch.where(lower > lo, torch.minimum(hi, lower + 1.0e-7), lo)
    a_max = torch.where(upper < hi, torch.maximum(a_min, upper - 1.0e-7), hi)
    applied = torch.minimum(a_max, torch.maximum(a_min, raw))
    below = lower > hi + 1.0e-10
    above = upper < lo - 1.0e-10
    applied = torch.where(below, hi, torch.where(above, lo, applied))
    next_v = v + DT * applied
    next_q = q + DT * v + 0.5 * DT * DT * applied
    peak = torch.where(
      v * next_v < 0, q - 0.5 * v * v / torch.where(applied != 0, applied, 1.0), q
    )
    ok = (lo <= hi) & (q >= self.lower - 0.030) & (q <= self.upper + 0.030)
    recover_low = (
      (hi >= -self.face(q - self.lower + 0.030, -v))
      & (hi <= upper)
      & (peak >= self.lower - 0.030 - 1e-10)
      & (peak <= self.upper + 1e-10)
    )
    recover_high = (
      (lo <= self.face(self.upper + 0.030 - q, v))
      & (lo >= lower)
      & (peak <= self.upper + 0.030 + 1e-10)
      & (peak >= self.lower - 1e-10)
    )
    ok = ok & (~below | recover_low) & (~above | recover_high)
    return next_q, next_v, applied, ok
