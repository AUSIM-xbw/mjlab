"""Training-only differentiable version of the normal tracking integral."""

from pathlib import Path

import torch
import yaml
from torch import nn

from .commands import CONTROL_NS, JOINT_NAMES


class DifferentiableExecutor(nn.Module):
  a_max: torch.Tensor
  v_max: torch.Tensor

  def __init__(self, controller_config: Path):
    super().__init__()
    params = yaml.safe_load(Path(controller_config).read_text())["/**"][
      "ros__parameters"
    ]
    mpc = params["trajectory_mpc"]
    common, teleop = mpc["common"]["joints"], mpc["teleop"].get("joints", {})
    limits = [common[name] | teleop.get(name, {}) for name in JOINT_NAMES]
    if any(item["stopping_distance_enabled"] for item in limits):
      raise ValueError(
        "Training integral requires the frozen stopping-distance-disabled profile"
      )
    self.register_buffer("a_max", torch.tensor([x["max_acceleration"] for x in limits]))
    self.register_buffer("v_max", torch.tensor([x["max_velocity"] for x in limits]))

  def forward(self, q, v, action, dt=CONTROL_NS / 1e9):
    lower = torch.maximum(-self.a_max, (-self.v_max - v) / dt)
    upper = torch.minimum(self.a_max, (self.v_max - v) / dt)
    a = torch.maximum(lower, torch.minimum(action, upper))
    return q + dt * v + 0.5 * dt * dt * a, v + dt * a, a
