"""MuJoCo 4 native PID with independent position, velocity and feedforward inputs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import mujoco
import mujoco_warp as mjwarp
import torch

from mjlab.actuator.actuator import Actuator, ActuatorCfg, ActuatorCmd

if TYPE_CHECKING:
  from mjlab.entity import Entity


@dataclass(kw_only=True)
class NativePidActuatorCfg(ActuatorCfg):
  """Keep XML gains, limits, native delay and PID dynamics unchanged."""

  def build(self, entity: Entity, target_ids: list[int], target_names: list[str]):
    return NativePidActuator(self, entity, target_ids, target_names)


class NativePidActuator(Actuator[NativePidActuatorCfg]):
  def edit_spec(self, spec: mujoco.MjSpec, target_names: list[str]) -> None:
    for name in target_names:
      matches = [a for a in spec.actuators if a.target == name]
      if len(matches) != 1:
        raise ValueError(f"Expected one native PID actuator for {name}")
      self._mjs_actuators.append(matches[0])

  def initialize(
    self,
    mj_model: mujoco.MjModel,
    model: mjwarp.Model,
    data: mjwarp.Data,
    device: str,
  ) -> None:
    super().initialize(mj_model, model, data, device)
    ids = [a.id for a in self._mjs_actuators]
    for i in ids:
      if (
        mj_model.actuator_gaintype[i] != mujoco.mjtGain.mjGAIN_PID
        or mj_model.actuator_ctrlnum[i] != 3
      ):
        raise ValueError("Expected XML <pid input='pos vel ff'>")
    self._history = cast(torch.Tensor, data.history)
    # Precompute value addresses only: native ring cursors/timestamps are untouched.
    hist, channels = [], []
    for index, i in enumerate(ids):
      n = int(mj_model.actuator_history[i, 0])
      start = int(mj_model.actuator_historyadr[i]) + 2 + n
      hist.extend(range(start, start + n * 3))
      channels.extend([index * 3 + c for _ in range(n) for c in range(3)])
    self._history_ids = torch.tensor(hist, device=device, dtype=torch.long)
    self._history_channels = torch.tensor(channels, device=device, dtype=torch.long)

  def seed_history(self, ctrl: torch.Tensor, env_ids: torch.Tensor | None) -> None:
    if env_ids is not None:
      self._history[env_ids[:, None], self._history_ids] = ctrl[env_ids][
        :, self._history_channels
      ]

  def compute(self, cmd: ActuatorCmd) -> torch.Tensor:
    ctrl = torch.stack(
      (cmd.position_target, cmd.velocity_target, cmd.effort_target), dim=-1
    ).flatten(1)
    self.seed_history(ctrl, cmd.reset_env_ids)
    return ctrl
