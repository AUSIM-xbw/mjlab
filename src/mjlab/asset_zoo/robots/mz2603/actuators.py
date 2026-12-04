"""Robot-specific transmissions; task actions remain in structural joint space."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import mujoco
import mujoco_warp as mjwarp
import numpy as np
import torch
from scipy.special import betainc

from mjlab.actuator.actuator import Actuator, ActuatorCfg, ActuatorCmd
from mjlab.actuator.native_pid_actuator import NativePidActuator, NativePidActuatorCfg
from mjlab.asset_zoo.robots.mz2603.kinematics import WaistKinematics
from mjlab.entity import Entity

MOTOR_NAMES = ("tendon_motor_left", "tendon_motor_right")
WAIST_NAMES = ("Waist2_Joint", "Waist3_Joint")
SMR_ENGAGEMENT_ALPHA = 4.191686553598485
SMR_ENGAGEMENT_BETA = 10.116712843697588


@dataclass(kw_only=True)
class JointHardStopActuatorCfg(NativePidActuatorCfg):
  """Unclipped position commands, with post-step stops on ordinary joints."""

  def build(self, entity: Entity, target_ids: list[int], target_names: list[str]):
    return JointHardStopActuator(self, entity, target_ids, target_names)


class JointHardStopActuator(NativePidActuator):
  def _apply_stops(self, env_ids: torch.Tensor | None = None) -> None:
    rows = slice(None) if env_ids is None else env_ids
    q = self.entity.data.joint_pos[rows][:, self.target_ids]
    v = self.entity.data.joint_vel[rows][:, self.target_ids]
    limits = self.entity.data.joint_pos_limits[rows][:, self.target_ids]
    lower, upper = limits.unbind(-1)
    stopped = ((q <= lower) & (v < 0)) | ((q >= upper) & (v > 0))
    self.entity.write_joint_state_to_sim(
      q.clamp(lower, upper), torch.where(stopped, 0.0, v), self.target_ids, env_ids
    )

  def compute(self, cmd: ActuatorCmd) -> torch.Tensor:
    if cmd.reset_env_ids is not None:
      self._apply_stops(cmd.reset_env_ids)
    return super().compute(cmd)

  def update(self, dt: float) -> None:
    super().update(dt)
    self._apply_stops()


@dataclass(kw_only=True)
class ParallelWaistActuatorCfg(NativePidActuatorCfg):
  control_decimation: int = 5
  use_velocity_target: bool = False
  """Map structural velocity to motor velocity; False preserves source training mode."""
  hard_pitch_limits: tuple[bool, bool] = (True, False)
  """Lower/upper state stops. Upper 0.55 rad remains an XML soft constraint."""
  hard_roll_limits: tuple[bool, bool] = (True, True)
  hard_coupled_limits: tuple[bool, bool, bool, bool] = (True, True, True, True)
  """Hard faces: -0.89*p+r, -0.89*p-r, 0.62*p+r, 0.62*p-r."""

  def build(self, entity: Entity, target_ids: list[int], target_names: list[str]):
    if target_names != list(WAIST_NAMES):
      raise ValueError("Parallel waist targets must be pitch then roll")
    if self.control_decimation < 1 or self.delay_max_lag:
      raise ValueError("Use positive control_decimation and native XML delay")
    return ParallelWaistActuator(self, entity, target_ids, target_names)


class ParallelWaistActuator(NativePidActuator):
  cfg: ParallelWaistActuatorCfg

  def edit_spec(self, spec: mujoco.MjSpec, target_names: list[str]) -> None:
    prefix = target_names[0].removesuffix(WAIST_NAMES[0])
    super().edit_spec(spec, [prefix + n for n in MOTOR_NAMES])

  def initialize(
    self, mj_model: mujoco.MjModel, model: mjwarp.Model, data: mjwarp.Data, device: str
  ) -> None:
    super().initialize(mj_model, model, data, device)
    self.kinematics = WaistKinematics(
      device,
      hard_limit_mask=(
        self.cfg.hard_pitch_limits[1],
        self.cfg.hard_roll_limits[1],
        self.cfg.hard_pitch_limits[0],
        self.cfg.hard_roll_limits[0],
        *self.cfg.hard_coupled_limits,
      ),
    )
    motor_ids, _ = self.entity.find_joints(MOTOR_NAMES, preserve_order=True)
    self.motor_joint_ids = torch.tensor(motor_ids, device=device, dtype=torch.long)
    self.ticks = torch.zeros(data.nworld, device=device, dtype=torch.long)
    self.held_ctrl = torch.zeros((data.nworld, 6), device=device)
    self.motor_feedforward = torch.zeros((data.nworld, 2), device=device)
    self.invalid_command = torch.zeros(data.nworld, device=device, dtype=torch.bool)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    super().reset(env_ids)
    rows = slice(None) if env_ids is None else env_ids
    self.ticks[rows] = 0
    self.held_ctrl[rows] = 0
    self.motor_feedforward[rows] = 0
    self.invalid_command[rows] = False

  def compute(self, cmd: ActuatorCmd) -> torch.Tensor:
    rows = cmd.reset_env_ids
    if rows is not None:
      q, v = self.kinematics.project_reset(cmd.pos[rows], cmd.vel[rows])
      motors, valid = self.kinematics.ik(q, check_limits=False)
      if not bool(valid.all()):
        raise ValueError("Nonfinite or unreachable MZ2603 reset state")
      motor_v = (self.kinematics.jacobian(q) @ v[..., None])[..., 0]
      self.entity.write_joint_state_to_sim(q.float(), v.float(), self.target_ids, rows)
      self.entity.write_joint_state_to_sim(
        motors.float(), motor_v.float(), self.motor_joint_ids, rows
      )
      cmd.pos[rows], cmd.vel[rows] = q.float(), v.float()
      cmd.position_target[rows] = q.float()
      self.ticks[rows] = 0

    # Command limits include every nominal face, even when an actual-state face
    # is configured soft. Keep caller targets intact; map the projected command.
    command_q, command_v = self.kinematics.project_command(
      cmd.position_target, cmd.velocity_target
    )
    motors, valid = self.kinematics.ik(command_q)
    valid &= torch.isfinite(cmd.position_target).all(-1)
    j = self.kinematics.jacobian(cmd.pos)
    # J = d motor / d structural. Virtual work gives tau_s = J.T @ tau_m.
    determinant = j[:, 0, 0] * j[:, 1, 1] - j[:, 0, 1] * j[:, 1, 0]
    valid = valid & (determinant.abs() > 1e-6) & torch.isfinite(j).all(dim=(1, 2))
    safe_det = torch.where(valid, determinant, torch.ones_like(determinant))
    tp, tr = cmd.effort_target.unbind(-1)
    ff = (
      torch.stack(
        (j[:, 1, 1] * tp - j[:, 1, 0] * tr, -j[:, 0, 1] * tp + j[:, 0, 0] * tr), dim=-1
      )
      / safe_det[:, None]
    )
    ff = ff.float() + self.motor_feedforward
    # Native PID applies the model's (possibly randomized) ffrange/forcerange.
    motor_velocity = torch.zeros_like(ff)
    if self.cfg.use_velocity_target:
      motor_velocity = (self.kinematics.jacobian(command_q) @ command_v[..., None])[
        ..., 0
      ].float()
    valid &= torch.isfinite(ff).all(-1) & torch.isfinite(motor_velocity).all(-1)
    ctrl = torch.stack((motors.float(), motor_velocity, ff), dim=-1).flatten(1)
    update = (self.ticks % self.cfg.control_decimation == 0) & valid
    if rows is not None:
      mask = torch.zeros_like(update)
      mask[rows] = True
      update &= mask
    self.held_ctrl.copy_(torch.where(update[:, None], ctrl, self.held_ctrl))
    if rows is None:
      self.invalid_command |= ~valid
      self.ticks += 1
    self.seed_history(self.held_ctrl, rows)
    return self.held_ctrl

  def update(self, dt: float) -> None:
    super().update(dt)
    q = self.entity.data.joint_pos[:, self.target_ids]
    v = self.entity.data.joint_vel[:, self.target_ids]
    projected_q, projected_v = self.kinematics.project_state(q, v)
    projected_q, projected_v = projected_q.float(), projected_v.float()
    hit = ((q != projected_q) | (v != projected_v)).any(-1)
    motors, _ = self.kinematics.ik(projected_q, check_limits=False)
    motor_v = (self.kinematics.jacobian(projected_q) @ projected_v.double()[..., None])[
      ..., 0
    ]
    # Only struck environments are reclosed. Interior solver states, including
    # their small physical rod-compliance errors, must remain untouched.
    self.entity.write_joint_state_to_sim(projected_q, projected_v, self.target_ids)
    self.entity.write_joint_state_to_sim(
      torch.where(
        hit[:, None],
        motors.float(),
        self.entity.data.joint_pos[:, self.motor_joint_ids],
      ),
      torch.where(
        hit[:, None],
        motor_v.float(),
        self.entity.data.joint_vel[:, self.motor_joint_ids],
      ),
      self.motor_joint_ids,
    )

  @property
  def structural_motor_effort(self) -> torch.Tensor:
    """Motor contribution only: excludes gas force and constraint reactions."""
    q = self.entity.data.joint_pos[:, self.target_ids]
    forces = self.entity.data.data.actuator_force[:, self.global_actuator_ids]
    return (self.kinematics.jacobian(q).transpose(-1, -2) @ forces.double()[..., None])[
      ..., 0
    ].float()


@dataclass(kw_only=True)
class GasSpringActuatorCfg(ActuatorCfg):
  force_n: float = 505.95
  zero_pitch_rad: float = 0.0003817037133890293
  full_pitch_rad: float = 0.025
  engagement: Literal["smr_beta", "linear"] = "smr_beta"

  def build(self, entity: Entity, target_ids: list[int], target_names: list[str]):
    if (
      not np.isfinite([self.force_n, self.zero_pitch_rad, self.full_pitch_rad]).all()
      or self.force_n < 0
      or self.full_pitch_rad <= self.zero_pitch_rad
      or self.engagement not in ("smr_beta", "linear")
    ):
      raise ValueError("Invalid gas spring force/engagement parameters")
    return GasSpringActuator(self, entity, target_ids, target_names)


class GasSpringActuator(Actuator[GasSpringActuatorCfg]):
  def edit_spec(self, spec: mujoco.MjSpec, target_names: list[str]) -> None:
    for name in target_names:
      self._mjs_actuators.append(next(a for a in spec.actuators if a.target == name))

  def initialize(
    self, mj_model: mujoco.MjModel, model: mjwarp.Model, data: mjwarp.Data, device: str
  ) -> None:
    super().initialize(mj_model, model, data, device)
    self.pitch_id = self.entity.find_joints((WAIST_NAMES[0],))[0][0]
    shape = (data.nworld, len(self._target_ids_list))
    self.force_n = torch.full(shape, self.cfg.force_n, device=device)
    self.zero_pitch_rad = torch.full(shape, self.cfg.zero_pitch_rad, device=device)
    self.full_pitch_rad = torch.full(shape, self.cfg.full_pitch_rad, device=device)
    # SMR uses boost::math::ibeta. Tabulate its regularized beta CDF once;
    # interpolation stays on device and is compatible with CUDA graph capture.
    # 8192 intervals keep absolute CDF error below 3e-7 in float32.
    self._beta_table = torch.tensor(
      betainc(SMR_ENGAGEMENT_ALPHA, SMR_ENGAGEMENT_BETA, np.linspace(0, 1, 8193)),
      dtype=torch.float32,
      device=device,
    )

  def beta_engagement(self, x: torch.Tensor) -> torch.Tensor:
    """SMR beta CDF at normalized pitch, clamped exactly at both endpoints."""
    index = x.clamp(0, 1) * (self._beta_table.numel() - 1)
    lower = index.long().clamp(0, self._beta_table.numel() - 2)
    return torch.lerp(
      self._beta_table[lower], self._beta_table[lower + 1], index - lower
    )

  def set_parameters(
    self,
    env_ids: torch.Tensor,
    *,
    force_n: torch.Tensor,
    zero_pitch_rad: torch.Tensor | None = None,
    full_pitch_rad: torch.Tensor | None = None,
  ) -> None:
    """Set sampled physical values [selected environments, 2 struts].

    Distribution and sampling schedule belong to task EventTerms. Writes are in
    place so existing CUDA graphs keep seeing updates. Reset preserves parameters.
    """
    zero = self.zero_pitch_rad[env_ids] if zero_pitch_rad is None else zero_pitch_rad
    full = self.full_pitch_rad[env_ids] if full_pitch_rad is None else full_pitch_rad
    if not bool(torch.isfinite(force_n).all() & (force_n >= 0).all()) or not bool(
      torch.isfinite(zero).all() & torch.isfinite(full).all() & (full > zero).all()
    ):
      raise ValueError("Spring parameters must be finite, force>=0 and full>zero")
    self.force_n[env_ids] = force_n
    self.zero_pitch_rad[env_ids] = zero
    self.full_pitch_rad[env_ids] = full

  def compute(self, cmd: ActuatorCmd) -> torch.Tensor:
    del cmd
    pitch = self.entity.data.joint_pos[:, self.pitch_id, None]
    engagement = (
      (pitch - self.zero_pitch_rad) / (self.full_pitch_rad - self.zero_pitch_rad)
    ).clamp(0, 1)
    if self.cfg.engagement == "smr_beta":
      engagement = self.beta_engagement(engagement)
    return self.force_n * engagement
