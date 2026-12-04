"""Apply 200 Hz acceleration commands with an optional force-control adapter."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import torch

from mjlab.asset_zoo.robots.mz2603 import POLICY_JOINT_NAMES, PUBLIC_JOINT_NAMES
from mjlab.managers.action_manager import ActionTerm, ActionTermCfg

from .commands import JOINT_NAMES

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


@dataclass
class BodyCommand:
  position: torch.Tensor
  velocity: torch.Tensor
  effort: torch.Tensor


class ForceControl(Protocol):
  """Batched structural-joint torque interface in JOINT_NAMES order."""

  def reset(self, env_ids: torch.Tensor) -> None:
    """Clear only the force-control state for the indicated trajectories."""

  def compute(
    self,
    q: torch.Tensor,
    dq: torch.Tensor,
    q_ref: torch.Tensor,
    dq_ref: torch.Tensor,
    ddq_ref: torch.Tensor,
  ) -> torch.Tensor:
    """Return feedforward torque in Nm for the current policy step."""


@dataclass(kw_only=True)
class JointAccelerationCfg(ActionTermCfg):
  def build(self, env: "ManagerBasedRlEnv") -> "JointAcceleration":
    return JointAcceleration(self, env)


class JointAcceleration(ActionTerm):
  """Turn a policy acceleration into commands for the existing native PID."""

  def __init__(self, cfg: JointAccelerationCfg, env: "ManagerBasedRlEnv"):
    super().__init__(cfg, env)
    ids, _ = self._entity.find_joints(JOINT_NAMES, preserve_order=True)
    self._joint_ids = torch.tensor(ids, device=self.device)
    body_ids, _ = self._entity.find_joints(PUBLIC_JOINT_NAMES, preserve_order=True)
    self._body_joint_ids = torch.tensor(body_ids, device=self.device)
    roll_ids, _ = self._entity.find_joints(("Waist3_Joint",), preserve_order=True)
    self._roll_joint_ids = torch.tensor(roll_ids, device=self.device)
    self._roll_zero = torch.zeros((self.num_envs, 1), device=self.device)
    shape = (self.num_envs, len(JOINT_NAMES))
    self._raw_action = torch.zeros(shape, device=self.device)
    self._q_ref = torch.zeros_like(self._raw_action)
    self._dq_ref = torch.zeros_like(self._raw_action)
    self._effort = torch.zeros_like(self._raw_action)
    self._needs_seed = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
    self.force_control: ForceControl | None = None
    self._queued_body_cmd: BodyCommand | None = None
    self._body_cmd: BodyCommand | None = None

  @property
  def action_dim(self) -> int:
    return len(JOINT_NAMES)

  @property
  def raw_action(self) -> torch.Tensor:
    return self._raw_action

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    rows = (
      env_ids
      if isinstance(env_ids, torch.Tensor)
      else torch.arange(self.num_envs, device=self.device)[
        slice(None) if env_ids is None else env_ids
      ]
    )
    self._raw_action[rows] = 0
    self._effort[rows] = 0
    self._needs_seed[rows] = True
    self._queued_body_cmd = self._body_cmd = None
    if self.force_control is not None:
      self.force_control.reset(rows)

  def reference_state(self) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the start state of the upcoming command interval."""
    q = self._entity.data.joint_pos[:, self._joint_ids]
    dq = self._entity.data.joint_vel[:, self._joint_ids]
    seed = self._needs_seed[:, None]
    return torch.where(seed, q, self._q_ref), torch.where(seed, dq, self._dq_ref)

  def process_actions(self, actions: torch.Tensor) -> None:
    self._raw_action.copy_(actions.detach())
    self._body_cmd, self._queued_body_cmd = self._queued_body_cmd, None
    if self._body_cmd is not None:
      return
    q = self._entity.data.joint_pos[:, self._joint_ids]
    dq = self._entity.data.joint_vel[:, self._joint_ids]
    # The asset projects the newly reset state before these measurements.
    q_prev, dq_prev = self.reference_state()
    self._needs_seed.zero_()

    dt = self._env.step_dt
    a = self._raw_action
    q_next = q_prev + dt * (dq_prev + 0.5 * dt * a)
    dq_next = dq_prev + dt * a
    lo, hi = self._entity.data.joint_pos_limits[:, self._joint_ids].unbind(-1)
    self._q_ref.copy_(torch.clamp(q_next, min=lo, max=hi))
    outward = ((q_next <= lo) & (dq_next < 0)) | ((q_next >= hi) & (dq_next > 0))
    self._dq_ref.copy_(torch.where(outward, 0.0, dq_next))

    if self.force_control is not None:
      effort = self.force_control.compute(q, dq, self._q_ref, self._dq_ref, a)
      if effort.shape != self._effort.shape:
        raise ValueError(
          "Force control must return one torque per environment and joint"
        )
      self._effort.copy_(effort.detach())
    else:
      self._effort.zero_()

  def set_body_command(self, command: BodyCommand) -> None:
    """Supply the controller's integrated command for the next environment step."""
    values = (command.position, command.velocity, command.effort)
    shapes = tuple(
      (self.num_envs, len(names))
      for names in (JOINT_NAMES, POLICY_JOINT_NAMES, PUBLIC_JOINT_NAMES)
    )
    if values[0].shape not in shapes or any(
      value.shape != values[0].shape for value in values
    ):
      raise ValueError(f"Body command fields must all have the same shape in {shapes}")
    self._queued_body_cmd = BodyCommand(
      *(value.to(self._raw_action) for value in values)
    )

  def apply_actions(self) -> None:
    command = self._body_cmd
    q, dq, effort = self._q_ref, self._dq_ref, self._effort
    if command is not None:
      q, dq, effort = command.position, command.velocity, command.effort
    hold_roll = q.shape[1] == len(JOINT_NAMES)
    ids = self._joint_ids if hold_roll else self._body_joint_ids[: q.shape[1]]
    self._entity.set_joint_position_target(q, ids)
    self._entity.set_joint_velocity_target(dq, ids)
    self._entity.set_joint_effort_target(effort, ids)
    if hold_roll:
      self._entity.set_joint_position_target(self._roll_zero, self._roll_joint_ids)
      self._entity.set_joint_velocity_target(self._roll_zero, self._roll_joint_ids)
      self._entity.set_joint_effort_target(self._roll_zero, self._roll_joint_ids)
