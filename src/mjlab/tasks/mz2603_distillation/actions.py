"""mjlab adapter for the single native body_cmd execution path."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mjlab.managers.action_manager import ActionTerm, ActionTermCfg

from .commands import JOINT_NAMES
from .native import ExecutionReceipt

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


@dataclass(kw_only=True)
class JointAccelerationCfg(ActionTermCfg):
  def build(self, env: "ManagerBasedRlEnv") -> "JointAcceleration":
    return JointAcceleration(self, env)


class JointAcceleration(ActionTerm):
  """Apply the native executor's endpoints at all five physics substeps."""

  def __init__(self, cfg: JointAccelerationCfg, env: "ManagerBasedRlEnv"):
    super().__init__(cfg, env)
    ids, _ = self._entity.find_joints(JOINT_NAMES, preserve_order=True)
    roll, _ = self._entity.find_joints(("Waist3_Joint",), preserve_order=True)
    self._joint_ids = torch.tensor(ids, device=self.device)
    self._roll_ids = torch.tensor(roll, device=self.device)
    self._zero = torch.zeros((self.num_envs, 1), device=self.device)
    self._raw_action = torch.zeros(
      (self.num_envs, len(JOINT_NAMES)), device=self.device
    )
    self._queued = self._command = None

  @property
  def action_dim(self) -> int:
    return len(JOINT_NAMES)

  @property
  def raw_action(self) -> torch.Tensor:
    return self._raw_action

  def reset(self, env_ids=None):
    self._raw_action[env_ids if env_ids is not None else slice(None)] = 0
    self._queued = self._command = None

  def queue_receipts(self, receipts: list[ExecutionReceipt]):
    if len(receipts) != self.num_envs or self._queued is not None:
      raise ValueError("Queue one execution receipt per environment per step")
    self._queued = tuple(
      torch.stack([torch.as_tensor(getattr(r, name)) for r in receipts]).to(
        self._raw_action
      )
      for name in ("position", "velocity", "effort", "acceleration")
    )

  def queue_batch(self, receipts: torch.Tensor):
    """One batch transfer of native q, v, effort and applied acceleration."""
    if self._queued is not None or receipts.shape != (
      self.num_envs,
      4,
      self.action_dim,
    ):
      raise ValueError("Expected one native receipt per lane")
    self._queued = receipts.to(self._raw_action).unbind(1)

  def process_actions(self, actions: torch.Tensor):
    if self._queued is None:
      raise RuntimeError(
        "The acceleration executor must supply a receipt before env.step"
      )
    self._command, self._queued = self._queued, None
    self._raw_action.copy_(self._command[3])

  def apply_actions(self):
    if self._command is None:
      raise RuntimeError("No native command is active")
    q, v, effort, _ = self._command
    self._entity.set_joint_position_target(q, self._joint_ids)
    self._entity.set_joint_velocity_target(v, self._joint_ids)
    self._entity.set_joint_effort_target(effort, self._joint_ids)
    self._entity.set_joint_position_target(self._zero, self._roll_ids)
    self._entity.set_joint_velocity_target(self._zero, self._roll_ids)
    self._entity.set_joint_effort_target(self._zero, self._roll_ids)
