"""Read the teleoperation targets and start each trajectory in the simulator."""

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

from mjlab.asset_zoo.robots.mz2603 import POLICY_JOINT_NAMES
from mjlab.managers import CommandTerm, CommandTermCfg

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

JOINT_NAMES = tuple(n for n in POLICY_JOINT_NAMES if n != "Waist3_Joint")
FRAME_NAMES = ("left_hand", "right_hand", "head")
FRAME_BODIES = ("base_link", "Larm09_link", "Rarm09_link", "head02_link")
POLICY_HZ = 200
TARGET_HZ = 50


@dataclass(kw_only=True)
class TeleopTrajectoryCfg(CommandTermCfg):
  trajectory_file: str = ""
  initial_states_file: str = ""
  # Trajectories change only through episode reset, not the command timer.
  resampling_time_range: tuple[float, float] = (1e9, 1e9)

  def build(self, env: "ManagerBasedRlEnv") -> "TeleopTrajectory":
    return TeleopTrajectory(self, env)


class TeleopTrajectory(CommandTerm):
  """50 Hz target frames held on the 200 Hz policy clock."""

  def __init__(self, cfg: TeleopTrajectoryCfg, env: "ManagerBasedRlEnv"):
    if not np.isclose(env.step_dt, 1 / POLICY_HZ, rtol=0, atol=1e-9):
      raise ValueError("MZ2603 distillation requires a 200 Hz environment step")
    super().__init__(cfg, env)
    if not cfg.trajectory_file:
      raise ValueError("Set teleop.trajectory_file to the 50 Hz trajectories.npz")
    path = Path(cfg.trajectory_file).expanduser()
    initial_path = (
      Path(cfg.initial_states_file).expanduser()
      if cfg.initial_states_file
      else path.with_name("initial_states.npz")
    )
    with np.load(path, allow_pickle=False) as data:
      time = data["time"]
      poses = data["poses"]
      if (
        time.ndim != 1
        or len(time) < 2
        or not np.allclose(time, np.arange(len(time)) / TARGET_HZ, rtol=0, atol=1e-8)
      ):
        raise ValueError("Target timestamps must start at zero and follow a 50 Hz grid")
      if (
        poses.ndim != 4
        or poses.shape[1:] != (len(time), len(FRAME_NAMES), 7)
        or poses.shape[0] == 0
        or tuple(data["frame_names"]) != FRAME_NAMES
        or not np.isfinite(poses).all()
        or not np.allclose(np.linalg.norm(poses[..., 3:], axis=-1), 1, atol=1e-4)
      ):
        raise ValueError(
          "Expected finite left hand, right hand and head xyz/xyzw poses"
        )
    with np.load(initial_path, allow_pickle=False) as data:
      names = tuple(data["joint_names"])
      q, dq = data["q"], data["dq"]
      if (
        len(names) != len(JOINT_NAMES)
        or set(names) != set(JOINT_NAMES)
        or q.shape != (len(poses), len(names))
        or dq.shape != q.shape
        or not np.isfinite(q).all()
        or not np.isfinite(dq).all()
      ):
        raise ValueError(
          "Initial states must match the trajectory rows and joint names"
        )
      columns = [names.index(name) for name in JOINT_NAMES]
    self._poses = torch.as_tensor(poses, dtype=torch.float32, device=self.device)
    self._q0 = torch.as_tensor(q[:, columns], dtype=torch.float32, device=self.device)
    self._dq0 = torch.as_tensor(dq[:, columns], dtype=torch.float32, device=self.device)
    self.robot = env.scene["robot"]
    joint_ids, _ = self.robot.find_joints(JOINT_NAMES, preserve_order=True)
    self.joint_ids = torch.tensor(joint_ids, device=self.device)
    self.trajectory_ids = torch.zeros(
      self.num_envs, dtype=torch.long, device=self.device
    )
    self.frame_ids = torch.zeros_like(self.trajectory_ids)
    self._queued_ids = torch.full_like(self.trajectory_ids, -1)
    self._command = self._poses[self.trajectory_ids, self.frame_ids].flatten(1)

  @property
  def command(self) -> torch.Tensor:
    """Held xyz + xyzw targets in base_link, flattened in FRAME_NAMES order."""
    return self._command

  def pose_at_frame(self, frame: int) -> torch.Tensor:
    """Return a 50 Hz frame for the selected trajectories."""
    return self._poses[self.trajectory_ids, frame].flatten(1)

  @property
  def trajectory_steps(self) -> int:
    return (self._poses.shape[1] - 1) * (POLICY_HZ // TARGET_HZ)

  def queue_trajectories(self, env_ids: torch.Tensor, ids: torch.Tensor) -> None:
    """Use these trajectory IDs at the next reset of the indicated environments."""
    env_ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
    ids = torch.as_tensor(ids, dtype=torch.long, device=self.device)
    if ids.ndim != 1 or ids.shape != env_ids.shape:
      raise ValueError("Provide one trajectory ID per environment ID")
    if torch.any((ids < 0) | (ids >= len(self._poses))):
      raise ValueError("Trajectory ID out of range")
    self._queued_ids[env_ids] = ids

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    queued = self._queued_ids[env_ids]
    ids = torch.randint(len(self._poses), queued.shape, device=self.device)
    ids = torch.where(queued >= 0, queued, ids)
    self.trajectory_ids[env_ids] = ids
    self._queued_ids[env_ids] = -1
    self.robot.write_joint_state_to_sim(
      self._q0[ids], self._dq0[ids], self.joint_ids, env_ids
    )

  def _update_command(self, env_ids: torch.Tensor | None) -> None:
    rows = slice(None) if env_ids is None else env_ids
    frames = self._env.episode_length_buf[rows] // (POLICY_HZ // TARGET_HZ)
    frames = frames.clamp(max=self._poses.shape[1] - 1)
    self.frame_ids[rows] = frames
    self._command[rows] = self._poses[self.trajectory_ids[rows], frames].flatten(1)

  def _update_metrics(self) -> None:
    pass
