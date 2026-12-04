"""Task configuration for MZ2603 teleoperation-policy distillation."""

from typing import TYPE_CHECKING

import torch

from mjlab.asset_zoo.robots.mz2603 import (
  get_mz2603_robot_cfg,
  get_mz2603_sim_cfg,
)
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.utils.lab_api.math import subtract_frame_transforms
from mjlab.viewer import ViewerConfig

from .actions import JointAccelerationCfg
from .commands import (
  FRAME_BODIES,
  JOINT_NAMES,
  POLICY_HZ,
  TeleopTrajectory,
  TeleopTrajectoryCfg,
)

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def _teleop(env: "ManagerBasedRlEnv") -> TeleopTrajectory:
  term = env.command_manager.get_term("teleop")
  assert isinstance(term, TeleopTrajectory)
  return term


def target_pose(env: "ManagerBasedRlEnv") -> torch.Tensor:
  return _teleop(env).command


def body_state(env: "ManagerBasedRlEnv", asset_cfg: SceneEntityCfg) -> torch.Tensor:
  """Measured joints and three FK poses from the current physics state."""
  robot = env.scene[asset_cfg.name]
  bodies = robot.data.body_link_pose_w[:, asset_cfg.body_ids]
  base = bodies[:, :1].expand_as(bodies[:, 1:])
  tracked = bodies[:, 1:]
  pos, quat = subtract_frame_transforms(
    base[..., :3], base[..., 3:], tracked[..., :3], tracked[..., 3:]
  )
  pose = torch.cat((pos, quat[..., 1:], quat[..., :1]), dim=-1)
  q = robot.data.joint_pos[:, asset_cfg.joint_ids]
  dq = robot.data.joint_vel[:, asset_cfg.joint_ids]
  return torch.cat((q, dq, pose.flatten(1)), dim=-1)


def trajectory_finished(env: "ManagerBasedRlEnv", drain_steps: int = 0) -> torch.Tensor:
  return env.episode_length_buf >= _teleop(env).trajectory_steps + drain_steps


def make_mz2603_distillation_env_cfg(
  trajectory_file: str = "",
  initial_states_file: str = "",
  *,
  num_envs: int = 1,
  history_steps: int = 4,
  auto_reset: bool = False,
  drain_steps: int = 0,
) -> ManagerBasedRlEnvCfg:
  """Create a task using the original MZ2603 simulation and robot factories."""
  if history_steps < 1:
    raise ValueError("history_steps must include at least the current body state")
  if drain_steps < 0:
    raise ValueError("drain_steps must be nonnegative")
  sim = get_mz2603_sim_cfg()
  sim.capture_actuator_graphs = True
  robot_cfg = SceneEntityCfg(
    "robot", joint_names=JOINT_NAMES, body_names=FRAME_BODIES, preserve_order=True
  )
  return ManagerBasedRlEnvCfg(
    scene=SceneCfg(
      num_envs=num_envs, entities={"robot": get_mz2603_robot_cfg(hold_roll=True)}
    ),
    sim=sim,
    decimation=round(1 / (POLICY_HZ * sim.mujoco.timestep)),
    episode_length_s=20.0 + drain_steps / POLICY_HZ,
    auto_reset=auto_reset,
    commands={
      "teleop": TeleopTrajectoryCfg(
        trajectory_file=trajectory_file, initial_states_file=initial_states_file
      )
    },
    observations={
      "actor": ObservationGroupCfg(
        terms={
          "target_pose": ObservationTermCfg(func=target_pose),
          "body_state": ObservationTermCfg(
            func=body_state,
            params={"asset_cfg": robot_cfg},
            history_length=history_steps,
          ),
        }
      )
    },
    actions={"joint_acceleration": JointAccelerationCfg(entity_name="robot")},
    terminations={
      "trajectory_finished": TerminationTermCfg(
        func=trajectory_finished, params={"drain_steps": drain_steps}, time_out=True
      )
    },
    viewer=ViewerConfig(body_name="base_link", entity_name="robot"),
  )
