"""MZ2603 physical rollout, without a policy or RL runner."""

from dataclasses import replace

import torch

from mjlab.asset_zoo.robots.mz2603 import (
  PUBLIC_JOINT_NAMES,
  get_mz2603_robot_cfg,
  get_mz2603_self_collision_sensor_cfg,
  get_mz2603_sim_cfg,
)
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.events import reset_scene_to_default
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.scene import SceneCfg
from mjlab.utils.lab_api.math import subtract_frame_transforms
from mjlab.viewer import ViewerConfig

from .actions import JointAccelerationCfg
from .commands import FRAME_BODIES, POLICY_HZ


def _reset_joints(env, env_ids, q, v):
  robot = env.scene["robot"]
  ids, _ = robot.find_joints(PUBLIC_JOINT_NAMES, preserve_order=True)
  ids = torch.tensor(ids, device=env.device)
  q = torch.as_tensor(q, device=env.device, dtype=robot.data.joint_pos.dtype)
  v = torch.as_tensor(v, device=env.device, dtype=robot.data.joint_vel.dtype)
  robot.write_joint_state_to_sim(q[env_ids], v[env_ids], ids, env_ids)


def body_state(env, asset_cfg: SceneEntityCfg) -> torch.Tensor:
  """Full model feedback for IK, with hand/head FK in base_link."""
  robot = env.scene[asset_cfg.name]
  bodies = robot.data.body_link_pose_w[:, asset_cfg.body_ids]
  base = bodies[:, :1].expand_as(bodies[:, 1:])
  tracked = bodies[:, 1:]
  pos, quat = subtract_frame_transforms(
    base[..., :3], base[..., 3:], tracked[..., :3], tracked[..., 3:]
  )
  pose = torch.cat((pos, quat[..., 1:], quat[..., :1]), dim=-1)
  q = robot.data.joint_pos[:, asset_cfg.joint_ids]
  v = robot.data.joint_vel[:, asset_cfg.joint_ids]
  return torch.cat((q, v, pose.flatten(1)), dim=-1)


def make_mz2603_distillation_env_cfg(q0, v0) -> ManagerBasedRlEnvCfg:
  """Keep the team's physical asset and actuator implementations unchanged."""
  sim = get_mz2603_sim_cfg()
  sim.capture_actuator_graphs = True
  robot_cfg = SceneEntityCfg(
    "robot",
    joint_names=PUBLIC_JOINT_NAMES,
    body_names=FRAME_BODIES,
    preserve_order=True,
  )
  sensor = replace(
    get_mz2603_self_collision_sensor_cfg(history_length=5),
    fields=("found", "dist"),
    reduce="mindist",
  )
  return ManagerBasedRlEnvCfg(
    scene=SceneCfg(
      num_envs=len(q0),
      entities={"robot": get_mz2603_robot_cfg(hold_roll=True)},
      sensors=(sensor,),
    ),
    sim=sim,
    decimation=round(1 / (POLICY_HZ * sim.mujoco.timestep)),
    auto_reset=False,
    events={
      "reset_scene_to_default": EventTermCfg(func=reset_scene_to_default, mode="reset"),
      "episode_initial_state": EventTermCfg(
        func=_reset_joints, mode="reset", params={"q": q0, "v": v0}
      ),
    },
    observations={
      "feedback": ObservationGroupCfg(
        terms={
          "body_state": ObservationTermCfg(
            func=body_state, params={"asset_cfg": robot_cfg}
          )
        }
      )
    },
    actions={"joint_acceleration": JointAccelerationCfg(entity_name="robot")},
    viewer=ViewerConfig(body_name="base_link", entity_name="robot"),
  )
