"""Compare mjlab GPU trajectories with the original robot-simulation CPU backend.

uv run --with pyyaml scripts/validate_mz2603_migration.py --source-repo PATH
The source checkout is only a validation dependency, never a runtime dependency.
"""

import argparse
import importlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

from mjlab.asset_zoo.robots.mz2603 import (
  POLICY_JOINT_NAMES,
  get_mz2603_robot_cfg,
  get_mz2603_sim_cfg,
)
from mjlab.asset_zoo.robots.mz2603.actuators import GasSpringActuatorCfg
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg, mdp
from mjlab.scene import SceneCfg


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--source-repo", type=Path, required=True)
  parser.add_argument("--output", type=Path)
  args = parser.parse_args()
  sys.path.insert(0, str(args.source_repo / "Simulator" / "src"))
  source = importlib.import_module("robot_sim")
  cpu = source.RobotEnv(action_mode="position", num_envs=3)
  robot_cfg = get_mz2603_robot_cfg()
  assert robot_cfg.articulation is not None
  for actuator in robot_cfg.articulation.actuators:
    if isinstance(actuator, GasSpringActuatorCfg):
      # This validates migration against the historical source, not SMR defaults.
      actuator.force_n = 550.0
      actuator.engagement = "linear"
  cfg = ManagerBasedRlEnvCfg(
    scene=SceneCfg(num_envs=3, entities={"robot": robot_cfg}),
    sim=get_mz2603_sim_cfg(),
    decimation=20,
    episode_length_s=10.0,
    seed=17,
    actions={
      "position": mdp.JointPositionActionCfg(
        entity_name="robot",
        actuator_names=POLICY_JOINT_NAMES,
        scale=1.0,
        use_default_offset=False,
      )
    },
  )
  env = ManagerBasedRlEnv(cfg, device="cuda:0")
  try:
    env.reset()
    robot = env.scene["robot"]
    public, _ = robot.find_joints(POLICY_JOINT_NAMES, preserve_order=True)
    public_ids = torch.tensor(public, device=env.device)
    action_names = env.action_manager._terms["position"].target_names
    order = [POLICY_JOINT_NAMES.index(n) for n in action_names]
    pose = np.tile(cpu.default_position, (3, 1))
    pose[:, 1:3] = [[0.05, 0.0], [0.2, 0.06], [0.35, -0.12]]
    cpu.reset(position=pose)
    rows = torch.arange(3, device=env.device)
    robot.write_joint_state_to_sim(
      torch.tensor(pose, device=env.device, dtype=torch.float32),
      torch.zeros((3, 17), device=env.device),
      public_ids,
      rows,
    )
    env.scene.write_data_to_sim(rows)
    env.sim.forward()
    max_q = max_v = 0.0
    for step in range(40):
      target = pose.copy()
      target[:, 1] += 0.003 * np.sin(step * 0.1)
      target[:, 3] += 0.01 * np.sin(step * 0.15)
      ff = np.zeros((3, 17))
      ff[1:, 1:3] = [-2.0, 1.0]
      ff[:, 3] = 1.0
      reference = cpu.step(target, feedforward=ff)
      assert not reference.fault.any(), cpu.fault_messages
      robot.set_joint_effort_target(
        torch.tensor(ff, device=env.device, dtype=torch.float32), public_ids
      )
      env.step(torch.tensor(target[:, order], device=env.device, dtype=torch.float32))
      max_q = max(
        max_q,
        float(
          np.max(
            np.abs(
              robot.data.joint_pos[:, public_ids].cpu().numpy() - reference.position
            )
          )
        ),
      )
      max_v = max(
        max_v,
        float(
          np.max(
            np.abs(
              robot.data.joint_vel[:, public_ids].cpu().numpy() - reference.velocity
            )
          )
        ),
      )
    result = {
      "spring_configuration": "historical source: 550 N per strut, linear engagement",
      "worlds": 3,
      "policy_steps": 40,
      "physics_steps_per_world": 800,
      "max_position_error_rad": max_q,
      "max_velocity_error_rad_s": max_v,
      "position_tolerance_rad": 3e-5,
      "velocity_tolerance_rad_s": 1e-3,
    }
    print(json.dumps(result, indent=2))
    if args.output:
      args.output.write_text(json.dumps(result, indent=2) + "\n")
    assert max_q < 3e-5 and max_v < 1e-3, result
  finally:
    env.close()
    cpu.close()


if __name__ == "__main__":
  main()
