"""Measure the preserved parallel-waist geometry and its physical pitch endpoints."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import torch
from mz2603_collect import read_feedback
from mz2603_teacher_acceptance import ASSET_URDF, CONFIG, NATIVE

from mjlab.asset_zoo.robots.mz2603.actuators import MOTOR_NAMES, ParallelWaistActuator
from mjlab.asset_zoo.robots.mz2603.kinematics import WaistKinematics
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.mz2603_distillation import make_mz2603_distillation_env_cfg
from mjlab.tasks.mz2603_distillation.commands import AXES, CONTROL_NS
from mjlab.tasks.mz2603_distillation.dataset import default_initial_state
from mjlab.tasks.mz2603_distillation.executor_native import NativeAccelerationExecutor


@torch.inference_mode()
def probe(device):
  kin = WaistKinematics("cpu")
  pitch = torch.linspace(0, 0.8, 801, dtype=torch.float64)
  q = torch.stack((pitch, torch.zeros_like(pitch)), axis=-1)
  motors, valid = kin.ik(q)
  motor_gains = {}
  q0, v0 = default_initial_state()
  ends = np.array([0.0, 0.4, 0.8])
  env = ManagerBasedRlEnv(
    make_mz2603_distillation_env_cfg(np.tile(q0, (3, 1)), np.tile(v0, (3, 1))),
    device=device,
  )
  try:
    robot = env.scene["robot"]
    model = env.sim.mj_model
    actuator = next(a for a in robot.actuators if isinstance(a, ParallelWaistActuator))
    for i in range(len(model.actuator_delay)):
      name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
      if name.endswith(("motor_Waist1_Joint", *MOTOR_NAMES)):
        motor_gains[name] = {
          "kp": float(-model.actuator_biasprm[i, 1]),
          "kd": float(-model.actuator_biasprm[i, 2]),
          "delay_ms": float(model.actuator_delay[i] * 1000),
        }
    action = env.action_manager.get_term("joint_acceleration")
    env.reset()
    history = []
    duration = 2.0
    with NativeAccelerationExecutor(
      NATIVE / "libmz2603_acceleration_executor.so",
      CONFIG / "controller.yaml",
      ASSET_URDF,
    ) as executor:
      for tick in range(700):
        t = tick * CONTROL_NS / 1e9
        wave = np.pi * min(t / duration, 1)
        delta = ends - q0[1]
        desired = q0[1] + delta * (1 - np.cos(wave)) / 2
        velocity = (
          (delta * (np.pi / duration) * np.sin(wave) / 2)
          if t < duration
          else np.zeros(3)
        )
        accel = (
          (delta * (np.pi / duration) ** 2 * np.cos(wave) / 2)
          if t < duration
          else np.zeros(3)
        )
        receipts = []
        for q_pitch, v_pitch, a_pitch in zip(desired, velocity, accel, strict=True):
          position, speed, a = q0[AXES].copy(), np.zeros(16), np.zeros(16)
          position[1], speed[1], a[1] = q_pitch, v_pitch, a_pitch
          receipts.append(
            executor.integrate(a, position, speed, tick * CONTROL_NS, sequence=tick + 1)
          )
        action.queue_receipts(receipts)
        obs, _, done, timeout, _ = env.step(torch.zeros((3, 16), device=device))
        if (done | timeout).any():
          raise RuntimeError("Parallel-waist endpoint probe terminated")
        motor = robot.data.joint_pos[:, actuator.motor_joint_ids].cpu().numpy()
        history.append(np.column_stack((read_feedback(obs)[:, [1, 2]], motor)))
    states = np.asarray(history)
    result = {
      "motor_names": MOTOR_NAMES,
      "runtime_gains": motor_gains,
      "orientation_pitch_grid": {
        "valid_targets": int(valid.sum()),
        "grid_count": len(pitch),
        "stroke_lower_rad": kin.motor_lower.tolist(),
        "stroke_upper_rad": kin.motor_upper.tolist(),
        "minimum_motor_rad": motors.amin(dim=0).tolist(),
        "maximum_motor_rad": motors.amax(dim=0).tolist(),
        "motor_rad_at_0_0p4_0p8": motors[[0, 400, 800]].tolist(),
      },
      "physical": [
        {
          "target_pitch_rad": float(end),
          "settled_pitch_rad": float(s[-100:, 0].mean()),
          "pitch_min_rad": float(s[:, 0].min()),
          "pitch_max_rad": float(s[:, 0].max()),
          "peak_abs_roll_rad": float(np.max(np.abs(s[:, 1]))),
          "motor_min_rad": s[:, 2:].min(axis=0).tolist(),
          "motor_max_rad": s[:, 2:].max(axis=0).tolist(),
        }
        for end, s in zip(ends, states.transpose(1, 0, 2), strict=True)
      ],
    }
    return result, states
  finally:
    env.close()


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--out", required=True, type=Path)
  p.add_argument("--device", default="cuda:0")
  args = p.parse_args()
  args.out.mkdir(parents=True)
  result, states = probe(args.device)
  (args.out / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
  np.savez_compressed(args.out / "physical.npz", states=states, control_ns=CONTROL_NS)


if __name__ == "__main__":
  main()
