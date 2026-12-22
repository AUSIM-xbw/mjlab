"""Integration snapshots taken on actual A2 prefix boundaries, before any perturbation."""

import numpy as np
import torch
from benchmark_v1.common import checked, read
from mz2603_collect import read_feedback

from .base import stage
from .records import load, wave, write

SLOTS = (115, 228, 335, 530, 675, 922, 1280)


def fields(sim):
  env = sim.env
  d = env.sim.data
  robot = env.scene["robot"]
  obj = {
    key: getattr(d, key)
    for key in (
      "time",
      "qpos",
      "qvel",
      "qacc",
      "act",
      "ctrl",
      "history",
      "qacc_warmstart",
      "xfrc_applied",
      "qfrc_applied",
      "mocap_pos",
      "mocap_quat",
      "eq_active",
      "userdata",
    )
  }
  for key in ("joint_pos_target", "joint_vel_target", "joint_effort_target"):
    obj[key] = getattr(robot.data, key)
  waist = next(v for v in robot.actuators if hasattr(v, "motor_feedforward"))
  for key in ("ticks", "held_ctrl", "motor_feedforward", "invalid_command"):
    obj[key] = getattr(waist, key)
  for key in ("action", "prev_action", "prev_prev_action"):
    obj[key] = getattr(env.action_manager, key)
  obj.update(episode=env.episode_length_buf, raw=sim.term.raw_action)
  for key, val in env.scene["self_collision"]._history_state.items():
    obj["contact_" + key] = val
  return {key: v for key, v in obj.items() if v.numel()}


def capture(sim):
  return {key: val.cpu().numpy().copy() for key, val in fields(sim).items()}


def path(c):
  folder = "physical_repeat" if c.get("repeat") else "physical"
  return stage(c["batch_id"]) / folder / (c["id"] + ".npz.zst")


def persist(c, history, j, n):
  if not history or c["suite"] == "D4":
    return None
  ticks = [t for t in history if t < n]
  if not ticks:
    return None
  values = {
    key: np.stack([history[t][key][j] for t in ticks]) for key in history[ticks[0]]
  }
  return write(path(c), dict(values, slots=np.array(ticks)))


def checkpoint(c, k):
  z = load(checked(path(c), read(wave(c).with_suffix(".json"))["snapshot"]))
  j = z.pop("slots").tolist().index(k)
  return {key: v[j].copy() for key, v in z.items()}


def restore(sim, states, k, copies=1):
  env = sim.env
  frame = fields(sim)
  assert set(frame) == set(states[0])
  env._sim_step_counter = k * env.cfg.decimation
  env.common_step_counter = k
  for key, v in frame.items():
    data = np.repeat(np.stack([row[key] for row in states]), copies, axis=0)
    v.copy_(torch.as_tensor(data, device=v.device))
  assert torch.all(env.episode_length_buf == k)
  env.sim.forward()
  sim.state = read_feedback(env.observation_manager.compute(update_history=True))
  # Forward also computes derived acceleration. Keep the exact solver restart state.
  for key in ("qacc", "qacc_warmstart"):
    x = np.repeat(np.stack([row[key] for row in states]), copies, axis=0)
    frame[key].copy_(torch.as_tensor(x, device=frame[key].device))
  return sim.state
