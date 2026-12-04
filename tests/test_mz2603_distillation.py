"""Integration checks for the two clocks, live history, and force reset."""

import numpy as np
import pytest
import torch
from conftest import get_test_device

from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.mz2603_distillation import make_mz2603_distillation_env_cfg
from mjlab.tasks.mz2603_distillation.actions import BodyCommand, JointAcceleration
from mjlab.tasks.mz2603_distillation.commands import (
  FRAME_NAMES,
  JOINT_NAMES,
  TeleopTrajectory,
)


def _make_dataset(tmp_path):
  poses = np.zeros((2, 3, 3, 7), dtype=np.float32)
  poses[..., -1] = 1
  poses[..., 0] = [[[0.1], [0.2], [0.3]], [[0.4], [0.5], [0.6]]]
  q0 = np.zeros((2, len(JOINT_NAMES)), dtype=np.float32)
  q0[:, 0] = [0.1, -0.1]
  q0[:, 1] = 0.2
  dq0 = np.zeros_like(q0)
  dq0[:, 0] = [0.2, -0.1]

  path = tmp_path / "trajectories.npz"
  np.savez(path, time=np.arange(3) / 50, poses=poses, frame_names=FRAME_NAMES)
  # Exercise name-based selection rather than relying on MuJoCo joint ordering.
  np.savez(
    tmp_path / "initial_states.npz",
    q=q0[:, ::-1],
    dq=dq0[:, ::-1],
    joint_names=JOINT_NAMES[::-1],
  )
  return path, poses, q0, dq0


@pytest.mark.parametrize("auto_reset", [False, True])
def test_mz2603_distillation_rollout_and_partial_trajectory_reset(tmp_path, auto_reset):
  path, poses, q0, dq0 = _make_dataset(tmp_path)
  cfg = make_mz2603_distillation_env_cfg(str(path), num_envs=2, auto_reset=auto_reset)
  env = ManagerBasedRlEnv(cfg, device=get_test_device())

  events = []
  measured_states = []

  class ForceProbe:
    def reset(self, env_ids):
      events.append(("reset", env_ids.tolist()))

    def compute(self, q, dq, q_ref, dq_ref, ddq_ref):
      del q_ref, dq_ref, ddq_ref
      events.append(("compute", None))
      measured_states.append(torch.cat((q, dq), dim=-1).clone())
      return torch.full_like(q, 0.1)

  def state(joint_ids):
    data = env.scene["robot"].data
    return torch.cat(
      (data.joint_pos[:, joint_ids], data.joint_vel[:, joint_ids]),
      dim=-1,
    )

  def actor(obs) -> torch.Tensor:
    value = obs["actor"]
    assert isinstance(value, torch.Tensor)
    return value

  def history(obs):
    return actor(obs)[:, 21:].reshape(2, 4, 53)

  try:
    assert env.physics_dt == pytest.approx(0.001)
    assert env.step_dt == pytest.approx(0.005)
    command = env.command_manager.get_term("teleop")
    action = env.action_manager.get_term("joint_acceleration")
    assert isinstance(command, TeleopTrajectory)
    assert isinstance(action, JointAcceleration)
    assert action.action_dim == 16
    action.force_control = ForceProbe()

    rows = torch.arange(2, device=env.device)
    command.queue_trajectories(rows, rows)
    obs, _ = env.reset()
    assert events == [("reset", [0, 1])]
    expected = torch.as_tensor(poses, device=env.device).flatten(2)
    torch.testing.assert_close(actor(obs)[:, :21], expected[:, 0])
    torch.testing.assert_close(command.pose_at_frame(1), expected[:, 1])
    first_state = torch.as_tensor(np.concatenate((q0, dq0), axis=1), device=env.device)
    torch.testing.assert_close(state(command.joint_ids), first_state)
    torch.testing.assert_close(
      history(obs)[:, :, :32], first_state[:, None].expand(-1, 4, -1)
    )

    action_tensor = torch.zeros((2, 16), device=env.device)
    recent = [first_state] * 4
    for tick in range(1, 6):
      obs, _, done, timeout, _ = env.step(action_tensor)
      assert not (done | timeout).any()
      assert command.frame_ids.tolist() == [tick // 4] * 2
      torch.testing.assert_close(actor(obs)[:, :21], expected[:, tick // 4])
      torch.testing.assert_close(measured_states[-1], recent[-1])
      recent = [*recent[1:], state(command.joint_ids)]
      torch.testing.assert_close(history(obs)[:, :, :32], torch.stack(recent, dim=1))
    assert not torch.equal(recent[-2], recent[-1])
    assert len(measured_states) == 5
    targets = env.scene["robot"].data.joint_effort_target[:, command.joint_ids]
    torch.testing.assert_close(targets, torch.full_like(targets, 0.1))

    old_history = history(obs)[1].clone()
    command.queue_trajectories(rows[:1], rows[1:])
    obs, _ = env.reset(env_ids=rows[:1])
    assert events[-1] == ("reset", [0])
    assert command.trajectory_ids.tolist() == [1, 1]
    assert command.frame_ids.tolist() == [0, 1]
    torch.testing.assert_close(actor(obs)[0, :21], expected[1, 0])
    torch.testing.assert_close(actor(obs)[1, :21], expected[1, 1])
    torch.testing.assert_close(
      command.pose_at_frame(2),
      expected[[1, 1], 2],
    )
    torch.testing.assert_close(history(obs)[1], old_history)
    torch.testing.assert_close(history(obs)[0, :, :32], first_state[1].expand(4, -1))

    command.queue_trajectories(rows[1:], rows[:1])
    for _ in range(3):
      obs, _, _, timeout, _ = env.step(action_tensor)
    assert timeout.tolist() == [False, True]
    resets = [("reset", [0, 1]), ("reset", [0])]
    if auto_reset:
      assert command.frame_ids.tolist() == [0, 0]
      torch.testing.assert_close(actor(obs)[1, :21], expected[0, 0])
      torch.testing.assert_close(history(obs)[1, :, :32], first_state[0].expand(4, -1))
      resets.append(("reset", [1]))
    else:
      assert command.frame_ids.tolist() == [0, 2]
      torch.testing.assert_close(actor(obs)[1, :21], expected[1, 2])
    assert [e for e in events if e[0] == "reset"] == resets

    env.reset()
    robot = env.scene["robot"]
    roll_ids, _ = robot.find_joints(("Waist3_Joint",), preserve_order=True)
    lock = env.sim.mj_model.equality("robot/zero_hold_Waist3")
    assert env.sim.mj_model.eq_active0[lock.id]
    offsets = torch.arange(1, 17, device=env.device).expand(2, -1) * 0.001
    q = robot.data.joint_pos[:, command.joint_ids] + offsets
    body_cmd = BodyCommand(q, offsets * 2, offsets * 3)
    action.set_body_command(body_cmd)
    env.step(action_tensor)
    for actual, expected in (
      (robot.data.joint_pos_target, body_cmd.position),
      (robot.data.joint_vel_target, body_cmd.velocity),
      (robot.data.joint_effort_target, body_cmd.effort),
    ):
      torch.testing.assert_close(actual[:, command.joint_ids], expected)
      assert torch.count_nonzero(actual[:, roll_ids]).item() == 0
    roll = robot.data.joint_pos[:, roll_ids]
    torch.testing.assert_close(roll, torch.zeros_like(roll), rtol=0, atol=1e-6)
  finally:
    env.close()
