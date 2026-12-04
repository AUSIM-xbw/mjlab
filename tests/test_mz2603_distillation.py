"""Clock, native transaction, and physical command-path regressions."""

from pathlib import Path

import mujoco
import numpy as np
import pytest
import torch
import yaml
from conftest import get_test_device

from mjlab.asset_zoo.robots.mz2603 import PUBLIC_JOINT_NAMES
from mjlab.asset_zoo.robots.mz2603.mz2603_constants import get_spec
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.mz2603_distillation import make_mz2603_distillation_env_cfg
from mjlab.tasks.mz2603_distillation.commands import (
  AXES,
  CONTROL_NS,
  FRAME_BODIES,
  JOINT_NAMES,
  PLAYBACK_NS,
  TARGET_NS,
  TargetPoseBuffer,
)
from mjlab.tasks.mz2603_distillation.dataset import read_episode
from mjlab.tasks.mz2603_distillation.executor_native import NativeAccelerationExecutor
from mjlab.tasks.mz2603_distillation.native import ExecutionReceipt, NativeController, Status
from mjlab.tasks.mz2603_distillation.pipeline import ControllerPipeline

REPO = Path(__file__).resolve().parents[1]
NATIVE = REPO / "artifacts/mz2603_distillation/native"
LIBRARY = NATIVE / "libmz2603_distillation_native.so"
EXECUTOR = NATIVE / "libmz2603_acceleration_executor.so"
IK = REPO / "controller-ik-source/mq02_kinematics/config/MZ2603_V1.1/analytic_ik_service_node.yaml"
MPC = REPO / "controller-ik-source/controller/config/MZ2603_V1.1/controller.yaml"
URDF = REPO / (
  "src/mjlab/asset_zoo/robots/mz2603/xmls/"
  "source_8bb48fbbefb0152869187336a8f2e1db63cf2fff0c07d82d5267b6a88de9e80f.urdf"
)
requires_native = pytest.mark.skipif(
  not LIBRARY.is_file() or not EXECUTOR.is_file(),
  reason="Build both ABI 2 native libraries before parity tests",
)


def test_target_buffer_never_exposes_unreceived_poses():
  stamps = np.arange(6) * TARGET_NS
  available = stamps.copy()
  available[1] += 7_000_000
  poses = np.zeros((6, 3, 7))
  buffer = TargetPoseBuffer(stamps, available, poses)
  seen = []
  for now in range(0, 101_000_000, CONTROL_NS):
    event = buffer.advance(now)
    if event is not None:
      seen.append((now, event.stamp_ns))
    assert np.all(available[buffer.preview_slice] <= now)
    assert buffer.reference_start_ns == now - PLAYBACK_NS
  assert seen[:3] == [(0, 0), (30_000_000, 20_000_000), (40_000_000, 40_000_000)]
  buffer.reset()
  assert buffer.advance(0).stamp_ns == 0


def test_npz_preserves_both_clocks_and_locked_roll(tmp_path):
  path = tmp_path / "episode.npz"
  source = 1_000_000_000 + np.arange(4) * TARGET_NS
  arrival = source + 2_000_000
  poses = np.zeros((4, 2, 7))
  poses[..., -1] = 1
  q, v = np.zeros(19), np.zeros(19)
  q[2], v[2] = 0.1, 0.2
  np.savez(
    path, target_stamp_ns=source, target_available_ns=arrival, poses=poses,
    frame_names=["left_hand", "right_hand"], frame_id="base_link",
    joint_names=PUBLIC_JOINT_NAMES, q0=q, v0=v, initial_stamp_ns=source[0],
  )
  episode = read_episode(path)
  assert episode.origin_ns == arrival[0]
  assert episode.stamp_ns[0] == -2_000_000
  assert episode.available_ns[0] == 0
  assert episode.q0[2] == episode.v0[2] == 0
  assert episode.measured_initial_roll == 0.1
  assert np.isnan(episode.poses[:,2]).all()


@pytest.fixture
def inputs(tmp_path):
  model = get_spec(hold_roll=True).compile()
  data = mujoco.MjData(model)
  mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
  addresses = [int(model.joint(name).qposadr[0]) for name in PUBLIC_JOINT_NAMES]
  general = yaml.safe_load(IK.read_text())["general_config"]
  data.qpos[addresses[:3]] = [0, 0, 0]
  data.qpos[addresses[3:10]] = general["left_joint_cmd"]
  data.qpos[addresses[10:17]] = general["right_joint_cmd"]
  q = data.qpos[addresses].copy()
  v = np.zeros_like(q)
  base, left, right = [model.body(name).id for name in FRAME_BODIES[:3]]
  poses = np.full((16, 3, 7), np.nan)
  for frame in range(len(poses)):
    data.qpos[addresses[0]] = 0.002 * frame
    data.qpos[addresses[9]] = q[9] + 0.008 * frame
    data.qpos[addresses[16]] = q[16] - 0.006 * frame
    mujoco.mj_kinematics(model, data)
    inv = data.xmat[base].reshape(3, 3).T
    for hand, body in enumerate((left, right)):
      rotation = inv @ data.xmat[body].reshape(3, 3)
      quat = np.empty(4)
      mujoco.mju_mat2Quat(quat, rotation.ravel())
      poses[frame, hand, :3] = inv @ (data.xpos[body] - data.xpos[base])
      poses[frame, hand, 3:] = quat[[1, 2, 3, 0]]
  # Numeric parity tests should not fail because independent QPs were preempted
  # by the host scheduler. Real-config timing is checked in recorded replays.
  params = yaml.safe_load(MPC.read_text())
  params["/**"]["ros__parameters"]["trajectory_mpc"]["common"]["acceleration_mpc"]["time_limit_sec"] = 1.0
  cfg = tmp_path / "controller.yaml"
  cfg.write_text(yaml.safe_dump(params, sort_keys=False))
  clock = np.arange(len(poses)) * TARGET_NS
  return cfg, q, v, clock, poses


@requires_native
def test_streaming_teacher_executor_matches_original_path(inputs):
  cfg, q, v, clock, poses = inputs
  with (
    NativeController(LIBRARY, IK, cfg, URDF, reference_only=True) as original,
    NativeController(LIBRARY, IK, cfg, URDF) as teacher,
    NativeAccelerationExecutor(EXECUTOR, cfg, URDF) as executor,
  ):
    buffer = TargetPoseBuffer(clock, clock, poses)
    original_buffer = TargetPoseBuffer(clock, clock, poses)
    pipeline = ControllerPipeline(teacher, executor, buffer)
    pipeline.reset()
    original.reset()
    tracking = 0
    for now in range(0, int(clock[-1]) + PLAYBACK_NS + CONTROL_NS, CONTROL_NS):
      expected = original.teacher_tick(now, q, v, original_buffer.advance(now))
      receipt, trace = pipeline.step(now, q, v)
      assert expected.command_valid
      np.testing.assert_array_equal(trace["status"], expected.status)
      np.testing.assert_array_equal(trace["reference_stamp_ns"], expected.reference_stamp_ns)
      np.testing.assert_allclose(trace["reference_position"], expected.reference_position,
                                 atol=1e-9, rtol=0, equal_nan=True)
      np.testing.assert_allclose(trace["reference_velocity"], expected.reference_velocity,
                                 atol=1e-8, rtol=0, equal_nan=True)
      np.testing.assert_allclose(trace["acceleration"], expected.acceleration, atol=1e-6, rtol=1e-6)
      np.testing.assert_allclose(receipt.position, expected.position, atol=1e-8, rtol=0)
      np.testing.assert_allclose(receipt.velocity, expected.velocity, atol=1e-7, rtol=0)
      np.testing.assert_allclose(receipt.effort, expected.effort, atol=1e-5, rtol=1e-6)
      assert np.all(trace["reference_time_ns"] == now - PLAYBACK_NS)
      if trace["ik_result"] in (1, 2):
        assert trace["ik_stamp_ns"] == clock[trace["target_event_id"]]
        np.testing.assert_allclose(trace["ik_position"], expected.ik_position, equal_nan=True)
      tracking += np.count_nonzero(trace["label_valid"])
    assert tracking > 0


@requires_native
def test_external_action_receipt_replaces_hypothetical_teacher_state(inputs):
  cfg, q, v, clock, poses = inputs
  with (
    NativeController(LIBRARY, IK, cfg, URDF) as teacher,
    NativeAccelerationExecutor(EXECUTOR, cfg, URDF) as executor,
  ):
    buffer = TargetPoseBuffer(clock, clock, poses)
    axis = JOINT_NAMES.index("Larm7_Joint")
    perturbed = None
    for now in range(0, int(clock[-1]), CONTROL_NS):
      tick = teacher.teacher_tick(now, q, v, buffer.advance(now))
      if perturbed is not None:
        receipt = perturbed
        np.testing.assert_allclose(tick.position_start, receipt.position, atol=1e-10, rtol=0)
        np.testing.assert_allclose(tick.velocity_start, receipt.velocity, atol=1e-10, rtol=0)
        np.testing.assert_allclose(tick.previous_acceleration, receipt.acceleration, atol=1e-10, rtol=0)
        teacher.commit(executor.execute(tick, tick.acceleration))
        break
      chosen = tick.acceleration.copy()
      if tick.status[axis] == Status.TRACKING and abs(chosen[axis]) < 50:
        chosen[axis] = 1000
        perturbed = executor.execute(tick, chosen)
        assert perturbed.acceleration[axis] <= 60
        assert not np.isclose(perturbed.acceleration[axis], tick.acceleration[axis])
        with pytest.raises(RuntimeError, match="Commit"):
          teacher.teacher_tick(now + CONTROL_NS, q, v)
        teacher.commit(perturbed)
        with pytest.raises(ValueError, match="pending"):
          teacher.commit(perturbed)
      else:
        teacher.commit(executor.execute(tick, chosen))
    else:
      pytest.fail("Fixture never reached the perturbed tracking interval")


def test_mjlab_uses_only_queued_native_receipt(inputs):
  _, q, v, _, _ = inputs
  env = ManagerBasedRlEnv(
    make_mz2603_distillation_env_cfg(q[None], v[None]), device=get_test_device()
  )
  try:
    obs, _ = env.reset()
    assert env.physics_dt == pytest.approx(0.001)
    assert env.step_dt == pytest.approx(0.005)
    assert obs["feedback"].shape == (1, 59)
    action = env.action_manager.get_term("joint_acceleration")
    assert action.action_dim == 16
    robot = env.scene["robot"]
    ids, _ = robot.find_joints(JOINT_NAMES, preserve_order=True)
    roll, _ = robot.find_joints(("Waist3_Joint",), preserve_order=True)
    receipt = ExecutionReceipt(1, q[AXES].copy(), np.zeros(16), np.ones(16),
                               np.zeros(16), np.full(16, CONTROL_NS))
    action.queue_receipts([receipt])
    env.step(torch.zeros((1,16),device=env.device))
    for actual, expected in (
      (robot.data.joint_pos_target, receipt.position),
      (robot.data.joint_vel_target, receipt.velocity),
      (robot.data.joint_effort_target, receipt.effort),
    ):
      torch.testing.assert_close(actual[:,ids], torch.as_tensor(expected).to(actual)[None])
      assert torch.count_nonzero(actual[:,roll]).item() == 0
    assert torch.abs(robot.data.joint_pos[:,roll]).max() < 1e-5
  finally:
    env.close()
