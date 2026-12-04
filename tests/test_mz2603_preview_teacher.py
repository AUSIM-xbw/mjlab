"""Regression checks for native preview labels and acceleration execution."""

from pathlib import Path

import mujoco
import numpy as np
import pytest
import torch
import yaml

from mjlab.asset_zoo.robots.mz2603 import POLICY_JOINT_NAMES, PUBLIC_JOINT_NAMES
from mjlab.asset_zoo.robots.mz2603.mz2603_constants import get_spec
from mjlab.tasks.mz2603_distillation.commands import FRAME_BODIES, JOINT_NAMES
from mjlab.tasks.mz2603_distillation.executor_native import NativeAccelerationExecutor
from mjlab.tasks.mz2603_distillation.native import CONTROL_NS, NativeController
from mjlab.tasks.mz2603_distillation.preview_native import (
  NativePreviewTeacher,
  PreviewStatus,
)

REPO = Path(__file__).resolve().parents[1]
ROLL_HELD_AXES = [PUBLIC_JOINT_NAMES.index(name) for name in JOINT_NAMES]
NATIVE = REPO / "artifacts/mz2603_distillation/native"
LIBRARY = NATIVE / "libmz2603_preview_teacher.so"
EXECUTOR = NATIVE / "libmz2603_acceleration_executor.so"
LEGACY = NATIVE / "libmz2603_distillation_native.so"
IK_CONFIG = (
  REPO
  / "controller-ik-source/mq02_kinematics/config/MZ2603_V1.1/analytic_ik_service_node.yaml"
)
CONTROLLER = REPO / "controller-ik-source/controller/config/MZ2603_V1.1/controller.yaml"
URDF = (
  REPO
  / "src/mjlab/asset_zoo/robots/mz2603/xmls"
  / "source_8bb48fbbefb0152869187336a8f2e1db63cf2fff0c07d82d5267b6a88de9e80f.urdf"
)


@pytest.fixture
def preview_inputs(tmp_path):
  model = get_spec().compile()
  data = mujoco.MjData(model)
  mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
  addresses = [int(model.joint(name).qposadr[0]) for name in PUBLIC_JOINT_NAMES]
  ik = yaml.safe_load(IK_CONFIG.read_text())
  general = ik["general_config"]
  # The XML home has extended elbows, so use the controller's bent-arm pose
  # where Express can estimate the seed elbow angles.
  data.qpos[addresses[3:10]] = general["left_joint_cmd"]
  data.qpos[addresses[10:17]] = general["right_joint_cmd"]
  q = torch.from_numpy(data.qpos[addresses].copy())
  dq = torch.zeros_like(q)
  base, left, right = [model.body(name).id for name in FRAME_BODIES[:3]]
  poses = np.empty((12, 2, 7))
  for frame in range(len(poses)):
    data.qpos[addresses[9]] = q[9].item() + 0.008 * frame
    data.qpos[addresses[16]] = q[16].item() - 0.006 * frame
    mujoco.mj_kinematics(model, data)
    inv = data.xmat[base].reshape(3, 3).T
    for hand, body in enumerate((left, right)):
      rotation = inv @ data.xmat[body].reshape(3, 3)
      quat = np.empty(4)
      mujoco.mju_mat2Quat(quat, rotation.ravel())
      poses[frame, hand, :3] = inv @ (data.xpos[body] - data.xpos[base])
      poses[frame, hand, 3:] = quat[[1, 2, 3, 0]]
  general["waist_control_mode"] = "hold"
  general["reset_home_waist_qpos"] = q[:3].tolist()
  config = tmp_path / "ik.yaml"
  config.write_text(yaml.safe_dump(ik, sort_keys=False))
  return config, (q, dq), torch.from_numpy(poses)


@pytest.mark.skipif(not LIBRARY.is_file(), reason="Build mz2603_preview_teacher")
def test_mz2603_preview_consumes_each_applied_tick_even_if_ik_fails(preview_inputs):
  ik, (q, dq), poses = preview_inputs
  applied = torch.zeros_like(q[:17])
  applied[9] = 4
  dt = CONTROL_NS * 1e-9
  with NativePreviewTeacher(
    LIBRARY, ik, CONTROLLER, URDF, control_roll=True
  ) as teacher:
    first = teacher.preview_step(0, (q, dq), poses[:5], None)
    assert first.acceleration is not None, first.reason
    assert first.acceleration.shape == (17,)
    assert torch.isfinite(first.acceleration).all()
    assert not hasattr(first, "body_cmd")
    assert first.ik_calls == 5
    assert first.target_stamp_ns.tolist() == [20_000_000 * i for i in range(5)]
    assert first.ik_position.shape == (5, 17)
    assert first.control_start_ns == 0 and first.control_end_ns == CONTROL_NS
    torch.testing.assert_close(first.previous_acceleration, torch.zeros_like(applied))

    skipped = teacher.preview_step(2 * CONTROL_NS, (q, dq), poses[:5], applied)
    assert skipped.status == PreviewStatus.TIME_MISMATCH
    for invalid_ns in (0, -CONTROL_NS, 7_000_000, 85_000_000):
      invalid = teacher.preview_step(
        CONTROL_NS, (q, dq), poses[:5], applied, dt_ns=invalid_ns
      )
      assert invalid.status == PreviewStatus.INVALID_INPUT
      assert invalid.acceleration is invalid.position_start is None
    missing = teacher.preview_step(CONTROL_NS, (q, dq), poses[:5], None)
    assert missing.status == PreviewStatus.INVALID_INPUT
    assert missing.acceleration is missing.position_start is None

    extended = q.clone()
    extended[3:17] = 0
    no_seed = teacher.preview_step(
      CONTROL_NS, (extended, dq), poses[:5], applied, dt_ns=20_000_000
    )
    assert no_seed.status == PreviewStatus.IK_FAILED
    assert no_seed.failure_stamp_ns == CONTROL_NS and no_seed.ik_calls == 1
    assert no_seed.control_end_ns == 25_000_000
    assert no_seed.acceleration is None
    torch.testing.assert_close(no_seed.position_start, q[:17] + 0.5 * applied * dt**2)
    torch.testing.assert_close(no_seed.velocity_start, applied * dt)
    torch.testing.assert_close(no_seed.previous_acceleration, applied)

    duplicate = teacher.preview_step(CONTROL_NS, (q, dq), poses[:5], applied)
    assert duplicate.status == PreviewStatus.TIME_MISMATCH
    assert duplicate.position_start is None

    unreachable = poses[:5].clone()
    # A shared goal below the base leaves no publishable pair of arm solutions.
    unreachable[-1, :, :3] = torch.tensor([0.0, 0.0, -0.4], dtype=poses.dtype)
    failed = teacher.preview_step(no_seed.control_end_ns, (q, dq), unreachable, applied)
    assert failed.status == PreviewStatus.IK_FAILED
    assert failed.failure_stamp_ns == 105_000_000
    assert failed.ik_result[-1].item() == 3 and failed.ik_calls == 5
    assert failed.acceleration is None

    resumed = teacher.preview_step(failed.control_end_ns, (q, dq), poses[:5], applied)
    assert resumed.ik_calls == 5 and resumed.acceleration is not None, resumed.reason
    assert resumed.control_start_ns == 30_000_000
    torch.testing.assert_close(resumed.position_start, q[:17] + 0.5 * applied * 0.03**2)
    torch.testing.assert_close(resumed.velocity_start, applied * 0.03)
    torch.testing.assert_close(resumed.previous_acceleration, applied)

    teacher.reset()
    new_dq = torch.full_like(dq, 0.1)
    restart = teacher.preview_step(0, (q, new_dq), poses[:5], None)
    assert restart.acceleration is not None, restart.reason
    torch.testing.assert_close(restart.velocity_start, new_dq[:17])
    torch.testing.assert_close(restart.previous_acceleration, torch.zeros_like(applied))


@pytest.mark.skipif(not LIBRARY.is_file(), reason="Build mz2603_preview_teacher")
def test_mz2603_preview_anchors_delta_a_to_the_applied_acceleration(preview_inputs):
  ik, (q, dq), poses = preview_inputs
  dt = CONTROL_NS * 1e-9
  planned = []
  with NativePreviewTeacher(
    LIBRARY, ik, CONTROLLER, URDF, control_roll=True
  ) as teacher:
    for a in (-6.0, 6.0):
      teacher.reset()
      previous = torch.zeros_like(q[:17])
      previous[9] = a
      seed_q, seed_dq = q.clone(), dq.clone()
      # Both applied actions lead to the same nominal state at the next tick.
      seed_q[9] += 0.5 * a * dt**2
      seed_dq[9] -= a * dt
      first = teacher.preview_step(0, (seed_q, seed_dq), poses[:5], None)
      assert first.acceleration is not None, first.reason
      tick = teacher.preview_step(CONTROL_NS, (q, dq), poses[:5], previous)
      assert tick.acceleration is not None and tick.mpc_status[9] == 1, tick.reason
      torch.testing.assert_close(tick.position_start, q[:17], atol=1e-12, rtol=0)
      torch.testing.assert_close(tick.velocity_start, dq[:17], atol=1e-12, rtol=0)
      torch.testing.assert_close(tick.previous_acceleration, previous)
      planned.append(tick.acceleration[9].item())
  assert planned[1] > planned[0] + 0.1


@pytest.mark.skipif(not LIBRARY.is_file(), reason="Build mz2603_preview_teacher")
@pytest.mark.parametrize("period_ns", [CONTROL_NS, 20_000_000])
def test_mz2603_preview_brakes_from_integrated_nominal_velocity(
  preview_inputs, tmp_path, period_ns
):
  ik, (q, dq), poses = preview_inputs
  yaml_data = yaml.safe_load(CONTROLLER.read_text())
  teleop = yaml_data["/**"]["ros__parameters"]["trajectory_mpc"]["teleop"]
  teleop["acceleration_mpc"].update(max_iterations=1, tolerance=1e-12)
  controller = tmp_path / "braking_controller.yaml"
  controller.write_text(yaml.safe_dump(yaml_data))
  dq[9] = 0.3
  applied = torch.zeros_like(q[:17])
  applied[9] = -20.0
  with NativePreviewTeacher(
    LIBRARY, ik, controller, URDF, control_roll=True
  ) as teacher:
    first = teacher.preview_step(0, (q, dq), poses[:5], None)
    assert first.status == PreviewStatus.BRAKING and first.mpc_status[9] == 3
    second = teacher.preview_step(
      CONTROL_NS, (q, dq), poses[:5], applied, dt_ns=period_ns
    )
    assert second.ik_calls == 5 and second.acceleration is not None, second.reason
    assert second.mpc_status[9] == 3
    assert second.control_end_ns == CONTROL_NS + period_ns
    assert second.acceleration[9].item() == pytest.approx(-0.2 / (period_ns * 1e-9))


@pytest.mark.skipif(
  not LIBRARY.is_file() or not EXECUTOR.is_file(),
  reason="Build the preview teacher and execution runtime for receipt comparison",
)
@pytest.mark.parametrize(
  "periods_ms",
  [(5,) * 4, (20,) * 4, (20, 5, 20, 35, 80, 5)],
  ids=["5ms", "20ms", "switch"],
)
@pytest.mark.parametrize("control_roll", [False, True], ids=["roll-held", "legacy"])
def test_mz2603_preview_nominal_state_matches_executor_receipts(
  preview_inputs, periods_ms, control_roll
):
  ik, (q, dq), poses = preview_inputs
  names = POLICY_JOINT_NAMES if control_roll else JOINT_NAMES
  if not control_roll:
    q, dq = q[ROLL_HELD_AXES], dq[ROLL_HELD_AXES]
  selected = torch.zeros_like(q[: len(names)])
  wrist_axis = names.index("Larm7_Joint")
  periods = tuple(ms * 1_000_000 for ms in periods_ms)
  with (
    NativePreviewTeacher(
      LIBRARY, ik, CONTROLLER, URDF, control_roll=control_roll
    ) as teacher,
    NativeAccelerationExecutor(
      EXECUTOR, CONTROLLER, URDF, control_roll=control_roll
    ) as executor,
  ):
    assert teacher.joint_names == executor.joint_names == names
    now = 1_000_000  # The reference grid follows the supplied start time.
    tick = teacher.preview_step(now, (q, dq), poses[:5], None, dt_ns=periods[0])
    for i, (period, next_period) in enumerate(
      zip(periods, (*periods[1:], CONTROL_NS), strict=True)
    ):
      assert tick.ik_calls == 5 and tick.acceleration is not None, tick.reason
      assert tick.mpc_status[wrist_axis] == 1, tick.reason
      assert tick.control_end_ns == now + period
      assert tick.target_stamp_ns.tolist() == [now + 20_000_000 * k for k in range(5)]
      assert tick.position_start is not None and tick.velocity_start is not None

      selected[wrist_axis] = 100 if i == 0 else -3
      cmd, applied = executor.body_cmd_from_acceleration(
        selected, (q, dq), dt_ns=period
      )
      if i == 0:
        assert applied[wrist_axis] < selected[wrist_axis]
        assert not torch.allclose(applied, tick.acceleration)
      h = period * 1e-9
      torch.testing.assert_close(
        cmd.position[0],
        tick.position_start + tick.velocity_start * h + 0.5 * applied * h**2,
      )
      torch.testing.assert_close(cmd.velocity[0], tick.velocity_start + applied * h)

      now = tick.control_end_ns
      tick = teacher.preview_step(now, (q, dq), poses[:5], applied, dt_ns=next_period)
      assert tick.acceleration is not None, tick.reason
      assert tick.control_start_ns == now
      torch.testing.assert_close(
        tick.position_start, cmd.position[0], atol=1e-12, rtol=0
      )
      torch.testing.assert_close(
        tick.velocity_start, cmd.velocity[0], atol=1e-12, rtol=0
      )
      torch.testing.assert_close(tick.previous_acceleration, applied)


@pytest.mark.skipif(
  not LIBRARY.is_file() or not EXECUTOR.is_file(),
  reason="Build both preview and executor libraries",
)
def test_mz2603_roll_held_mode_uses_zero_roll_for_ik_and_feedforward(
  preview_inputs, tmp_path
):
  _, (q, dq), poses = preview_inputs
  q[2] = dq[2] = 0.0
  body = (q[ROLL_HELD_AXES], dq[ROLL_HELD_AXES])
  config = yaml.safe_load(IK_CONFIG.read_text())
  config["general_config"]["waist3_enabled"] = True
  config["general_config"]["reset_home_waist_qpos"][2] = 0.05
  ik = tmp_path / "roll_enabled.yaml"
  ik.write_text(yaml.safe_dump(config))
  with (
    NativePreviewTeacher(
      LIBRARY, IK_CONFIG, CONTROLLER, URDF, control_roll=True
    ) as legacy_teacher,
    NativePreviewTeacher(LIBRARY, ik, CONTROLLER, URDF) as teacher,
    NativeAccelerationExecutor(
      EXECUTOR, CONTROLLER, URDF, control_roll=True
    ) as legacy_executor,
    NativeAccelerationExecutor(EXECUTOR, CONTROLLER, URDF) as executor,
  ):
    full = legacy_teacher.preview_step(0, (q, dq), poses[:5], None)
    held = teacher.preview_step(0, body, poses[:5], None)
    assert held.acceleration is not None, held.reason
    assert full.acceleration is not None, full.reason
    assert held.ik_position.shape == (5, 16)
    assert held.mpc_status.shape == held.acceleration.shape == (16,)
    assert torch.count_nonzero(full.ik_position[:, 2]).item() == 0
    torch.testing.assert_close(held.ik_position, full.ik_position[:, ROLL_HELD_AXES])
    torch.testing.assert_close(held.acceleration, full.acceleration[ROLL_HELD_AXES])

    a = torch.linspace(-4.0, 4.0, 17, dtype=q.dtype)
    a[2] = 0.0
    full_cmd, full_applied = legacy_executor.body_cmd_from_acceleration(a, (q, dq))
    held_cmd, held_applied = executor.body_cmd_from_acceleration(
      a[ROLL_HELD_AXES], body
    )
    for field in ("position", "velocity", "effort"):
      torch.testing.assert_close(
        getattr(held_cmd, field), getattr(full_cmd, field)[:, ROLL_HELD_AXES]
      )
    torch.testing.assert_close(held_applied, full_applied[ROLL_HELD_AXES])


@pytest.mark.skipif(
  not EXECUTOR.is_file() or not LEGACY.is_file(),
  reason="Build the executor and legacy runtime to compare commands",
)
def test_mz2603_executor_matches_legacy_and_only_seeds_after_reset(preview_inputs):
  ik, (q, dq), _ = preview_inputs
  poison = torch.full_like(q, torch.nan)
  legacy = NativeController(LEGACY, ik, CONTROLLER, URDF, 1)
  try:
    with NativeAccelerationExecutor(
      EXECUTOR, CONTROLLER, URDF, control_roll=True
    ) as executor:
      executor.reset()
      q_ref = q[:17].clone()
      dq[9] = 0.2
      dq_ref = dq[:17].clone()
      a = torch.zeros_like(q_ref)
      a[9] = 100
      for invalid_ns in (0, -CONTROL_NS, 7_000_000, 85_000_000):
        with pytest.raises(RuntimeError, match="dt_ns"):
          executor.body_cmd_from_acceleration(a, (q, dq), dt_ns=invalid_ns)
      with pytest.raises(RuntimeError, match="Cannot integrate"):
        executor.body_cmd_from_acceleration(a, (poison, poison))
      for i in range(4):
        expected, expected_a = legacy.body_cmd_from_acceleration(
          a[None], q_ref[None], dq_ref[None], CONTROL_NS, start_ns=i * CONTROL_NS
        )
        if i == 2:
          bad_a = a.clone()
          bad_a[-1] = torch.nan
          with pytest.raises(RuntimeError, match="Cannot integrate"):
            executor.body_cmd_from_acceleration(bad_a, (poison, poison))
        body_state = (q, dq) if i == 0 else (poison, poison)
        cmd, applied = executor.body_cmd_from_acceleration(a, body_state)
        torch.testing.assert_close(applied, expected_a[0])
        assert applied[9] < a[9]
        torch.testing.assert_close(cmd.position, expected.position)
        torch.testing.assert_close(cmd.velocity, expected.velocity)
        torch.testing.assert_close(cmd.effort, expected.effort)
        q_ref, dq_ref = cmd.position[0], cmd.velocity[0]
      executor.reset()
      q[9] -= 0.05
      dq[9] = -0.2
      cmd, applied = executor.body_cmd_from_acceleration(torch.zeros_like(a), (q, dq))
      torch.testing.assert_close(cmd.position[0], q[:17] + 0.005 * dq[:17])
      torch.testing.assert_close(cmd.velocity[0], dq[:17])
      assert not applied.any()
  finally:
    legacy.close()
