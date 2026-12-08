"""Clock, native transaction, and physical command-path regressions."""

import json
import runpy
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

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
from mjlab.tasks.mz2603_distillation.actions import JointAcceleration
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
from mjlab.tasks.mz2603_distillation.native import (
  ExecutionReceipt,
  NativeController,
  Status,
)
from mjlab.tasks.mz2603_distillation.pipeline import ControllerPipeline

REPO = Path(__file__).resolve().parents[1]
NATIVE = REPO / "artifacts/mz2603_distillation/native"
LIBRARY = NATIVE / "libmz2603_distillation_native.so"
EXECUTOR = NATIVE / "libmz2603_acceleration_executor.so"
IK = (
  REPO
  / "controller-ik-source/mq02_kinematics/config/MZ2603_V1.1/analytic_ik_service_node.yaml"
)
MPC = REPO / "controller-ik-source/controller/config/MZ2603_V1.1/controller.yaml"
URDF = REPO / (
  "src/mjlab/asset_zoo/robots/mz2603/xmls/"
  "source_8bb48fbbefb0152869187336a8f2e1db63cf2fff0c07d82d5267b6a88de9e80f.urdf"
)
requires_native = pytest.mark.skipif(
  not LIBRARY.is_file() or not EXECUTOR.is_file(),
  reason="Build both ABI 2 native libraries before parity tests",
)
QUALITY = runpy.run_path(str(REPO / "scripts/mz2603_data_quality.py"))


def test_ik_pitch_floor_matches_parallel_waist():
  config = yaml.safe_load(
    (REPO / "configs/mz2603_teacher_20261208/analytic_ik_service_node.yaml").read_text()
  )
  geometry = json.loads(
    (REPO / "src/mjlab/asset_zoo/robots/mz2603/xmls/geometry.json").read_text()
  )
  floor = geometry["pitch"]["limits"][0]
  assert floor == 0.0
  assert config["waist_shoulder"]["pitch"]["lower_bound"] == floor
  assert config["waist_shoulder"]["pitch"]["upper_bound"] == 0.8
  for section in ("general_config", "auto_general_config"):
    assert floor <= config[section]["waist_joint_cmd"][1] <= 0.8
    assert config[section]["reset_home_waist_qpos"][1] == floor
  assert floor <= (
    config["wbs_solver"]["waist_sampling"]["waist_heuristic_targets"][
      "waistPitchTarget"
    ]
    <= 0.8
  )


def test_target_buffer_never_exposes_unreceived_poses():
  stamps = np.arange(6) * TARGET_NS
  available = stamps.copy()
  available[1] += 7_000_000
  poses = np.zeros((6, 3, 7))
  buffer = TargetPoseBuffer(stamps, available, poses)
  seen = []
  for now in range(0, 101_000_000, CONTROL_NS):
    for event in buffer.advance(now):
      seen.append((now, event.stamp_ns))
    assert np.all(available[buffer.preview_slice] <= now)
    assert buffer.reference_start_ns == now - PLAYBACK_NS
  assert seen[:3] == [(0, 0), (30_000_000, 20_000_000), (40_000_000, 40_000_000)]
  buffer.reset()
  assert buffer.advance(0)[0].stamp_ns == 0


def test_npz_preserves_both_clocks_and_locked_roll(tmp_path):
  path = tmp_path / "episode.npz"
  source = 1_000_000_000 + np.arange(4) * TARGET_NS
  arrival = source + 2_000_000
  poses = np.zeros((4, 2, 7))
  poses[..., -1] = 1
  q, v = np.zeros(19), np.zeros(19)
  q[2], v[2] = 0.1, 0.2
  np.savez(
    path,
    target_stamp_ns=source,
    target_available_ns=arrival,
    poses=poses,
    frame_names=["left_hand", "right_hand"],
    frame_id="base_link",
    joint_names=PUBLIC_JOINT_NAMES,
    q0=q,
    v0=v,
    initial_stamp_ns=source[0],
  )
  episode = read_episode(path)
  assert episode.origin_ns == arrival[0]
  assert episode.stamp_ns[0] == -2_000_000
  assert episode.available_ns[0] == 0
  assert episode.q0[2] == episode.v0[2] == 0
  assert episode.measured_initial_roll == 0.1
  assert np.isnan(episode.poses[:, 2]).all()


@pytest.mark.parametrize("state_offset_ms", [-10, 12, None])
def test_rosbag_uses_only_feedback_available_at_first_target(tmp_path, state_offset_ms):
  rosbag = pytest.importorskip("rosbags.rosbag2")
  typesys = pytest.importorskip("rosbags.typesys")
  store = typesys.get_typestore(typesys.Stores.ROS2_HUMBLE)
  types = store.types

  def header(ns, frame="base_link"):
    return types["std_msgs/msg/Header"](
      types["builtin_interfaces/msg/Time"](*divmod(ns, 1_000_000_000)), frame
    )

  pose_type = "geometry_msgs/msg/PoseArray"
  state_type = "sensor_msgs/msg/JointState"
  pose = types["geometry_msgs/msg/Pose"](
    types["geometry_msgs/msg/Point"](0.3, 0.1, 0.8),
    types["geometry_msgs/msg/Quaternion"](0.0, 0.0, 0.0, 1.0),
  )
  stamps = np.arange(3) * TARGET_NS + 1_000_000_000
  q = np.linspace(-0.1, 0.1, len(PUBLIC_JOINT_NAMES))
  state_stamp = int(stamps[0] + (state_offset_ms or 0) * 1_000_000)
  bag = tmp_path / "recording"
  with rosbag.Writer(
    bag, version=9, storage_plugin=rosbag.StoragePlugin.MCAP
  ) as writer:
    target = writer.add_connection("/target_pose", pose_type, typestore=store)
    state = writer.add_connection("/body_state", state_type, typestore=store)
    feedback = types[state_type](
      header(state_stamp),
      list(PUBLIC_JOINT_NAMES),
      q,
      np.zeros_like(q),
      np.zeros_like(q),
    )
    if state_offset_ms is not None:
      writer.write(
        state, state_stamp + 1_000_000, store.serialize_cdr(feedback, state_type)
      )
    for source in stamps:
      msg = types[pose_type](header(int(source)), [pose, pose])
      writer.write(target, int(source + 2_000_000), store.serialize_cdr(msg, pose_type))

  episode = read_episode(bag)
  assert episode.skipped_initial_targets == 0
  np.testing.assert_array_equal(episode.stamp_ns + episode.origin_ns, stamps)
  np.testing.assert_array_equal(
    episode.available_ns + episode.origin_ns, stamps + 2_000_000
  )
  if state_offset_ms == -10:
    assert episode.initial_state_source == "measured"
    assert episode.initial_stamp_ns + episode.origin_ns == state_stamp
    np.testing.assert_array_equal(episode.q0[AXES], q[AXES])
  else:
    assert episode.initial_state_source == "simulation_home"
    assert episode.initial_stamp_ns == 0 and episode.measured_initial_roll is None
    assert episode.q0[PUBLIC_JOINT_NAMES.index("Waist2_Joint")] == 0.025


@pytest.fixture
def inputs():
  model = get_spec(hold_roll=True).compile()
  data = mujoco.MjData(model)
  mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
  addresses = [int(model.joint(name).qposadr[0]) for name in PUBLIC_JOINT_NAMES]
  general = yaml.safe_load(IK.read_text())["general_config"]
  data.qpos[addresses[:3]] = general["waist_joint_cmd"]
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
  clock = np.arange(len(poses)) * TARGET_NS
  return MPC, q, v, clock, poses


@requires_native
def test_streaming_teacher_executor_matches_original_path(inputs):
  cfg, q, v, clock, poses = inputs
  origin = 1_796_223_332_444_056_517
  with (
    NativeController(
      LIBRARY, IK, cfg, URDF, origin_ns=origin, reference_only=True
    ) as original,
    NativeController(LIBRARY, IK, cfg, URDF, origin_ns=origin) as teacher,
    NativeAccelerationExecutor(EXECUTOR, cfg, URDF) as executor,
  ):
    buffer = TargetPoseBuffer(clock, clock, poses)
    original_buffer = TargetPoseBuffer(clock, clock, poses)
    pipeline = ControllerPipeline(teacher, executor, buffer)
    pipeline.reset()
    original.reset()
    tracking = 0
    solved_pitch = []
    for now in range(0, int(clock[-1]) + PLAYBACK_NS + CONTROL_NS, CONTROL_NS):
      expected = original.teacher_tick(now, q, v, original_buffer.advance(now))
      receipt, trace, ik = pipeline.step(now, q, v)
      assert expected.command_valid
      np.testing.assert_array_equal(trace["status"], expected.status)
      np.testing.assert_array_equal(
        trace["reference_stamp_ns"], expected.reference_stamp_ns
      )
      np.testing.assert_allclose(
        trace["reference_position"],
        expected.reference_position,
        atol=1e-9,
        rtol=0,
        equal_nan=True,
      )
      np.testing.assert_allclose(
        trace["reference_velocity"],
        expected.reference_velocity,
        atol=1e-8,
        rtol=0,
        equal_nan=True,
      )
      np.testing.assert_allclose(
        trace["acceleration"], expected.acceleration, atol=1e-6, rtol=1e-6
      )
      np.testing.assert_allclose(receipt.position, expected.position, atol=1e-8, rtol=0)
      np.testing.assert_allclose(receipt.velocity, expected.velocity, atol=1e-7, rtol=0)
      np.testing.assert_allclose(receipt.effort, expected.effort, atol=1e-5, rtol=1e-6)
      assert np.all(trace["reference_time_ns"] == now - PLAYBACK_NS)
      for event, original_event in zip(ik, expected.ik_events, strict=True):
        assert event.stamp_ns == original_event.stamp_ns == clock[event.event_id]
        assert event.result == original_event.result
        assert event.admitted == original_event.admitted
        if event.result in (1, 2) and np.isfinite(event.position[1]):
          solved_pitch.append(float(event.position[1]))
        for name in ("position", "elbow_angle", "residual"):
          np.testing.assert_allclose(
            getattr(event, name),
            getattr(original_event, name),
            atol=1e-10,
            rtol=0,
            equal_nan=True,
          )
      tracking += np.count_nonzero(trace["label_valid"])
    assert tracking > 0
    assert solved_pitch
    assert min(solved_pitch) >= 0.025 - 1e-7


@requires_native
def test_external_action_receipt_replaces_hypothetical_teacher_state(inputs):
  cfg, q, v, clock, poses = inputs
  with (
    NativeController(LIBRARY, IK, cfg, URDF) as teacher,
    NativeAccelerationExecutor(EXECUTOR, cfg, URDF) as executor,
  ):
    buffer = TargetPoseBuffer(clock, clock, poses)
    axes = [JOINT_NAMES.index("Larm7_Joint"), JOINT_NAMES.index("Rarm7_Joint")]
    last = None
    perturbed = synchronized = saturated = speed_limited = 0
    for now in range(0, int(clock[-1]), CONTROL_NS):
      tick = teacher.teacher_tick(now, q, v, buffer.advance(now))
      tracking = tick.status == Status.TRACKING
      if last is not None and tracking.any():
        for actual, expected in (
          (tick.position_start, last.position),
          (tick.velocity_start, last.velocity),
          (tick.previous_acceleration, last.acceleration),
          (tick.start_ns, last.endpoint_ns),
        ):
          np.testing.assert_allclose(
            actual[tracking], expected[tracking], atol=1e-10, rtol=0
          )
        synchronized += 1
      chosen = tick.acceleration.copy()
      chosen[axes] = [120, -120]
      receipt = executor.execute(tick, chosen)
      if tracking[axes].all():
        perturbed += int(
          np.any(abs(receipt.acceleration[axes] - tick.acceleration[axes]) > 1e-8)
        )
        saturated += int(np.allclose(np.abs(receipt.acceleration[axes]), [60, 80]))
        speed_limited += int(np.allclose(np.abs(receipt.velocity[axes]), [6, 8]))
      if now == 0:
        with pytest.raises(RuntimeError, match="Commit"):
          teacher.teacher_tick(CONTROL_NS, q, v)
        with pytest.raises(RuntimeError, match="Invalid execution receipt"):
          teacher.commit(replace(receipt, endpoint_ns=receipt.endpoint_ns + 1))
      teacher.commit(receipt)
      last = receipt
    assert min(perturbed, synchronized, saturated, speed_limited) >= 10
    assert last is not None
    with pytest.raises(ValueError, match="pending"):
      teacher.commit(last)
    teacher.reset()
    reset = teacher.teacher_tick(0, q, v)
    assert reset.sequence > last.sequence
    with pytest.raises(ValueError, match="pending"):
      teacher.commit(last)
    teacher.commit(executor.execute(reset, reset.acceleration))


@requires_native
def test_executor_can_integrate_without_teacher(inputs):
  cfg, q, v, _, _ = inputs
  with NativeAccelerationExecutor(EXECUTOR, cfg, URDF) as executor:
    initial_v = v[AXES].copy()
    initial_v[2] = 5.95
    selected = np.full(16, 100.0)
    first = executor.integrate(selected, q[AXES], initial_v, -PLAYBACK_NS, sequence=1)
    second = executor.integrate(
      selected, first.position, first.velocity, first.endpoint_ns, sequence=2
    )
    assert first.acceleration[2] == pytest.approx(10.0)
    assert second.acceleration[2] == pytest.approx(0.0)
    assert np.isfinite([first.effort, second.effort]).all()
    np.testing.assert_array_equal(second.endpoint_ns, 2 * CONTROL_NS - PLAYBACK_NS)
    assert second.velocity[2] == pytest.approx(6.0)
    with pytest.raises(ValueError, match="finite acceleration"):
      executor.integrate(np.full(16, np.nan), q[AXES], v[AXES], 0, sequence=1)


@requires_native
def test_streaming_respects_jitter_gaps_late_events_and_reset(inputs):
  cfg, q, v, stamps, poses = inputs
  ids = np.array([0, 1, 2, 3, 2, 2, 4, 5, 12, 13, 14, 15])
  availability = stamps[ids] + 2_000_000
  availability[2:6] = [61_000_000, 62_000_000, 63_000_000, 64_000_000]
  buffer = TargetPoseBuffer(stamps[ids], availability, poses[ids])
  with (
    NativeController(LIBRARY, IK, cfg, URDF) as teacher,
    NativeAccelerationExecutor(EXECUTOR, cfg, URDF) as executor,
  ):
    pipe = ControllerPipeline(teacher, executor, buffer)
    history = []
    for _ in range(2):
      pipe.reset()
      seen = []
      status = []
      for now in range(0, int(stamps[-1]) + 260_000_000, CONTROL_NS):
        receipt, trace, results = pipe.step(now, q, v)
        seen.extend(results)
        status.extend(trace["status"])
        last = trace["preview_end"]
        assert np.all(availability[:last] <= now)
        assert np.all(availability[last:] > now)
        assert np.all(trace["reference_time_ns"] == now - PLAYBACK_NS)
        assert np.isfinite(receipt.position).all()
      assert [result.event_id for result in seen] == list(range(len(ids)))
      assert [result.stamp_ns for result in seen] == stamps[ids].tolist()
      assert all(
        result.reason == "duplicate_or_old_source_stamp" for result in seen[4:6]
      )
      assert {Status.TRACKING, Status.HOLD, Status.BRAKING} <= set(status)
      history.append(np.stack([event.elbow_angle for event in seen]))
    np.testing.assert_allclose(*history, atol=1e-10, rtol=0)


def test_mjlab_uses_only_queued_native_receipt(inputs):
  _, q, v, _, _ = inputs
  initial = np.stack((q, q.copy()))
  initial[:, 1] = [0.05, 0.10]
  initial[1, 0] += 0.07
  env = ManagerBasedRlEnv(
    make_mz2603_distillation_env_cfg(initial, np.stack((v, v))),
    device=get_test_device(),
  )
  try:
    obs, _ = env.reset()
    feedback = obs["feedback"]
    assert isinstance(feedback, torch.Tensor)
    assert env.physics_dt == pytest.approx(0.001)
    assert env.step_dt == pytest.approx(0.005)
    assert feedback.shape == (2, 59)
    torch.testing.assert_close(
      feedback[:, :19], torch.as_tensor(initial).to(feedback), atol=1e-5, rtol=0
    )
    action = env.action_manager.get_term("joint_acceleration")
    assert isinstance(action, JointAcceleration)
    assert action.action_dim == 16
    robot = env.scene["robot"]
    ids, _ = robot.find_joints(JOINT_NAMES, preserve_order=True)
    roll, _ = robot.find_joints(("Waist3_Joint",), preserve_order=True)
    receipts = [
      ExecutionReceipt(
        1,
        joints[AXES],
        np.zeros(16),
        np.full(16, i + 1.0),
        np.zeros(16),
        np.full(16, CONTROL_NS),
      )
      for i, joints in enumerate(initial)
    ]
    action.queue_receipts(receipts)
    start_time = env.sim.data.time.clone()
    env.step(torch.zeros((2, 16), device=env.device))
    torch.testing.assert_close(
      env.sim.data.time - start_time,
      torch.full_like(start_time, 0.005),
      atol=1e-8,
      rtol=0,
    )
    for actual, expected in (
      (robot.data.joint_pos_target, [r.position for r in receipts]),
      (robot.data.joint_vel_target, [r.velocity for r in receipts]),
      (robot.data.joint_effort_target, [r.effort for r in receipts]),
    ):
      torch.testing.assert_close(
        actual[:, ids], torch.as_tensor(np.stack(expected)).to(actual)
      )
      assert torch.count_nonzero(actual[:, roll]).item() == 0
    assert torch.abs(robot.data.joint_pos[:, roll]).max() < 1e-5
    other_before = robot.data.joint_pos[1].clone()
    obs, _ = env.reset(env_ids=torch.tensor([0], device=env.device))
    feedback = obs["feedback"]
    assert isinstance(feedback, torch.Tensor)
    torch.testing.assert_close(robot.data.joint_pos[1], other_before)
    torch.testing.assert_close(
      feedback[0, :19], torch.as_tensor(initial[0]).to(feedback), atol=1e-5, rtol=0
    )
    with pytest.raises(RuntimeError, match="receipt"):
      env.step(torch.zeros((2, 16), device=env.device))
  finally:
    env.close()


@pytest.fixture
def quality_episode(inputs, tmp_path, request):
  cfg, q, v, stamps, poses = inputs
  poses = np.broadcast_to(poses[:1], poses.shape).copy()
  feedback = np.r_[q, v, poses[0, :2].ravel(), [0, 0, 0, 0, 0, 0, 1]]
  if getattr(request, "param", False):
    poses[len(poses) // 2, 0] = np.nan
  ik_rows, rows = [], []
  output = tmp_path / "quality_episode"
  output.mkdir()
  with (
    NativeController(LIBRARY, IK, cfg, URDF) as teacher,
    NativeAccelerationExecutor(EXECUTOR, cfg, URDF) as executor,
  ):
    pipeline = ControllerPipeline(
      teacher, executor, TargetPoseBuffer(stamps, stamps, poses)
    )
    for now in range(0, int(stamps[-1]) + PLAYBACK_NS + CONTROL_NS, CONTROL_NS):
      # Build the legacy raw-target trace exercised by the compatibility tests.
      targets = pipeline.buffer.advance(now)
      tick = teacher.teacher_tick(now, q, v, targets)
      receipt = executor.execute(tick, tick.acceleration)
      teacher.commit(receipt)
      row = pipeline.record(now, targets, tick, receipt, tick.acceleration)
      events = tick.ik_events
      row.update(
        body_state=feedback, body_state_next=feedback, contact_penetration_mm=0.0
      )
      rows.append(row)
      ik_rows.extend({"decision_ns": now, **asdict(event)} for event in events)
  np.savez(output / "targets.npz", stamp_ns=stamps, available_ns=stamps, poses=poses)
  event_arrays: dict[str, Any] = {
    key: np.stack([row[key] for row in ik_rows]) for key in ik_rows[0]
  }
  np.savez(output / "ik_events.npz", **event_arrays)
  shards = (rows[:19], rows[19:])
  for shard, records in enumerate(shards):
    trace_arrays: dict[str, Any] = {
      key: np.stack([row[key] for row in records]) for key in records[0]
    }
    np.savez(output / f"trace_{shard:06}.npz", **trace_arrays)
  (output / "meta.json").write_text(
    json.dumps(
      {
        "result": "complete",
        "schema_version": 2,
        "joint_names": JOINT_NAMES,
        "body_joint_names": PUBLIC_JOINT_NAMES,
        "target_pose_groups": ["left_hand", "right_hand", "waist"],
        "reference_frame": "base_link",
        "roll_locked": True,
        "control_ns": CONTROL_NS,
        "target_ns": TARGET_NS,
        "playback_ns": PLAYBACK_NS,
        "horizon_ns": 60_000_000,
        "ik_offset_ns": 0,
        "provenance": {"controller_config": "cfg", "scene": "scene"},
        "ticks": len(rows),
        "expected_ticks": len(rows),
        "ik_events": len(ik_rows),
        "shards": len(shards),
      }
    )
  )
  limits = QUALITY["read_joint_limits"](cfg, QUALITY["SCENE"], JOINT_NAMES)
  settings = QUALITY["QualityConfig"].load(QUALITY["DEFAULT_CONFIG"])
  return output, limits, settings


@requires_native
@pytest.mark.parametrize(
  ("mutation", "expected", "code"),
  [
    ("none", "valid", None),
    ("clock", "invalid", "clock_or_preview_mismatch"),
    ("integration", "invalid", "integration_mismatch"),
    ("future", "invalid", "reference_future_information"),
    ("nan", "invalid", "nonfinite"),
    ("admitted_missing_pose", "invalid", "invalid_hand_pose_admitted"),
    ("tracking", "valid_difficult", "tracking_p95"),
  ],
)
def test_quality_distinguishes_corruption_and_difficult_tracking(
  quality_episode, mutation, expected, code
):
  output, limits, settings = quality_episode
  if mutation == "admitted_missing_pose":
    path = output / "targets.npz"
    with np.load(path) as data:
      targets = dict(data)
    targets["poses"][8, 0] = np.nan
    np.savez(path, **targets)
  elif mutation == "future":
    path = output / "ik_events.npz"
    with np.load(path) as data:
      ik = dict(data)
    # No available IK knot can support the reference grid in the trace.
    ik["admitted"][:] = False
    np.savez(path, **ik)
  elif mutation != "none":
    for path in output.glob("trace_*.npz"):
      with np.load(path) as data:
        raw = dict(data)
      if mutation == "clock":
        raw["decision_ns"][2] += 1
      elif mutation == "integration":
        index = np.argwhere(raw["status"] == Status.TRACKING)[0]
        raw["body_cmd"][*index, 0] += 0.01
      elif mutation == "nan":
        raw["body_state"][0, 0] = np.nan
      else:
        for key in ("body_state", "body_state_next"):
          raw[key][:, 2 * len(PUBLIC_JOINT_NAMES)] += 0.2
      np.savez(path, **raw)
  report = QUALITY["evaluate_episode"](output, limits, settings, "cfg", "scene")
  assert report["result"] == expected, report
  if code is not None:
    issues = report["hard_issues"] + report["difficult_issues"]
    assert code in {issue["code"] for issue in issues}


@requires_native
@pytest.mark.parametrize("quality_episode", [True], indirect=True)
def test_quality_retains_missing_pose_when_ik_rejects_it(quality_episode):
  output, limits, settings = quality_episode
  report = QUALITY["evaluate_episode"](output, limits, settings, "cfg", "scene")
  assert report["result"] == "valid_difficult", report
  assert report["missing_hand_pose_events"] == 1
  assert report["tracking_label_fraction"] > 0
  assert report["target_speed"] is not None
  assert set(report["tracking"]) == {"left_hand", "right_hand"}


@requires_native
def test_sidecar_receives_student_state_even_in_hold_and_after_reset(inputs):
  cfg, q, v, _, _ = inputs
  with (
    NativeController(LIBRARY, IK, cfg, URDF) as teacher,
    NativeAccelerationExecutor(EXECUTOR, cfg, URDF) as executor,
  ):
    previous = None
    for i in range(8):
      tick = teacher.teacher_tick(i * CONTROL_NS, q, v)
      assert np.all(tick.status == Status.HOLD)
      if previous is not None:
        for actual, expected in (
          (tick.position_start, previous.position),
          (tick.velocity_start, previous.velocity),
          (tick.previous_acceleration, previous.acceleration),
          (tick.start_ns, previous.endpoint_ns),
        ):
          np.testing.assert_array_equal(actual, expected)
      student_hold = i == 4
      actual = executor.integrate(
        np.full(16, 0.0 if student_hold else 0.75),
        tick.position_start,
        np.zeros(16) if student_hold else tick.velocity_start,
        tick.start_ns,
        sequence=tick.sequence,
      )
      if i == 0:
        with pytest.raises(RuntimeError, match="differs"):
          teacher.commit(actual)  # Protected legacy fallback.
        with pytest.raises(RuntimeError, match="differs"):
          teacher.commit(
            replace(actual, velocity=actual.velocity + 1), independent_student=True
          )
        with pytest.raises(RuntimeError, match="Invalid execution receipt"):
          teacher.commit(
            replace(actual, endpoint_ns=actual.endpoint_ns + 1),
            independent_student=True,
          )
      teacher.commit(actual, independent_student=True)
      previous = actual
    teacher.reset()
    tick = teacher.teacher_tick(0, q, v)
    np.testing.assert_array_equal(tick.position_start, q[AXES])
    np.testing.assert_array_equal(tick.previous_acceleration, 0)


@requires_native
def test_dagger_quality_checks_sidecar_and_receipt_separately(quality_episode):
  directory, limits, settings = quality_episode
  meta = json.loads((directory / "meta.json").read_text())
  meta["data_source"] = "dagger"
  (directory / "meta.json").write_text(json.dumps(meta))
  for path in sorted(directory.glob("trace_*.npz")):
    with np.load(path) as f:
      raw = dict(f)
    n = len(raw["decision_ns"])
    for key in (
      "position_start",
      "velocity_start",
      "previous_acceleration",
      "integration_start_ns",
      "integration_period_ns",
    ):
      raw["teacher_" + key] = raw[key].copy()
    raw["execution_actor"] = np.repeat("student", n)
    raw["student_mode"] = np.repeat("tracking", n)
    raw["student_acceleration"] = raw["selected_acceleration"].copy()
    raw["integration_period_ns"] = np.full((n, 16), CONTROL_NS, dtype=np.int64)
    # Keep the same visited state but give its sidecar a different legal candidate.
    t, j = np.argwhere(raw["status"] == Status.TRACKING)[0]
    raw["acceleration"][t, j] += 0.2
    dt = CONTROL_NS / 1e9
    raw["teacher_body_cmd"][t, j, 0] += 0.5 * 0.2 * dt**2
    raw["teacher_body_cmd"][t, j, 1] += 0.2 * dt
    np.savez(path, **raw)
  report = QUALITY["evaluate_episode"](directory, limits, settings, "cfg", "scene")
  assert report["result"] == "valid", report
  # The final failed transaction is unrecorded. A checked continuous
  # prefix is usable; a mismatched declaration of its takeover is not.
  meta.update(
    result="partial", error="physical terminal", expected_ticks=meta["ticks"] + 1
  )
  meta["student_stop_tick"] = meta["expected_ticks"]
  (directory / "meta.json").write_text(json.dumps(meta))
  prefix = QUALITY["evaluate_episode"](directory, limits, settings, "cfg", "scene")
  assert prefix["result"] == "valid_difficult"
  assert prefix["student_executed_ticks"] == meta["ticks"]
  meta["student_start_tick"] = 2
  (directory / "meta.json").write_text(json.dumps(meta))
  wrong_actor = QUALITY["evaluate_episode"](directory, limits, settings, "cfg", "scene")
  assert "invalid_execution_actor" in {
    issue["code"] for issue in wrong_actor["hard_issues"]
  }
  meta["student_start_tick"] = 0
  (directory / "meta.json").write_text(json.dumps(meta))
  path = sorted(directory.glob("trace_*.npz"))[-1]
  with np.load(path) as f:
    raw = dict(f)
  raw["applied_acceleration"][1, 3] += 1
  np.savez(path, **raw)
  report = QUALITY["evaluate_episode"](directory, limits, settings, "cfg", "scene")
  assert "student_applied_mismatch" in {
    issue["code"] for issue in report["hard_issues"]
  }


@requires_native
def test_sidecar_tracking_and_braking_do_not_select_student_actions(inputs):
  cfg, q, v, stamps, poses = inputs
  # Four valid IK knots, then an actual data gap long enough for a native brake.
  stream = TargetPoseBuffer(stamps[:4], stamps[:4], poses[:4])
  with (
    NativeController(LIBRARY, IK, cfg, URDF) as teacher,
    NativeAccelerationExecutor(EXECUTOR, cfg, URDF) as executor,
  ):
    previous = None
    reversed_modes = set()
    for i in range(75):
      now = i * CONTROL_NS
      tick = teacher.teacher_tick(now, q, v, stream.advance(now))
      if previous is not None:
        np.testing.assert_array_equal(tick.position_start, previous.position)
        np.testing.assert_array_equal(tick.velocity_start, previous.velocity)
        np.testing.assert_array_equal(tick.previous_acceleration, previous.acceleration)
      student_hold = np.all(tick.status == Status.TRACKING) and i % 5 == 0
      if student_hold:
        reversed_modes.add("tracking_teacher_holding_student")
      if np.any(tick.status == Status.BRAKING):
        reversed_modes.add("braking_teacher_tracking_student")
      actual = executor.integrate(
        np.full(16, 0.0 if student_hold else 1.25),
        tick.position_start,
        np.zeros(16) if student_hold else tick.velocity_start,
        tick.start_ns,
        sequence=tick.sequence,
      )
      teacher.commit(actual, independent_student=True)
      previous = actual
    assert reversed_modes == {
      "tracking_teacher_holding_student",
      "braking_teacher_tracking_student",
    }
