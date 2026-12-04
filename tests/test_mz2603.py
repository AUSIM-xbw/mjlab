"""Physical closure, native input routing, reset isolation and rollout checks."""

import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import pytest
import torch
from conftest import get_test_device
from scipy.special import betainc

from mjlab.actuator.actuator import ActuatorCmd
from mjlab.asset_zoo.robots.mz2603 import (
  MZ2603_URDF,
  POLICY_JOINT_NAMES,
  PUBLIC_JOINT_NAMES,
  get_mz2603_robot_cfg,
  get_mz2603_sim_cfg,
)
from mjlab.asset_zoo.robots.mz2603.actuators import (
  SMR_ENGAGEMENT_ALPHA,
  SMR_ENGAGEMENT_BETA,
  GasSpringActuator,
  JointHardStopActuator,
  ParallelWaistActuator,
)
from mjlab.asset_zoo.robots.mz2603.kinematics import WaistKinematics
from mjlab.asset_zoo.robots.mz2603.mdp import gas_spring_force, native_pid_gains
from mjlab.asset_zoo.robots.mz2603.mz2603_constants import get_spec
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg, mdp
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.scene import SceneCfg


def test_xml_default_pose_drives_reset_and_action_offset():
  expected = {
    "Head1_Joint": -0.2,
    "Head2_Joint": 0.0,
    "Waist2_Joint": 0.025,
    "Waist3_Joint": 0.0,
  }
  model = get_spec().compile()
  data = mujoco.MjData(model)
  mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
  mujoco.mj_forward(model, data)
  for name, value in expected.items():
    assert data.qpos[model.joint(name).qposadr[0]] == pytest.approx(value)
  np.testing.assert_allclose(model.joint("Waist2_Joint").range, [0.025, 0.55])
  for side in ("left", "right"):
    assert data.ten_length[model.tendon(f"tendon_rod_{side}").id] == pytest.approx(
      0.079, abs=1e-12
    )
  cfg = ManagerBasedRlEnvCfg(
    scene=SceneCfg(num_envs=1, entities={"robot": get_mz2603_robot_cfg()}),
    sim=get_mz2603_sim_cfg(),
    decimation=1,
    episode_length_s=1.0,
    actions={
      "position": mdp.JointPositionActionCfg(
        entity_name="robot", actuator_names=PUBLIC_JOINT_NAMES, scale=1.0
      )
    },
  )
  default_env = ManagerBasedRlEnv(cfg, device=get_test_device())
  try:
    default_env.reset()
    robot = default_env.scene["robot"]
    # mjlab reset, not the XML pose keyframe, initializes multi-input PID controls.
    model = default_env.sim.mj_model
    for i in range(model.nactuator):
      if model.actuator_ctrlnum[i] == 3:
        adr = int(model.actuator_ctrladr[i])
        qadr = model.jnt_qposadr[model.actuator_trnid[i, 0]]
        torch.testing.assert_close(
          default_env.sim.data.ctrl[:, adr], default_env.sim.data.qpos[:, qadr]
        )
    default_env.action_manager.process_action(
      torch.zeros((1, len(PUBLIC_JOINT_NAMES)), device=default_env.device)
    )
    default_env.action_manager.apply_action()
    for name, value in expected.items():
      ids, _ = robot.find_joints((name,))
      target = torch.full((1, 1), value, device=default_env.device)
      torch.testing.assert_close(robot.data.default_joint_pos[:, ids], target)
      torch.testing.assert_close(robot.data.joint_pos[:, ids], target)
      torch.testing.assert_close(robot.data.joint_pos_target[:, ids], target)
  finally:
    default_env.close()


def test_pitch_lower_stop_excludes_spring_transition_for_commands_and_state():
  k = WaistKinematics("cpu", (False, True, True, True, True, True, True, True))
  q = torch.tensor([[0.0, 0.0], [0.01, 0.0]], dtype=torch.float64)
  v = torch.tensor([[-0.1, 0.0], [0.1, 0.0]], dtype=torch.float64)
  for project in (k.project_command, k.project_reset, k.project_state):
    projected_q, projected_v = project(q, v)
    torch.testing.assert_close(
      projected_q, torch.tensor([[0.025, 0.0]]).double().expand(2, -1)
    )
    torch.testing.assert_close(
      projected_v, torch.tensor([[0.0, 0.0], [0.1, 0.0]]).double()
    )
    _, valid = k.ik(projected_q)
    assert valid.all()


def test_opposite_motor_coordinates_preserve_pose_forces_and_acceleration():
  spec = get_spec()
  model = spec.compile()
  # Reference is the previous +X/+X convention with exactly the same mechanics.
  reference_spec = get_spec()
  reference_joint = reference_spec.joint("tendon_motor_right")
  assert reference_joint is not None
  reference_joint.axis[:] = [1, 0, 0]
  reference_joint.range[:] = [-1.02, 0.01]
  reference = reference_spec.compile()
  urdf = ET.parse(MZ2603_URDF)
  for side in ("left", "right"):
    joint = urdf.find(f"joint[@name='waist_{side}_crank_joint']")
    assert joint is not None
    limit, axis = joint.find("limit"), joint.find("axis")
    assert limit is not None and axis is not None
    mid = model.joint(f"tendon_motor_{side}").id
    np.testing.assert_allclose(
      [float(limit.attrib["lower"]), float(limit.attrib["upper"])], model.jnt_range[mid]
    )
    np.testing.assert_allclose(
      np.fromstring(axis.attrib["xyz"], sep=" "), model.jnt_axis[mid]
    )
  k = WaistKinematics("cpu")
  ids = [model.joint(n).qposadr[0] for n in ("Waist2_Joint", "Waist3_Joint")]
  mids = [model.joint(f"tendon_motor_{s}").qposadr[0] for s in ("left", "right")]
  sign = np.ones(model.nv)
  sign[mids[1]] = -1
  for pose in ([0.15, 0.06], [0.3, -0.15], [0.5, 0.2]):
    q = torch.tensor([pose], dtype=torch.float64)
    motor, valid = k.ik(q)
    assert valid.all() and motor[0, 0] < 0 < motor[0, 1]
    data, old = mujoco.MjData(model), mujoco.MjData(reference)
    data.qpos[ids], data.qpos[mids] = pose, motor[0].numpy()
    data.qvel[ids] = [0.1, -0.03]
    data.qvel[mids] = k.jacobian(q)[0].numpy() @ data.qvel[ids]
    old.qpos[:] = data.qpos * sign
    old.qvel[:] = data.qvel * sign
    for side, torque in (("left", 3.0), ("right", -5.0)):
      aid = model.actuator(f"tendon_motor_{side}").id
      adr = model.actuator_ctrladr[aid]
      jid = model.joint(f"tendon_motor_{side}").qposadr[0]
      ctrl = np.array([data.qpos[jid], data.qvel[jid], torque])
      data.ctrl[adr : adr + 3] = ctrl
      old.ctrl[adr : adr + 3] = ctrl * (-1 if side == "right" else 1)
      gas = model.actuator_ctrladr[model.actuator(f"tendon_gas_{side}").id]
      data.ctrl[gas] = old.ctrl[gas] = 505.95
    mujoco.mj_forward(model, data)
    mujoco.mj_forward(reference, old)
    np.testing.assert_allclose(data.xpos, old.xpos, atol=1e-12)
    np.testing.assert_allclose(data.xmat, old.xmat, atol=1e-12)
    np.testing.assert_allclose(data.ten_length, old.ten_length, atol=1e-12)
    np.testing.assert_allclose(data.ten_velocity, old.ten_velocity, atol=1e-12)
    np.testing.assert_allclose(data.qfrc_actuator, old.qfrc_actuator * sign, atol=1e-10)
    np.testing.assert_allclose(data.qacc, old.qacc * sign, atol=1e-8, rtol=1e-10)


def test_ik_closes_physical_rods_and_jacobian_velocity():
  m = get_spec().compile()
  d = mujoco.MjData(m)
  k = WaistKinematics("cpu")
  structural = [m.joint(n).qposadr[0] for n in ("Waist2_Joint", "Waist3_Joint")]
  motors = [m.joint(n).qposadr[0] for n in ("tendon_motor_left", "tendon_motor_right")]
  rods = [m.tendon(n).id for n in ("tendon_rod_left", "tendon_rod_right")]
  for pose in ([0.025, 0.0], [0.15, 0.06], [0.3, -0.15], [0.5, 0.2]):
    q = torch.tensor([pose], dtype=torch.float64)
    theta, valid = k.ik(q)
    assert valid.all()
    d.qpos[structural], d.qpos[motors] = pose, theta[0].numpy()
    mujoco.mj_forward(m, d)
    np.testing.assert_allclose(d.ten_length[rods], [0.079, 0.079], atol=1e-12)
    d.qvel[structural] = [0.1, -0.03]
    d.qvel[motors] = k.jacobian(q)[0].numpy() @ np.array([0.1, -0.03])
    mujoco.mj_forward(m, d)
    np.testing.assert_allclose(d.ten_velocity[rods], 0, atol=1e-9)


def test_reset_projects_coupled_stop_and_outward_velocity():
  k = WaistKinematics("cpu")
  q, v = k.project_reset(torch.tensor([[0.0, 0.5]]), torch.tensor([[0.0, 1.0]]))
  normal = np.array([-0.89, 1.0])
  expected = np.array([0.0, 0.5]) - normal * 0.492 / (normal @ normal)
  np.testing.assert_allclose(q[0].numpy(), expected, atol=1e-12)
  assert float(v[0] @ k.a[4]) <= 1e-12
  _, valid = k.ik(q)
  assert valid.all()


def test_smr_beta_spring_force_and_device_interpolation(env):
  robot = env.scene["robot"]
  spring = next(a for a in robot.actuators if isinstance(a, GasSpringActuator))
  assert spring.cfg.force_n == 1011.9 / 2
  assert spring.cfg.engagement == "smr_beta"
  x = torch.linspace(-0.1, 1.1, 100001, device=env.device)
  actual = spring.beta_engagement(x).cpu().numpy()
  expected = betainc(
    SMR_ENGAGEMENT_ALPHA, SMR_ENGAGEMENT_BETA, x.cpu().numpy().astype(float).clip(0, 1)
  )
  np.testing.assert_allclose(actual, expected, atol=3e-7, rtol=0)
  assert np.all(np.diff(actual) >= 0)
  assert actual[0] == 0 and actual[-1] == 1

  # Exercise the actual force path, including per-environment normalization.
  saved = robot.data.joint_pos[:, spring.pitch_id].clone()
  pitch = torch.tensor([-0.01, 0.01, 0.025, 0.3], device=env.device)
  ids = torch.tensor([spring.pitch_id], device=env.device)
  unused = torch.zeros((4, 2), device=env.device)
  try:
    robot.write_joint_position_to_sim(pitch[:, None], ids)
    force = spring.compute(ActuatorCmd(unused, unused, unused, unused, unused))
    normalized = (
      (pitch[:, None].double() - spring.zero_pitch_rad.double())
      / (spring.full_pitch_rad.double() - spring.zero_pitch_rad.double())
    ).clamp(0, 1)
    expected_force = spring.force_n.cpu().numpy() * betainc(
      SMR_ENGAGEMENT_ALPHA, SMR_ENGAGEMENT_BETA, normalized.cpu().numpy()
    )
    np.testing.assert_allclose(force.cpu().numpy(), expected_force, atol=0.0002, rtol=0)
    torch.testing.assert_close(force[0], torch.zeros_like(force[0]))
    torch.testing.assert_close(force[2:], spring.force_n[2:])
  finally:
    robot.write_joint_position_to_sim(saved[:, None], ids)


def test_task_spring_dr_is_partial_nominal_and_reset_persistent(env):
  robot = env.scene["robot"]
  spring = next(a for a in robot.actuators if isinstance(a, GasSpringActuator))
  original = spring.force_n.clone()
  ids = torch.tensor([1, 3], device=env.device)
  other = torch.tensor([0, 2], device=env.device)
  try:
    for _ in range(2):
      gas_spring_force(env, ids, ranges=(0.8, 0.8))
      torch.testing.assert_close(
        spring.force_n[ids], torch.full((2, 2), 505.95 * 0.8, device=env.device)
      )
    torch.testing.assert_close(spring.force_n[other], original[other])
    robot.reset(ids)
    torch.testing.assert_close(
      spring.force_n[ids], torch.full((2, 2), 505.95 * 0.8, device=env.device)
    )
    gas_spring_force(env, None, ranges=(1.0, 0.05), distribution="gaussian")
    torch.testing.assert_close(spring.force_n[:, 0], spring.force_n[:, 1])
    assert torch.unique(spring.force_n[:, 0]).numel() > 1
    gas_spring_force(
      env, ids, ranges=(400.0, 600.0), operation="abs", shared_between_struts=False
    )
    assert bool(((spring.force_n[ids] >= 400) & (spring.force_n[ids] <= 600)).all())
    assert not torch.equal(spring.force_n[ids, 0], spring.force_n[ids, 1])
    gas_spring_force(env, ids, ranges=(-1000.0, -1000.0), operation="add")
    torch.testing.assert_close(
      spring.force_n[ids], torch.zeros((2, 2), device=env.device)
    )
  finally:
    spring.set_parameters(
      torch.arange(env.num_envs, device=env.device), force_n=original
    )


@pytest.fixture(scope="module")
def env():
  robot = get_mz2603_robot_cfg()
  # Do not mix wildcard and exact keys: use an explicit complete initial pose.
  robot.init_state.joint_pos = dict.fromkeys(
    (
      *POLICY_JOINT_NAMES,
      "Head1_Joint",
      "Head2_Joint",
      "tendon_motor_left",
      "tendon_motor_right",
    ),
    0.0,
  )
  robot.init_state.joint_pos.update(
    {"Waist2_Joint": 0.15, "Waist3_Joint": 0.04, "Larm1_Joint": 0.2}
  )
  cfg = ManagerBasedRlEnvCfg(
    scene=SceneCfg(num_envs=4, entities={"robot": robot}),
    sim=get_mz2603_sim_cfg(),
    decimation=20,
    episode_length_s=10.0,
    seed=7,
    observations={
      "actor": ObservationGroupCfg(
        terms={
          "q": ObservationTermCfg(func=lambda env: env.scene["robot"].data.joint_pos),
        }
      )
    },
    actions={
      "position": mdp.JointPositionActionCfg(
        entity_name="robot",
        actuator_names=POLICY_JOINT_NAMES,
        scale=1.0,
        use_default_offset=False,
      )
    },
  )
  result = ManagerBasedRlEnv(cfg, device=get_test_device())
  yield result
  result.close()


def test_controls_action_boundary_and_reset_history(env):
  env.reset()
  robot = env.scene["robot"]
  m = env.sim.mj_model
  assert env.action_manager.total_action_dim == 17
  assert len(robot.indexing.ctrl_ids) == 59
  assert robot.data.actuator_force.shape == (4, 21)
  assert all(
    "tendon_motor" not in name
    for name in env.action_manager._terms["position"].target_names
  )
  for i in range(m.nactuator):
    if m.actuator_ctrlnum[i] != 3:
      continue
    adr, n = int(m.actuator_historyadr[i]), int(m.actuator_history[i, 0])
    start = int(m.actuator_ctrladr[i])
    ctrl = env.sim.data.ctrl[:, start : start + 3]
    history = env.sim.data.history[:, adr + 2 + n : adr + 2 + 4 * n].reshape(4, n, 3)
    torch.testing.assert_close(history, ctrl[:, None].expand_as(history))
  waist = next(a for a in robot.actuators if isinstance(a, ParallelWaistActuator))
  q = robot.data.joint_pos[:, waist.target_ids]
  motor, valid = waist.kinematics.ik(q)
  assert valid.all()
  torch.testing.assert_close(
    robot.data.joint_pos[:, waist.motor_joint_ids], motor.float()
  )


def test_partial_reset_preserves_other_worlds_and_spring_parameters(env):
  env.reset()
  robot = env.scene["robot"]
  spring = next(a for a in robot.actuators if isinstance(a, GasSpringActuator))
  waist = next(a for a in robot.actuators if isinstance(a, ParallelWaistActuator))
  ids = torch.tensor([1, 3], device=env.device)
  untouched = torch.tensor([0, 2], device=env.device)
  spring.set_parameters(
    ids, force_n=torch.tensor([[0.0, 0.0], [300.0, 600.0]], device=env.device)
  )
  action = robot.data.joint_pos[
    :, env.action_manager._terms["position"].target_ids
  ].clone()
  env.step(action)
  history = env.sim.data.history[untouched].clone()
  q = robot.data.joint_pos[untouched].clone()
  ticks = waist.ticks[untouched].clone()
  env.reset(env_ids=ids)
  torch.testing.assert_close(history, env.sim.data.history[untouched], atol=0, rtol=0)
  torch.testing.assert_close(q, robot.data.joint_pos[untouched], atol=0, rtol=0)
  torch.testing.assert_close(ticks, waist.ticks[untouched], atol=0, rtol=0)
  torch.testing.assert_close(
    spring.force_n[ids], torch.tensor([[0.0, 0.0], [300.0, 600.0]], device=env.device)
  )
  torch.testing.assert_close(
    env.sim.data.ctrl[ids[:, None], spring.global_ctrl_ids], spring.force_n[ids]
  )
  spring.set_parameters(
    ids, force_n=torch.full((2, 2), spring.cfg.force_n, device=env.device)
  )


def test_batched_rollout_native_pid_and_waist_schedule(env):
  env.reset()
  robot = env.scene["robot"]
  waist = next(a for a in robot.actuators if isinstance(a, ParallelWaistActuator))
  action = robot.data.joint_pos[
    :, env.action_manager._terms["position"].target_ids
  ].clone()
  for _ in range(15):
    env.step(action)
  assert torch.isfinite(robot.data.joint_pos).all()
  assert torch.isfinite(waist.structural_motor_effort).all()
  assert not waist.invalid_command.any()
  assert (waist.ticks == 300).all()
  assert (
    robot.data.joint_pos[:, waist.target_ids]
    - torch.tensor([0.15, 0.04], device=env.device)
  ).abs().max() < 0.1


def test_native_pid_dr_uses_actuator_ids_not_ctrl_addresses(env):
  env.sim.expand_model_fields(("actuator_biasprm",))
  before = env.sim.model.actuator_biasprm.clone()
  ids = torch.tensor([1, 3], device=env.device)
  selected = SceneEntityCfg("robot", actuator_names="tendon_motor_right")
  native_pid_gains(
    env, ids, kp_range=(0.5, 0.5), kd_range=(0.8, 0.8), asset_cfg=selected
  )
  aid = env.sim.mj_model.actuator("robot/tendon_motor_right").id
  default = env.sim.get_default_field("actuator_biasprm")
  torch.testing.assert_close(
    env.sim.model.actuator_biasprm[ids, aid, 1], default[aid, 1].expand(2) * 0.5
  )
  torch.testing.assert_close(
    env.sim.model.actuator_biasprm[ids, aid, 2], default[aid, 2].expand(2) * 0.8
  )
  before[ids, aid, 1] = default[aid, 1] * 0.5
  before[ids, aid, 2] = default[aid, 2] * 0.8
  torch.testing.assert_close(env.sim.model.actuator_biasprm[:], before)
  native_pid_gains(
    env, ids, kp_range=(1.0, 1.0), kd_range=(1.0, 1.0), asset_cfg=selected
  )


def test_recorded_velocity_mapping_and_command_hold(env):
  env.reset()
  robot = env.scene["robot"]
  waist = next(a for a in robot.actuators if isinstance(a, ParallelWaistActuator))
  cmd = waist.get_command(robot.data)
  cmd.position_target[:] = torch.tensor([0.2, 0.04], device=env.device)
  cmd.velocity_target[:] = torch.tensor([0.1, -0.02], device=env.device)
  cmd.effort_target.zero_()
  waist.cfg.use_velocity_target = True
  try:
    first = waist.compute(cmd).clone()
    expected = (
      waist.kinematics.jacobian(cmd.position_target)
      @ cmd.velocity_target.double()[..., None]
    )[..., 0]
    torch.testing.assert_close(first[:, [1, 4]], expected.float())
    torch.testing.assert_close(first[:, [2, 5]], torch.zeros((4, 2), device=env.device))
    cmd.position_target[:, 0] += 0.01
    for _ in range(4):
      torch.testing.assert_close(waist.compute(cmd), first)
    assert not torch.equal(waist.compute(cmd)[:, [0, 3]], first[:, [0, 3]])
  finally:
    waist.cfg.use_velocity_target = False


def test_ordinary_out_of_range_position_commands_are_sent_unchanged(env):
  env.reset()
  robot = env.scene["robot"]
  ordinary = next(a for a in robot.actuators if isinstance(a, JointHardStopActuator))
  cmd = ordinary.get_command(robot.data)
  cmd.position_target[:] = robot.data.joint_pos_limits[:, ordinary.target_ids, 1] + 0.2
  torch.testing.assert_close(
    ordinary.compute(cmd).reshape(4, -1, 3)[..., 0], cmd.position_target
  )


def test_waist_commands_project_before_ik_and_velocity_mapping(env):
  env.reset()
  robot = env.scene["robot"]
  waist = next(a for a in robot.actuators if isinstance(a, ParallelWaistActuator))
  cmd = waist.get_command(robot.data)
  # Soft state upper bound, unreachable raw IK, raw IK branch switch, and
  # negative roll face. Commands must be projected before either IK or J.
  cmd.position_target[:] = torch.tensor(
    [[0.6, 0.0], [0.0, 0.5], [1.44, 0.185], [-0.05, -0.3]], device=env.device
  )
  cmd.velocity_target[:] = torch.tensor(
    [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.1], [0.0, -1.0]], device=env.device
  )
  original_q, original_v = cmd.position_target.clone(), cmd.velocity_target.clone()
  state = robot.data.joint_pos.clone()
  q, v = waist.kinematics.project_command(original_q, original_v)
  normal = torch.tensor([-0.89, 1.0], device=env.device, dtype=torch.float64)
  expected_second = original_q[1].double() - normal * 0.492 / (normal @ normal)
  torch.testing.assert_close(q[1], expected_second)
  torch.testing.assert_close(
    q[0], torch.tensor([0.55, 0.0], device=env.device, dtype=torch.float64)
  )
  torch.testing.assert_close(
    v[0], torch.zeros(2, device=env.device, dtype=torch.float64)
  )
  torch.testing.assert_close(v[2], original_v[2].double())
  assert (v[1] @ normal) <= 1e-10
  expected_motor, valid = waist.kinematics.ik(q)
  assert valid.all()
  waist.cfg.use_velocity_target = True
  try:
    actual = waist.compute(cmd).clone()
  finally:
    waist.cfg.use_velocity_target = False
  torch.testing.assert_close(actual[:, [0, 3]], expected_motor.float())
  expected_velocity = (waist.kinematics.jacobian(q) @ v[..., None])[..., 0]
  torch.testing.assert_close(actual[:, [1, 4]], expected_velocity.float())
  torch.testing.assert_close(cmd.position_target, original_q, atol=0, rtol=0)
  torch.testing.assert_close(cmd.velocity_target, original_v, atol=0, rtol=0)
  torch.testing.assert_close(robot.data.joint_pos, state, atol=0, rtol=0)
  assert not waist.invalid_command.any()


def test_command_pitch_upper_is_independent_of_soft_state_upper():
  k = WaistKinematics("cpu", (False, True, True, True, True, True, True, True))
  q = torch.tensor([[0.6, 0.0]], dtype=torch.float64)
  v = torch.tensor([[0.1, 0.0]], dtype=torch.float64)
  state_q, state_v = k.project_state(q, v)
  torch.testing.assert_close(state_q, q, atol=0, rtol=0)
  torch.testing.assert_close(state_v, v, atol=0, rtol=0)
  command_q, command_v = k.project_command(q, v)
  torch.testing.assert_close(
    command_q, torch.tensor([[0.55, 0.0]], dtype=torch.float64)
  )
  torch.testing.assert_close(command_v, torch.zeros_like(v))
  # Feasible commands must remain bitwise unchanged, including their velocities.
  q = torch.tensor([[0.2, 0.04]], dtype=torch.float64)
  command_q, command_v = k.project_command(q, v)
  torch.testing.assert_close(command_q, q, atol=0, rtol=0)
  torch.testing.assert_close(command_v, v, atol=0, rtol=0)


def test_ordinary_hard_stops_preserve_inward_velocity_and_commands(env):
  env.reset()
  robot = env.scene["robot"]
  act = next(a for a in robot.actuators if isinstance(a, JointHardStopActuator))
  limits = robot.data.joint_pos_limits[:, act.target_ids]
  lower, upper = limits.unbind(-1)
  q = (lower + upper) / 2
  q[0], q[1], q[2] = lower[0] - 0.1, upper[1] + 0.1, upper[2] + 0.1
  v = torch.ones_like(q)
  v[0], v[2] = -1.0, -1.0
  robot.write_joint_state_to_sim(q, v, act.target_ids)
  target = upper + 0.4
  robot.set_joint_position_target(target, act.target_ids)
  act.update(env.physics_dt)
  torch.testing.assert_close(
    robot.data.joint_pos[:, act.target_ids], q.clamp(lower, upper)
  )
  expected_v = v.clone()
  expected_v[:2] = 0
  torch.testing.assert_close(robot.data.joint_vel[:, act.target_ids], expected_v)
  torch.testing.assert_close(robot.data.joint_pos_target[:, act.target_ids], target)


def test_runtime_coupled_stop_soft_pitch_and_closure(env):
  env.reset()
  robot = env.scene["robot"]
  waist = next(a for a in robot.actuators if isinstance(a, ParallelWaistActuator))
  q = torch.tensor(
    [[0.0, 0.5], [0.56, 0.0], [0.2, 0.02], [0.2, 0.02]], device=env.device
  )
  v = torch.tensor([[0.0, 1.0], [0.1, 0.0], [0.0, 0.0], [0.0, 0.0]], device=env.device)
  robot.write_joint_state_to_sim(q, v, waist.target_ids)
  original_motor_q = robot.data.joint_pos[:, waist.motor_joint_ids].clone()
  original_motor_v = robot.data.joint_vel[:, waist.motor_joint_ids].clone()
  target = q + 0.1
  robot.set_joint_position_target(target, waist.target_ids)
  # Exercise the shared training/replay post-step entry, not just the projector.
  env.scene.update(env.physics_dt)
  actual_q = robot.data.joint_pos[:, waist.target_ids]
  actual_v = robot.data.joint_vel[:, waist.target_ids]
  assert (
    actual_q.double() @ waist.kinematics.hard_a.T <= waist.kinematics.hard_b + 1e-7
  ).all()
  assert (actual_v[0].double() @ waist.kinematics.hard_a[3]) <= 1e-7
  torch.testing.assert_close(actual_q[1:], q[1:], atol=0, rtol=0)
  torch.testing.assert_close(actual_v[1:], v[1:], atol=0, rtol=0)
  torch.testing.assert_close(
    robot.data.joint_pos[:, waist.motor_joint_ids][1:],
    original_motor_q[1:],
    atol=0,
    rtol=0,
  )
  torch.testing.assert_close(
    robot.data.joint_vel[:, waist.motor_joint_ids][1:],
    original_motor_v[1:],
    atol=0,
    rtol=0,
  )
  torch.testing.assert_close(robot.data.joint_pos_target[:, waist.target_ids], target)

  # Independently verify the projected state closes both physical rods and
  # their velocity constraints using the CPU MuJoCo model.
  m = env.sim.mj_model
  d = mujoco.MjData(m)
  d.qpos[:] = env.sim.data.qpos[0].cpu().numpy()
  d.qvel[:] = env.sim.data.qvel[0].cpu().numpy()
  mujoco.mj_forward(m, d)
  rods = [m.tendon(f"robot/tendon_rod_{side}").id for side in ("left", "right")]
  np.testing.assert_allclose(d.ten_length[rods], 0.079, atol=1e-7)
  np.testing.assert_allclose(d.ten_velocity[rods], 0.0, atol=1e-7)


def test_pitch_upper_can_be_configured_hard_and_corner_velocity():
  q = torch.tensor([[0.6, 0.0], [0.8, 0.8]], dtype=torch.float64)
  v = torch.tensor([[0.1, 0.2], [0.0, 1.0]], dtype=torch.float64)
  k = WaistKinematics("cpu")
  projected_q, projected_v = k.project_state(q, v)
  torch.testing.assert_close(
    projected_q[0], torch.tensor([0.55, 0.0], dtype=torch.float64)
  )
  torch.testing.assert_close(
    projected_v[0], torch.tensor([0.0, 0.2], dtype=torch.float64)
  )
  assert (projected_q @ k.a.T <= k.b + 1e-10).all()
  active = (k.b - projected_q @ k.a.T) <= 1e-8
  assert ((projected_v @ k.a.T <= 1e-10) | ~active).all()


def test_unclipped_target_drives_against_stop_through_env_step(env):
  env.reset()
  robot = env.scene["robot"]
  ids = torch.tensor(robot.find_joints(("Waist1_Joint",))[0], device=env.device)
  robot.write_joint_state_to_sim(
    torch.full((4, 1), 0.499, device=env.device),
    torch.full((4, 1), 2.0, device=env.device),
    ids,
  )
  action = robot.data.joint_pos[
    :, env.action_manager._terms["position"].target_ids
  ].clone()
  action[:, 0] = 0.8
  for _ in range(5):
    env.step(action)
    assert (robot.data.joint_pos[:, ids] <= 0.5).all()
    torch.testing.assert_close(
      robot.data.joint_pos_target[:, ids], torch.full((4, 1), 0.8, device=env.device)
    )


def test_reset_hard_stops_are_partial_and_soft_pitch_is_preserved(env):
  env.reset()
  robot = env.scene["robot"]
  selected = torch.tensor([1, 3], device=env.device)
  untouched = torch.tensor([0, 2], device=env.device)
  ids = torch.tensor(
    robot.find_joints(("Waist1_Joint", "Waist2_Joint"), preserve_order=True)[0],
    device=env.device,
  )
  robot.write_joint_state_to_sim(
    torch.tensor([[0.7, 0.56]], device=env.device).expand(2, -1),
    torch.tensor([[1.0, 0.1]], device=env.device).expand(2, -1),
    ids,
    selected,
  )
  q, v = (
    robot.data.joint_pos[untouched].clone(),
    robot.data.joint_vel[untouched].clone(),
  )
  env.scene.write_data_to_sim(selected)
  torch.testing.assert_close(robot.data.joint_pos[untouched], q, atol=0, rtol=0)
  torch.testing.assert_close(robot.data.joint_vel[untouched], v, atol=0, rtol=0)
  torch.testing.assert_close(
    robot.data.joint_pos[selected][:, ids],
    torch.tensor([[0.5, 0.56]], device=env.device).expand(2, -1),
  )
  torch.testing.assert_close(
    robot.data.joint_vel[selected][:, ids],
    torch.tensor([[0.0, 0.1]], device=env.device).expand(2, -1),
  )
