"""URDF-driven collision geometry, physical pair filtering and task sensor path."""

import itertools
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import pytest
import torch
from conftest import get_test_device

from mjlab.asset_zoo.robots.mz2603 import (
  MZ2603_URDF,
  get_mz2603_robot_cfg,
  get_mz2603_self_collision_sensor_cfg,
  get_mz2603_sim_cfg,
)
from mjlab.asset_zoo.robots.mz2603.collisions import load_collision_capsules
from mjlab.asset_zoo.robots.mz2603.mz2603_constants import MZ2603_XML, get_spec
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.scene import SceneCfg
from mjlab.tasks.tracking.mdp.rewards import self_collision_cost


def endpoints(m, d, name):
  i = m.geom(f"ik_{name}_collision").id
  delta = d.geom_xmat[i].reshape(3, 3)[:, 2] * m.geom_size[i, 1]
  return np.array([d.geom_xpos[i] - delta, d.geom_xpos[i] + delta])


def world(m, d, name, p):
  i = m.body(name).id
  return d.xpos[i] + d.xmat[i].reshape(3, 3) @ p


def unordered_error(a, b):
  return min(
    np.max(np.linalg.norm(a - b, axis=1)), np.max(np.linalg.norm(a - b[::-1], axis=1))
  )


def segment_distance(a, b):
  """Independent constrained least-squares segment distance."""
  u, v = a[1] - a[0], b[1] - b[0]
  x = np.linalg.lstsq(np.column_stack([u, -v]), b[0] - a[0], rcond=None)[0]
  candidates = [x] if np.all((x >= 0) & (x <= 1)) else []
  for t in (0, 1):
    candidates += [np.array([t, np.clip((a[0] + t * u - b[0]) @ v / (v @ v), 0, 1)])]
    candidates += [np.array([np.clip((b[0] + t * v - a[0]) @ u / (u @ u), 0, 1), t])]
  return min(np.linalg.norm(a[0] + s * u - b[0] - t * v) for s, t in candidates)


def test_capsules_follow_physical_joint_chain_and_contacts():
  m = get_spec().compile()
  d = mujoco.MjData(m)
  rng = np.random.default_rng(12)
  collided = clear = 0
  capsule_ids = [i for i in range(m.ngeom) if m.geom(i).name.startswith("ik_")]
  assert len(capsule_ids) == 6
  for _ in range(128):
    for j in range(m.njnt):
      if m.joint(j).name.startswith(("Larm", "Rarm", "Waist")):
        d.qpos[m.jnt_qposadr[j]] = rng.uniform(*m.jnt_range[j])
    mujoco.mj_forward(m, d)
    for side, label in (("L", "left"), ("R", "right")):
      # Physical joint centers from different links, not the capsule parent.
      elbow = world(m, d, side + "arm03_Link", [0, 0, 0.1851])
      wrist = world(m, d, side + "arm06_Link", [0, 0, -0.033])
      assert (
        unordered_error(endpoints(m, d, label + "_forearm"), np.array([elbow, wrist]))
        < 3e-6
      )
      mount = side + "arm08_link"
      # Independent fixed tool mount: wrist lies 64 mm behind its origin.
      x = 0.0002 if side == "L" else -0.0002
      tool_axis = np.array(
        [world(m, d, mount, [x, 0, -0.064]), world(m, d, mount, [x, 0, 0.116])]
      )
      assert unordered_error(endpoints(m, d, label + "_gripper"), tool_axis) < 3e-6
    actual = {tuple(sorted((int(c.geom1), int(c.geom2)))) for c in d.contact}
    expected = set()
    for a, b in itertools.combinations(capsule_ids, 2):
      if m.geom_contype[a] == m.geom_contype[b]:
        continue
      ea = endpoints(
        m, d, m.geom(a).name.removeprefix("ik_").removesuffix("_collision")
      )
      eb = endpoints(
        m, d, m.geom(b).name.removeprefix("ik_").removesuffix("_collision")
      )
      if segment_distance(ea, eb) < m.geom_size[a, 0] + m.geom_size[b, 0]:
        expected.add((a, b))
    assert actual == expected
    collided += bool(actual)
    clear += not actual
  assert collided > 0 and clear > 0


def test_lower_body_encloses_moving_ik_capsule():
  m = get_spec().compile()
  d = mujoco.MjData(m)
  mujoco.mj_forward(m, d)
  bound = endpoints(m, d, "lower_body")
  radius = m.geom_size[m.geom("ik_lower_body_collision").id, 0]
  # Includes motion beyond nominal soft pitch limit, full yaw/pitch cycles.
  for yaw in np.linspace(-np.pi, np.pi, 17):
    for pitch in np.linspace(-np.pi, np.pi, 23):
      d.qpos[m.joint("Waist1_Joint").qposadr[0]] = yaw
      d.qpos[m.joint("Waist2_Joint").qposadr[0]] = pitch
      mujoco.mj_forward(m, d)
      tip = d.xpos[m.body("waist03_link").id]
      axis = bound[1] - bound[0]
      for t in np.linspace(0, 1, 9):
        p = t * tip
        closest = bound[0] + np.clip((p - bound[0]) @ axis / (axis @ axis), 0, 1) * axis
        assert np.linalg.norm(p - closest) + 0.14 <= radius + 1e-10


def test_urdf_is_authoritative_and_invalid_triplets_fail(tmp_path):
  root = ET.parse(MZ2603_URDF)
  for part in ("cylinder", "cap0", "cap1"):
    geometry = root.find(f".//collision[@name='ik_left_gripper_{part}']/geometry")
    assert geometry is not None
    geometry[0].set("radius", ".055")
  changed = tmp_path / "robot.urdf"
  root.write(changed)
  spec = mujoco.MjSpec.from_file(str(MZ2603_XML))
  load_collision_capsules(spec, changed)
  m = spec.compile()
  assert m.geom_size[m.geom("ik_left_gripper_collision").id, 0] == 0.055
  origin = root.find(".//collision[@name='ik_left_gripper_cap0']/origin")
  assert origin is not None
  origin.set("xyz", "0 0 0")
  root.write(changed)
  with pytest.raises(ValueError, match="must form one capsule"):
    load_collision_capsules(mujoco.MjSpec.from_file(str(MZ2603_XML)), changed)


def test_collision_geoms_do_not_change_cad_inertia_or_actuators():
  old = mujoco.MjSpec.from_file(str(MZ2603_XML)).compile()
  new = get_spec().compile()
  for i in range(1, new.nbody):
    old_id = old.body(new.body(i).name).id
    for attr in ("body_mass", "body_inertia", "body_ipos", "body_iquat"):
      np.testing.assert_allclose(
        getattr(new, attr)[i], getattr(old, attr)[old_id], atol=1e-12
      )
  for attr in ("actuator_ctrladr", "actuator_ctrlnum", "actuator_forcerange"):
    np.testing.assert_array_equal(getattr(new, attr), getattr(old, attr))


def test_warp_contact_sensor_drives_tracking_reward():
  robot = get_mz2603_robot_cfg()
  # A penetrating pose found independently by the CPU collision check.
  left = [0.371858, -0.15975, -2.309998, -1.625435, -2.864102, 0.383868, 0.246983]
  right = [-0.910011, -1.106856, -2.643812, 0.770218, 1.965656, -0.96793, 0.481126]
  robot.init_state.joint_pos = {
    f"{s}arm{i + 1}_Joint": q
    for s, qs in (("L", left), ("R", right))
    for i, q in enumerate(qs)
  }
  robot.init_state.joint_pos.update(
    {"Waist1_Joint": 0.38601, "Waist2_Joint": 0.172549, "Waist3_Joint": 0.018576}
  )
  cfg = ManagerBasedRlEnvCfg(
    scene=SceneCfg(
      num_envs=2,
      entities={"robot": robot},
      sensors=(get_mz2603_self_collision_sensor_cfg(),),
    ),
    sim=get_mz2603_sim_cfg(),
    decimation=4,
    episode_length_s=1,
    observations={
      "actor": ObservationGroupCfg(
        terms={
          "q": ObservationTermCfg(func=lambda env: env.scene["robot"].data.joint_pos)
        }
      )
    },
  )
  env = ManagerBasedRlEnv(cfg, device=get_test_device())
  try:
    env.reset()
    env.step(torch.zeros((2, 0), device=env.device))
    sensor = env.scene["self_collision"]
    assert sensor.data.force_history is not None
    assert bool((sensor.data.force_history.norm(dim=-1) > 10).any())
    assert bool((self_collision_cost(env, "self_collision") > 0).all())
  finally:
    env.close()
