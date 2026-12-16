"""MZ2603 RL contracts. Native GPU test requires the frozen H50 assets."""

import shutil
from dataclasses import asdict
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation, Slerp

from mjlab.asset_zoo.robots.mz2603.mz2603_constants import get_spec
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper
from mjlab.tasks.mz2603_distillation.commands import AXES
from mjlab.tasks.mz2603_distillation.unified.pure_mlp.features import TICK, Observer
from mjlab.tasks.mz2603_distillation.unified.pure_mlp.model import MLP
from mjlab.tasks.mz2603_distillation.unified.pure_mlp.observer_build import observer_dir
from mjlab.tasks.mz2603_teleop import TASK, TeleopRunner, TeleopVecEnv
from mjlab.tasks.mz2603_teleop.commands import (
  Recording,
  Sampler,
  h50_root,
  initial_state,
  perturb_start,
  reference_grid,
  train_rows,
  validation_rows,
)
from mjlab.tasks.mz2603_teleop.env_cfg import TeleopCfg
from mjlab.tasks.mz2603_teleop.motion import perturb
from mjlab.tasks.mz2603_teleop.native import (
  acceleration_limits,
  bridge_path,
  reacquire_dir,
)
from mjlab.tasks.mz2603_teleop.pauses import insert_pauses, pause_plan
from mjlab.tasks.mz2603_teleop.posture import (
  arm_angles,
  braking_clearance,
  elbow_width,
  shoulder_centers,
  wrap,
  wrist_centers,
)
from mjlab.tasks.mz2603_teleop.rewards import (
  EXTRA_TERMS,
  WAIST_CHANNELS,
  VelocityHistory,
  Weights,
  continuous_terms,
  measured_jerk_cost,
  normalized_acceleration_mse,
  path_cost,
  radial_margin_cost,
  reward,
  slow_tracking_cost,
  stopping_error_cost,
  tracking_errors,
  waist_effort_cost,
)
from mjlab.tasks.registry import (
  list_tasks,
  load_env_cfg,
  load_rl_cfg,
  load_runner_cls,
  load_vecenv_cls,
)


def test_registry_and_simulation_contract():
  assert TASK in list_tasks()
  assert load_runner_cls(TASK) is TeleopRunner
  assert load_vecenv_cls(TASK) is TeleopVecEnv
  assert load_vecenv_cls("Mjlab-Tracking-Flat-Unitree-G1") is RslRlVecEnvWrapper
  for play in (True, False):
    cfg = load_env_cfg(TASK, play=play)
    assert cfg.sim.mujoco.timestep == 0.001
    assert cfg.decimation == 5 and not cfg.auto_reset
    assert not cfg.observations["actor"].terms["body_state"].noise
  agent = load_rl_cfg(TASK)
  assert isinstance(agent, RslRlOnPolicyRunnerCfg)
  assert agent.algorithm.class_name == "PPO"
  assert agent.clip_actions is None and not agent.actor.obs_normalization
  assert agent.actor.class_name.endswith(":H50Actor")
  assert agent.critic.hidden_dims == (512, 256, 128)


def test_reset_projection_uses_measured_q_and_inward_v():
  class Sample:
    q0 = np.array([-1.2, -1.1, 0.2, 1.2, 1.1])
    v0 = np.array([-0.4, 0.1, 0.3, 0.2, -0.4])

  q, v = initial_state(Sample, np.tile([-1.0, 1.0], (5, 1)))
  np.testing.assert_array_equal(q, [-1, -1, 0, 1, 1])
  np.testing.assert_array_equal(v, [0, 0.1, 0, 0, -0.4])


def test_reward_interpolates_measured_fk_and_masks_gaps():
  poses = np.zeros((3, 3, 7))
  poses[:, :, 6] = 1
  poses[0, 0, 0] = 0.025
  poses[0, 1] = np.nan
  poses[0, 0, 3:] = Rotation.from_euler("z", 22.5, degrees=True).as_quat()
  ref = reference_grid(np.array([TICK // 4, 2 * TICK, 5 * TICK]), poses, 6)
  np.testing.assert_array_equal(
    ref[:, :, 7] > 0, [[1, 0], [1, 1], [0, 0], [0, 0], [1, 1], [0, 0]]
  )
  assert ref[4, :, 11].sum() == 0
  before = np.zeros((1, 59))
  before[:, [44, 51, 58]] = 1
  after = before.copy()
  after[0, 38] = 0.1
  after[0, 41:45] = -Rotation.from_euler("z", 90, degrees=True).as_quat()
  pos, rot, _ = tracking_errors(before, after, ref[:1])
  assert pos[0, 0] < 1e-9 and rot[0, 0] < 1e-7
  bounds = SimpleNamespace(upper=np.ones(16), lower=-np.ones(16))
  cmd = np.zeros((1, 4, 16))

  def score(k, failed=False):
    return reward(
      Weights(),
      before,
      after,
      ref[k : k + 1],
      cmd,
      cmd,
      np.zeros((1, 16)),
      bounds,
      np.array([failed]),
      mismatch=np.zeros(1),
    )[0][0]

  assert score(0) == pytest.approx(1.35)
  assert score(2) == 0 and score(2, True) == -10
  assert score(1) < score(0)


def test_reward_charges_actual_acceleration_difference_even_without_flags():
  # Identical state, receipt and flags isolate this term from the tracking reward.
  limits = np.array([30, 30] + [60] * 5 + [80] * 2 + [60] * 5 + [80] * 2)
  cmd = np.zeros((5, 4, 16))
  cmd[:, 3, 15] = -73.5082
  raw = cmd[:, 3].copy()
  raw[1, 0] = 15
  raw[2, 2] = -30
  raw[3, 15] = 75.9207
  raw[4] += limits
  mse = normalized_acceleration_mse(raw, cmd[:, 3], limits)
  expected = np.array([0, 0.25 / 16, 0.25 / 16, (149.4289 / 80) ** 2 / 16, 1])
  np.testing.assert_allclose(mse, expected)
  state = np.zeros((5, 59))
  state[:, [44, 51]] = 1
  ref = np.zeros((5, 2, 12))
  ref[:, :, 6] = 1
  bounds = SimpleNamespace(upper=np.ones(16), lower=-np.ones(16))

  def score(weight):
    return reward(
      Weights(acceleration_mismatch=weight),
      state,
      state,
      ref,
      cmd,
      cmd,
      np.zeros_like(raw),
      bounds,
      np.zeros(5, dtype=bool),
      mismatch=mse,
    )[0]

  np.testing.assert_allclose(score(0) - score(0.25), 0.25 * expected, atol=1e-8)
  assert score(0.25)[0] == score(0)[0]


def test_recovery_compares_the_same_target_with_a_continuous_error_cost():
  n = 5
  start = np.zeros((n, 59))
  start[:, 1] = 0.025
  end = start.copy()
  end[:, 38] = [0.01, -0.01, 0.01, 0, 0.01]
  ref = np.zeros((n, 2, 12))
  ref[:, 0, 0] = [0.25, 0.25, 0.65, 0.05, 0.25]
  ref[:4, 0, 7] = 1
  ref[:, 1, 0] = 3  # missing hand
  commands = np.zeros((n, 4, 16))
  bounds = SimpleNamespace(upper=np.ones(16), lower=-np.ones(16))
  terms = continuous_terms(
    start,
    end,
    ref,
    commands,
    bounds,
    np.full(16, 60),
    np.zeros((n, 2)),
    waist_effort_nm=np.zeros((n, len(WAIST_CHANNELS))),
  )
  np.testing.assert_allclose(terms[:, 1], [1, -1, 1, 0, 0])
  assert terms[2, 0] < terms[1, 0] < terms[0, 0] < 0
  np.testing.assert_array_equal(terms[3:, 0], 0)
  np.testing.assert_array_equal(terms[:, 2:], 0)


def test_posture_confidence_circular_rate_and_symmetric_elbows():
  q = np.zeros((2, 16))
  q[1, [5, 12]] = -1.2
  angle, confidence = arm_angles(q)
  assert np.isfinite(angle).all()
  np.testing.assert_array_equal(confidence[0], 0)
  np.testing.assert_array_equal(confidence[1], 1)
  assert np.rad2deg(wrap(np.deg2rad(-179 - 179))) == pytest.approx(2)
  coords = np.array([[0, 0.25, 1], [0, -0.25, 1], [0.3, 0.45, 0.8], [0.25, -0.40, 0.9]])
  # Rigid rotations and translations leave the local elbow measure unchanged.
  transformed = Rotation.from_euler("xyz", [1, 2, 3]).apply(coords) + np.array(
    [1, 2, 3]
  )
  width = elbow_width(np.stack((coords, transformed)))
  np.testing.assert_allclose(width, [[0.45, 0.40]] * 2)


def test_discrete_braking_margin_and_direction():
  speed = np.array([0.0, 0.17, 0.30, 0.7, 2.5])
  amax = np.full_like(speed, 60.0)
  v = speed.copy()
  distance = np.zeros_like(speed)
  for _ in range(10):
    vn = np.maximum(0, v - 0.005 * amax)
    distance += 0.0025 * (v + vn)
    v = vn
  for sign in (-1, 1):
    np.testing.assert_allclose(
      braking_clearance(sign * 0.9, sign * speed, -1, 1, amax), 0.1 - distance
    )
  cmd = np.zeros((3, 4, 16))
  cmd[:, 0, 0] = 0.98
  cmd[:, 1, 0] = [1.0, -1.0, 0.0]
  bounds = SimpleNamespace(upper=np.ones(16), lower=-np.ones(16))
  body = np.zeros((3, 59))
  terms = continuous_terms(
    body,
    body,
    np.zeros((3, 2, 12)),
    cmd,
    bounds,
    np.full(16, 60),
    np.full((3, 2), 0.52),
    waist_effort_nm=np.zeros((3, len(WAIST_CHANNELS))),
  )
  braking = EXTRA_TERMS.index("braking")
  assert terms[0, braking] < 0
  np.testing.assert_array_equal(terms[1:, braking], 0)
  np.testing.assert_allclose(terms[:, EXTRA_TERMS.index("elbow")], -1)


def test_waist_reward_charges_signed_motor_feedback_once_and_ignores_command():
  # Roll is held. The two motor torques have already been projected to pitch.
  feedback_nm = np.array(
    [
      [0, 0, 8, 10, -20],
      [20, 0, 0, 0, 0],
      [0, -20, 0, 10, -10],
      [-20, 20, 8, -15, 5],
      [40, 0, 0, 0, 0],
    ],
    dtype=float,
  )
  cost = np.array([0, 0.5, 0.5, 1, 2])
  np.testing.assert_allclose(waist_effort_cost(feedback_nm), cost)
  n = len(cost)
  cmd = np.zeros((n, 4, 16))
  cmd[:, 2, :2] = 100
  body = np.zeros((n, 59))
  body[:, [44, 51]] = 1
  bounds = SimpleNamespace(upper=np.ones(16), lower=-np.ones(16))
  ref = np.zeros((n, 2, 12))
  ref[:, :, 6] = 1
  extra = continuous_terms(
    body,
    body,
    ref,
    cmd,
    bounds,
    np.full(16, 60),
    np.zeros((n, 2)),
    waist_effort_nm=feedback_nm,
  )
  np.testing.assert_allclose(extra[:, EXTRA_TERMS.index("waist_effort")], -cost)

  def score(weight):
    return reward(
      Weights(waist_effort=weight),
      body,
      body,
      ref,
      cmd,
      cmd,
      np.zeros((n, 16)),
      bounds,
      np.zeros(n, dtype=bool),
      mismatch=np.zeros(n),
      extra=extra,
    )[0]

  np.testing.assert_allclose(score(0), 0)
  np.testing.assert_allclose(score(0.04), -0.04 * cost)
  with pytest.raises(ValueError):
    waist_effort_cost(feedback_nm[:, :2])
  feedback_nm[0, 1] = np.nan
  with pytest.raises(FloatingPointError):
    waist_effort_cost(feedback_nm)


def test_low_pitch_uses_only_post_physics_state_and_has_no_upper_penalty():
  n = 5
  before = np.zeros((n, 59))
  before[:, [44, 51]] = 1
  after = before.copy()
  after[:, 1] = [0, 0.0125, 0.025, 0.05, 0.8]
  cmd = np.zeros((n, 4, 16))
  cmd[:, 0, 1] = 0.4
  bounds = SimpleNamespace(upper=np.ones(16), lower=-np.ones(16))
  ref = np.zeros((n, 2, 12))
  extra = continuous_terms(
    before,
    after,
    ref,
    cmd,
    bounds,
    np.full(16, 60),
    np.zeros((n, 2)),
    waist_effort_nm=np.zeros((n, len(WAIST_CHANNELS))),
  )
  cost = np.array([1, 0.25, 0, 0, 0])
  np.testing.assert_allclose(extra[:, EXTRA_TERMS.index("low_pitch")], -cost)

  def score(weights):
    return reward(
      weights,
      before,
      after,
      ref,
      cmd,
      cmd,
      np.zeros((n, 16)),
      bounds,
      np.zeros(n, dtype=bool),
      mismatch=np.zeros(n),
      extra=extra,
    )[0]

  np.testing.assert_allclose(score(Weights()), 0)
  np.testing.assert_allclose(score(Weights(low_pitch=0.15)), -0.15 * cost)


def test_motion_cost_has_separate_joint_scales_and_symmetric_tails():
  j = np.zeros((4, 16))
  j[1, :2] = 150.0
  j[2, 2:] = 500.0
  j[3] = -j[1] - j[2]
  np.testing.assert_allclose(
    measured_jerk_cost(j), np.array([0, 0.25, 0.75, 1]) * (np.sqrt(2) - 1)
  )
  assert Weights().state_jerk == 0
  with pytest.raises(ValueError):
    measured_jerk_cost(j[:, :15])


def test_velocity_history_uses_only_measured_samples_since_each_lane_reset():
  rng = np.random.default_rng(123)
  v = rng.normal(size=(40, 3, 16))
  v[:, 0] = np.arange(40)[:, None] * 0.125
  history = VelocityHistory(3)
  for k in range(len(v) - 1):
    age = np.array([k, k if k < 17 else k - 17, k])
    actual = history.step(age, v[k], v[k + 1])
    expected = np.zeros(3)
    if k >= 11:
      diff = v[k + 1] - 2 * v[k - 5] + v[k - 11]
      expected = 0.25 * (np.hypot(1, diff[:, :2] / 0.034) - 1).mean(1)
      expected += 0.75 * (np.hypot(1, diff[:, 2:] / 0.28) - 1).mean(1)
      expected[age < 11] = 0
    np.testing.assert_allclose(actual, expected)
    assert actual[0] == 0
  assert Weights().velocity_bend == 0


def test_radial_distance_matches_mjlab_fk_for_both_arms_and_rotated_world():
  rng = np.random.default_rng(156)
  model = get_spec(hold_roll=True).compile()
  d = mujoco.MjData(model)
  base, left, right, *tips = [
    model.body(name).id
    for name in (
      "base_link",
      "Larm02_Link",
      "Rarm02_Link",
      "Larm09_link",
      "Rarm09_link",
    )
  ]
  addresses = [model.joint(f"{s}arm4_Joint").qposadr[0] for s in "LR"]
  for _ in range(30):
    d.qpos[:] = rng.uniform(*model.jnt_range.T)
    mujoco.mj_kinematics(model, d)
    ids = [base, left, right]
    rotation = Rotation.random(random_state=rng)
    pose = np.column_stack(
      (
        rotation.apply(d.xpos[ids]) + rng.normal(size=3),
        (rotation * Rotation.from_matrix(d.xmat[ids].reshape(-1, 3, 3))).as_quat(
          scalar_first=True
        ),
      )
    )
    ref = np.column_stack((d.xpos[tips], d.xquat[tips, 1:], d.xquat[tips, 0]))
    radius = np.linalg.norm(
      wrist_centers(ref[None]) - shoulder_centers(pose[None]), axis=-1
    )
    reach = np.sqrt(
      0.33**2 + 0.26404**2 + 2 * 0.33 * 0.26404 * np.cos(d.qpos[addresses])
    )
    np.testing.assert_allclose(radius[0], reach, atol=6e-6)


def test_radial_margin_only_penalizes_valid_targets_outside_band():
  ref = np.zeros((4, 2, 12))
  ref[..., 6:8] = 1
  ref[:, :, :3] -= wrist_centers(ref)
  ref[:, :, 0] += np.array([[0.26, 0.4], [0.61, 0.58], [0.1, 0.55], [0.6, 0.5]])
  ref[1, 1, 7] = 0
  ref[2, 0, 7] = 0
  ref[3, :, 7] = 0
  cost = radial_margin_cost(np.zeros((4, 2, 3)), ref)
  np.testing.assert_allclose(cost, (np.sqrt(2) - 1) * np.array([0.5, 1, 0, 0]))
  assert Weights().radial_margin == 0


def test_stopping_error_predicts_overshoot_in_the_moving_target_frame():
  before = np.zeros((8, 59))
  after = before.copy()
  ref = np.zeros((8, 2, 12))
  ref[:, 0, 7] = ref[:, 0, 11] = 1
  # At 0.2 m/s, a linear 60 ms stop covers 6 mm along the direction of motion.
  after[:, 38] = 0.001
  ref[0, 0, 0] = 0.007
  ref[1, 0, 0] = 0.001
  ref[2, 0, 0] = -0.005
  ref[3, 0, 0] = 0.001
  ref[3, 0, 8] = 0.2
  ref[4, 0, 11] = 0
  ref[5, 0, 7] = 0
  ref[6, 0, 7] = 0.5
  ref[6, 0, 0] = 0.0065
  ref[7, 0, 0] = -0.002
  ref[7, 0, 8] = 0.1
  cost = stopping_error_cost(before, after, ref)
  np.testing.assert_allclose(cost[[0, 3, 4, 5, 6]], 0, atol=1e-12)
  np.testing.assert_allclose(cost[1], np.sqrt(2) - 1)
  np.testing.assert_allclose(cost[2], np.sqrt(5) - 1)
  np.testing.assert_allclose(cost[7], (np.sqrt(2) - 1) / 2)
  assert Weights().stopping_error == 0


def test_slow_tracking_uses_measured_velocity_and_masks_gaps_in_both_targets():
  before = np.zeros((7, 59))
  after = before.copy()
  after[:2, 38] = 0.05 / 200
  ref = np.zeros((7, 2, 12))
  ref[:, 0, [7, 11]] = 1.0
  ref[1:, 0, 8] = 0.05
  past = ref.copy()
  past[3, 0, 7] = 0
  past[4, 0, 11] = 0
  ref[5, 0, 11] = 0
  ref[6, 0, 8] = 0.5
  cost = slow_tracking_cost(before, after, ref, past)
  np.testing.assert_allclose(cost[0], np.sqrt(2) - 1)
  np.testing.assert_allclose(cost[[1, 3, 4, 5]], 0)
  assert 0 < cost[6] < cost[2] < cost[0]
  assert Weights().slow_tracking == 0


def test_shape_regularization_never_substitutes_the_current_target():
  state = np.zeros((4, 59))
  state[:, [44, 51]] = 1
  ref = np.zeros((4, 2, 12))
  ref[:, :, 6:8] = 1
  past = ref.copy()
  ref[:, :, 0] = 0.04
  past[1:, 0, 0] = 0.008
  past[2, 0, 7] = 0
  ref[3, 0, 7] = 0
  np.testing.assert_allclose(
    path_cost(state, state, ref, past), [0, (np.sqrt(2) - 1) / 2, 0, 0]
  )
  np.testing.assert_allclose(tracking_errors(state, state, ref)[0], 0.04)
  assert Weights().path_fidelity == 0


def test_perturbed_reset_is_reproducible_and_preserves_held_axes():
  rule = SimpleNamespace(upper=np.full(16, 0.015), lower=np.full(16, -0.015))

  def sample(seed):
    q, v = np.zeros(19), np.zeros(19)
    perturb_start(q, v, rule, np.random.default_rng(seed))
    return q, v

  q, v = sample(4)
  np.testing.assert_array_equal((q, v), sample(4))
  assert not np.array_equal(q, sample(5)[0])
  assert np.max(np.abs(q)) <= 0.015
  assert np.max(np.abs(v)) <= 0.3
  assert not np.any((np.abs(q) == 0.015) & (q * v > 0))
  np.testing.assert_array_equal(np.stack((q, v))[:, [2, 17, 18]], 0)
  cfg = load_env_cfg(TASK)
  assert isinstance(cfg, TeleopCfg)
  assert not cfg.train_reacquire and cfg.initial_perturb_probability == 0


@pytest.mark.skipif(shutil.which("g++") is None, reason="Requires CPU observer")
def test_reacquire_requires_two_fresh_consistent_packets_only_in_training():
  def observe(directory, x, stamps=None, malformed=None):
    n = len(x)
    fk = [0, 0, 0, 1, 0, 0, 0, 1, 0] * 2
    packet = np.zeros((n, 21))
    packet[:, :18] = fk
    packet[:, 18:20] = 1
    packet[:, 0] = x
    if malformed is not None:
      packet[malformed, 20] = 1
    body = np.zeros((n, 98))
    body[:, 32:50] = fk
    arrival = np.arange(n) * TICK
    host = Observer(directory)
    try:
      return host.run(
        body, arrival if stamps is None else stamps, arrival, packet, np.arange(n + 1)
      )
    finally:
      host.close()

  poses = [0.2, 0.4, 0.41, 0.42]
  _, deployed = observe(observer_dir(), poses)
  features, training = observe(reacquire_dir(), poses)
  np.testing.assert_array_equal(deployed[:, 1], 4)
  np.testing.assert_array_equal(deployed[:, 3], 1)
  np.testing.assert_array_equal(training[:, 1], [4, 4, 7, 5])
  np.testing.assert_array_equal(training[:, 3], [1, 1, 0, 0])
  np.testing.assert_allclose(features[:, 0], [0, 0, 0.41, 0.42])
  _, bad = observe(reacquire_dir(), [0.2] * 4, malformed=1)
  np.testing.assert_array_equal(bad[:, 1], [4, 3, 4, 7])
  _, duplicate = observe(
    reacquire_dir(), [0.2] * 4, stamps=np.array([0, 0, TICK, 2 * TICK])
  )
  np.testing.assert_array_equal(duplicate[:, 1], [4, 1, 4, 7])
  _, stale = observe(reacquire_dir(), [0.2] * 3, stamps=[-200_000_000, 0, TICK])
  np.testing.assert_array_equal(stale[:, 1], [2, 4, 7])


def test_acceleration_limits_use_teleop_override_and_compact_order(tmp_path):
  path = tmp_path / "controller.yaml"
  joints = ["Waist1", "Waist2", *(f"{a}arm{j}" for a in "LR" for j in range(1, 8))]
  common = "\n".join(
    f"          {name}_Joint: {{max_acceleration: {j}}}"
    for j, name in enumerate(joints, 1)
  )
  path.write_text(
    "/**:\n  ros__parameters:\n    trajectory_mpc:\n      common:\n        joints:\n"
    + common
    + "\n      teleop:\n        joints:\n          Rarm7_Joint: {max_acceleration: 80}\n"
  )
  np.testing.assert_array_equal(acceleration_limits(path), [*range(1, 16), 80])
  path.write_text(path.read_text().replace("acceleration: 80", "acceleration: 0"))
  with pytest.raises(ValueError, match="positive finite"):
    acceleration_limits(path)


def test_reward_slerp_matches_independent_rotation_interpolator():
  rng = np.random.default_rng(75)
  quat = Rotation.random(4, random_state=rng).as_quat()
  t = np.array([0.2, 0.7])
  states = np.zeros((2, 59))
  states[:, 38:52].reshape(2, 2, 7)[:, :, 3:] = quat.reshape(2, 2, 4)
  ref = np.zeros((1, 2, 12))
  ref[:, :, 6] = 1
  ref[:, :, 7] = t
  expected = [
    Slerp([0, 1], Rotation.from_quat(quat[j::2]))(w).magnitude()
    for j, w in enumerate(t)
  ]
  np.testing.assert_allclose(
    tracking_errors(states[:1], states[1:], ref)[1][0], expected, atol=1e-10
  )


@pytest.mark.skipif(
  not (bridge_path().is_file() and (h50_root() / "release/selected.pt").is_file()),
  reason="Requires the native bridge and frozen H50 release",
)
def test_frozen_runner_and_partial_reset():
  if not torch.cuda.is_available():
    pytest.skip("Requires mjlab CUDA")
  root = h50_root()
  train = train_rows(root)
  valid = validation_rows(root)
  assert len(train) == 3812 and len(valid) == 68
  assert sum(r["samples"] for r in valid) == 871224
  assert len({r["id"] for r in train}) == len(train)
  assert not {r["source_sha256"] for r in train} & {r["source_sha256"] for r in valid}
  short = min(train, key=lambda r: r["ticks"])
  long = max(train, key=lambda r: r["ticks"])
  cfg = load_env_cfg(TASK)
  cfg.scene.num_envs = 2
  base = ManagerBasedRlEnv(cfg, device="cuda:0")
  env = TeleopVecEnv(base, fixed=[short, long])
  try:
    runner = TeleopRunner(env, asdict(load_rl_cfg(TASK)), device="cuda:0")
    policy = runner.get_inference_policy()
    with torch.inference_mode():
      first = env.get_observations()["actor"].clone()
      initial = env.state.copy()
      initial_host = env.host.copy()
      assert first.shape == (2, 384)
      assert env.waist.cfg.hard_pitch_limits == (True, False)
      np.testing.assert_allclose(
        [env.batch.rule.lower[1], env.batch.rule.upper[1]], [0.0, 0.8]
      )
      assert torch.equal(first, env.get_observations()["actor"])
      assert not env.steps.any()
      with pytest.raises(ValueError, match="Non-finite"):
        env.step(torch.full((2, 16), float("nan"), device=env.device))
      assert not env.steps.any()
      v0 = initial[:, 19 + AXES].astype(float)
      last_a = np.zeros_like(v0)
      for i in range(short["ticks"]):
        obs = env.get_observations()
        a = policy(obs)
        if i == 0:
          a[0] = 1e4
        raw = a.clone()
        start = env.receipt.copy()
        _, rew, done, info = env.step(a)
        assert torch.equal(a, raw)
        assert env.last is not None and not env.last.failed.any()
        v1 = env.last.state[:, 19 + AXES].astype(float)
        a1 = 200 * (v1 - v0)
        j = 200 * (a1 - last_a) if i else np.zeros_like(v0)
        np.testing.assert_allclose(
          env.last.terms[:, EXTRA_TERMS.index("state_jerk")],
          -measured_jerk_cost(j),
          atol=1e-10,
        )
        v0, last_a = v1, a1
        receipt = env.last.receipt
        if i in (0, 17, 100):
          # Independently use named actuators, including non-contiguous crank IDs.
          mj = env.unwrapped.sim.mj_model
          ids = [
            mj.actuator("robot/" + name).id
            for name in (
              "motor_Waist1_Joint",
              "tendon_motor_left",
              "tendon_motor_right",
            )
          ]
          force = env.unwrapped.sim.data.actuator_force[:, ids]
          q = torch.as_tensor(env.last.state[:, 1:3], device=env.device)
          jac = env.waist.kinematics.jacobian(q)
          mapped = torch.einsum("bij,bi->bj", jac, force[:, 1:].double())
          actual = torch.cat((force[:, :1], mapped, force[:, 1:]), dim=1).cpu().numpy()
          np.testing.assert_allclose(env.last.waist_effort_nm, actual, atol=1e-5)
          np.testing.assert_allclose(
            env.last.terms[:, EXTRA_TERMS.index("waist_effort")],
            -np.square(actual[:, :2] / 20).mean(1),
            rtol=1e-6,
          )
          if i == 0:
            assert np.max(abs(actual[:, :2] - receipt[:, 2, :2])) > 1e-4
        expected = np.mean(
          ((raw.cpu().numpy() - receipt[:, 3]) / env.batch.max_acceleration) ** 2,
          axis=1,
        )
        np.testing.assert_allclose(env.last.acceleration_mse, expected)
        if i == 0:
          assert np.any(receipt[0, 3] != raw[0].cpu().numpy())
          assert env.last.acceleration_mse[0] > 0
          np.testing.assert_array_equal(
            env.batch.max_acceleration, [30, 30] + 2 * ([60] * 5 + [80] * 2)
          )
        np.testing.assert_allclose(
          receipt[:, 1], start[:, 1] + 0.005 * receipt[:, 3], atol=1e-9
        )
        assert torch.isfinite(rew).all()
        if i + 1 < short["ticks"]:
          assert not done.any()
      assert done.tolist() == [1, 0] and info["time_outs"].tolist() == [True, False]
      assert env.steps.tolist() == [0, short["ticks"]]
      np.testing.assert_array_equal(env.host[0], initial_host[0])
      np.testing.assert_allclose(env.state[0], initial[0], rtol=0, atol=1e-7)
      np.testing.assert_allclose(env.receipt[0, 0], initial[0, AXES])
      assert not env.receipt[0, 1:].any()
      assert env.last is not None
      np.testing.assert_array_equal(env.receipt[1], env.last.receipt[1])
      torch.testing.assert_close(env.get_observations()["actor"][0], first[0])
      assert env.last.host[0, 3] and not env.last.valid[0].any()
      _, _, done, _ = env.step(policy(env.get_observations()))
      assert env.last is not None
      assert env.last.terms[0, EXTRA_TERMS.index("state_jerk")] == 0
      new, _ = env.reset()
      torch.testing.assert_close(new["actor"], first)
      assert not env.steps.any()
      assert runner.current_learning_iteration == 0 and not runner.alg.optimizer.state
  finally:
    env.close()


@torch.inference_mode()
def test_structured_weights_are_folded_without_host_changes():
  base = MLP().eval()
  x = torch.randn(12, 384)
  expected = base(x)
  theta = dict(
    gain=1.5,
    rgain=1.33,
    history=0.81,
    velocity=0.9,
    gap=1.01,
    inertia=1.02,
    damping=0.98,
  )
  tuned = perturb(base, **theta)
  assert (
    tuned.layout == base.layout
    and sum(p.numel() for p in tuned.parameters()) == 5568528
  )
  equivalent = x.clone()
  equivalent[:, :18] *= x.new_tensor(([1.5] * 3 + [1.33] * 6) * 2)
  equivalent[:, 36:52] *= 0.9
  equivalent[:, 70:86] *= 1.01
  equivalent[:, 86:102] *= 0.98
  equivalent[:, 102:118] *= 1.02
  for col in range(120, 252, 22):
    equivalent[:, col : col + 18] *= 0.81
  torch.testing.assert_close(tuned(x), base(equivalent))
  torch.testing.assert_close(perturb(base)(x), expected, rtol=0, atol=0)
  torch.testing.assert_close(base(x), expected, rtol=0, atol=0)


def test_train_pauses_preserve_packets_arrival_delays_and_restart():
  row = {"id": 11, "split": "train"}
  stamp = np.arange(20000) * TICK
  arrival = stamp + 3_000_000
  pose = np.zeros((len(stamp), 3, 7))
  pose[:, :, -1] = 1
  pose[:, 0, 0] = np.arange(len(stamp)) * 0.003
  seed, plan = next(
    (s, p) for s in range(10) if (p := pause_plan(row, stamp, arrival, pose, s))
  )
  assert plan == pause_plan(row, stamp, arrival, pose, seed)
  s, a, targets = insert_pauses(stamp, arrival, pose, plan)
  np.testing.assert_equal(np.diff(a), TICK)
  np.testing.assert_equal(a - s, 3_000_000)
  ref = reference_grid(s, targets, len(s))
  original = np.ones(len(s), bool)
  added = 0
  for i, n, start in plan:
    assert 24 <= n <= 80
    j = i + added
    assert a[j] <= (start - 1) * TICK < a[j + 1] <= start * TICK
    original[j + 1 : j + n + 1] = False
    np.testing.assert_equal(targets[j : j + n + 1], np.tile(pose[i], (n + 1, 1, 1)))
    np.testing.assert_equal(ref[j : j + n, :, 8:11], 0)
    np.testing.assert_equal(ref[j : j + n, :, 11], 1)
    if i + 1 < len(stamp):
      np.testing.assert_allclose(ref[j + n, 0, 8], 0.6)
    added += n
  np.testing.assert_equal(targets[original], pose)
  assert len(s) == len(stamp) + added
  assert not pause_plan(row, stamp, arrival, np.broadcast_to(pose[0], pose.shape), seed)
  with pytest.raises(ValueError, match="Train"):
    pause_plan(dict(row, split="validation"), stamp, arrival, pose, 4)
  with pytest.raises(ValueError, match="Fixed"):
    Sampler(None, None, 4, [row], train_pauses=True)


def test_replay_reuses_only_identical_source_objects(monkeypatch):
  calls = []

  def load(row, limits):
    calls.append(row)
    return SimpleNamespace(row=row)

  monkeypatch.setattr(Recording, "load", load)
  row = {"id": 12}
  sampler = Sampler(None, None, 0, [row, row, dict(row)])
  assert sampler.draw(0) is sampler.draw(1)
  assert sampler.draw(1) is not sampler.draw(2)
  assert len(calls) == 2
