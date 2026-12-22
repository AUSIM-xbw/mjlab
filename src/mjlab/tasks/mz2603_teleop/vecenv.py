"""200 Hz native execution with independent recording clocks and lane resets."""

from contextlib import ExitStack
from typing import NamedTuple

import numpy as np
import torch
from tensordict import TensorDict

from mjlab.asset_zoo.robots.mz2603 import PUBLIC_JOINT_NAMES
from mjlab.asset_zoo.robots.mz2603.actuators import ParallelWaistActuator
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.mz2603_distillation.actions import JointAcceleration
from mjlab.tasks.mz2603_distillation.commands import AXES
from mjlab.utils.spaces import Box, Dict, batch_space

from . import b0_track, t03
from .commands import Sampler, h50_root, perturb_start
from .native import NativeBatch
from .posture import elbow_width, shoulder_centers
from .rewards import (
  VelocityHistory,
  continuous_terms,
  normalized_acceleration_mse,
  reward,
)


def feedback(obs):
  value = obs["actor"]
  if not isinstance(value, torch.Tensor) or value.shape[1:] != (59,):
    raise TypeError("Expected flat measured feedback")
  return value.cpu().numpy()


class Transition(NamedTuple):
  state: np.ndarray
  receipt: np.ndarray
  request: np.ndarray
  flags: np.ndarray
  host: np.ndarray
  contact: np.ndarray
  reward: np.ndarray
  failed: np.ndarray
  position: np.ndarray
  rotation: np.ndarray
  valid: np.ndarray
  acceleration_mse: np.ndarray
  terms: np.ndarray
  waist_effort_nm: np.ndarray


class TeleopVecEnv(RslRlVecEnvWrapper):
  """The only state transition is step(). Reading observations never advances time."""

  def __init__(self, env, clip_actions=None, *, fixed=None):
    base = env.unwrapped
    cfg = base.cfg
    n = base.num_envs
    if (
      cfg.auto_reset
      or clip_actions is not None
      or base.step_dt != 0.005
      or base.physics_dt != 0.001
      or (fixed is not None and len(fixed) != n)
    ):
      raise ValueError("Require manual physical reset, 5x1ms and unscaled actions")
    term = base.action_manager.get_term("joint_acceleration")
    if not isinstance(term, JointAcceleration):
      raise TypeError("Missing acceleration action")
    self.term = term
    self.track = cfg.b0_track
    self.recipe = cfg.t03_recipe
    if self.recipe is not None and (
      t03.profile.PHYSICS != "P1"
      or self.recipe not in t03.TABLE
      or not self.track
      or cfg.recording_order is None
    ):
      raise ValueError("T03 needs P1, B0_TRACK and the locked Train order")
    if self.track and (cfg.weights != b0_track.weights() or fixed is not None):
      raise ValueError("B0_TRACK requires frozen weights and Train lanes")
    self.weights = cfg.weights
    self.yaw_scale_nm = cfg.yaw_scale_nm
    for name in (
      "waist_effort",
      "low_pitch",
      "state_jerk",
      "path_fidelity",
      "velocity_bend",
      "radial_margin",
      "slow_tracking",
      "stopping_error",
    ):
      weight = getattr(self.weights, name)
      if not np.isfinite(weight) or weight < 0:
        raise ValueError(f"{name} weight must be finite and nonnegative")
    self.perturb_probability = cfg.initial_perturb_probability
    self.path_age = cfg.path_age_ticks
    if self.weights.velocity_bend and fixed is not None:
      raise ValueError("Velocity history cost is for training only")
    if self.weights.stopping_error and fixed is not None:
      raise ValueError("Stopping error cost is for training only")
    self.velocity_history = VelocityHistory(n) if self.weights.velocity_bend else None
    self.reach_ids = None
    if self.weights.radial_margin or fixed is not None:
      if self.weights.radial_margin and fixed is not None:
        raise ValueError("Arm reach cost is for training only")
      names = ["base_link", "Larm02_Link", "Rarm02_Link"]
      ids, found = base.scene["robot"].find_bodies(names, preserve_order=True)
      if found != names:
        raise ValueError("Missing ordered MZ2603 shoulder frames")
      self.reach_ids = torch.as_tensor(ids, device=base.device)
    self.use_history = bool(self.weights.path_fidelity or self.weights.slow_tracking)
    if self.use_history and (fixed is not None or self.path_age <= 0):
      raise ValueError("Path regularization needs Train and a positive history age")
    self.paired = cfg.paired_exploration
    if self.paired and (fixed is not None or n % 2):
      raise ValueError("Paired exploration requires an even number of Train lanes")
    if not 0 <= self.perturb_probability <= 1:
      raise ValueError("Initial perturbation probability outside [0,1]")
    if fixed is not None and (cfg.train_reacquire or self.perturb_probability):
      raise ValueError("Recovery augmentation is Train only")
    self.augment_rng = np.random.default_rng(cfg.seed)
    self.perturbed = np.zeros(n, dtype=bool)
    model = base.sim.mj_model
    self.waist = next(
      a for a in base.scene["robot"].actuators if isinstance(a, ParallelWaistActuator)
    )
    yaw = model.actuator("robot/motor_Waist1_Joint")
    if yaw.gear[0] != 1:
      raise ValueError("Waist yaw feedback assumes a unit transmission")
    self.yaw_id = yaw.id
    self.posture_ids = torch.tensor(
      [model.body(f"robot/{side}arm0{i}_Link").id for i in (1, 4) for side in "LR"],
      device=base.device,
    )
    limits = np.stack(
      [model.joint("robot/" + name).range for name in PUBLIC_JOINT_NAMES]
    )
    self.sampler = Sampler(
      h50_root(),
      limits,
      cfg.seed,
      fixed,
      train_pauses=cfg.train_pauses,
      order=cfg.recording_order,
    )
    self.q0 = np.empty((n, 19), np.float64)
    self.v0 = np.empty_like(self.q0)
    self.steps = np.zeros(n, np.int64)
    self.lengths = np.zeros(n, np.int64)
    self.receipt = np.zeros((n, 4, 16), np.float64)
    self.detach_steps = np.zeros((n, 16), np.int32)
    self.previous_acceleration = np.zeros((n, 16), np.float64)
    self.episode_reward = np.zeros(n, np.float64)
    self.last: Transition | None = None
    self._space = batch_space(
      Dict(spaces={k: Box(shape=(384,)) for k in ("actor", "critic")}), n
    )
    self._initial = base.event_manager.get_term_cfg("episode_initial_state")
    with ExitStack() as stack:
      self.batch = NativeBatch(
        h50_root(), n, cfg.executor_threads, stack, train_reacquire=cfg.train_reacquire
      )
      if self.track:
        faces = np.column_stack((self.batch.rule.lower, self.batch.rule.upper))
        np.testing.assert_array_equal(limits[AXES[2:]], faces[2:])
        if self.recipe:
          np.testing.assert_allclose(limits[AXES], faces, rtol=0, atol=1e-7)
      self._prepare(range(n))
      with self._initial_state():
        super().__init__(env, clip_actions)
      self.state = feedback(base.obs_buf).copy()
      self.receipt[:, 0] = self.state[:, AXES]
      self._observe()
      self._resources = stack.pop_all()

  def _initial_state(self):
    stack = ExitStack()
    saved = self._initial.params
    stack.callback(setattr, self._initial, "params", saved)
    self._initial.params = dict(q=self.q0, v=self.v0)
    return stack

  @property
  def observation_space(self):
    return self._space

  def _prepare(self, ids):
    if self.paired:
      # Shared immutable inputs only. Execution, state and causal hosts are
      # independent and may reacquire the target at different times.
      twins = np.asarray(ids).reshape(-1, 2)
      if (twins[:, 0] % 2).any() or (twins[:, 0] + 1 != twins[:, 1]).any():
        raise RuntimeError("Unexpected partial reset of paired training lanes")
    for j in ids:
      twin = self.paired and j % 2 == 1
      if twin:
        rec = self.sampler.active[j] = self.sampler.active[j - 1]
        self.q0[j], self.v0[j] = self.q0[j - 1], self.v0[j - 1]
        self.perturbed[j] = self.perturbed[j - 1]
      else:
        rec = self.sampler.draw(j)
        self.q0[j], self.v0[j] = rec.q, rec.v
        self.perturbed[j] = (
          self.perturb_probability > 0
          and self.augment_rng.random() < self.perturb_probability
        )
        if self.perturbed[j]:
          perturb_start(self.q0[j], self.v0[j], self.batch.rule, self.augment_rng)
      self.batch.reset(j, rec)
      self.lengths[j] = len(rec.reference)
      self.steps[j] = self.episode_reward[j] = 0
      self.detach_steps[j] = 0
      self.previous_acceleration[j] = 0

  def _restart(self, ids):
    self._prepare(ids)
    with self._initial_state():
      obs, _ = self.env.reset(env_ids=torch.as_tensor(ids, device=self.device))
    self.state[ids] = feedback(obs)[ids]
    self.receipt[ids] = 0
    self.receipt[ids, 0] = self.state[ids][:, AXES]

  def _observe(self):
    x, self.host = self.batch.observe(self.steps, self.state, self.receipt)
    features = torch.as_tensor(x, device=self.device)
    self.obs = TensorDict(
      {"actor": features, "critic": features}, batch_size=[self.num_envs]
    )

  def get_observations(self):
    return self.obs

  def _waist_feedback(self):
    """200 Hz feedback after forward(), before any lane reset. See WAIST_CHANNELS."""
    force = self.unwrapped.sim.data.actuator_force
    # PID output includes tracking and feed-forward. The parallel transmission
    # maps the two signed motor torques through J(q_measured).T. Gas springs and
    # constraint reactions are not part of the motor effort in body_state.
    return (
      torch.cat(
        (
          force[:, self.yaw_id : self.yaw_id + 1],
          self.waist.structural_motor_effort,
          force[:, self.waist.global_actuator_ids],
        ),
        dim=1,
      )
      .cpu()
      .numpy()
    )

  def reset(self):
    self._restart(np.arange(self.num_envs))
    self.last = None
    self._observe()
    return self.obs, {}

  def step(self, actions):
    # Keep PPO's sample immutable, including on guarded or constrained steps.
    if actions.shape != (self.num_envs, 16):
      raise ValueError("Expected [num_envs,16]")
    policy = actions.detach().cpu().numpy()
    if not np.isfinite(policy).all():
      raise ValueError("Non-finite policy acceleration")
    # A guard can replace the request even when no native constraint fires.
    request = policy.astype(np.float64, copy=True)
    guard = self.host[:, 3].astype(bool)
    request[guard] = -self.receipt[guard, 1] / 0.005
    cmd, flags = self.batch.execute(self.steps, request, self.receipt)
    mismatch = normalized_acceleration_mse(
      policy, cmd[:, 3], self.batch.max_acceleration
    )
    targets = torch.as_tensor(cmd, device=self.device, dtype=torch.float32)
    self.term.queue_batch(targets)
    obs, _, terminated, truncated, _ = self.env.step(targets[:, 3])
    # auto_reset=False: this is post-forward FK at t+5ms, even on the last step.
    state = feedback(obs).copy()
    waist_effort_nm = self._waist_feedback()
    sensor = self.unwrapped.scene["self_collision"].data.dist_history
    contact = (-sensor).clamp_min(0).flatten(1).amax(1).cpu().numpy() * 1000
    rule = self.batch.rule
    detach = rule.axis_mask(cmd[:, 0], cmd[:, 1], state[:, AXES])
    self.detach_steps = (self.detach_steps + 1) * detach
    failed = (
      terminated.cpu().numpy()
      | ~np.isfinite(state).all(1)
      | (self.detach_steps >= rule.sustained_ticks).any(1)
    )
    ref = np.stack(
      [self.sampler.active[j].reference[k] for j, k in enumerate(self.steps)]
    )
    xyz = self.unwrapped.sim.data.xpos.index_select(1, self.posture_ids)
    measured_a = (state[:, 19 + AXES].astype(float) - self.state[:, 19 + AXES]) / 0.005
    jerk = (measured_a - self.previous_acceleration) / 0.005
    jerk[self.steps == 0] = 0
    self.previous_acceleration = measured_a
    shoulders = None
    if self.reach_ids is not None:
      poses = self.unwrapped.scene["robot"].data.body_link_pose_w
      shoulders = shoulder_centers(poses.index_select(1, self.reach_ids).cpu().numpy())
    bend = None
    if self.velocity_history is not None:
      bend = self.velocity_history.step(
        self.steps, self.state[:, 19 + AXES], state[:, 19 + AXES]
      )
    past_ref = None
    if self.use_history:
      past_ref = np.stack(
        [
          self.sampler.active[j].reference[max(0, k - self.path_age)]
          for j, k in enumerate(self.steps)
        ]
      )
      past_ref[self.steps < self.path_age, :, 7] = 0
    self.shoulders = shoulders
    if self.track:
      score, pos, rot, valid, terms = b0_track.score(
        self.state, state, ref, rule, failed, mismatch, jerk, bend, shoulders
      )
      if self.recipe:
        self.ref = ref
        self.geom = t03.geometry(state, ref)
        score, terms = t03.apply(self.recipe, terms, self.geom, failed)
    else:
      terms = continuous_terms(
        self.state,
        state,
        ref,
        cmd,
        rule,
        self.batch.max_acceleration,
        elbow_width(xyz.cpu().numpy()),
        waist_effort_nm=waist_effort_nm,
        yaw_scale_nm=self.yaw_scale_nm,
        state_jerk=jerk,
        past_ref=past_ref,
        velocity_bend=bend,
        shoulders=shoulders if self.weights.radial_margin else None,
        slow_tracking=bool(self.weights.slow_tracking),
        stopping_error=bool(self.weights.stopping_error),
      )
      score, pos, rot, valid = reward(
        self.weights,
        self.state,
        state,
        ref,
        self.receipt,
        cmd,
        flags,
        rule,
        failed,
        mismatch=mismatch,
        extra=terms,
      )
    self.last = Transition(
      state,
      cmd,
      request,
      flags,
      self.host,
      contact,
      score,
      failed,
      pos,
      rot,
      valid,
      mismatch,
      terms,
      waist_effort_nm,
    )
    self.steps += 1
    self.episode_reward += score
    timed = ((self.steps >= self.lengths) | truncated.cpu().numpy()) & ~failed
    done = timed | failed
    ids = np.flatnonzero(done)
    self.state, self.receipt = state, cmd
    extras = {"time_outs": torch.as_tensor(timed, device=self.device)}
    if len(ids):
      extras["log"] = {
        "Tracking/reward_per_step": float(
          np.mean(self.episode_reward[ids] / self.steps[ids])
        ),
        "Tracking/failure": float(failed[ids].mean()),
        "Tracking/duration_s": float(self.steps[ids].mean() * 0.005),
      }
      # Preserve terminal evidence and reset only the completed physical lanes.
      self.state, self.receipt = state.copy(), cmd.copy()
      self._restart(ids)
    self._observe()
    return (
      self.obs,
      torch.as_tensor(score, device=self.device),
      torch.as_tensor(done, dtype=torch.long, device=self.device),
      extras,
    )

  def close(self):
    self._resources.close()
    self.env.close()
