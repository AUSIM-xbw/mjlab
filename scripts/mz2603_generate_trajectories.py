"""Sample smooth MZ2603 target trajectories with separate motion and timing profiles."""

import argparse
import json
import math
import tempfile
from collections import Counter
from dataclasses import dataclass, replace
from itertools import combinations
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import torch
import yaml
from scipy.spatial.transform import Rotation

from mjlab.asset_zoo.robots.mz2603.actuators import MOTOR_NAMES
from mjlab.asset_zoo.robots.mz2603.collisions import CAPSULE_NAMES
from mjlab.asset_zoo.robots.mz2603.kinematics import WaistKinematics
from mjlab.asset_zoo.robots.mz2603.mz2603_constants import get_spec
from mjlab.tasks.mz2603_distillation.commands import (
  FRAME_BODIES,
  FRAME_NAMES,
  JOINT_NAMES,
  TARGET_HZ,
)

REPO = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO / "configs/mz2603_trajectory_generation.yaml"
ARMS = (slice(2, 9), slice(9, 16))
MOTIONS = (
  "single_hand",
  "dual_same_direction",
  "dual_opposite_direction",
  "waist_arm",
  "wrist_turn",
)
RAMP_SLOPE_MAX = 1.875


class RejectedPath(ValueError):
  """A sampled geometry or schedule does not fit the configured limits."""


def read_yaml(path: Path) -> dict[str, Any]:
  data = yaml.safe_load(path.read_text())
  if not isinstance(data, dict):
    raise ValueError(f"Expected a YAML mapping in {path}")
  return data


def interval(value, name: str, *, maximum=math.inf) -> tuple[float, float]:
  low, high = value
  if not (np.isfinite([low, high]).all() and 0 <= low <= high <= maximum and high > 0):
    raise ValueError(f"Invalid range for {name}")
  return float(low), float(high)


@dataclass(frozen=True)
class SpeedProfile:
  joint_speed_fraction: tuple[float, float]
  joint_accel_fraction: tuple[float, float]
  max_tcp_speed_m_s: float
  max_tcp_angular_speed_deg_s: float
  segments: str = "all"
  cycles: int | None = None
  prefer_high_speed_for: str | None = None

  def __post_init__(self):
    interval(self.joint_speed_fraction, "joint_speed_fraction", maximum=1)
    interval(self.joint_accel_fraction, "joint_accel_fraction", maximum=1)
    speeds = (self.max_tcp_speed_m_s, self.max_tcp_angular_speed_deg_s)
    if not (np.isfinite(speeds).all() and min(speeds) > 0):
      raise ValueError("TCP speed caps must be positive and finite")
    if self.segments not in {"all", "shortest", "longest"}:
      raise ValueError("segments must be all, shortest, or longest")
    if self.cycles is not None and (type(self.cycles) is not int or self.cycles < 1):
      raise ValueError("cycles must be a positive integer")
    if (
      self.prefer_high_speed_for is not None
      and self.prefer_high_speed_for not in MOTIONS
    ):
      raise ValueError(f"Unknown motion {self.prefer_high_speed_for}")


def motion_settings(motion: dict, family: str) -> dict:
  return motion | motion.get("overrides", {}).get(family, {})


def validate_motion(motion: dict) -> None:
  for key in (
    "tcp_excursion_m",
    "tcp_rotation_excursion_deg",
    "wrist_turn_rad",
    "waist_excursion_rad",
  ):
    interval(motion[key], key)
  lo, hi = motion["waypoints_per_path"]
  if type(lo) is not int or type(hi) is not int or not 3 <= lo <= hi:
    raise ValueError(
      "waypoints_per_path needs at least three points including both ends"
    )
  radius = motion["max_joint_excursion_rad"]
  if not (math.isfinite(radius) and radius > 0):
    raise ValueError("max_joint_excursion_rad must be positive and finite")


def validate_config(config: dict) -> dict[str, SpeedProfile]:
  sampling, episode, motion, precheck, coverage = (
    config[key] for key in ("sampling", "episode", "motion", "precheck", "coverage")
  )
  for key in (
    "anchor_count",
    "paths_per_anchor",
    "candidate_pool",
    "max_candidates_per_path",
  ):
    if type(sampling[key]) is not int or sampling[key] < 1:
      raise ValueError(f"{key} must be a positive integer")
  if sampling["candidate_pool"] > sampling["max_candidates_per_path"]:
    raise ValueError("The candidate pool must fit within the candidate budget")
  if episode["target_hz"] != TARGET_HZ:
    raise ValueError("The collector requires 50 Hz target poses")
  check_hz = precheck["check_hz"]
  if type(check_hz) is not int or check_hz < TARGET_HZ or check_hz % TARGET_HZ:
    raise ValueError("check_hz must be a positive multiple of target_hz")
  times = [
    episode[k] for k in ("duration_s", "start_hold_s", "end_hold_s", "between_cycles_s")
  ]
  if not np.isfinite(times).all() or min(times) < 0 or times[0] <= sum(times[1:3]):
    raise ValueError("Episode times must leave a positive motion interval")
  if not all(
    math.isclose(t * TARGET_HZ, round(t * TARGET_HZ), abs_tol=1e-8) for t in times[:3]
  ):
    raise ValueError("Episode duration and start/end holds must fit the 50 Hz grid")
  for key in ("max_joint_step_rad", "min_ramp_s", "jacobian_rotation_scale_m"):
    if not (math.isfinite(precheck[key]) and precheck[key] > 0):
      raise ValueError(f"{key} must be positive and finite")
  if precheck["min_ramp_s"] < 1 / TARGET_HZ:
    raise ValueError("The velocity ramp must span at least one target period")
  for key in (
    "joint_margin_rad",
    "min_self_collision_clearance_m",
    "min_arm_jacobian_singular_value",
  ):
    if not (math.isfinite(precheck[key]) and precheck[key] >= 0):
      raise ValueError(f"{key} must be nonnegative and finite")
  validate_motion(motion)
  for family, overrides in motion.get("overrides", {}).items():
    if family not in MOTIONS or overrides.keys() - (
      motion.keys() - {"weights", "overrides"}
    ):
      raise ValueError(f"Invalid amplitude overrides for {family}")
    validate_motion(motion_settings(motion, family))
  weights = motion["weights"]
  if (
    set(weights) - set(MOTIONS)
    or not weights
    or not np.isfinite(list(weights.values())).all()
  ):
    raise ValueError(f"Unsupported motion or weight, expected {MOTIONS}")
  if min(weights.values()) < 0 or sum(weights.values()) <= 0:
    raise ValueError("Motion weights must be nonnegative with a positive total")
  bins = coverage["position_bins_xyz"]
  if len(bins) != 3 or any(
    type(n) is not int or n < 1
    for n in (*bins, coverage["orientation_bins"], coverage["hand_distance_bins"])
  ):
    raise ValueError("Coverage bins must be positive integers")
  edges = np.asarray(coverage["dynamic_fraction_edges"], dtype=float)
  if (
    len(edges) < 2 or edges[0] != 0 or edges[-1] != 1 or not (np.diff(edges) > 0).all()
  ):
    raise ValueError("Dynamic fraction edges must strictly increase from 0 to 1")
  profiles = {
    name: SpeedProfile(**values) for name, values in config["speed_profiles"].items()
  }
  background = profiles[episode["background_profile"]]
  if background.segments != "all":
    raise ValueError("The background profile must cover all segments")
  return profiles


def joint_limits(config: dict, config_dir: Path, robot_bounds: np.ndarray):
  limits = config["limits"]
  controller = read_yaml(config_dir / limits["controller_config"])["/**"][
    "ros__parameters"
  ]
  ik = read_yaml(config_dir / limits["ik_config"])
  mpc = controller["trajectory_mpc"]
  overrides = mpc["teleop"].get("joints", {})
  settings = [
    mpc["common"]["joints"][name] | overrides.get(name, {}) for name in JOINT_NAMES
  ]
  velocity = np.array([x["max_velocity"] for x in settings], dtype=np.float64)
  acceleration = np.array([x["max_acceleration"] for x in settings], dtype=np.float64)
  velocity[2:] = np.minimum(velocity[2:], limits["max_arm_speed_rad_s"])
  acceleration[2:] = np.minimum(acceleration[2:], limits["max_arm_accel_rad_s2"])
  ik_bounds = {
    name: (values["lower_bound"], values["upper_bound"])
    for name, values in zip(
      JOINT_NAMES[:2],
      (ik["waist_shoulder"][k] for k in ("yaw", "pitch")),
      strict=True,
    )
  }
  for arm in (ik["left_arm"], ik["right_arm"]):
    ik_bounds.update(
      zip(
        arm["joint_names"],
        np.deg2rad(
          np.column_stack((arm["joint_lower_bound"], arm["joint_upper_bound"]))
        ),
        strict=True,
      )
    )
  parsed = np.array([ik_bounds[name] for name in JOINT_NAMES])
  margin = config["precheck"]["joint_margin_rad"]
  lower = np.maximum(robot_bounds[:, 0], parsed[:, 0]) + margin
  upper = np.minimum(robot_bounds[:, 1], parsed[:, 1]) - margin
  if not np.isfinite([lower, upper, velocity, acceleration]).all() or (
    (lower >= upper).any() or (velocity <= 0).any() or (acceleration <= 0).any()
  ):
    raise ValueError("Joint limits and margins leave an invalid coordinate range")
  return lower, upper, velocity, acceleration


class RobotGeometry:
  def __init__(self, config: dict, config_dir: Path):
    self.model = model = get_spec().compile()
    self.data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, self.data, model.key("home").id)
    joint_ids = [model.joint(name).id for name in JOINT_NAMES]
    self.qpos = model.jnt_qposadr[joint_ids]
    self.dofs = model.jnt_dofadr[joint_ids]
    self.motors = [int(model.joint(name).qposadr[0]) for name in MOTOR_NAMES]
    self.roll = float(self.data.qpos[model.joint("Waist3_Joint").qposadr[0]])
    self.waist = WaistKinematics("cpu")
    self.base, *frames = [model.body(name).id for name in FRAME_BODIES]
    self.frames = np.array(frames)
    geoms = [model.geom(f"ik_{name}_collision").id for name in CAPSULE_NAMES]
    self.pairs = [
      (i, j)
      for i, j in combinations(geoms, 2)
      if model.geom_contype[i] & model.geom_conaffinity[j]
      or model.geom_contype[j] & model.geom_conaffinity[i]
    ]
    self.lower, self.upper, self.velocity, self.acceleration = joint_limits(
      config,
      config_dir,
      model.jnt_range[joint_ids],
    )
    self.clearance = config["precheck"]["min_self_collision_clearance_m"]
    self.rotation_scale = config["precheck"]["jacobian_rotation_scale_m"]
    self.min_singular = config["precheck"]["min_arm_jacobian_singular_value"]
    self.jac_pos = np.empty((3, model.nv))
    self.jac_rot = np.empty_like(self.jac_pos)

  def evaluate(self, q: np.ndarray, *, check: bool):
    if (
      not np.isfinite(q).all()
      or (q < self.lower - 1e-9).any()
      or (q > self.upper + 1e-9).any()
    ):
      raise RejectedPath("joint_margin")
    waist = np.column_stack((q[:, 1], np.full(len(q), self.roll)))
    motors, valid = self.waist.ik(torch.from_numpy(waist))
    if not valid.all().item():
      raise RejectedPath("parallel_waist")
    positions = np.empty((len(q), 3, 3))
    rotations = np.empty((len(q), 3, 3, 3))
    jacobians = np.empty((len(q), 2, 6, len(JOINT_NAMES))) if check else None
    for i, (joints, motors_at_q) in enumerate(zip(q, motors.numpy(), strict=True)):
      self.data.qpos[self.qpos] = joints
      self.data.qpos[self.motors] = motors_at_q
      mujoco.mj_kinematics(self.model, self.data)
      base_r = self.data.xmat[self.base].reshape(3, 3)
      positions[i] = (self.data.xpos[self.frames] - self.data.xpos[self.base]) @ base_r
      rotations[i] = base_r.T @ self.data.xmat[self.frames].reshape(3, 3, 3)
      if jacobians is None:
        continue
      if any(
        mujoco.mj_geomDistance(self.model, self.data, a, b, 1.0, None) < self.clearance
        for a, b in self.pairs
      ):
        raise RejectedPath("self_collision_clearance")
      mujoco.mj_comPos(self.model, self.data)
      for side, arm in enumerate(ARMS):
        mujoco.mj_jacBody(
          self.model, self.data, self.jac_pos, self.jac_rot, int(self.frames[side])
        )
        jp = base_r.T @ self.jac_pos[:, self.dofs]
        jr = base_r.T @ self.jac_rot[:, self.dofs]
        jacobians[i, side] = np.vstack((jp, jr))
        scaled = np.vstack((jp[:, arm], self.rotation_scale * jr[:, arm]))
        if np.linalg.svd(scaled, compute_uv=False)[-1] < self.min_singular:
          raise RejectedPath("arm_near_singularity")
    quaternions = Rotation.from_matrix(rotations.reshape(-1, 3, 3)).as_quat()
    quaternions = quaternions.reshape(len(q), 3, 4)
    flips = (quaternions[1:] * quaternions[:-1]).sum(axis=-1) < 0
    quaternions[1:] *= np.cumprod(np.where(flips, -1, 1), axis=0)[..., None]
    return np.concatenate((positions, quaternions), axis=-1), jacobians


def pose_features(poses: np.ndarray) -> np.ndarray:
  wrists = poses[:, :2]
  orientations = Rotation.from_quat(wrists[..., 3:].reshape(-1, 4)).as_matrix()
  # Two local axes cover approach orientation and wrist rotation separately.
  directions = orientations[:, :, (0, 2)].reshape(len(poses), 12)
  spacing = np.linalg.norm(wrists[:, 0, :3] - wrists[:, 1, :3], axis=1)
  return np.column_stack((wrists[..., :3].reshape(len(poses), 6), directions, spacing))


class SpatialCoverage:
  def __init__(self, reference: np.ndarray, config: dict):
    self.bins = np.array(
      (
        *(config["position_bins_xyz"] * 2),
        *([config["orientation_bins"]] * 12),
        config["hand_distance_bins"],
      )
    )
    self.low = reference.min(axis=0)
    self.width = np.maximum(reference.max(axis=0) - self.low, 1e-6)
    self.counts = np.zeros((len(self.bins), int(self.bins.max())), dtype=np.int64)

  def cells(self, features: np.ndarray):
    index = np.floor((features - self.low) / self.width * self.bins).astype(int)
    index = np.clip(index, 0, self.bins - 1)
    cells = np.unique(index + np.arange(len(self.bins)) * self.counts.shape[1])
    return np.unravel_index(cells, self.counts.shape)

  def score(self, features: np.ndarray) -> float:
    cells = self.cells(features)
    return float((1 / (1 + self.counts[cells])).sum())

  def add(self, features: np.ndarray):
    self.counts[self.cells(features)] += 1

  def report(self) -> dict:
    labels = (
      *(f"{hand}_{axis}" for hand in FRAME_NAMES[:2] for axis in "xyz"),
      *(
        f"{hand}_local_{local}_along_{world}"
        for hand in FRAME_NAMES[:2]
        for world in "xyz"
        for local in "xz"
      ),
      "hand_distance_m",
    )
    return {
      name: {
        "range": [float(self.low[i]), float(self.low[i] + self.width[i])],
        "paths_per_bin": self.counts[i, : self.bins[i]].tolist(),
      }
      for i, name in enumerate(labels)
    }


@dataclass
class Anchor:
  q: np.ndarray
  poses: np.ndarray
  jacobian: np.ndarray
  file: str
  index: int
  frame: int
  preferred: bool


def anchor_rows(settings: dict, config_dir: Path):
  for index, record in enumerate(settings.get("manual_q0", [])):
    if set(record) != set(JOINT_NAMES):
      raise ValueError("A manual_q0 row must name all 16 joints")
    yield (
      np.array([record[name] for name in JOINT_NAMES], dtype=float),
      "manual_q0",
      index,
      0,
      True,
    )
  for source in settings.get("sources", []):
    file = (config_dir / source["file"]).resolve()
    with np.load(file, allow_pickle=False) as data:
      columns = [tuple(data["joint_names"]).index(name) for name in JOINT_NAMES]
      states = data["q"]
      if states.ndim == 2:
        states = states[:, None, :]
      if states.ndim != 3:
        raise ValueError(
          f"Expected q with trajectory, optional time, and joint axes in {file}"
        )
      states = states[..., columns]
    stride = source.get("frame_stride", TARGET_HZ)
    if type(stride) is not int or stride < 1:
      raise ValueError(f"frame_stride must be a positive integer for {file}")
    indices = np.arange(len(states)).tolist()
    if source.get("quality_report"):
      report = json.loads((config_dir / source["quality_report"]).read_text())
      indices = report["accepted_trajectory_ids"]
      if any(type(i) is not int or not 0 <= i < len(states) for i in indices):
        raise ValueError(f"Quality report IDs do not match {file}")
    for index in indices:
      for frame in range(0, states.shape[1], stride):
        yield (
          states[index, frame],
          str(file),
          index,
          frame,
          source.get("preferred", False),
        )


def choose_anchors(robot: RobotGeometry, cfg: dict, config_dir: Path, rng):
  anchors: list[Anchor] = []
  rejected: Counter[str] = Counter()
  seen: set[tuple] = set()
  for q, file, index, frame, preferred in anchor_rows(cfg["anchors"], config_dir):
    identity = tuple(np.round(q, 7))
    if identity in seen:
      continue
    seen.add(identity)
    try:
      poses, jac = robot.evaluate(q[None], check=True)
    except RejectedPath as error:
      rejected[str(error)] += 1
      continue
    assert jac is not None
    anchors.append(Anchor(q, poses[0], jac[0], file, index, frame, preferred))
  count = cfg["sampling"]["anchor_count"]
  if len(anchors) < count:
    raise ValueError(
      f"Only {len(anchors)} eligible anchors for {count} requested. {dict(rejected)}"
    )
  features = pose_features(np.stack([anchor.poses for anchor in anchors]))
  reference = SpatialCoverage(features, cfg["coverage"])
  order = rng.permutation(len(anchors)).tolist()
  selected = []
  for _ in range(count):
    index = max(
      order, key=lambda i: (anchors[i].preferred, reference.score(features[i : i + 1]))
    )
    order.remove(index)
    reference.add(features[index : index + 1])
    selected.append(anchors[index])
  return selected, features, rejected


def unit_vector(rng: np.random.Generator) -> np.ndarray:
  direction = rng.normal(size=3)
  return direction / np.linalg.norm(direction)


def local_arm_step(robot: RobotGeometry, jacobian, position, rotation):
  length = robot.rotation_scale
  jac = np.vstack((jacobian[:3], length * jacobian[3:]))
  target = np.r_[position, length * rotation]
  damping = 0.025
  return jac.T @ np.linalg.solve(jac @ jac.T + damping**2 * np.eye(6), target)


def sample_waypoints(
  robot: RobotGeometry, anchor: Anchor, family: str, side: int, cfg, rng
):
  delta = np.zeros(len(JOINT_NAMES))
  if family == "wrist_turn":
    delta[ARMS[side].stop - 1] = rng.choice((-1, 1)) * rng.uniform(
      *cfg["wrist_turn_rad"]
    )
  else:
    direction = unit_vector(rng)
    distance = rng.uniform(*cfg["tcp_excursion_m"])
    for which in (side,) if family == "single_hand" else (0, 1):
      sign = -1 if family == "dual_opposite_direction" and which == 1 else 1
      turn = unit_vector(rng) * np.deg2rad(
        rng.uniform(*cfg["tcp_rotation_excursion_deg"])
      )
      arm = ARMS[which]
      delta[arm] = local_arm_step(
        robot,
        anchor.jacobian[which, :, arm],
        sign * distance * direction,
        turn,
      )
    if family == "waist_arm":
      axis = int(rng.integers(2))
      delta[axis] = rng.choice((-1, 1)) * rng.uniform(*cfg["waist_excursion_rad"])
  low, high = cfg["waypoints_per_path"]
  count = int(rng.integers(low, high + 1))
  # Include both short moves and long sweeps where the waypoint budget allows.
  fractions = [0.0, 1.0, 0.0]
  if count >= 4:
    fractions.insert(1, rng.uniform(0.18, 0.36))
  while len(fractions) < count:
    sign = -1 if len(fractions) % 2 == 0 else 1
    fractions.insert(-1, sign * rng.uniform(0.65, 0.95))
  offsets = np.outer(fractions, delta)
  span = np.maximum(np.abs(offsets).max(), 1e-12)
  scale = min(1.0, cfg["max_joint_excursion_rad"] / span)
  for extent, room in (
    (offsets.max(axis=0), robot.upper - anchor.q),
    (-offsets.min(axis=0), anchor.q - robot.lower),
  ):
    moving = extent > 1e-10
    if moving.any():
      scale = min(scale, float((room[moving] / extent[moving]).min()) * 0.98)
  q = anchor.q + offsets * scale
  if np.any(np.abs(np.diff(q, axis=0)).max(axis=1) < 1e-4):
    raise RejectedPath("insufficient_joint_motion")
  return q, fractions.index(1.0)


@dataclass
class JointPath:
  knots: np.ndarray
  tcp_slopes: (
    np.ndarray
  )  # Peak linear speed and angular speed per unit segment progress.
  features: np.ndarray


def check_path(
  robot: RobotGeometry, anchor: Anchor, family, side, cfg, rng
) -> JointPath:
  motion = motion_settings(cfg["motion"], family)
  knots, main_knot = sample_waypoints(robot, anchor, family, side, motion, rng)
  parts = []
  for start, end in zip(knots[:-1], knots[1:], strict=True):
    delta = end - start
    count = max(
      12, math.ceil(float(np.abs(delta).max()) / cfg["precheck"]["max_joint_step_rad"])
    )
    parts.append(start + np.linspace(0, 1, count + 1)[:, None] * delta)
  poses, jac = robot.evaluate(np.concatenate(parts), check=True)
  assert jac is not None
  slopes = []
  offset = 0
  for i, part in enumerate(parts):
    dposes = jac[offset : offset + len(part)] @ (knots[i + 1] - knots[i])
    slopes.append(
      [
        np.linalg.norm(dposes[..., :3], axis=-1).max(),
        np.linalg.norm(dposes[..., 3:], axis=-1).max(),
      ]
    )
    offset += len(part)
  end = sum(len(part) for part in parts[:main_knot]) - 1
  shifts = poses[end, :2, :3] - poses[0, :2, :3]
  if family in {"dual_same_direction", "dual_opposite_direction"}:
    lengths = np.linalg.norm(shifts, axis=-1)
    sign = 1 if family == "dual_same_direction" else -1
    if min(lengths) < 0.012 or sign * float(shifts[0] @ shifts[1]) < 0.4 * float(
      lengths.prod()
    ):
      raise RejectedPath("bimanual_direction")
  translation = np.linalg.norm(poses[:, :2, :3] - poses[0, :2, :3], axis=-1).max()
  rotation = (
    Rotation.from_quat(poses[:, :2, 3:].reshape(-1, 4))
    * Rotation.from_quat(np.tile(poses[0, :2, 3:], (len(poses), 1))).inv()
  ).magnitude()
  if translation < 0.015 and np.rad2deg(rotation.max()) < 4:
    raise RejectedPath("insufficient_tcp_motion")
  return JointPath(knots, np.asarray(slopes), pose_features(poses))


@dataclass(frozen=True)
class SegmentTiming:
  duration_steps: int
  ramp_s: float
  speed: float
  duration_s: float

  @property
  def acceleration(self) -> float:
    return self.speed / self.ramp_s * RAMP_SLOPE_MAX

  def sample(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Integrate quintic velocity ramps, with zero v/a at both endpoints."""
    t = np.linspace(0, self.duration_s, self.duration_steps + 1)
    r = self.ramp_s
    u = np.clip(np.minimum(t, self.duration_s - t) / r, 0, 1)
    easing = u**3 * (10 + u * (-15 + 6 * u))
    integral = u**4 * (2.5 + u * (-3 + u))
    rise = self.speed * r * integral
    progress = np.where(t < r, rise, self.speed * (t - r / 2))
    progress = np.where(t > self.duration_s - r, 1 - rise, progress)
    speed = self.speed * easing
    accel = self.speed / r * 30 * u**2 * (1 - u) ** 2
    accel = np.where(t > self.duration_s / 2, -accel, accel)
    return progress, speed, accel


def time_segment(
  max_speed: float, max_accel: float, min_ramp: float, hz: int
) -> SegmentTiming:
  """Keep distance at one and stretch to the dense time grid without overspeed."""
  speed = min(max_speed, math.sqrt(max_accel / RAMP_SLOPE_MAX), 1 / min_ramp)
  ramp = max(min_ramp, RAMP_SLOPE_MAX * speed / max_accel)
  duration = 1 / speed + ramp
  steps = max(1, math.ceil(duration * hz))
  stretch = steps / (duration * hz)
  return SegmentTiming(steps, ramp * stretch, speed / stretch, steps / hz)


def time_path(path, robot, profile, request, cfg) -> tuple[SegmentTiming, ...]:
  timings = []
  v_frac, a_frac = request
  for delta, (linear, angular) in zip(
    np.abs(np.diff(path.knots, axis=0)), path.tcp_slopes, strict=True
  ):
    speed = min(
      v_frac / float((delta / robot.velocity).max()),
      profile.max_tcp_speed_m_s / max(float(linear), 1e-12),
      np.deg2rad(profile.max_tcp_angular_speed_deg_s) / max(float(angular), 1e-12),
    )
    accel = a_frac / float((delta / robot.acceleration).max())
    timings.append(time_segment(speed, accel, cfg["min_ramp_s"], cfg["check_hz"]))
  return tuple(timings)


def mix_segments(path, timings, background, selection):
  if selection == "all":
    return timings
  lengths = np.linalg.norm(np.diff(path.knots, axis=0), axis=1)
  select = int(np.argmin(lengths) if selection == "shortest" else np.argmax(lengths))
  return tuple(timings[i] if i == select else old for i, old in enumerate(background))


def stratified_requests(profiles, motions, rng) -> dict[str, np.ndarray]:
  count = len(motions)
  requests = {}
  for name, profile in profiles.items():
    ranges = np.array((profile.joint_speed_fraction, profile.joint_accel_fraction))
    strata = np.column_stack((rng.permutation(count), rng.permutation(count)))
    if profile.prefer_high_speed_for is not None:
      preferred = motions == profile.prefer_high_speed_for
      order = np.r_[
        rng.permutation(np.flatnonzero(~preferred)),
        rng.permutation(np.flatnonzero(preferred)),
      ]
      strata[order, 0] = np.arange(count)
    fractions = (strata + rng.random((count, 2))) / count
    requests[name] = ranges[:, 0] + fractions * (ranges[:, 1] - ranges[:, 0])
  return requests


def plan_path(robot, anchor, family, side, config, profiles, requests, coverage, rng):
  limits = config["sampling"]
  base_name = config["episode"]["background_profile"]
  motion_steps = round(
    (
      config["episode"]["duration_s"]
      - config["episode"]["start_hold_s"]
      - config["episode"]["end_hold_s"]
    )
    * config["precheck"]["check_hz"]
  )
  rejected: Counter[str] = Counter()
  choices = []
  for _ in range(limits["max_candidates_per_path"]):
    try:
      path = check_path(robot, anchor, family, side, config, rng)
      planned = {
        name: time_path(path, robot, profile, requests[name], config["precheck"])
        for name, profile in profiles.items()
      }
      base = profiles[base_name]
      schedules = {}
      for name, profile in profiles.items():
        background = planned[base_name]
        constrained_base = replace(
          base,
          max_tcp_speed_m_s=min(base.max_tcp_speed_m_s, profile.max_tcp_speed_m_s),
          max_tcp_angular_speed_deg_s=min(
            base.max_tcp_angular_speed_deg_s, profile.max_tcp_angular_speed_deg_s
          ),
        )
        fallback_request = np.minimum(requests[base_name], requests[name])
        if constrained_base != base or not np.array_equal(
          fallback_request, requests[base_name]
        ):
          background = time_path(
            path, robot, constrained_base, fallback_request, config["precheck"]
          )
        active = mix_segments(path, planned[name], background, profile.segments)
        schedules[name] = (active, background)
      if any(
        sum(s.duration_steps for s in cycle) > motion_steps
        for cycle, _ in schedules.values()
      ):
        raise RejectedPath("motion_interval")
    except RejectedPath as error:
      rejected[str(error)] += 1
      continue
    delta = np.abs(np.diff(path.knots, axis=0))
    attainment = []
    for name, (cycle, _) in schedules.items():
      speed = (
        delta * np.array([seg.speed for seg in cycle])[:, None] / robot.velocity
      ).max()
      accel = (
        delta
        * np.array([seg.acceleration for seg in cycle])[:, None]
        / robot.acceleration
      ).max()
      attainment.append(
        float(np.minimum(np.array((speed, accel)) / requests[name], 1).mean())
      )
    score = coverage.score(path.features) / len(coverage.bins) + float(
      np.mean(attainment)
    )
    choices.append((score, path, schedules))
    if len(choices) >= limits["candidate_pool"]:
      break
  if not choices:
    raise ValueError(
      f"Anchor {anchor.index} in {anchor.file} has no {family} path. {dict(rejected)}"
    )
  _, path, planned = max(choices, key=lambda item: item[0])
  coverage.add(path.features)
  return path, planned, rejected


def render(robot, path, planned, name, profile, config):
  hz = config["precheck"]["check_hz"]
  episode = config["episode"]
  steps = round(episode["duration_s"] * hz)
  cursor = round(episode["start_hold_s"] * hz)
  end = steps - round(episode["end_hold_s"] * hz)
  hold = round(episode["between_cycles_s"] * hz)
  base_name = episode["background_profile"]
  selected, background = planned[name]
  active_steps = sum(timing.duration_steps for timing in selected)
  background_steps = sum(timing.duration_steps for timing in background)
  q = np.repeat(path.knots[:1], steps + 1, axis=0)
  dq, ddq = np.zeros_like(q), np.zeros_like(q)
  used: Counter[str] = Counter()
  if (
    name != base_name
    and profile.cycles is not None
    and cursor + background_steps + hold + active_steps <= end
  ):
    schedule = [base_name]
  else:
    schedule = []
  budget = end - cursor - (background_steps + hold if schedule else 0)
  while budget >= active_steps and (
    profile.cycles is None or schedule.count(name) < profile.cycles
  ):
    schedule.append(name)
    budget -= active_steps + hold
  while budget >= background_steps:
    schedule.append(base_name)
    budget -= background_steps + hold
  for cycle in schedule:
    timings = selected if cycle == name else background
    for i, timing in enumerate(timings):
      delta = path.knots[i + 1] - path.knots[i]
      progress, vel, accel = timing.sample()
      rows = slice(cursor, cursor + timing.duration_steps + 1)
      q[rows] = path.knots[i] + progress[:, None] * delta
      dq[rows] = vel[:, None] * delta
      ddq[rows] = accel[:, None] * delta
      cursor += timing.duration_steps
    cursor += hold
    used[cycle] += 1
  if (
    not (np.abs(dq) <= robot.velocity + 1e-9).all()
    or not (np.abs(ddq) <= robot.acceleration + 1e-8).all()
  ):
    raise RuntimeError("Timed path exceeds its joint limits")
  stride = hz // TARGET_HZ
  q, dq, ddq = q[::stride].copy(), dq[::stride].copy(), ddq[::stride].copy()
  poses, _ = robot.evaluate(q, check=False)
  twitch = np.linalg.norm(np.diff(poses[:, :2, :3], axis=0), axis=-1) * TARGET_HZ
  rot = (
    Rotation.from_quat(poses[:, :2, 3:].reshape(-1, 4)).as_matrix().reshape(-1, 2, 3, 3)
  )
  relative = np.swapaxes(rot[:-1], -1, -2) @ rot[1:]
  angular = Rotation.from_matrix(relative.reshape(-1, 3, 3)).magnitude().reshape(-1, 2)
  if (twitch > profile.max_tcp_speed_m_s * 1.002 + 1e-5).any() or (
    np.rad2deg(angular) * TARGET_HZ > profile.max_tcp_angular_speed_deg_s * 1.002 + 1e-4
  ).any():
    raise RuntimeError(f"Retimed path violates the {name} TCP speed caps")
  return {
    "q": q,
    "dq": dq,
    "ddq": ddq,
    "poses": poses.astype(np.float32),
    "cycles": dict(used),
    "max_joint_speed_rad_s": float(np.abs(dq).max()),
    "max_joint_accel_rad_s2": float(np.abs(ddq).max()),
    "max_tcp_speed_m_s": twitch.max(axis=0).tolist(),
    "max_tcp_angular_speed_deg_s": (
      np.rad2deg(angular.max(axis=0)) * TARGET_HZ
    ).tolist(),
  }


def motion_assignments(count: int, weights: dict, rng):
  families = list(weights)
  mass = np.array([weights[name] for name in families], dtype=float)
  quota = count * mass / mass.sum()
  counts = np.floor(quota).astype(int)
  remainder = count - int(counts.sum())
  counts[np.argsort(-(quota - counts), kind="stable")[:remainder]] += 1
  assignments = np.repeat(families, counts)
  rng.shuffle(assignments)
  return assignments


def dynamic_hist(values, limits, edges):
  fractions = np.abs(values) / limits
  fractions = np.minimum(fractions, 1)
  # Keep exact holds visible separately, rather than counting them as motion.
  moving = fractions > 1e-8
  peak = fractions.max(axis=-1)
  return {
    "fraction_edges": edges,
    "nonzero_target_frames_per_bin": np.histogram(peak[peak > 1e-8], bins=edges)[
      0
    ].tolist(),
    "zero_target_frames": int((peak <= 1e-8).sum()),
    "positive_joint_samples": dict(
      zip(JOINT_NAMES, (values > 1e-8).sum(axis=(0, 1)).tolist(), strict=True)
    ),
    "negative_joint_samples": dict(
      zip(JOINT_NAMES, (values < -1e-8).sum(axis=(0, 1)).tolist(), strict=True)
    ),
    "moving_joint_samples_per_bin": {
      name: np.histogram(fractions[..., i][moving[..., i]], bins=edges)[0].tolist()
      for i, name in enumerate(JOINT_NAMES)
    },
    "peak_per_joint": dict(
      zip(JOINT_NAMES, np.abs(values).max(axis=(0, 1)).tolist(), strict=True)
    ),
  }


def generate(config: dict, profiles: dict[str, SpeedProfile], config_dir: Path):
  rng = np.random.default_rng(config["sampling"]["seed"])
  robot = RobotGeometry(config, config_dir)
  anchors, features, rejected_anchors = choose_anchors(robot, config, config_dir, rng)
  paths_per_anchor = config["sampling"]["paths_per_anchor"]
  total_paths = len(anchors) * paths_per_anchor
  jobs = motion_assignments(total_paths, config["motion"]["weights"], rng)
  sampled = stratified_requests(profiles, jobs, rng)
  spatial = SpatialCoverage(features, config["coverage"])
  rejected_paths: Counter[str] = Counter()
  arrays: dict[str, list[np.ndarray]] = {key: [] for key in ("poses", "q", "dq", "ddq")}
  metadata = []
  path_metadata = []
  sides: Counter[str] = Counter()
  for path_id, (anchor, family) in enumerate(
    zip(
      (anchor for anchor in anchors for _ in range(paths_per_anchor)),
      jobs,
      strict=True,
    )
  ):
    side = sides[family] % 2
    sides[family] += 1
    request = {name: fractions[path_id] for name, fractions in sampled.items()}
    path, planned, rejected = plan_path(
      robot, anchor, family, side, config, profiles, request, spatial, rng
    )
    rejected_paths.update(rejected)
    path_metadata.append(
      {"path_id": path_id, "joint_waypoints_rad": path.knots.tolist()}
    )
    for name, profile in profiles.items():
      result = render(robot, path, planned, name, profile, config)
      for key in arrays:
        arrays[key].append(result.pop(key))
      metadata.append(
        {
          "trajectory_id": len(metadata),
          "path_id": path_id,
          "motion": str(family),
          "active_hand": FRAME_NAMES[side]
          if family in {"wrist_turn", "single_hand"}
          else "both",
          "anchor_file": anchor.file,
          "anchor_index": anchor.index,
          "anchor_frame": anchor.frame,
          "profile": name,
          "requested_joint_speed_fraction": float(request[name][0]),
          "requested_joint_accel_fraction": float(request[name][1]),
          **result,
        }
      )
    print(f"Generated path {path_id + 1}/{total_paths} ({family})", flush=True)
  dataset = {name: np.stack(rows) for name, rows in arrays.items()}
  edges = config["coverage"]["dynamic_fraction_edges"]
  report = {
    "config": config,
    "trajectories": metadata,
    "paths": path_metadata,
    "anchor_rejections": dict(rejected_anchors),
    "candidate_rejections": dict(rejected_paths),
    "spatial_coverage": spatial.report(),
    "joint_speed_limits_rad_s": dict(
      zip(JOINT_NAMES, robot.velocity.tolist(), strict=True)
    ),
    "joint_accel_limits_rad_s2": dict(
      zip(JOINT_NAMES, robot.acceleration.tolist(), strict=True)
    ),
    "dynamic_coverage_by_profile": {},
  }
  for name in profiles:
    indices = np.flatnonzero(
      np.array([row["profile"] == name for row in metadata], dtype=bool)
    )
    velocity = dataset["dq"][indices]
    acceleration = dataset["ddq"][indices]
    v_frac = np.minimum(np.abs(velocity) / robot.velocity, 1)
    a_frac = np.minimum(np.abs(acceleration) / robot.acceleration, 1)
    active = (v_frac > 1e-8) | (a_frac > 1e-8)
    joint_counts, _, _ = np.histogram2d(
      v_frac[active], a_frac[active], bins=(edges, edges)
    )
    report["dynamic_coverage_by_profile"][name] = {
      "velocity": dynamic_hist(velocity, robot.velocity, edges),
      "acceleration": dynamic_hist(acceleration, robot.acceleration, edges),
      "velocity_acceleration_joint_sample_counts": joint_counts.astype(int).tolist(),
    }
  return dataset, report


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
  parser.add_argument("--out-dir", type=Path, required=True)
  args = parser.parse_args()
  if args.out_dir.exists():
    parser.error("Choose a new output directory")
  torch.set_num_threads(1)
  try:
    config = read_yaml(args.config)
    profiles = validate_config(config)
    dataset, report = generate(config, profiles, args.config.resolve().parent)
  except (KeyError, TypeError, ValueError, OSError, yaml.YAMLError) as error:
    parser.error(str(error))
  time = np.arange(dataset["poses"].shape[1], dtype=np.float64) / TARGET_HZ
  args.out_dir.parent.mkdir(parents=True, exist_ok=True)
  with tempfile.TemporaryDirectory(
    dir=args.out_dir.parent, prefix=".trajectories-"
  ) as tmp:
    staging = Path(tmp)
    np.savez_compressed(
      staging / "trajectories.npz",
      time=time,
      frame_names=FRAME_NAMES,
      joint_names=JOINT_NAMES,
      **dataset,
    )
    np.savez_compressed(
      staging / "initial_states.npz",
      joint_names=JOINT_NAMES,
      q=dataset["q"][:, 0],
      dq=dataset["dq"][:, 0],
    )
    (staging / "manifest.json").write_text(
      json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    if args.out_dir.exists():
      parser.error("Choose a new output directory")
    staging.rename(args.out_dir)
  print(f"Wrote {len(dataset['poses'])} trajectories to {args.out_dir}")


if __name__ == "__main__":
  main()
