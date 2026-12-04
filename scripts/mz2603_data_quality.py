"""Check recorded MZ2603 demonstrations and export the passing trajectories."""

import argparse
import json
import math
import pickle
import tempfile
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

REPO = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO / "configs/mz2603_data_quality.yaml"
CONTROLLER_CONFIG = (
  REPO / "controller-ik-source/controller/config/MZ2603_V1.1/controller.yaml"
)
SCENE = REPO / "src/mjlab/asset_zoo/robots/mz2603/xmls/scene.xml"
CONTROL_NS = 5_000_000
TARGET_NS = 20_000_000
RECORD_ADVANCE_NS = 80_000_000
NS_PER_MS = 1_000_000
HANDS = ("left_hand", "right_hand")
SAMPLE_CLOCKS = ("sample_stamp_ns", "target_pose_stamp_ns", "source_decision_stamp_ns")
IK_FIELDS = ("ik_target_pose", "ik_joint_position", "ik_elbow_angle", "ik_residual")
INTEGER_CODES = (torch.int32, torch.int64)


@dataclass(frozen=True)
class Thresholds:
  position_p95_mm: float = 30.0
  position_max_mm: float = 100.0
  orientation_p95_deg: float = 5.0
  orientation_max_deg: float = 15.0
  tracking_over_limit_ms: float = 100.0
  ik_residual_mm: float = 30.0
  ik_residual_deg: float = 10.0
  ik_jump_rad: float = 0.30
  ik_elbow_jump_deg: float = 35.0
  ik_step_tolerance_rad: float = 0.03
  smooth_target_step_mm: float = 40.0
  smooth_target_step_deg: float = 12.0
  position_tolerance_rad: float = 0.03
  velocity_tolerance_rad_s: float = 0.25
  acceleration_tolerance_rad_s2: float = 0.1
  fallback_max_ms: float = 100.0
  fallback_max_fraction: float = 0.05
  saturation_fraction: float = 0.99
  saturation_max_ms: float = 500.0
  stall_window_ms: float = 300.0
  stall_max_ms: float = 150.0
  stall_target_min_mm: float = 30.0
  stall_feedback_max_mm: float = 2.0
  stall_target_min_deg: float = 10.0
  stall_feedback_max_deg: float = 1.0
  lag_search_ms: float = 300.0
  contact_penetration_mm: float = 2.0
  contact_max_ms: float = 25.0

  @classmethod
  def from_mapping(cls, values, location: str) -> "Thresholds":
    if not isinstance(values, dict) or values.keys() - asdict(cls()).keys():
      raise ValueError(f"Expected known quality threshold names in {location}")
    for name, value in values.items():
      if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a finite positive number")
    cfg = cls(**values)
    if (
      cfg.position_max_mm < cfg.position_p95_mm
      or cfg.orientation_max_deg < cfg.orientation_p95_deg
      or cfg.fallback_max_fraction > 1
      or cfg.saturation_fraction > 1
    ):
      raise ValueError(
        "Hard error limits must cover P95 limits and fractions must be <= 1"
      )
    return cfg


@dataclass(frozen=True)
class SpeedGroup:
  min_tcp_speed_m_s: float
  min_tcp_angular_speed_deg_s: float
  thresholds: Thresholds


@dataclass(frozen=True)
class QualityConfig:
  defaults: Thresholds
  speed_window_ms: int
  groups: dict[str, SpeedGroup]

  @classmethod
  def load(cls, path: Path) -> "QualityConfig":
    data = yaml.safe_load(path.read_text())
    if not isinstance(data, dict):
      raise ValueError(f"Expected a quality configuration mapping in {path}")
    keys = {"defaults", "speed_window_ms", "speed_groups"}
    if not data.keys() & keys:
      defaults = Thresholds.from_mapping(data, str(path))
      return cls(defaults, 60, {"fixed": SpeedGroup(0, 0, defaults)})
    unknown = data.keys() - keys
    if unknown:
      raise ValueError(f"Unknown quality configuration keys in {path}: {unknown}")
    defaults = Thresholds.from_mapping(data.get("defaults", {}), "defaults")
    window_ms = data.get("speed_window_ms", 60)
    target_ms = TARGET_NS // NS_PER_MS
    if type(window_ms) is not int or window_ms < target_ms or window_ms % target_ms:
      raise ValueError(f"speed_window_ms must be a positive multiple of {target_ms}")
    group_data = data.get("speed_groups", {"fixed": {}})
    if not isinstance(group_data, dict) or not group_data:
      raise ValueError("speed_groups must be a nonempty mapping")
    definitions = []
    for name, group in group_data.items():
      if not isinstance(name, str) or not name or not isinstance(group, dict):
        raise ValueError("Speed groups require names and mappings")
      if group.keys() - {
        "min_tcp_speed_m_s",
        "min_tcp_angular_speed_deg_s",
        "overrides",
      }:
        raise ValueError(f"Unknown configuration key in speed group {name}")
      lower = (
        group.get("min_tcp_speed_m_s", 0),
        group.get("min_tcp_angular_speed_deg_s", 0),
      )
      if any(
        type(value) not in (int, float) or not math.isfinite(value) for value in lower
      ):
        raise ValueError(f"Speed minima in {name} must be finite numbers")
      overrides = group.get("overrides", {})
      if not isinstance(overrides, dict):
        raise ValueError(f"Expected threshold overrides in speed group {name}")
      thresholds = Thresholds.from_mapping(asdict(defaults) | overrides, name)
      definitions.append((lower, name, thresholds))
    groups = {}
    previous = None
    for lower, name, thresholds in sorted(definitions, key=lambda entry: entry[0]):
      if previous is None:
        if lower != (0, 0):
          raise ValueError("The slowest speed group must start at zero for both speeds")
      elif lower == previous or any(
        minimum <= 0 or minimum < old
        for minimum, old in zip(lower, previous, strict=True)
      ):
        raise ValueError("Faster speed groups need increasing, positive speed minima")
      groups[name] = SpeedGroup(*lower, thresholds)
      previous = lower
    return cls(defaults, window_ms, groups)

  def select(self, linear: float, angular: float) -> str:
    for name, group in reversed(self.groups.items()):
      if (
        linear >= group.min_tcp_speed_m_s
        or angular >= group.min_tcp_angular_speed_deg_s
      ):
        return name
    return next(iter(self.groups))


def read_joint_limits(controller: Path, scene: Path, axes: tuple[str, ...]):
  params = yaml.safe_load(controller.read_text())["/**"]["ros__parameters"]
  mpc = params["trajectory_mpc"]
  timing = mpc["common"]["timing"] | mpc["teleop"].get("timing", {})
  fallback_timeout_ns = round(
    mpc["teleop"].get("body_state_timeout_sec", mpc["common"]["body_state_timeout_sec"])
    * 1e9
  )
  if not np.allclose(
    [timing["control_period_sec"], timing["input_period_sec"]],
    [CONTROL_NS / 1e9, TARGET_NS / 1e9],
    rtol=0,
    atol=1e-9,
  ):
    raise ValueError(
      "The controller configuration must use 5 ms control and 20 ms targets"
    )
  joint_config = mpc["common"]["joints"]
  overrides = mpc["teleop"].get("joints", {})
  limits = [joint_config[name] | overrides.get(name, {}) for name in axes]
  velocity = np.array([item["max_velocity"] for item in limits])
  acceleration = np.array([item["max_acceleration"] for item in limits])
  ranges = {
    joint.attrib["name"]: np.array(joint.attrib["range"].split(), dtype=float)
    for joint in ET.parse(scene).iter("joint")
    if "name" in joint.attrib and "range" in joint.attrib
  }
  lower, upper = np.stack([ranges[name] for name in axes]).T
  if not np.isfinite([lower, upper, velocity, acceleration]).all() or (
    (velocity <= 0).any() or (acceleration <= 0).any() or (lower >= upper).any()
  ):
    raise ValueError(
      "Joint limits must be finite with positive speed and acceleration limits"
    )
  return lower, upper, velocity, acceleration, fallback_timeout_ns


def angle_deg(left: np.ndarray, right: np.ndarray) -> np.ndarray:
  a = left.astype(np.float64)
  b = right.astype(np.float64)
  dot = np.sum(a * b, axis=-1) / (
    np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
  )
  return np.rad2deg(2 * np.arccos(np.clip(np.abs(dot), 0.0, 1.0)))


def position_mm(left: np.ndarray, right: np.ndarray) -> np.ndarray:
  delta = np.subtract(left[..., :3], right[..., :3], dtype=np.float64)
  return np.linalg.norm(delta, axis=-1) * 1000


def invalid_pose(poses: np.ndarray) -> np.ndarray:
  norms = np.linalg.norm(poses[..., 3:].astype(np.float64), axis=-1)
  return ~np.isfinite(poses).all(axis=-1) | (np.abs(norms - 1) > 1e-4)


def target_speed(goals: np.ndarray, window_ms: int) -> dict[str, Any] | None:
  """Peak mean TCP speed per hand on the original 50 Hz target clock."""
  if len(goals) < 2 or invalid_pose(goals).any():
    return None
  target_ms = TARGET_NS // NS_PER_MS
  frames = min(window_ms // target_ms, len(goals) - 1)
  distances = position_mm(goals[1:], goals[:-1]) / 1000
  angles = angle_deg(goals[1:, :, 3:], goals[:-1, :, 3:])
  cumulative = np.vstack(
    (np.zeros(4), np.cumsum(np.column_stack((distances, angles)), axis=0))
  )
  elapsed_s = frames * TARGET_NS / 1e9
  peaks = (cumulative[frames:] - cumulative[:-frames]).max(axis=0) / elapsed_s
  if not np.isfinite(peaks).all():
    return None
  return {
    "window_ms": frames * target_ms,
    "peak_linear_m_s_left_right": peaks[:2].tolist(),
    "peak_angular_deg_s_left_right": peaks[2:].tolist(),
  }


def longest_run(mask: np.ndarray) -> tuple[int, int]:
  breaks = np.flatnonzero(np.diff(np.r_[False, mask, False]))
  if len(breaks) == 0:
    return 0, 0
  starts = breaks[::2]
  lengths = breaks[1::2] - starts
  i = int(np.argmax(lengths))
  return int(starts[i]), int(lengths[i])


def add_first_issue(
  issues: list[dict[str, Any]],
  code: str,
  bad: np.ndarray,
  stamps: np.ndarray,
  *,
  names: tuple[str, ...] = (),
  values: np.ndarray | None = None,
  limits: np.ndarray | float | None = None,
  **details: Any,
) -> None:
  if not bad.any():
    return
  index = np.unravel_index(int(np.argmax(bad)), bad.shape)
  issue = {
    "code": code,
    "stamp_ns": int(stamps[index[0]]),
    "clock": "decision",
    **details,
  }
  if names:
    issue["channel"] = names[index[1]]
  if values is not None:
    value = float(values[index])
    issue["value"] = value if math.isfinite(value) else None
  if limits is not None:
    issue["limit"] = float(np.broadcast_to(limits, bad.shape)[index])
  issues.append(issue)


def check_shape(
  data: dict[str, Any],
  name: str,
  shape: tuple[int, ...],
  dtype: torch.dtype | tuple[torch.dtype, ...] = (torch.float32, torch.float64),
) -> None:
  tensor = data.get(name)
  allowed = dtype if isinstance(dtype, tuple) else (dtype,)
  if (
    not isinstance(tensor, torch.Tensor)
    or tuple(tensor.shape) != shape
    or tensor.dtype not in allowed
  ):
    raise ValueError(f"Invalid or missing tensor {name}; expected shape {shape}")


class Collection:
  def __init__(self, directory: Path):
    self.samples = s = torch.load(
      directory / "teacher_samples.pt", map_location="cpu", mmap=True, weights_only=True
    )
    self.trace = t = torch.load(
      directory / "teacher_trace.pt", map_location="cpu", mmap=True, weights_only=True
    )
    self.ids = ids = list(s["trajectory_ids"])
    train = list(s["train_ids"])
    validation = list(s["validation_ids"])
    if not ids or ids != list(t["trajectory_ids"]) or ids != train + validation:
      raise ValueError(
        "Samples, trace and training/validation IDs must be in the same order"
      )
    if len(set(ids)) != len(ids) or any(type(i) is not int or i < 0 for i in ids):
      raise ValueError("Expected unique nonnegative integer trajectory IDs")
    self.axes = axes = tuple(t["acceleration_joint_names"])
    self.body_names = body = tuple(t["body_joint_names"])
    labels = tuple(s["joint_names"])
    if (
      len(set(axes)) != 17
      or len(set(body)) != 19
      or set(axes) - set(body)
      or set(labels) != set(axes) - {"Waist3_Joint"}
      or len(labels) != 16
      or tuple(s["acceleration_joint_names"]) != axes
      or tuple(s["body_joint_names"]) != body
      or tuple(s["body_cmd_fields"]) != ("position", "velocity", "effort")
      or tuple(s["target_pose_groups"]) != (*HANDS, "head")
      or tuple(s["target_pose_fields"]) != ("x", "y", "z", "qx", "qy", "qz", "qw")
      or s["reference_frame"] != "base_link"
    ):
      raise ValueError("Collection must use the MZ2603 joint and base_link pose schema")
    if s["sample_rate_hz"] != 200 or s["record_advance_ns"] != RECORD_ADVANCE_NS:
      raise ValueError("Collection must use 200 Hz samples and 80 ms pairing")
    self.label_axes = [axes.index(name) for name in labels]
    self.label_body = [body.index(name) for name in labels]
    self.mpc_body = [body.index(name) for name in axes]
    obs = s.get("obs")
    if not isinstance(obs, torch.Tensor) or obs.ndim != 3:
      raise ValueError("Expected obs with trajectory, time and feature axes")
    steps = obs.shape[1]
    self.ik_offset_ns = int(s["ik_offset_ns"])
    drain_ns = max(RECORD_ADVANCE_NS, s["playback_delay_ns"] + self.ik_offset_ns)
    if steps < 1 or drain_ns % CONTROL_NS:
      raise ValueError("Collection has an invalid sample count or control period")
    raw_steps = steps + drain_ns // CONTROL_NS
    self.raw_clock = np.arange(raw_steps, dtype=np.int64) * CONTROL_NS
    self.sample_clock = self.raw_clock[:steps]
    offset = RECORD_ADVANCE_NS // CONTROL_NS
    self.paired_rows = slice(offset, offset + steps)
    self.source_clock = self.raw_clock[self.paired_rows]
    target_ticks = TARGET_NS // CONTROL_NS
    target_count = (steps + target_ticks - 1) // target_ticks + 1
    self.target_rows = np.arange(target_count) * target_ticks
    self.target_clock = self.raw_clock[self.target_rows]
    self.held_rows = np.arange(steps) // target_ticks * target_ticks
    self.target_starts = self.target_rows[self.target_rows < steps]
    self.ik_available = all(name in t for name in IK_FIELDS)
    n = len(ids)
    for name, suffix in (
      ("obs", (233,)),
      ("target_pose", (3, 7)),
      ("a", (17,)),
      ("acceleration", (16,)),
      ("body_state", (59,)),
      ("body_cmd", (19, 3)),
    ):
      check_shape(s, name, (n, steps, *suffix))
    check_shape(s, "valid", (n, steps, 16), torch.bool)
    check_shape(s, "status", (n, steps, 17), INTEGER_CODES)
    check_shape(s, "mpc_pose_reference_stamp_ns", (n, steps), torch.int64)
    if "command_valid" in s:
      check_shape(s, "command_valid", (n, steps), torch.bool)
    for name in SAMPLE_CLOCKS:
      check_shape(s, name, (steps,), torch.int64)
    for name in (
      "decision_stamp_ns",
      "target_stamp_ns",
      "aligned_pose_time_ns",
      "ik_stamp_ns",
    ):
      check_shape(t, name, (n, raw_steps), torch.int64)
    for name in ("ik_admitted", "command_valid"):
      check_shape(t, name, (n, raw_steps), torch.bool)
    check_shape(t, "ik_result", (n, raw_steps), INTEGER_CODES)
    check_shape(t, "status", (n, raw_steps, 17), INTEGER_CODES)
    check_shape(t, "feedback_stamp_ns", (n, raw_steps, 17), torch.int64)
    for name, suffix in (
      ("acceleration", (17,)),
      ("body_state", (59,)),
      ("body_cmd", (19, 3)),
    ):
      check_shape(t, name, (n, raw_steps, *suffix))
    for name, suffix in zip(IK_FIELDS, ((2, 7), (17,), (2,), (2, 2)), strict=True):
      if name in t:
        check_shape(t, name, (n, target_count, *suffix))
    self.common_issues: list[dict[str, Any]] = []
    for name, expected in zip(
      SAMPLE_CLOCKS,
      (self.sample_clock, self.sample_clock[self.held_rows], self.source_clock),
      strict=True,
    ):
      add_first_issue(
        self.common_issues,
        "sample_clock",
        s[name].numpy() != expected,
        self.sample_clock,
        field=name,
        clock="sample",
      )
    self.target_send = np.full(raw_steps, -1, dtype=np.int64)
    self.target_send[self.target_rows] = self.target_clock

  def row(self, row: int):
    return tuple(
      {
        key: value[row].numpy()
        for key, value in payload.items()
        if isinstance(value, torch.Tensor)
        and value.ndim > 1
        and value.shape[0] == len(self.ids)
      }
      for payload in (self.samples, self.trace)
    )


def check_integrity(collection: Collection, sample, raw, issues) -> bool:
  for key, expected in (
    ("decision_stamp_ns", collection.raw_clock),
    ("target_stamp_ns", collection.target_send),
  ):
    add_first_issue(
      issues, "raw_clock", raw[key] != expected, collection.raw_clock, field=key
    )
  paired = collection.paired_rows
  for key, raw_key in (
    ("a", "acceleration"),
    ("body_state", "body_state"),
    ("body_cmd", "body_cmd"),
    ("status", "status"),
    ("command_valid", "command_valid"),
    ("mpc_pose_reference_stamp_ns", "aligned_pose_time_ns"),
  ):
    if key in sample:
      add_first_issue(
        issues,
        "paired_signal_mismatch",
        sample[key] != raw[raw_key][paired],
        collection.source_clock,
        field=key,
      )
  goals = sample["target_pose"]
  obs = sample["obs"]
  add_first_issue(
    issues,
    "target_pose_mismatch",
    (goals != goals[collection.held_rows]).any(axis=(1, 2))
    | (obs[:, :21] != goals.reshape(-1, 21)).any(axis=1),
    collection.sample_clock,
    clock="sample",
  )
  body = raw["body_state"]
  label_body = np.array(collection.label_body)
  state = np.concatenate(
    (body[:, label_body], body[:, 19 + label_body], body[:, 38:]), axis=1
  )
  rows = np.arange(paired.start, paired.stop)[:, None] + np.arange(-3, 1)
  add_first_issue(
    issues,
    "observation_history_mismatch",
    obs[:, 21:] != state[rows].reshape(-1, 212),
    collection.source_clock,
  )
  labels = sample["a"][:, collection.label_axes].astype(np.float32)
  add_first_issue(
    issues,
    "invalid_training_label",
    (sample["acceleration"] != labels) | ~sample["valid"],
    collection.source_clock,
  )
  for key in ("acceleration", "body_state", "body_cmd"):
    add_first_issue(
      issues,
      "nonfinite_signal",
      ~np.isfinite(raw[key]),
      collection.raw_clock,
      field=key,
    )
  add_first_issue(
    issues,
    "invalid_command",
    ~raw["command_valid"],
    collection.raw_clock,
  )
  add_first_issue(
    issues,
    "invalid_mpc_status",
    (raw["status"] < 1) | (raw["status"] > 4),
    collection.raw_clock,
    names=collection.axes,
    values=raw["status"],
  )
  measured = sample["body_state"][:, 38:].reshape(-1, 3, 7)
  poses_ok = True
  for field, poses, stamps in (
    ("target_pose", goals, collection.sample_clock),
    ("body_state", measured, collection.source_clock),
  ):
    bad = invalid_pose(poses)
    add_first_issue(
      issues, "invalid_pose", bad, stamps, field=field, names=(*HANDS, "head")
    )
    poses_ok = poses_ok and not bad.any()
  return poses_ok


def check_ik(collection: Collection, sample, raw, velocity, cfg: Thresholds, issues):
  targets = collection.target_rows
  clock = collection.target_clock
  unexpected = (collection.target_send < 0) & (
    (raw["ik_result"] != 0) | raw["ik_admitted"]
  )
  add_first_issue(issues, "unexpected_ik_event", unexpected, collection.raw_clock)
  result = raw["ik_result"][targets]
  solved = (result == 1) | (result == 2)
  admitted = raw["ik_admitted"][targets]
  add_first_issue(issues, "ik_failed", ~solved, clock, clock="target", values=result)
  add_first_issue(issues, "ik_not_admitted", solved & ~admitted, clock, clock="target")
  add_first_issue(
    issues,
    "ik_stamp_mismatch",
    solved & (raw["ik_stamp_ns"][targets] != clock + collection.ik_offset_ns),
    clock,
    clock="target",
  )
  if not collection.ik_available:
    return
  goals = raw["ik_target_pose"]
  observed = sample["target_pose"][collection.target_starts, :2]
  add_first_issue(
    issues,
    "ik_target_mismatch",
    goals[: len(observed)] != observed,
    clock[: len(observed)],
    clock="target",
  )
  bad_goal = invalid_pose(goals)
  add_first_issue(
    issues, "invalid_ik_target", bad_goal, clock, clock="target", names=HANDS
  )
  q = raw["ik_joint_position"]
  theta = raw["ik_elbow_angle"]
  residual = raw["ik_residual"]
  arm_axes = np.array([name.startswith(("Larm", "Rarm")) for name in collection.axes])
  finite_angles = np.isfinite(q[:, arm_axes]).all(axis=1) & np.isfinite(theta).all(
    axis=1
  )
  valid_residuals = (np.isfinite(residual) & (residual >= 0)).all(axis=(1, 2))
  add_first_issue(
    issues,
    "invalid_ik_diagnostics",
    solved & (~finite_angles | ~valid_residuals),
    clock,
    clock="target",
  )
  for column, name, scale, limit in (
    (0, "ik_position_residual_mm", 1000, cfg.ik_residual_mm),
    (1, "ik_orientation_residual_deg", 180 / np.pi, cfg.ik_residual_deg),
  ):
    values = residual[:, :, column] * scale
    add_first_issue(
      issues,
      name,
      solved[:, None] & (values > limit),
      clock,
      names=HANDS,
      values=values,
      limits=limit,
      clock="target",
    )
  if bad_goal.any():
    return
  usable = solved & admitted & finite_angles
  angles = np.where(usable[:, None], theta, 0)
  elbow_delta = np.abs((np.diff(angles, axis=0) + np.pi) % (2 * np.pi) - np.pi)
  goal_dp = position_mm(goals[1:], goals[:-1])
  goal_da = angle_deg(goals[1:, :, 3:], goals[:-1, :, 3:])
  smooth_goal = (goal_dp <= cfg.smooth_target_step_mm) & (
    goal_da <= cfg.smooth_target_step_deg
  )
  consecutive = usable[1:] & usable[:-1]
  for side, prefix in enumerate(("Larm", "Rarm")):
    axes = [i for i, name in enumerate(collection.axes) if name.startswith(prefix)]
    delta = np.abs(np.diff(np.where(usable[:, None], q[:, axes], 0), axis=0))
    step_limit = velocity[axes] * (TARGET_NS / 1e9) + cfg.ik_step_tolerance_rad
    elbow_jump = np.rad2deg(elbow_delta[:, side]) > cfg.ik_elbow_jump_deg
    jump_limit = np.where(
      elbow_jump[:, None], step_limit, np.maximum(step_limit, cfg.ik_jump_rad)
    )
    add_first_issue(
      issues,
      "ik_branch_jump",
      (delta > jump_limit) & (consecutive & smooth_goal[:, side])[:, None],
      clock[1:],
      names=tuple(collection.axes[i] for i in axes),
      values=delta,
      limits=jump_limit,
      clock="target",
      hand=HANDS[side],
    )
  waist = [collection.axes.index(name) for name in ("Waist1_Joint", "Waist2_Joint")]
  waist_q = q[:, waist]
  finite = np.isfinite(waist_q)
  delta = np.abs(np.diff(np.where(finite, waist_q, 0), axis=0))
  limit = velocity[waist] * (TARGET_NS / 1e9) + cfg.ik_step_tolerance_rad
  add_first_issue(
    issues,
    "ik_waist_jump",
    (delta > limit)
    & finite[1:]
    & finite[:-1]
    & (consecutive & smooth_goal.all(axis=1))[:, None],
    clock[1:],
    clock="target",
    names=tuple(collection.axes[i] for i in waist),
    values=delta,
    limits=limit,
  )


def check_control(collection: Collection, raw, limits, cfg: Thresholds, issues):
  lower, upper, velocity, acceleration, timeout_ns = limits
  clock = collection.raw_clock
  axes = collection.mpc_body
  q_cmd = raw["body_cmd"][:, axes, 0]
  dq_cmd = raw["body_cmd"][:, axes, 1]
  a = raw["acceleration"]
  q = raw["body_state"][:, axes]
  dq = raw["body_state"][:, [19 + i for i in axes]]
  for name, q_values in (("body_cmd", q_cmd), ("body_state", q)):
    outside = np.maximum(lower - q_values, q_values - upper)
    add_first_issue(
      issues,
      "joint_position_limit",
      outside > cfg.position_tolerance_rad,
      clock,
      field=name,
      names=collection.axes,
      values=outside,
      limits=cfg.position_tolerance_rad,
    )
  for name, signal, bound in (
    ("body_cmd_velocity", dq_cmd, velocity + cfg.velocity_tolerance_rad_s),
    ("body_state_velocity", dq, velocity + cfg.velocity_tolerance_rad_s),
    ("acceleration", a, acceleration + cfg.acceleration_tolerance_rad_s2),
  ):
    speed = np.abs(signal)
    add_first_issue(
      issues,
      "joint_rate_limit",
      speed > bound,
      clock,
      field=name,
      names=collection.axes,
      values=speed,
      limits=bound,
    )
  elapsed = clock[:, None] - raw["feedback_stamp_ns"]
  add_first_issue(
    issues,
    "feedback_timestamp",
    (elapsed < 0) | (elapsed > timeout_ns),
    clock,
    names=collection.axes,
    values=elapsed,
    limits=float(timeout_ns),
  )
  paired = collection.paired_rows
  step_ms = CONTROL_NS / NS_PER_MS
  saturation = (np.abs(dq_cmd[paired]) >= cfg.saturation_fraction * velocity) | (
    np.abs(a[paired]) >= cfg.saturation_fraction * acceleration
  )
  for i, name in enumerate(collection.axes):
    start, count = longest_run(saturation[:, i])
    if count * step_ms >= cfg.saturation_max_ms:
      issues.append(
        {
          "code": "sustained_saturation",
          "channel": name,
          "stamp_ns": int(collection.source_clock[start]),
          "duration_ms": count * step_ms,
          "limit_ms": cfg.saturation_max_ms,
        }
      )
  status = raw["status"][paired]
  fallback = ((status == 3) | (status == 4)).any(axis=1)
  start, count = longest_run(fallback)
  fraction = float(fallback.mean())
  duration = count * step_ms
  if duration >= cfg.fallback_max_ms or fraction > cfg.fallback_max_fraction:
    issues.append(
      {
        "code": "mpc_fallback",
        "stamp_ns": int(collection.source_clock[start]),
        "duration_ms": duration,
        "fraction": fraction,
        "limit_ms": cfg.fallback_max_ms,
        "limit_fraction": cfg.fallback_max_fraction,
      }
    )
  return {
    "brake_ticks": int((status == 3).any(axis=1).sum()),
    "reused_ticks": int((status == 4).any(axis=1).sum()),
    "longest_fallback_ms": duration,
  }


def fitted_lag(collection: Collection, goal, raw_pose, cfg: Thresholds) -> float | None:
  max_steps = int(cfg.lag_search_ms * NS_PER_MS / CONTROL_NS)
  frames = collection.target_starts[
    collection.target_starts + max_steps < len(raw_pose)
  ]
  if len(frames) < 3:
    return None
  targets = goal[frames]
  use_position = position_mm(targets, targets[0]).max() >= 5
  if use_position:
    moving = position_mm(targets[1:], targets[:-1]) >= 0.1
  else:
    moving = angle_deg(targets[1:, 3:], targets[:-1, 3:]) >= 0.05
  frames = frames[1:][moving]
  if len(frames) < 3:
    return None
  targets = goal[frames]
  candidates = raw_pose[frames[None, :] + np.arange(max_steps + 1)[:, None]]
  errors = (
    position_mm(candidates, targets)
    if use_position
    else angle_deg(candidates[..., 3:], targets[:, 3:])
  )
  return float(np.argmin(np.square(errors).mean(axis=1)) * CONTROL_NS / NS_PER_MS)


def check_tracking(collection: Collection, sample, raw, hand_thresholds, issues):
  metrics = {}
  received = raw["body_state"][:, 38:].reshape(-1, 3, 7)
  measured = sample["body_state"][:, 38:].reshape(-1, 3, 7)
  step_ms = CONTROL_NS / NS_PER_MS
  for side, (hand, cfg) in enumerate(zip(HANDS, hand_thresholds, strict=True)):
    window = max(1, math.ceil(cfg.stall_window_ms / step_ms))
    goal = sample["target_pose"][:, side]
    state = measured[:, side]
    position = position_mm(goal, state)
    rotation = angle_deg(goal[:, 3:], state[:, 3:])
    stats = {}
    for name, values, limit, hard in (
      ("position_mm", position, cfg.position_p95_mm, cfg.position_max_mm),
      ("orientation_deg", rotation, cfg.orientation_p95_deg, cfg.orientation_max_deg),
    ):
      p95 = float(np.quantile(values, 0.95))
      maximum = float(values.max())
      exceeds = values > limit
      start, count = longest_run(exceeds)
      duration = count * step_ms
      stats[name] = {"p95": p95, "max": maximum, "over_limit_ms": duration}
      add_first_issue(
        issues,
        "tracking_hard_limit",
        values > hard,
        collection.source_clock,
        hand=hand,
        field=name,
        values=values,
        limits=hard,
      )
      if p95 > limit or duration >= cfg.tracking_over_limit_ms:
        if p95 > limit:
          start = int(np.argmax(exceeds))
        issues.append(
          {
            "code": "tracking_error",
            "hand": hand,
            "field": name,
            "stamp_ns": int(collection.source_clock[start]),
            "clock": "decision",
            "p95": p95,
            "duration_ms": duration,
            "limit": limit,
            "limit_duration_ms": cfg.tracking_over_limit_ms,
          }
        )
    stats["fitted_lag_ms"] = (
      fitted_lag(collection, goal, received[:, side], cfg)
      if not invalid_pose(received[:, side]).any()
      else None
    )
    if len(goal) > window:
      target_motion = position_mm(goal[window:], goal[:-window])
      motion = position_mm(state[window:], state[:-window])
      target_rot = angle_deg(goal[window:, 3:], goal[:-window, 3:])
      state_rot = angle_deg(state[window:, 3:], state[:-window, 3:])
      stalled = (
        (target_motion > cfg.stall_target_min_mm) & (motion < cfg.stall_feedback_max_mm)
      ) | (
        (target_rot > cfg.stall_target_min_deg)
        & (state_rot < cfg.stall_feedback_max_deg)
      )
      start, count = longest_run(stalled)
      if count * step_ms >= cfg.stall_max_ms:
        issues.append(
          {
            "code": "stalled_hand",
            "hand": hand,
            "duration_ms": count * step_ms,
            "stamp_ns": int(collection.source_clock[start + window]),
          }
        )
    metrics[hand] = stats
  return metrics


def check_contacts(events, clock: np.ndarray, cfg: Thresholds, issues):
  penetration: dict[tuple[str, ...], list[int]] = {}
  for event in sorted(events, key=lambda item: item["stamp_ns"]):
    pair = tuple(sorted(event["geom_pair"]))
    stamp = event["stamp_ns"]
    depth = float(event["penetration_m"])
    if (
      type(stamp) is not int
      or stamp < 0
      or stamp > clock[-1]
      or stamp % CONTROL_NS
      or len(pair) != 2
      or any(not isinstance(name, str) for name in pair)
      or not math.isfinite(depth)
      or depth < 0
      or type(event["forbidden"]) is not bool
    ):
      issues.append({"code": "invalid_contact_record"})
      continue
    if event["forbidden"] or depth * 1000 > cfg.contact_penetration_mm:
      issues.append(
        {
          "code": "self_contact",
          "stamp_ns": stamp,
          "geom_pair": pair,
          "penetration_mm": depth * 1000,
        }
      )
      return
    if depth > 0:
      penetration.setdefault(pair, []).append(stamp)
  for pair, stamps in penetration.items():
    clock = np.unique(stamps)
    runs = np.split(clock, np.flatnonzero(np.diff(clock) != CONTROL_NS) + 1)
    for run in runs:
      duration = len(run) * CONTROL_NS / NS_PER_MS
      if duration >= cfg.contact_max_ms:
        issues.append(
          {
            "code": "sustained_penetration",
            "stamp_ns": int(run[0]),
            "geom_pair": pair,
            "duration_ms": duration,
          }
        )
        return


def evaluate(
  collection: Collection, limits, settings: QualityConfig
) -> list[dict[str, Any]]:
  contact_events = collection.trace.get("self_contact_events")
  results = []
  for index, trajectory_id in enumerate(collection.ids):
    sample, raw = collection.row(index)
    goals = sample["target_pose"][collection.target_starts, :2]
    speed = target_speed(goals, settings.speed_window_ms)
    linear = speed["peak_linear_m_s_left_right"] if speed else (0, 0)
    angular = speed["peak_angular_deg_s_left_right"] if speed else (0, 0)
    group = settings.select(max(linear), max(angular))
    hand_groups = {
      hand: settings.select(v, w)
      for hand, v, w in zip(HANDS, linear, angular, strict=True)
    }
    cfg = settings.groups[group].thresholds
    issues = collection.common_issues.copy()
    poses_ok = check_integrity(collection, sample, raw, issues)
    check_ik(collection, sample, raw, limits[2], cfg, issues)
    control = check_control(collection, raw, limits, cfg, issues)
    tracking = (
      check_tracking(
        collection,
        sample,
        raw,
        [settings.groups[hand_groups[h]].thresholds for h in HANDS],
        issues,
      )
      if poses_ok
      else None
    )
    if contact_events is not None:
      check_contacts(
        [e for e in contact_events if e["trajectory_id"] == trajectory_id],
        collection.raw_clock,
        cfg,
        issues,
      )
    result = "accepted"
    if issues:
      result = "rejected"
    elif not collection.ik_available:
      result = "unverified"
    reasons = {
      event["target_stamp_ns"]: event["reason"][index]
      for event in collection.trace.get("ik_events", [])
    }
    for issue in issues:
      if issue["code"] in {"ik_failed", "ik_not_admitted"}:
        issue["reason"] = reasons.get(issue["stamp_ns"], "")
    results.append(
      {
        "trajectory_id": trajectory_id,
        "speed_group": group,
        "hand_speed_groups": hand_groups,
        "target_speed": speed,
        "result": result,
        "issues": issues,
        "tracking": tracking,
        "control": control,
      }
    )
  return results


def select_rows(data, collection: Collection, rows: list[int]):
  index = torch.tensor(rows, dtype=torch.long)
  accepted = {collection.ids[i] for i in rows}
  selected = dict(data)
  for name, value in data.items():
    if (
      name not in SAMPLE_CLOCKS
      and isinstance(value, torch.Tensor)
      and value.ndim
      and value.shape[0] == len(collection.ids)
    ):
      selected[name] = value.index_select(0, index)
  for name in ("trajectory_ids", "train_ids", "validation_ids"):
    if name in data:
      selected[name] = [i for i in data[name] if i in accepted]
  if "trajectory_names" in data:
    selected["trajectory_names"] = [data["trajectory_names"][i] for i in rows]
  if "ik_events" in data:
    selected["ik_events"] = [
      {**event, "reason": tuple(event["reason"][i] for i in rows)}
      for event in data["ik_events"]
    ]
  if "self_contact_events" in data:
    selected["self_contact_events"] = [
      event
      for event in data["self_contact_events"]
      if event["trajectory_id"] in accepted
    ]
  return selected


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
    "run_dir", type=Path, help="Directory containing the two teacher files"
  )
  parser.add_argument("--out-dir", type=Path, required=True)
  parser.add_argument(
    "--config",
    "--thresholds",
    type=Path,
    default=DEFAULT_CONFIG,
    help="Quality YAML with speed groups, or a legacy flat threshold YAML",
  )
  parser.add_argument("--controller-config", type=Path, default=CONTROLLER_CONFIG)
  parser.add_argument("--scene", type=Path, default=SCENE)
  parser.add_argument("--report-only", action="store_true")
  args = parser.parse_args()
  if args.out_dir.exists():
    parser.error("Choose a new output directory")
  try:
    settings = QualityConfig.load(args.config)
    collection = Collection(args.run_dir)
    limits = read_joint_limits(args.controller_config, args.scene, collection.axes)
    results = evaluate(collection, limits, settings)
  except (
    OSError,
    KeyError,
    TypeError,
    ValueError,
    ET.ParseError,
    pickle.UnpicklingError,
    yaml.YAMLError,
  ) as error:
    parser.error(str(error))
  rows = [i for i, result in enumerate(results) if result["result"] == "accepted"]
  counts = Counter(result["result"] for result in results)
  group_counts = Counter(
    (result["speed_group"], result["result"]) for result in results
  )
  outcomes = ("accepted", "rejected", "unverified")
  report = {
    "input": str(args.run_dir.resolve()),
    "controller_config": str(args.controller_config.resolve()),
    "scene": str(args.scene.resolve()),
    "quality_config": str(args.config.resolve()),
    "thresholds": asdict(settings.defaults),
    "speed_window_ms": settings.speed_window_ms,
    "speed_groups": {name: asdict(group) for name, group in settings.groups.items()},
    "ik_diagnostics_available": collection.ik_available,
    "missing_ik_diagnostics": [f for f in IK_FIELDS if f not in collection.trace],
    "contact_data_available": "self_contact_events" in collection.trace,
    "accepted_trajectory_ids": [collection.ids[i] for i in rows],
    "counts": {name: counts[name] for name in outcomes},
    "counts_by_speed_group": {
      group: {name: group_counts[group, name] for name in outcomes}
      for group in settings.groups
    },
    "trajectories": results,
  }
  args.out_dir.parent.mkdir(parents=True, exist_ok=True)
  with tempfile.TemporaryDirectory(dir=args.out_dir.parent, prefix=".quality-") as tmp:
    staging = Path(tmp)
    (staging / "quality.json").write_text(
      json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    if rows and not args.report_only:
      torch.save(
        select_rows(collection.samples, collection, rows),
        staging / "teacher_samples.pt",
      )
      torch.save(
        select_rows(collection.trace, collection, rows), staging / "teacher_trace.pt"
      )
    if args.out_dir.exists():
      parser.error("Choose a new output directory")
    staging.rename(args.out_dir)
  print(f"Accepted {len(rows)}/{len(results)}. Report: {args.out_dir / 'quality.json'}")


if __name__ == "__main__":
  main()
