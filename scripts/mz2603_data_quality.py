"""Validate causal v2 episode shards and write a non-copying dataset manifest."""

import argparse
import hashlib
import json
import math
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO / "configs/mz2603_data_quality.yaml"
CONTROLLER_CONFIG = (
  REPO / "controller-ik-source/controller/config/MZ2603_V1.1/controller.yaml"
)
SCENE = REPO / "src/mjlab/asset_zoo/robots/mz2603/xmls/scene.xml"
CONTROL_NS = 5_000_000
TARGET_NS = 20_000_000
PLAYBACK_NS = 80_000_000
HORIZON_NS = 60_000_000
NS_PER_MS = 1_000_000
HANDS = ("left_hand", "right_hand")
AXES = (
  "Waist1_Joint",
  "Waist2_Joint",
  *(f"Larm{i}_Joint" for i in range(1, 8)),
  *(f"Rarm{i}_Joint" for i in range(1, 8)),
)
BODY = (*AXES[:2], "Waist3_Joint", *AXES[2:], "Head1_Joint", "Head2_Joint")
BODY_INDEX = np.array([BODY.index(name) for name in AXES])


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


def validate_completed_targets(raw, poses, raw_valid, source, decision_rows, feedback):
  """Independently audit sparse hold runs against the actual pre-decision FK."""
  raw_hands = raw[:, :2]
  present = np.isfinite(raw_hands).all(axis=-1) & (
    np.linalg.norm(raw_hands[..., 3:], axis=-1) > 1e-8
  )
  if not np.array_equal(raw_valid, present) or source.shape != present.shape:
    raise ValueError("Target completion validity/source shape mismatch")
  if (
    not np.array_equal(source == 1, present)
    or not np.array_equal(raw_hands[present], poses[:, :2][present])
    or not np.array_equal(raw[:, 2], poses[:, 2], equal_nan=True)
  ):
    raise ValueError("Target completion changed an original valid target or waist")
  fk = feedback[:, 38:52].reshape(-1, 2, 7)
  for side in range(2):
    missing = ~present[:, side]
    starts = np.flatnonzero(missing & ~np.r_[False, missing[:-1]])
    ends = np.flatnonzero(missing & ~np.r_[missing[1:], False]) + 1
    for start, end in zip(starts, ends, strict=True):
      anchor, kind = None, 0
      for k in range(start, end):
        if anchor is None:
          candidate = fk[decision_rows[k], side]
          if np.isfinite(candidate).all() and np.linalg.norm(candidate[3:]) > 1e-8:
            anchor, kind = candidate, 2
          elif start:
            anchor, kind = raw[start - 1, side], 3
        if present[k, 1 - side] and anchor is not None:
          if source[k, side] != kind or not np.array_equal(poses[k, side], anchor):
            raise ValueError("Held target does not match the causal frozen anchor")
        elif source[k, side] != 0 or not np.isnan(poses[k, side]).all():
          raise ValueError("Absent hand incorrectly supplied as a motion target")


def target_speed(
  goals: np.ndarray, stamps: np.ndarray, window_ms: int
) -> dict[str, Any] | None:
  """Peak mean TCP speed per hand on the original 50 Hz target clock."""
  if len(goals) < 2:
    return None
  target_ms = TARGET_NS // NS_PER_MS
  frames = min(window_ms // target_ms, len(goals) - 1)
  valid = ~invalid_pose(goals)
  adjacent = valid[1:] & valid[:-1]
  counts = np.vstack((np.zeros(2, dtype=int), np.cumsum(adjacent, axis=0)))
  complete = counts[frames:] - counts[:-frames] == frames
  if not complete.any():
    return None
  distances = position_mm(goals[1:], goals[:-1]) / 1000
  angles = angle_deg(goals[1:, :, 3:], goals[:-1, :, 3:])
  increments = np.column_stack(
    (np.where(adjacent, distances, 0.0), np.where(adjacent, angles, 0.0))
  )
  cumulative = np.vstack((np.zeros(4), np.cumsum(increments, axis=0)))
  elapsed_s = (stamps[frames:] - stamps[:-frames]) / 1e9
  rates = (cumulative[frames:] - cumulative[:-frames]) / elapsed_s[:, None]
  peaks = np.where(np.tile(complete, (1, 2)), rates, 0.0).max(axis=0)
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


def sustained(issues, code, mask, clock, duration_ms, **details):
  start, count = longest_run(mask)
  if count * CONTROL_NS / NS_PER_MS >= duration_ms:
    issues.append(
      {
        "code": code,
        "stamp_ns": int(clock[start]),
        "duration_ms": count * CONTROL_NS / NS_PER_MS,
        **details,
      }
    )


def validate_shard(
  raw,
  targets,
  clock,
  previous,
  hard,
  last_admitted,
  *,
  student_limits=None,
  student_start_tick=0,
  teacher_recovery_ticks=None,
):
  """Check clocks and the executed command receipt, not shifted training rows."""
  stamps, available = targets["stamp_ns"], targets["available_ns"]
  count = np.searchsorted(available, clock, side="right")
  old_count = np.r_[0 if previous is None else previous["preview_end"][-1], count[:-1]]
  event = np.where(count > old_count, count - 1, -1)
  begin = np.zeros_like(count)
  if np.all(np.diff(stamps) > 0):
    begin = np.maximum(
      0,
      np.minimum(np.searchsorted(stamps, clock - PLAYBACK_NS, side="right"), count) - 2,
    )
  for key, expected in (
    ("decision_ns", clock),
    ("preview_end", count),
    ("preview_begin", begin),
    ("target_event_id", event),
    (
      "reference_time_ns",
      np.broadcast_to((clock - PLAYBACK_NS)[:, None], (len(clock), 16)),
    ),
    ("feedback_stamp_ns", np.broadcast_to(clock[:, None], (len(clock), 16))),
  ):
    if raw[key].shape != expected.shape:
      raise ValueError(f"Unexpected shape for {key}")
    add_first_issue(
      hard, "clock_or_preview_mismatch", raw[key] != expected, clock, field=key
    )
  expected_seq = np.arange(
    1 if previous is None else previous["sequence"][-1] + 1,
    (1 if previous is None else previous["sequence"][-1] + 1) + len(clock),
  )
  add_first_issue(hard, "sequence_mismatch", raw["sequence"] != expected_seq, clock)
  status = raw["status"]
  tracking = status == 1
  applied = raw["applied_acceleration"]
  cmd = raw["body_cmd"]
  for key in (
    "body_state",
    "body_state_next",
    "body_cmd",
    "teacher_body_cmd",
    "position_start",
    "velocity_start",
    "previous_acceleration",
    "acceleration",
    "applied_acceleration",
    "selected_acceleration",
    "contact_penetration_mm",
  ):
    add_first_issue(hard, "nonfinite", ~np.isfinite(raw[key]), clock, field=key)
  add_first_issue(hard, "invalid_command", ~raw["command_valid"], clock)
  add_first_issue(
    hard, "invalid_status", ~np.isin(status, (1, 2, 3, 4)), clock, names=AXES
  )
  add_first_issue(hard, "invalid_label_mask", raw["label_valid"] != tracking, clock)
  h = raw["integration_period_ns"] / 1e9
  start_v = raw["velocity_start"]
  integrated = tracking | (status == 3)
  if student_limits is not None:
    student = (clock >= student_start_tick * CONTROL_NS)[:, None]
    if teacher_recovery_ticks is not None:
      begin, end = teacher_recovery_ticks
      teacher_recovery = (clock >= begin * CONTROL_NS) & (clock < end * CONTROL_NS)
      student &= ~teacher_recovery[:, None]
    warm = ~student
    mode = raw["student_mode"]
    add_first_issue(
      hard,
      "invalid_execution_actor",
      raw["execution_actor"] != np.where(student[:, 0], "student", "teacher"),
      clock,
    )
    add_first_issue(
      hard,
      "invalid_student_mode",
      ~np.isin(mode, ("hold", "tracking", "braking")),
      clock,
    )
    add_first_issue(
      hard,
      "nonfinite_student_prediction",
      ~np.isfinite(raw["student_acceleration"]),
      clock,
    )
    for key in (
      "position_start",
      "velocity_start",
      "previous_acceleration",
      "integration_start_ns",
    ):
      add_first_issue(
        hard,
        "teacher_not_at_visited_state",
        raw["teacher_" + key] != raw[key],
        clock,
        field=key,
      )
    add_first_issue(
      hard,
      "wrong_student_period",
      student & (raw["integration_period_ns"] != CONTROL_NS),
      clock,
    )
    add_first_issue(
      hard,
      "wrong_student_epoch",
      student & (raw["integration_start_ns"] != (clock - PLAYBACK_NS)[:, None]),
      clock,
    )
    dt = CONTROL_NS / 1e9
    requested = np.where(
      (mode == "tracking")[:, None],
      raw["student_acceleration"],
      np.where((mode == "braking")[:, None], -start_v / dt, 0.0),
    )
    requested = np.where(student, requested, raw["acceleration"])
    add_first_issue(
      hard,
      "warmup_command_mismatch",
      warm[..., None] & ~np.isclose(raw["teacher_body_cmd"], cmd, atol=1e-8, rtol=1e-9),
      clock,
      names=AXES,
    )
    add_first_issue(
      hard,
      "warmup_action_mismatch",
      warm & ~np.isclose(raw["acceleration"], applied, atol=1e-10, rtol=0),
      clock,
      names=AXES,
    )
    add_first_issue(
      hard,
      "student_selection_mismatch",
      ~np.isclose(requested, raw["selected_acceleration"], atol=1e-9, rtol=0),
      clock,
      names=AXES,
    )
    start_v = np.where(student & (mode == "hold")[:, None], 0.0, start_v)
    velocity, acceleration = student_limits
    candidate = raw["acceleration"]
    teacher_h = raw["teacher_integration_period_ns"] / 1e9
    teacher_v = raw["teacher_velocity_start"]
    candidate_q = (
      raw["teacher_position_start"]
      + teacher_h * teacher_v
      + 0.5 * candidate * teacher_h**2
    )
    candidate_v = teacher_v + candidate * teacher_h
    teacher_integrated = tracking | (status == 3)
    add_first_issue(
      hard,
      "invalid_teacher_candidate",
      teacher_integrated
      & (
        (teacher_h <= 0)
        | (np.abs(candidate) > acceleration + 1e-7)
        | ~np.isclose(raw["teacher_body_cmd"][..., 0], candidate_q, atol=1e-10, rtol=0)
        | ~np.isclose(raw["teacher_body_cmd"][..., 1], candidate_v, atol=1e-10, rtol=0)
      ),
      clock,
      names=AXES,
    )
    expected_a = np.clip(
      requested,
      np.maximum(-acceleration, (-velocity - start_v) / dt),
      np.minimum(acceleration, (velocity - start_v) / dt),
    )
    add_first_issue(
      hard,
      "student_applied_mismatch",
      student & ~np.isclose(expected_a, applied, atol=1e-9, rtol=0),
      clock,
      names=AXES,
    )
    integrated = student | teacher_integrated
  q = raw["position_start"] + h * start_v + 0.5 * applied * h**2
  v = start_v + applied * h
  add_first_issue(
    hard,
    "integration_mismatch",
    integrated
    & (
      (raw["integration_period_ns"] <= 0)
      | (
        raw["integration_start_ns"] + raw["integration_period_ns"]
        != raw["integration_end_ns"]
      )
      | ~np.isclose(q, cmd[..., 0], atol=1e-10, rtol=0)
      | ~np.isclose(v, cmd[..., 1], atol=1e-10, rtol=0)
    ),
    clock,
    names=AXES,
  )
  if student_limits is None:
    # This is teacher-only production: the original streaming command is the oracle.
    add_first_issue(
      hard,
      "teacher_executor_mismatch",
      ~np.isclose(raw["teacher_body_cmd"], cmd, atol=1e-8, rtol=1e-9),
      clock,
      names=AXES,
    )
    add_first_issue(
      hard,
      "teacher_action_mismatch",
      ~np.isclose(raw["acceleration"], applied, atol=1e-10, rtol=0),
      clock,
      names=AXES,
    )
    add_first_issue(
      hard,
      "unexpected_selected_action",
      raw["selected_acceleration"] != raw["acceleration"],
      clock,
      names=AXES,
    )

  continuity = tracking if student_limits is None else integrated
  for key, end in (
    ("position_start", cmd[..., 0]),
    ("velocity_start", cmd[..., 1]),
    ("previous_acceleration", applied),
  ):
    if previous is None:
      start, before, ticks, mask = raw[key][1:], end[:-1], clock[1:], continuity[1:]
    else:
      if key == "position_start":
        last = previous["body_cmd"][-1, :, 0]
      elif key == "velocity_start":
        last = previous["body_cmd"][-1, :, 1]
      else:
        last = previous["applied_acceleration"][-1]
      start, before, ticks, mask = (
        raw[key],
        np.vstack((last, end[:-1])),
        clock,
        continuity,
      )
    add_first_issue(
      hard,
      "execution_state_discontinuity",
      mask & ~np.isclose(start, before, atol=1e-10, rtol=0),
      ticks,
      names=AXES,
      field=key,
    )

  counts = raw["reference_count"]
  grid = raw["reference_stamp_ns"]
  nodes = np.arange(grid.shape[-1]) < counts[..., None]
  add_first_issue(
    hard,
    "reference_count",
    (counts < 0) | (counts > 13) | (tracking & (counts < 2)),
    clock,
    names=AXES,
  )
  bad = nodes & (
    ~np.isfinite(raw["reference_position"])
    | ~np.isfinite(raw["reference_velocity"])
    | (grid > clock[:, None, None] - PLAYBACK_NS + HORIZON_NS)
  )
  add_first_issue(hard, "reference_grid", bad, clock, names=AXES)
  add_first_issue(
    hard,
    "reference_future_information",
    nodes & (grid > last_admitted[..., None]),
    clock,
    names=AXES,
  )
  add_first_issue(
    hard,
    "reference_grid_start",
    (counts > 0) & (grid[..., 0] != raw["integration_start_ns"]),
    clock,
    names=AXES,
  )
  add_first_issue(
    hard,
    "reference_grid_cadence",
    nodes[..., 1:]
    & ((grid[..., 1:] - raw["reference_time_ns"][..., None]) % CONTROL_NS != 0),
    clock,
    names=AXES,
  )
  add_first_issue(
    hard,
    "reference_grid_order",
    nodes[..., 1:] & (np.diff(grid, axis=-1) <= 0),
    clock,
    names=AXES,
  )
  add_first_issue(
    hard,
    "roll_not_locked",
    np.abs(raw["body_state"][:, BODY.index("Waist3_Joint")]) > 1e-4,
    clock,
  )
  if previous is not None:
    if not np.array_equal(previous["body_state_next"][-1], raw["body_state"][0]):
      hard.append({"code": "physical_shard_discontinuity", "stamp_ns": int(clock[0])})
  add_first_issue(
    hard,
    "physical_state_discontinuity",
    raw["body_state_next"][:-1] != raw["body_state"][1:],
    clock[:-1],
  )


def fitted_lag(stamps, poses, clock, state, cfg):
  # Diagnostic only: never changes input or label clocks.
  max_steps = int(cfg.lag_search_ms * NS_PER_MS / CONTROL_NS)
  rows = np.searchsorted(clock, stamps, side="left")
  use = (stamps >= clock[0]) & (rows + max_steps < len(clock))
  rows, goals = rows[use], poses[use]
  if len(rows) < 3:
    return None
  position = position_mm(goals, goals[0]).max() >= 5
  if not position and angle_deg(goals[:, 3:], goals[0, 3:]).max() < 0.5:
    return None
  scores = []
  for step in range(max_steps + 1):
    candidate = state[rows + step]
    err = (
      position_mm(candidate, goals)
      if position
      else angle_deg(candidate[:, 3:], goals[:, 3:])
    )
    scores.append(np.square(err).mean())
  return float(np.argmin(scores) * CONTROL_NS / NS_PER_MS)


def evaluate_episode(directory, limits, settings, controller_hash, scene_hash):
  meta = json.loads((directory / "meta.json").read_text())
  hard, difficult = [], []
  data_source = meta.get("data_source", "bc")
  if data_source not in ("bc", "dagger"):
    raise ValueError("Unknown data source")
  dagger = data_source == "dagger"
  result = {
    "episode": directory.name,
    "data_source": data_source,
    "source": meta.get("source"),
    "hard_issues": hard,
    "difficult_issues": difficult,
  }
  partial = dagger and meta.get("result") == "partial"
  if dagger:
    start = meta.get("student_start_tick", 0)
    stop = meta.get("student_stop_tick", meta["expected_ticks"])
    if not (0 <= start < stop == meta["expected_ticks"]) or (
      partial and not (meta.get("error") and start < meta["ticks"] < stop)
    ):
      hard.append({"code": "invalid_takeover_or_partial_bounds"})
    recovery = meta.get("teacher_recovery_ticks")
    learning = meta.get("supervision_start_tick", start)
    if recovery is not None and not (
      start <= learning < recovery[0] < recovery[1] < meta["ticks"]
    ):
      hard.append({"code": "invalid_recovery_bounds"})
  if partial:
    difficult.append({"code": "retained_causal_prefix", "reason": meta.get("error")})
  if meta.get("result") != "complete" and not partial:
    hard.append({"code": "collection_failed", "reason": meta.get("error")})
    return {**result, "result": "invalid"}
  if (
    meta["schema_version"] != 2
    or tuple(meta["joint_names"]) != AXES
    or tuple(meta["body_joint_names"]) != BODY
    or tuple(meta["target_pose_groups"]) != (*HANDS, "waist")
    or meta["reference_frame"] != "base_link"
    or not meta["roll_locked"]
    or [
      meta["control_ns"],
      meta["target_ns"],
      meta["playback_ns"],
      meta["horizon_ns"],
      meta["ik_offset_ns"],
    ]
    != [CONTROL_NS, TARGET_NS, PLAYBACK_NS, HORIZON_NS, 0]
    or meta["provenance"]["controller_config"] != controller_hash
    or meta["provenance"]["scene"] != scene_hash
  ):
    raise ValueError("Episode does not match the locked controller/schema")
  with np.load(directory / "targets.npz", allow_pickle=False) as data:
    targets = {key: data[key] for key in ("stamp_ns", "available_ns", "poses")}
    completion = meta.get("target_completion")
    if completion is not None:
      if completion != "fk_anchor_hold_v1":
        raise ValueError("Unrecognized target completion version")
      targets.update(
        {
          key: data[key]
          for key in ("effective_poses", "raw_valid", "completion_source")
        }
      )
  stamps, available, poses = (targets[k] for k in ("stamp_ns", "available_ns", "poses"))
  raw_poses = poses
  if completion:
    poses = targets["effective_poses"]
  if (
    len(stamps) < 1
    or np.any(np.diff(available) < 0)
    or np.any(available < stamps)
    or available[0] != 0
    or poses.shape != (len(stamps), 3, 7)
  ):
    raise ValueError("Invalid target event clock or shape")
  with np.load(directory / "ik_events.npz", allow_pickle=False) as events:
    ik = {key: events[key] for key in events.files}
  if meta["ik_events"] != len(stamps) or not np.array_equal(
    ik["event_id"], np.arange(len(stamps))
  ):
    raise ValueError("Expected one IK result per arrived target event")
  event_clock = (available + CONTROL_NS - 1) // CONTROL_NS * CONTROL_NS
  add_first_issue(hard, "ik_event_clock", ik["decision_ns"] != event_clock, event_clock)
  add_first_issue(hard, "ik_stamp_mismatch", ik["stamp_ns"] != stamps, event_clock)
  add_first_issue(
    hard, "invalid_ik_status", ~np.isin(ik["result"], (1, 2, 3)), event_clock
  )
  solved = np.isin(ik["result"], (1, 2))
  admitted = ik["admitted"]
  add_first_issue(hard, "failed_ik_admitted", admitted & ~solved, event_clock)
  # Per-axis provenance matters when only part of a waypoint is publishable.
  valid_knots = admitted[:, None] & np.isfinite(ik["position"])
  admissible = np.maximum.accumulate(
    np.vstack(
      (
        np.full(len(AXES), np.iinfo(np.int64).min),
        np.where(valid_knots, stamps[:, None], np.iinfo(np.int64).min),
      )
    ),
    axis=0,
  )
  source_order = np.unique(stamps, return_index=True)[1]
  goals = poses[source_order, :2]
  invalid_hands = invalid_pose(poses[:, :2])
  missing_hands = np.isnan(raw_poses[:, :2]).all(axis=-1)
  if completion:
    zero_quat = np.isfinite(raw_poses[:, :2]).all(axis=-1) & (
      np.linalg.norm(raw_poses[:, :2, 3:], axis=-1) <= 1e-8
    )
    missing_hands |= zero_quat
  if np.any(invalid_pose(raw_poses[:, :2]) & ~missing_hands):
    hard.append({"code": "invalid_dual_hand_pose"})
  add_first_issue(
    hard,
    "invalid_hand_pose_admitted",
    invalid_hands.any(axis=1) & admitted,
    event_clock,
  )
  missing_frames = int(missing_hands.any(axis=1).sum())
  if missing_frames:
    difficult.append({"code": "missing_hand_pose", "events": missing_frames})
  result["missing_hand_pose_events"] = missing_frames
  speed = target_speed(goals, stamps[source_order], settings.speed_window_ms)
  linear = speed["peak_linear_m_s_left_right"] if speed else (0, 0)
  angular = speed["peak_angular_deg_s_left_right"] if speed else (0, 0)
  group = settings.select(max(linear), max(angular))
  cfg = settings.groups[group].thresholds
  result.update(speed_group=group, target_speed=speed)
  previous = None
  offset = 0
  aggregate = {}
  keys = (
    "decision_ns",
    "preview_end",
    "status",
    "label_valid",
    "body_cmd",
    "body_state",
    "applied_acceleration",
    "contact_penetration_mm",
  )
  shards = sorted(directory.glob("trace_*.npz"))
  if len(shards) != meta["shards"]:
    raise ValueError("Missing trace shards")
  for shard in shards:
    with np.load(shard, allow_pickle=False) as data:
      raw = {name: data[name] for name in data.files}
    clock = (
      np.arange(offset, offset + len(raw["decision_ns"]), dtype=np.int64) * CONTROL_NS
    )
    latest = admissible[np.searchsorted(available, clock, side="right")]
    validate_shard(
      raw,
      targets,
      clock,
      previous,
      hard,
      latest,
      student_limits=(limits[2], limits[3]) if dagger else None,
      student_start_tick=meta.get("student_start_tick", 0),
      teacher_recovery_ticks=meta.get("teacher_recovery_ticks"),
    )
    offset += len(clock)
    previous = raw
    for key in keys:
      aggregate.setdefault(key, []).append(raw[key])
  if (
    offset != meta["ticks"]
    or not offset
    or (
      offset != meta["expected_ticks"]
      and not (partial and offset < meta["expected_ticks"])
    )
  ):
    raise ValueError("Incomplete episode")
  data = {key: np.concatenate(values) for key, values in aggregate.items()}
  if completion:
    validate_completed_targets(
      raw_poses,
      poses,
      targets["raw_valid"],
      targets["completion_source"],
      event_clock // CONTROL_NS,
      data["body_state"],
    )
    result["completion_source_counts"] = {
      name: (targets["completion_source"] == value).sum(axis=0).tolist()
      for value, name in enumerate(("absent", "raw", "fk_hold", "previous_target"))
    }
  clock = data["decision_ns"]
  if data["preview_end"][-1] != len(stamps):
    hard.append({"code": "undelivered_target_events"})
  add_first_issue(difficult, "ik_failed", ~solved, event_clock)
  add_first_issue(difficult, "ik_not_admitted", solved & ~admitted, event_clock)
  ik_q, theta, residual = (ik[k] for k in ("position", "elbow_angle", "residual"))
  finite = (
    np.isfinite(ik_q).all(axis=1)
    & np.isfinite(theta).all(axis=1)
    & np.isfinite(residual).all(axis=(1, 2))
  )
  add_first_issue(hard, "invalid_ik_diagnostics", solved & ~finite, event_clock)
  for column, scale, limit, name in (
    (0, 1000, cfg.ik_residual_mm, "ik_position_residual_mm"),
    (1, 180 / np.pi, cfg.ik_residual_deg, "ik_orientation_residual_deg"),
  ):
    values = residual[..., column] * scale
    add_first_issue(
      difficult,
      name,
      solved[:, None] & (values > limit),
      event_clock,
      names=HANDS,
      values=values,
      limits=limit,
    )
  lower, upper, velocity, acceleration, _ = limits
  if len(stamps) > 1:
    valid = solved & admitted & finite
    dt = np.diff(stamps) / 1e9
    consecutive = valid[1:] & valid[:-1] & (dt > 0)
    delta = np.abs(np.diff(ik_q, axis=0))
    step_limit = dt[:, None] * velocity + cfg.ik_step_tolerance_rad
    delta_theta = np.rad2deg(
      np.abs((np.diff(theta, axis=0) + np.pi) % (2 * np.pi) - np.pi)
    )
    raw_goals = poses[:, :2]
    smooth = (
      position_mm(raw_goals[1:], raw_goals[:-1]) <= cfg.smooth_target_step_mm
    ) & (
      angle_deg(raw_goals[1:, :, 3:], raw_goals[:-1, :, 3:])
      <= cfg.smooth_target_step_deg
    )
    for side, sl in enumerate((slice(2, 9), slice(9, 16))):
      bound = np.where(
        (delta_theta[:, side] > cfg.ik_elbow_jump_deg)[:, None],
        step_limit[:, sl],
        np.maximum(step_limit[:, sl], cfg.ik_jump_rad),
      )
      add_first_issue(
        difficult,
        "ik_branch_jump",
        (delta[:, sl] > bound) & (consecutive & smooth[:, side])[:, None],
        event_clock[1:],
        names=AXES[sl],
      )
    add_first_issue(
      difficult,
      "ik_waist_jump",
      (delta[:, :2] > step_limit[:, :2]) & (consecutive & smooth.all(axis=1))[:, None],
      event_clock[1:],
      names=AXES[:2],
    )

  q, v, a = (
    data["body_cmd"][..., 0],
    data["body_cmd"][..., 1],
    data["applied_acceleration"],
  )
  for name, values in (
    ("body_cmd", q),
    ("body_state", data["body_state"][:, BODY_INDEX]),
  ):
    add_first_issue(
      difficult if dagger and name == "body_cmd" else hard,
      "joint_position_limit",
      np.maximum(lower - values, values - upper) > cfg.position_tolerance_rad,
      clock,
      names=AXES,
      field=name,
    )
  for name, values, bound in (
    ("velocity", v, velocity + cfg.velocity_tolerance_rad_s),
    ("acceleration", a, acceleration + cfg.acceleration_tolerance_rad_s2),
  ):
    add_first_issue(
      hard, "command_rate_limit", np.abs(values) > bound, clock, names=AXES, field=name
    )
  add_first_issue(
    difficult,
    "feedback_velocity_limit",
    np.abs(data["body_state"][:, len(BODY) + BODY_INDEX])
    > velocity + cfg.velocity_tolerance_rad_s,
    clock,
    names=AXES,
  )
  ordered_stamps = stamps[source_order]
  active = (clock - PLAYBACK_NS >= ordered_stamps[0]) & (
    clock - PLAYBACK_NS <= ordered_stamps[-1]
  )
  supervision = (
    clock
    >= meta.get("supervision_start_tick", meta.get("student_start_tick", 0))
    * CONTROL_NS
  )
  if dagger:
    warmup = clock < meta.get("student_start_tick", 0) * CONTROL_NS
    student = ~warmup
    if recovery is not None:
      begin, end = recovery
      teacher_recovery = (clock >= begin * CONTROL_NS) & (clock < end * CONTROL_NS)
      student &= ~teacher_recovery
      result["teacher_recovery_executed_ticks"] = int(teacher_recovery.sum())
      result["recovery_supervised_ticks"] = int(supervision.sum())
      if (
        meta.get("teacher_recovery_executed_ticks")
        != result["teacher_recovery_executed_ticks"]
      ):
        hard.append({"code": "invalid_teacher_recovery_budget"})
    result["warmup_ticks"] = int(warmup.sum())
    result["student_executed_ticks"] = int(student.sum())
    if meta.get("student_executed_ticks", int(student.sum())) != int(student.sum()):
      hard.append({"code": "invalid_student_budget"})
  if not active.any() or not data["label_valid"][supervision].any():
    hard.append({"code": "no_tracking_labels"})
  fallback = np.isin(data["status"], (3, 4)).any(axis=1) & active
  sustained(difficult, "mpc_fallback", fallback, clock, cfg.fallback_max_ms)
  fraction = int(fallback.sum()) / max(1, int(active.sum()))
  if fraction > cfg.fallback_max_fraction:
    difficult.append({"code": "mpc_fallback_fraction", "fraction": fraction})
  saturated = (np.abs(v) >= cfg.saturation_fraction * velocity) | (
    np.abs(a) >= cfg.saturation_fraction * acceleration
  )
  for axis, name in enumerate(AXES):
    sustained(
      difficult,
      "sustained_saturation",
      saturated[:, axis] & active,
      clock,
      cfg.saturation_max_ms,
      channel=name,
    )
  # In DAgger, a collision is a visited failure state with valid expert labels.
  sustained(
    difficult if dagger else hard,
    "self_collision",
    data["contact_penetration_mm"] > cfg.contact_penetration_mm,
    clock,
    cfg.contact_max_ms,
  )
  result["tracking_label_fraction"] = float(data["label_valid"].mean())
  result["fallback_fraction"] = fraction

  # Evaluate against the original pose at the playback time, on the original
  # physical decision clock. The policy's preview window is never shifted.
  target_id = np.searchsorted(ordered_stamps, clock - PLAYBACK_NS, side="right") - 1
  eval_rows = np.flatnonzero(
    active
    & (target_id >= 0)
    & (source_order[np.maximum(target_id, 0)] < data["preview_end"])
  )
  stats = {}
  measured = data["body_state"][:, 2 * len(BODY) :].reshape(-1, 3, 7)
  if len(eval_rows) and not invalid_pose(measured[:, :2]).any():
    valid_goals = ~invalid_hands[source_order]
    for side, hand in enumerate(HANDS):
      hand_rows = eval_rows[valid_goals[target_id[eval_rows], side]]
      if not len(hand_rows):
        continue
      hcfg = settings.groups[settings.select(linear[side], angular[side])].thresholds
      goal = goals[target_id[hand_rows], side]
      state = measured[hand_rows, side]
      position = position_mm(goal, state)
      rotation = angle_deg(goal[:, 3:], state[:, 3:])
      stats[hand] = {}
      for name, values, limit, maximum in (
        ("position_mm", position, hcfg.position_p95_mm, hcfg.position_max_mm),
        (
          "orientation_deg",
          rotation,
          hcfg.orientation_p95_deg,
          hcfg.orientation_max_deg,
        ),
      ):
        p95 = float(np.quantile(values, 0.95))
        stats[hand][name] = {"p95": p95, "max": float(values.max())}
        add_first_issue(
          difficult,
          "tracking_hard_limit",
          values > maximum,
          clock[hand_rows],
          hand=hand,
          field=name,
          values=values,
          limits=maximum,
        )
        if p95 > limit:
          difficult.append(
            {
              "code": "tracking_p95",
              "hand": hand,
              "field": name,
              "value": p95,
              "limit": limit,
            }
          )
        full = np.zeros(len(clock), dtype=bool)
        full[hand_rows] = values > limit
        sustained(
          difficult,
          "tracking_error_duration",
          full,
          clock,
          hcfg.tracking_over_limit_ms,
          hand=hand,
          field=name,
        )
      stats[hand]["fitted_lag_ms"] = fitted_lag(
        ordered_stamps[valid_goals[:, side]],
        goals[valid_goals[:, side], side],
        clock,
        measured[:, side],
        hcfg,
      )
      window = max(1, math.ceil(hcfg.stall_window_ms * NS_PER_MS / CONTROL_NS))
      if len(hand_rows) > window:
        contiguous = hand_rows[window:] - hand_rows[:-window] == window
        stalled = contiguous & (
          (
            (position_mm(goal[window:], goal[:-window]) > hcfg.stall_target_min_mm)
            & (
              position_mm(state[window:], state[:-window]) < hcfg.stall_feedback_max_mm
            )
          )
          | (
            (
              angle_deg(goal[window:, 3:], goal[:-window, 3:])
              > hcfg.stall_target_min_deg
            )
            & (
              angle_deg(state[window:, 3:], state[:-window, 3:])
              < hcfg.stall_feedback_max_deg
            )
          )
        )
        full = np.zeros(len(clock), dtype=bool)
        full[hand_rows[window:]] = stalled
        sustained(difficult, "stalled_hand", full, clock, hcfg.stall_max_ms, hand=hand)
  if len(stats) != len(HANDS):
    hard.append({"code": "no_valid_tracking_evaluation"})
  result["tracking"] = stats
  return {
    **result,
    "result": "invalid" if hard else "valid_difficult" if difficult else "valid",
  }


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("run_dir", type=Path)
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
  parser.add_argument("--controller-config", type=Path, default=CONTROLLER_CONFIG)
  parser.add_argument("--scene", type=Path, default=SCENE)
  args = parser.parse_args()
  settings = QualityConfig.load(args.config)
  limits = read_joint_limits(args.controller_config, args.scene, AXES)
  controller_hash = hashlib.sha256(args.controller_config.read_bytes()).hexdigest()
  scene_hash = hashlib.sha256(args.scene.read_bytes()).hexdigest()
  episodes = sorted(p.parent for p in args.run_dir.glob("*/meta.json"))
  if not episodes:
    parser.error("No collected episodes")
  results = []
  for episode in episodes:
    try:
      result = evaluate_episode(episode, limits, settings, controller_hash, scene_hash)
    except (ValueError, KeyError, IndexError, OSError) as error:
      result = {
        "episode": episode.name,
        "result": "invalid",
        "hard_issues": [{"code": "schema_or_trace_error", "reason": str(error)}],
        "difficult_issues": [],
      }
    results.append(result)
    print(json.dumps({"episode": episode.name, "result": result["result"]}), flush=True)
  report = {
    "schema_version": 2,
    "input": str(args.run_dir.resolve()),
    "counts": dict(Counter(r["result"] for r in results)),
    "usable_episodes": [r["episode"] for r in results if r["result"] != "invalid"],
    "thresholds": asdict(settings),
    "episodes": results,
  }
  args.out.parent.mkdir(parents=True, exist_ok=True)
  args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
  main()
