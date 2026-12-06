"""Safety, tracking and recovery statistics for complete independent Student rollouts."""

from functools import lru_cache

import numpy as np

from mjlab.asset_zoo.robots.mz2603.actuators import (
  WAIST_NAMES,
  ParallelWaistActuatorCfg,
)
from mjlab.asset_zoo.robots.mz2603.kinematics import WaistKinematics
from mjlab.asset_zoo.robots.mz2603.mz2603_constants import (
  PUBLIC_JOINT_NAMES,
  get_mz2603_robot_cfg,
)

from .commands import AXES, CONTROL_NS, JOINT_NAMES

DT = CONTROL_NS / 1e9
# Ignore single-precision boundary round-off when counting position excursions.
LIMIT_EPS_RAD = 1e-5


def _median(values):
  return float(np.median(values)) if len(values) else None


def _mean(values):
  return float(np.mean(values)) if len(values) else None


def deviation_recovery(errors, threshold=0.1, duration=20):
  """Same 0.1 rad / 100 ms criterion in both directions, on the post-step clock."""
  rms = np.sqrt(np.mean(np.square(errors, dtype=np.float64), axis=1))
  high = rms > threshold
  edges = np.r_[0, np.flatnonzero(high[1:] != high[:-1]) + 1, len(high)]
  intervals: list[tuple[int, int | None]] = []
  for begin, end in zip(edges[:-1], edges[1:], strict=True):
    if end - begin < duration:
      continue
    if high[begin] and (not intervals or intervals[-1][1] is not None):
      intervals.append((int(begin), None))
    elif not high[begin] and intervals and intervals[-1][1] is None:
      intervals[-1] = (intervals[-1][0], int(begin))
  recovered = [(b - a) * DT for a, b in intervals if b is not None]
  occupied = sum((b if b is not None else len(rms)) - a for a, b in intervals)
  first = intervals[0] if intervals else None
  return {
    "first_deviation_s": (first[0] + 1) * DT if first is not None else None,
    "first_recovery_s": (first[1] + 1) * DT
    if first is not None and first[1] is not None
    else None,
    "first_deviation_to_recovery_s": (first[1] - first[0]) * DT
    if first is not None and first[1] is not None
    else None,
    "sustained_deviations": len(intervals),
    "recovered_deviations": len(recovered),
    "deviated_ticks": int(occupied),
    "completed_recovery_times_s": recovered,
    "initial_q_state_rmse_rad": {
      str(h): float(np.sqrt(np.mean(rms[: round(h / DT)] ** 2)))
      for h in (0.1, 0.5, 1.0)
      if len(rms) >= round(h / DT)
    },
  }


@lru_cache(maxsize=1)
def _waist_hard_faces():
  # Use the asset's selected physical hard faces. In particular the upper
  # pitch command bound is soft in physics and the actual roll can be nonzero.
  articulation = get_mz2603_robot_cfg(hold_roll=True).articulation
  assert articulation is not None
  cfg = next(
    x for x in articulation.actuators if isinstance(x, ParallelWaistActuatorCfg)
  )
  mask = (
    cfg.hard_pitch_limits[1],
    cfg.hard_roll_limits[1],
    cfg.hard_pitch_limits[0],
    cfg.hard_roll_limits[0],
    *cfg.hard_coupled_limits,
  )
  kin = WaistKinematics("cpu", hard_limit_mask=mask)
  return kin.hard_a.numpy(), kin.hard_b.numpy()


def physical_diagnostics(command, state, rule):
  q, v = command[..., 0], command[..., 1]
  measured = state[:, AXES]
  nominal = np.maximum(np.maximum(rule.lower - q, q - rule.upper), 0)
  severe = rule.sustained(rule.axis_mask(q, v, measured))
  first = np.flatnonzero(severe.any(axis=1))
  # Ordinary command and physical ranges coincide on hard-stopped axes.
  pitch = JOINT_NAMES.index(WAIST_NAMES[0])
  outside = np.maximum(np.maximum(rule.lower - measured, measured - rule.upper), 0)
  outside[:, pitch] = 0
  a, b = _waist_hard_faces()
  waist_state = state[:, [PUBLIC_JOINT_NAMES.index(k) for k in WAIST_NAMES]]
  faces = np.maximum(waist_state @ a.T - b, 0) / np.linalg.norm(a, axis=1)
  hard = np.maximum(outside.max(axis=1), faces.max(axis=1))
  soft = np.maximum(measured[:, pitch] - rule.upper[pitch], 0)
  return {
    "nominal_overshoot_ticks": int((nominal > LIMIT_EPS_RAD).any(axis=1).sum()),
    "max_nominal_overshoot_rad": float(nominal.max()),
    "large_nominal_overshoot_ticks": int(
      (nominal > rule.overshoot_rad).any(axis=1).sum()
    ),
    "max_nominal_feedback_gap_rad": float(np.abs(q - measured).max()),
    "severe_ticks": int(severe.any(axis=1).sum()),
    "first_severe_s": float((first[0] + 1) * DT) if len(first) else None,
    "first_severe_joints": [JOINT_NAMES[j] for j in np.flatnonzero(severe[first[0]])]
    if len(first)
    else [],
    "severe_axis_ticks": severe.sum(axis=0).astype(int).tolist(),
    "physical_hard_violation_ticks": int((hard > LIMIT_EPS_RAD).sum()),
    "max_physical_hard_violation_rad": float(hard.max()),
    "pitch_soft_upper_exceedance_ticks": int((soft > LIMIT_EPS_RAD).sum()),
    "max_pitch_soft_overshoot_rad": float(soft.max()),
  }


def summarize_recording(raw, recording_id, rule):
  """Read the actual command/feedback samples from the same physical run as its JSON."""
  row = {
    k: raw[k]
    for k in (
      "complete",
      "ticks",
      "expected_ticks",
      "error",
      "joint_error",
      "contact",
      "saturation",
      "endpoints",
      "held_hand",
    )
    if k in raw
  }
  row["recording_id"] = int(recording_id)
  if row["ticks"] == 0:
    return row
  with np.load(raw["waveform"], allow_pickle=False) as w:
    row["physics"] = {}
    for role in ("student", "teacher"):
      row["physics"][role] = physical_diagnostics(
        w[role + "_cmd"], w[role + "_state"], rule
      )
    row["recovery"] = deviation_recovery(
      w["student_state"][:, AXES] - w["teacher_state"][:, AXES]
    )
  return row


def _paired_tracking_stats(rows, role):
  result = {}
  for align in ("source_clock", "playback_80_ms", "fitted_for_evaluation"):
    sides = {}
    all_positions = []
    all_rotations = []
    all_lags = []
    for hand in ("left_hand", "right_hand"):
      matches = [
        r["endpoints"][role][hand][align]
        for r in rows
        if align in r["endpoints"][role][hand]
      ]
      pos = [m["position_mm"]["p95"] for m in matches]
      ori = [m["orientation_deg"]["p95"] for m in matches]
      lag = [m["offset_ms"] for m in matches]
      sides[hand] = {
        "records": len(matches),
        "position_p95_mean_mm": _mean(pos),
        "orientation_p95_mean_deg": _mean(ori),
        "lag_median_ms": _median(lag),
      }
      all_positions.extend(pos)
      all_rotations.extend(ori)
      all_lags.extend(lag)
    result[align] = {
      "hands": sides,
      "position_p95_mean_mm": _mean(all_positions),
      "orientation_p95_mean_deg": _mean(all_rotations),
      "lag_median_ms": _median(all_lags),
    }
  return result


def summarize_physical(rows):
  """All post-step samples count for interval metrics. Per-hand P95s use completed runs."""
  complete = [r for r in rows if r["complete"]]
  active = [r for r in rows if r["ticks"]]
  counts = [r["ticks"] for r in active]
  total = sum(counts)
  result = {
    "requested": len(rows),
    "completed": len(complete),
    "control_ticks": total,
    "expected_control_ticks": sum(r["expected_ticks"] for r in rows),
    "control_seconds": total * DT,
    "endpoints": {},
    "physics": {},
  }
  if not total:
    return result
  result["joint_error"] = {
    key: float(
      np.sqrt(np.average([r["joint_error"][key] ** 2 for r in active], weights=counts))
    )
    for key in ("q_cmd_rmse", "v_cmd_rmse", "q_state_rmse", "v_state_rmse")
  }
  for role in ("student", "teacher"):
    phys = [r["physics"][role] for r in active]
    s = {
      "severe_recordings": sum(v["severe_ticks"] > 0 for v in phys),
      "contact_ticks": sum(r["contact"][role]["positive_ticks"] for r in active),
      "max_contact_mm": max(r["contact"][role]["max_mm"] for r in active),
      "velocity_saturated_axis_ticks": sum(
        r["saturation"][role]["velocity_axis_ticks"] for r in active
      ),
      "acceleration_saturated_axis_ticks": sum(
        r["saturation"][role]["acceleration_axis_ticks"] for r in active
      ),
    }
    for key in (
      "severe_ticks",
      "nominal_overshoot_ticks",
      "large_nominal_overshoot_ticks",
      "physical_hard_violation_ticks",
      "pitch_soft_upper_exceedance_ticks",
    ):
      s[key] = sum(v[key] for v in phys)
      s[key.removesuffix("_ticks") + "_fraction"] = s[key] / total
    for key in (
      "max_physical_hard_violation_rad",
      "max_pitch_soft_overshoot_rad",
      "max_nominal_feedback_gap_rad",
      "max_nominal_overshoot_rad",
    ):
      s[key] = max(v[key] for v in phys)
    s["axis_ticks"] = total * len(JOINT_NAMES)
    s["velocity_saturated_axis_fraction"] = (
      s["velocity_saturated_axis_ticks"] / s["axis_ticks"]
    )
    s["acceleration_saturated_axis_fraction"] = (
      s["acceleration_saturated_axis_ticks"] / s["axis_ticks"]
    )
    s["contact_fraction"] = s["contact_ticks"] / total
    s["severe_axis_ticks"] = np.sum(
      [v["severe_axis_ticks"] for v in phys], axis=0
    ).tolist()
    result["physics"][role] = s
    result["endpoints"][role] = _paired_tracking_stats(complete, role)
  rec = [r["recovery"] for r in active]
  first = [v["first_deviation_s"] for v in rec if v["first_deviation_s"] is not None]
  recovered = [t for v in rec for t in v["completed_recovery_times_s"]]
  deviations = sum(v["sustained_deviations"] for v in rec)
  result["recovery"] = {
    "recordings_with_deviation": len(first),
    "first_deviation_median_s": _median(first),
    "sustained_deviations": deviations,
    "recovered_deviations": len(recovered),
    "recovery_fraction": len(recovered) / deviations if deviations else None,
    "recovered_duration_median_s": _median(recovered),
    "deviated_time_fraction": sum(v["deviated_ticks"] for v in rec) / total,
    "initial_q_state_rmse_rad": {
      key: _mean(
        [
          v["initial_q_state_rmse_rad"][key]
          for v in rec
          if key in v["initial_q_state_rmse_rad"]
        ]
      )
      for key in ("0.1", "0.5", "1.0")
    },
  }
  return result
