"""Paired source-to-FK statistics for the MZ2603 attribution experiments."""

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .commands import CONTROL_NS, PLAYBACK_NS

SEARCH_NS = np.arange(0, 300_000_001, CONTROL_NS)
HANDS = ("left_hand", "right_hand")
ALIGNMENTS = ("source_clock", "playback_80_ms", "own_fit", "teacher_fit")


def _error_grid(stamp, target, clock, measured):
  # Subtract the same integer origin before interpolation, including for
  # recordings whose original ROS clock cannot be represented in float64 ns.
  query = stamp[:, None] - clock[0] + SEARCH_NS
  time = clock - clock[0]
  pos = np.stack([np.interp(query, time, xyz) for xyz in measured[:, :3].T], -1)
  magnitude = np.linalg.norm(pos - target[:, None, :3], axis=-1)
  rotate = Slerp(time / 1e9, Rotation.from_quat(measured[:, 3:]))
  orientation = rotate(query.ravel() / 1e9).as_quat().reshape(*query.shape, 4)
  # Stable near zero and invariant to the two quaternion signs.
  target_q = Rotation.from_quat(target[:, 3:]).as_quat()[:, None, :]
  dot = (orientation * target_q).sum(axis=-1)
  orientation *= np.where(dot < 0, -1, 1)[..., None]
  delta = 4 * np.arctan2(
    np.linalg.norm(orientation - target_q, axis=-1),
    np.linalg.norm(orientation + target_q, axis=-1),
  )
  return magnitude * 1000, np.rad2deg(delta)


def _fit(target, pos, orientation):
  shift_mm = np.linalg.norm(target[:, :3] - target[0, :3], axis=-1) * 1000
  rotation = Rotation.from_quat(target[:, 3:])
  shift_deg = np.rad2deg((rotation[0].inv() * rotation).magnitude())
  info = {
    "target_excursion_mm": float(shift_mm.max()),
    "target_excursion_deg": float(shift_deg.max()),
    "target_q90_excursion_mm": float(np.quantile(shift_mm, 0.9)),
    "target_q90_excursion_deg": float(np.quantile(shift_deg, 0.9)),
  }
  if info["target_q90_excursion_mm"] > 5:
    objective, mode, near_optimal_tolerance = pos, "position_rmse_mm", 0.05
  elif info["target_q90_excursion_deg"] > 0.5:
    objective, mode, near_optimal_tolerance = orientation, "orientation_rmse_deg", 0.02
  else:
    return None, {**info, "status": "low_excitation"}
  cost = np.sqrt(np.mean(objective**2, axis=0))
  index = int(np.argmin(cost))
  near = SEARCH_NS[cost <= cost[index] + near_optimal_tolerance] / 1e6
  status = (
    "flat"
    if np.ptp(near) > 30
    else "edge"
    if index in (0, len(cost) - 1)
    else "identified"
  )
  return (index if status == "identified" else None), {
    **info,
    "status": status,
    "objective": mode,
    "grid_argmin_ms": int(SEARCH_NS[index] // 1_000_000),
    "near_optimal_ms": [int(near[0]), int(near[-1])],
    "objective_minimum": float(cost[index]),
    "alignment_gain_from_zero": float(cost[0] - cost[index]),
  }


def _summary(pos, orientation, offset):
  return {
    "samples": len(pos),
    "offset_ms": float(SEARCH_NS[offset] / 1e6),
    "position_mean_mm": float(pos.mean()),
    "orientation_mean_deg": float(orientation.mean()),
    "position_rmse_mm": float(np.sqrt(np.mean(pos**2))),
    "orientation_rmse_deg": float(np.sqrt(np.mean(orientation**2))),
  }


def paired_endpoints(stamps, raw_target, branches):
  """Compare clocks/actual states on exactly the same valid raw target rows.

  Branch values are (post-step integer clock, [N, 3, 7] base-link FK).
  Fitted comparisons use the intersection of recordings with identified lags
  on every branch. Fixed-Teacher alignment only needs Teacher's fit.
  """
  if "teacher" not in branches:
    raise ValueError("Fixed-Teacher alignment requires the independent Teacher")
  names = tuple(branches)
  output = {role: {} for role in names}
  for axis, hand in enumerate(HANDS):
    target = raw_target[:, axis]
    common = np.isfinite(target).all(axis=-1) & (
      np.linalg.norm(target[:, 3:], axis=-1) > 1e-8
    )
    for clock, states in branches.values():
      if len(clock) == 0 or not np.isfinite(states[:, axis]).all():
        raise ValueError("Expected complete finite closed-loop FK")
      common &= (clock[0] <= stamps) & (stamps + SEARCH_NS[-1] <= clock[-1])
    if not common.any():
      continue
    expected = target[common]
    grids, indices, details = {}, {}, {}
    for role, (clock, states) in branches.items():
      grid = _error_grid(stamps[common], expected, clock, states[:, axis])
      grids[role] = grid
      indices[role], details[role] = _fit(expected, *grid)
    for role, grid in grids.items():
      offsets = dict(zip(ALIGNMENTS[:2], (0, PLAYBACK_NS // CONTROL_NS), strict=True))
      if all(i is not None for i in indices.values()):
        offsets["own_fit"] = indices[role]
      if indices["teacher"] is not None:
        offsets["teacher_fit"] = indices["teacher"]
      output[role][hand] = {
        "fit": details[role],
        "target_samples": int(common.sum()),
        **{
          key: _summary(grid[0][:, i], grid[1][:, i], i) for key, i in offsets.items()
        },
      }
  return output


def aggregate(records):
  """Pooled target-sample errors and equal-recording identifiable lags."""
  output = {}
  for role in records[0]["endpoints"]:
    output[role] = {}
    for hand in HANDS:
      rows = [
        r["endpoints"][role][hand] for r in records if hand in r["endpoints"][role]
      ]
      fits = [
        row["fit"]["grid_argmin_ms"]
        for row in rows
        if row["fit"]["status"] == "identified"
      ]
      out = {
        "lag_mean_ms": float(np.mean(fits)) if fits else None,
        "lag_median_ms": float(np.median(fits)) if fits else None,
        "lag_identified_records": len(fits),
        "lag_total_records": len(rows),
        "fit_status_counts": {
          mode: sum(r["fit"]["status"] == mode for r in rows)
          for mode in ("identified", "low_excitation", "flat", "edge")
        },
      }
      for mode in ALIGNMENTS:
        samples = [row[mode] for row in rows if mode in row]
        if not samples:
          continue
        n = sum(s["samples"] for s in samples)
        summary = {"samples": n, "recordings": len(samples)}
        for name, units in (("position", "mm"), ("orientation", "deg")):
          l1 = f"{name}_mean_{units}"
          l2 = f"{name}_rmse_{units}"
          summary[l1] = sum(s[l1] * s["samples"] for s in samples) / n
          summary[l2] = float(
            np.sqrt(sum(s[l2] ** 2 * s["samples"] for s in samples) / n)
          )
        out[mode] = summary
      output[role][hand] = out
  return output
