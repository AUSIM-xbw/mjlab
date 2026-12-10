"""Synthesize offline target streams; never interpolate live future messages."""

import numpy as np


def resample_pose_stream(
  stamps,
  arrivals,
  poses,
  period_ns=5_000_000,
  max_gap_ns=40_000_000,
  *,
  orientation_only=(),
  grid_origin_ns=None,
):
  """Position lerp, shortest-arc quaternion SLERP, synthetic arrival clock.

  Missing poses and long gaps are not bridged. Original inputs are unchanged.
  """
  stamps = np.asarray(stamps, dtype=np.int64)
  arrivals = np.asarray(arrivals, dtype=np.int64)
  poses = np.asarray(poses, dtype=np.float64)
  if (
    stamps.ndim != 1
    or not len(stamps)
    or arrivals.shape != stamps.shape
    or poses.shape != (len(stamps), 3, 7)
    or np.any(np.diff(stamps) <= 0)
    or np.any(np.diff(arrivals) < 0)
    or np.any(arrivals < stamps)
    or not 0 < period_ns <= max_gap_ns
  ):
    raise ValueError("Expected an ordered causal source trajectory")
  start = int(stamps[0])
  if grid_origin_ns is not None:
    start += (int(grid_origin_ns) - start) % period_ns
  grid = np.arange(start, int(stamps[-1]) + 1, period_ns, dtype=np.int64)
  right = np.searchsorted(stamps, grid, side="left")
  exact = stamps[right] == grid
  left = np.maximum(right - 1, 0)
  span = stamps[right] - stamps[left]
  keep = exact | ((span > 0) & (span <= max_gap_ns))
  grid, right, left, exact, span = (x[keep] for x in (grid, right, left, exact, span))
  u = (grid - stamps[left]) / np.maximum(span, 1)
  output = np.full((len(grid), 3, 7), np.nan)
  output[exact] = poses[right[exact]]
  ii = np.flatnonzero(~exact)
  if len(ii):
    a, b = poses[left[ii]], poses[right[ii]]
    translation_valid = np.isfinite(a[..., :3]).all(-1) & np.isfinite(b[..., :3]).all(
      -1
    )
    translation_valid[:, orientation_only] = True
    valid = (
      translation_valid
      & np.isfinite(a[..., 3:]).all(-1)
      & np.isfinite(b[..., 3:]).all(-1)
      & (np.linalg.norm(a[..., 3:], axis=-1) > 1e-8)
      & (np.linalg.norm(b[..., 3:], axis=-1) > 1e-8)
    )
    rows, sides = np.where(valid)
    if len(rows):
      f = u[ii[rows], None]
      pa, pb = a[rows, sides], b[rows, sides]
      qa, qb = pa[:, 3:].copy(), pb[:, 3:].copy()
      qa /= np.linalg.norm(qa, axis=-1, keepdims=True)
      qb /= np.linalg.norm(qb, axis=-1, keepdims=True)
      dot = (qa * qb).sum(-1, keepdims=True)
      qb *= np.where(dot < 0, -1, 1)
      angle = np.arccos(np.clip(np.abs(dot), 0, 1))
      near = angle[:, 0] < 1e-6
      quat = (1 - f) * qa + f * qb
      if (~near).any():
        w, theta = f[~near], angle[~near]
        quat[~near] = (
          np.sin((1 - w) * theta) * qa[~near] + np.sin(w * theta) * qb[~near]
        ) / np.sin(theta)
      quat /= np.linalg.norm(quat, axis=-1, keepdims=True)
      output[ii[rows], sides, :3] = (1 - f) * pa[:, :3] + f * pb[:, :3]
      output[ii[rows], sides, 3:] = quat
  delay = arrivals - stamps
  arrival = grid + np.rint((1 - u) * delay[left] + u * delay[right]).astype(np.int64)
  arrival[exact] = arrivals[right[exact]]
  if np.any(np.diff(arrival) < 0) or np.any(arrival < grid):
    raise ValueError("Resampled clock violates the synthetic arrival contract")
  return grid, arrival, output
