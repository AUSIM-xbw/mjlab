"""Independent engineering diagnostics on source events and measured feedback."""

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .cases import HZ

MS = 1000 // HZ


def norm(x):
  return np.linalg.norm(x, axis=-1)


def rms(x):
  return float(np.sqrt(np.mean(np.square(x, dtype=float)))) if np.size(x) else None


def runs(mask, minimum=1):
  edges = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(int)))
  return [(int(i), int(j)) for i, j in edges.reshape(-1, 2) if j - i >= minimum]


def rot(q):
  return Rotation.from_quat(q)


def angle(q1, q2):
  return np.rad2deg((rot(q1).inv() * rot(q2)).magnitude())


def velocity(p):
  return np.diff(p[:, :3], axis=0) * 1000 * HZ, angle(p[:-1, 3:], p[1:, 3:]) * HZ


def fit_delay(target, actual, cfg):
  """One mean-distance minimizer, identical sample set at every candidate."""
  n = len(target)
  hi = cfg["max_ms"]
  if n < 2 or len(actual) < n + (hi + MS - 1) // MS:
    return dict(lag_status="insufficient_tail")
  excursion = np.max(norm(target[:, :3] - target[0, :3])) * 1000
  angular = np.max(angle(target[:, 3:], np.tile(target[0, 3:], (n, 1))))
  angular_only = excursion < cfg["excursion_min_mm"]
  if angular_only and angular < cfg["angular_min_deg"]:
    return dict(lag_status="fixed")
  grid = np.arange(cfg["min_ms"], hi + 1, cfg["step_ms"])
  actual = actual[: n + hi // MS].astype(float)
  curve = Slerp(np.arange(len(actual)) * MS, rot(actual[:, 3:]))
  times = np.arange(n) * MS

  def distance(lag):
    i, j = divmod(int(lag), MS)
    p = actual[i : i + n, :3].copy()
    if j:
      p += (actual[i + 1 : i + n + 1, :3] - p) * (j / MS)
    return norm(p - target[:, :3]) * 1000

  def orientation(lag):
    return np.rad2deg((rot(target[:, 3:]).inv() * curve(times + lag)).magnitude())

  objective = orientation if angular_only else distance
  costs = np.array([objective(lag).mean() for lag in grid])
  k = int(np.argmin(costs))
  lag = int(grid[k])
  minima = np.flatnonzero((costs[1:-1] <= costs[:-2]) & (costs[1:-1] <= costs[2:])) + 1
  ambiguous = any(
    abs(grid[m] - lag) >= cfg["separation_ms"]
    and costs[m] <= costs[k] * (1 + cfg["ambiguous_relative"]) + 1e-10
    for m in minima
  )
  info = dict(best_grid_ms=lag, lag_basis="angle" if angular_only else "position")
  if k == 0 or k == len(grid) - 1 or ambiguous:
    return dict(info, lag_status="ambiguous" if ambiguous else "boundary")
  if angular_only:
    return dict(
      info,
      lag_status="angle_only",
      angular_lag_ms=lag,
      angular_aligned_deg=orientation(lag).mean(),
    )
  return dict(
    info,
    lag_status="identified",
    lag_ms=lag,
    aligned_mm=distance(lag).mean(),
    aligned_deg=orientation(lag).mean(),
  )


def harmonic(t, reference, measured, hz):
  w = 2 * np.pi * hz
  design = np.c_[np.sin(w * t), np.cos(w * t), np.ones(len(t))]
  z = np.linalg.lstsq(design, np.c_[reference, measured], rcond=None)[0]
  amp = np.hypot(*z[:2])
  if min(amp) < 1e-9:
    return dict(fit_status="insufficient fundamental")
  phase = np.arctan2(z[1], z[0])
  lag = np.angle(np.exp(1j * (phase[0] - phase[1])))
  return dict(
    fit_status="ok",
    gain=amp[1] / amp[0],
    gain_error=abs(amp[1] / amp[0] - 1),
    phase_deg=np.rad2deg(lag),
    phase_lag_ms=1000 * lag / w,
    fit_residual=rms(measured - design @ z[:, 1]),
    reference_amplitude=amp[0],
    measured_amplitude=amp[1],
  )


def tracking(target, measured, indices):
  delta = (measured[:, :3] - target[:, :3]) * 1000
  pos = norm(delta)
  ori = angle(target[:, 3:], measured[:, 3:])
  phase = indices % 4 == 0
  result = dict(
    sync_mm=pos.mean(),
    sync_deg=ori.mean(),
    pos_rms_mm=rms(pos),
    max_error_mm=pos.max(),
    max_error_ms=int(indices[pos.argmax()]) * MS,
    max_angle_deg=ori.max(),
    n50=int(phase.sum()),
  )
  if phase.any():
    result.update(sync50_mm=pos[phase].mean(), sync50_deg=ori[phase].mean())
  return result


def holding(target, measured):
  delta = (measured[:, :3] - target[:, :3]) * 1000
  mean = delta.mean(0)
  v, omega = velocity(measured)
  rotation = rot(measured[:, 3:])
  dev = (rotation.mean().inv() * rotation).magnitude()
  return dict(
    bias_mm=norm(mean),
    bias_x_mm=mean[0],
    bias_y_mm=mean[1],
    bias_z_mm=mean[2],
    jitter_mm=rms(norm(delta - mean)),
    jitter_deg=rms(np.rad2deg(dev)),
    speed_rms_mm_s=rms(norm(v)),
    angular_rms_deg_s=rms(omega),
    drift_mm=norm(delta[-1] - delta[0]),
    drift_deg=angle(measured[:1, 3:], measured[-1:, 3:])[0],
    peak_deviation_mm=norm(delta - mean).max(),
  )


def slow_move(target, measured, cfg, offset=0):
  """Use only the annotated constant-speed segment, never natural stops."""
  ref, _ = velocity(target)
  actual, _ = velocity(measured)
  speed = norm(ref)
  direction = ref / speed[:, None]
  along = (actual * direction).sum(1)
  perp = norm(actual - along[:, None] * direction)
  result = dict(
    speed_ratio=np.mean(along / speed),
    speed_std_mm_s=along.std(),
    lateral_rms_mm_s=rms(perp),
    displacement_ratio=along.sum() / speed.sum(),
  )
  length = cfg["window_ms"] // MS
  sums = np.cumsum(np.vstack([np.zeros(3), ref]), axis=0)
  total = np.cumsum(np.r_[0.0, speed])
  coherent = norm(sums[length:] - sums[:-length]) > cfg["coherence"] * (
    total[length:] - total[:-length]
  )
  valid = np.zeros(len(ref), bool)
  valid[length - 1 :] = coherent & (
    np.convolve((speed > cfg["speed_mm_s"]).astype(int), np.ones(length), mode="valid")
    == length
  )
  events = []
  for name, active, stop in [
    ("absolute", valid, norm(actual) < cfg["actual_mm_s"]),
    ("relative", speed > 0, along < speed * cfg["projected_ratio"]),
  ]:
    stalls = runs(active & stop, cfg["min_ms"] // MS)
    exposure = int(active.sum()) * MS
    durations = [(b - a) * MS for a, b in stalls]
    peaks = []
    for a, b in stalls:
      end = min(len(actual), b + cfg["follow_ms"] // MS)
      future = norm(actual[b:end])
      peak = float(future.max()) if len(future) else None
      if peak is not None:
        peaks.append(peak)
      events.append(
        dict(
          event=name + "_stall",
          start_ms=(offset + a) * MS,
          end_ms=(offset + b) * MS,
          duration_ms=(b - a) * MS,
          catchup_mm_s=peak,
          follow_ms=(end - b) * MS,
          catchup_at_ms=(offset + b + int(future.argmax()) + 1) * MS
          if len(future)
          else None,
          min_projected_mm_s=along[a:b].min(),
          ref_mm_s=speed[a:b].mean(),
        )
      )
    result.update(
      {
        name + "_" + k: v
        for k, v in dict(
          exposure_ms=exposure,
          count=len(stalls) if exposure else None,
          per_min=len(stalls) * 60000 / exposure if exposure else None,
          longest_ms=max(durations, default=0) if exposure else None,
          total_ms=sum(durations) if exposure else None,
          catchup_mm_s=max(peaks, default=None),
          status="eligible" if exposure else "speed_below_gate",
        ).items()
      }
    )
  return result, events


def stopping(goal, measured, direction, cfg):
  """At t=0 evaluate pose. Speed first becomes available after one new step."""
  err = (measured[:, :3] - goal[:3]) * 1000
  distance = norm(err)
  angles = angle(measured[:, 3:], np.tile(goal[3:], (len(err), 1)))
  v, omega = velocity(measured)
  quiet = (norm(v) <= cfg["speed_mm_s"]) & (omega <= cfg["angular_deg_s"])
  in_band = (distance <= cfg["position_mm"]) & (angles <= cfg["angle_deg"])
  full = in_band[1:] & quiet
  dwell = cfg["dwell_ms"] // MS

  def first(mask):
    return int(np.argmax(mask)) if mask.any() else None

  dwell_runs = runs(full, dwell)
  entered = first(in_band)
  calm = first(quiet)
  start = dwell_runs[0][0] if dwell_runs else None
  stable = dwell_runs[-1][0] if dwell_runs and dwell_runs[-1][1] == len(full) else None
  exits = runs(~full)
  departures = [(i, j) for i, j in exits if start is not None and i > start]
  status = (
    "short"
    if len(full) < dwell
    else "settled"
    if stable is not None
    else "quiet_off_target"
    if quiet[-dwell:].all() and not in_band[-1]
    else "unrecovered"
  )
  row = dict(
    initial_mm=distance[0],
    endpoint_mm=distance[-1],
    stop_status=status,
    peak_recovery_mm=distance.max(),
    first_in_band_ms=None if entered is None else entered * MS,
    first_quiet_ms=None if calm is None else (calm + 1) * MS,
    first_dwell_ms=None if start is None else (start + 1) * MS,
    settled_ms=None if stable is None else (stable + 1) * MS,
    not_settled=int(stable is None),
    unsettled_fraction=1 - full.mean(),
    band_exits=sum(1 for i, j in runs(~in_band) if i > 0),
    re_exits=len(departures),
  )
  if norm(direction) > 1e-6:
    axis = direction / norm(direction)
    along = err @ axis
    row.update(
      overshoot_mm=max(0.0, along.max()),
      lateral_peak_mm=norm(err - np.outer(along, axis)).max(),
      overshoot_at_ms=int(along.argmax()) * MS if along.max() > 0 else None,
    )
  return row, departures


def reversal(target, actual, center, start, end):
  """Interpolate the first velocity sign change in the incoming direction."""
  axis = target[center, :3] - target[center - 1, :3]
  axis = axis / norm(axis)
  rel = (actual[start : end + 1, :3] - target[center, :3]) @ axis * 1000
  v = np.diff(rel) * HZ
  changes = np.flatnonzero((v[:-1] > 0) & (v[1:] <= 0))
  lag = None
  if len(changes):
    k = changes[0]
    lag = (start + k + 0.5 + v[k] / (v[k] - v[k + 1]) - center) * MS
  return dict(
    reversal_lag_ms=lag,
    extra_reversals=max(0, len(changes) - 1),
    cut_mm=max(0.0, -rel.max()),
    rebound_mm=max(0.0, rel.max()),
    peak_accel_mm_s2=np.max(abs(np.diff(v))) * HZ,
    direction_changes=int((v[1:] * v[:-1] < 0).sum()),
  )


def joint_window(values, labels, first, width):
  """Worst axis and worst contiguous RMS window, with global time coordinates."""
  if not len(values):
    return {}
  axis_rms = np.sqrt(np.square(values).mean(0))
  i, j = np.unravel_index(abs(values).argmax(), values.shape)
  result = dict(
    rms=rms(values),
    worst_axis=labels[axis_rms.argmax()],
    worst_rms=axis_rms.max(),
    peak=abs(values[i, j]),
    peak_axis=labels[j],
    peak_ms=int(first + i) * MS,
    n=len(values),
  )
  if len(values) >= width:
    energy = np.square(values).mean(1)
    power = np.convolve(energy, np.ones(width) / width, mode="valid")
    result.update(
      short_rms=np.sqrt(power.max()),
      short_start_ms=(first + int(np.argmax(power)) - 1) * MS,
    )
  return result
