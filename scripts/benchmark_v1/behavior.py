"""Spatial pose errors and control diagnostics. All windows are half-open in source ticks."""

import numpy as np
from scipy.spatial.transform import Rotation as R

from .common import norm


def mean(x):
  return float(np.mean(x)) if len(x) else None


def rms(x):
  return float(np.sqrt(np.mean(np.square(x)))) if np.size(x) else None


def first(mask):
  j = np.flatnonzero(mask)
  return int(j[0]) if len(j) else None


def spans(mask, least=1):
  edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
  return [(int(i), int(j)) for i, j in edges.reshape(-1, 2) if j - i >= least]


def rot(x, y):
  return np.rad2deg((R.from_quat(x) * R.from_quat(y).inv()).as_rotvec())


def diff(p, q):
  return ((p[:, :3] - q[:, :3]) * 1000, rot(p[:, 3:], q[:, 3:]))


def vel(x):
  # At right endpoint. No zero at the first sample.
  return tuple(np.vstack(([np.nan] * 3, e * 200)) for e in diff(x[1:], x[:-1]))


def pairs(mask):
  return mask & np.r_[False, mask[:-1]]


def hold(ref, actual, valid):
  ids = np.flatnonzero(valid)
  if len(ids) < 2:
    return {}
  a = actual[ids]
  e, r = diff(a, ref[ids])
  m = R.from_rotvec(np.deg2rad(r)).mean()
  spread = (R.from_rotvec(np.deg2rad(r)) * m.inv()).magnitude()
  w = min(len(ids) // 2, 40)
  s, t = (R.from_quat(z[:, 3:]).mean() for z in (a[:w], a[-w:]))
  v, o = vel(actual)
  ok = pairs(valid)
  return dict(
    bias_mm=norm(e.mean(0)),
    vibration_mm=rms(norm(e - e.mean(0))),
    bias_deg=np.rad2deg(m.magnitude()),
    vibration_deg=rms(np.rad2deg(spread)),
    linear_rms=rms(norm(v[ok])),
    angular_rms=rms(norm(o[ok])),
    drift_mm=norm(a[-w:, :3].mean(0) - a[:w, :3].mean(0)),
    drift_deg=np.rad2deg((t * s.inv()).magnitude()),
    edge_ticks=w,
  )


def project(z, u):
  along = (z * u).sum(-1)
  return along, norm(z - along[:, None] * u)


def path(e, vt, va, mask, stable, angular=False):
  speed = norm(vt)
  valid = mask & (speed > (0.02 if angular else 0.2))
  if not valid.any():
    return {}, []
  u = vt / np.maximum(speed, 1e-8)[:, None]
  along, across = project(e, u)
  rate, side = project(va, u)
  steady = valid & stable
  events: list[dict] = []
  for a, b in spans(steady & (rate < 0.25 * speed), 5):
    # Stop the chase window at a gap or change of direction.
    end = min(len(valid), b + 30)
    bad = first(~mask[b:end] | ((u[b:end] * u[a]).sum(1) < 0.8))
    if bad is not None:
      end = b + bad
    peak = np.max(rate[b:end]) if end > b else None
    events.append(
      dict(
        start=a,
        end=b,
        duration_ms=(b - a) * 5,
        peak=peak,
        ratio=peak / speed[a] if peak is not None else None,
      )
    )
  old = spans(steady & (norm(va) < (8.59436692696 if angular else 35)), 5)
  return dict(
    moving_ticks=int(valid.sum()),
    cross_mean=mean(across[valid]),
    cross_rms=rms(across[valid]),
    cross_speed_rms=rms(side[valid]),
    along_bias=mean(along[valid]),
    speed_error_rms=rms((rate - speed)[valid]),
    reproduction=rate[valid].mean() / speed[valid].mean(),
    speed_std=rate[valid].std(),
    steady_ms=int(steady.sum()) * 5,
    near_count=len(events),
    near_ms=sum(x["duration_ms"] for x in events),
    old_near_count=len(old),
    old_near_ms=sum((j - i) * 5 for i, j in old),
    reverse_ms=int((steady & (rate < 0)).sum()) * 5,
    catchup_max=max((x["peak"] for x in events if x["peak"] is not None), default=None),
  ), events


def frequency(ref, actual, mask, channel, hz):
  if mask.sum() < 20:
    return {}
  x = diff(ref, np.repeat(ref[:1], len(ref), axis=0))[channel]
  y = diff(actual, np.repeat(ref[:1], len(ref), axis=0))[channel]
  z = x[mask] - x[mask].mean(0)
  if norm(np.ptp(z, 0)) < (0.01 if channel else 0.1):
    return {}
  axis = np.linalg.svd(z, full_matrices=False)[2][0]
  phase = 2 * np.pi * hz * np.arange(len(x))[mask] / 200
  design = np.column_stack((np.sin(phase), np.cos(phase), np.ones(len(phase))))
  v = np.stack([x[mask] @ axis, y[mask] @ axis], 1)
  a = np.linalg.lstsq(design, v, rcond=None)[0]
  amp = norm(a[:2].T)
  phi = np.arctan2(a[1], a[0])
  delta = np.angle(np.exp(1j * (phi[0] - phi[1])))
  if amp[0] < 0.0001:
    return {}
  return dict(
    hz=hz,
    reference_amplitude=amp[0],
    measured_amplitude=amp[1],
    gain=amp[1] / amp[0],
    bias=a[2, 1] - a[2, 0],
    phase_deg=np.degrees(delta) if amp[1] > 1.0e-5 else None,
    phase_ms=1000 * delta / (2 * np.pi * hz) if amp[1] > 1.0e-5 else None,
    residual=rms((v - design @ a)[:, 1]),
    ticks=int(mask.sum()),
  )


def stability(p, r, v, w, valid):
  entered = valid & (p <= 10) & (r <= 3)
  quiet = valid & (v <= 20) & (w <= 10)
  ok = entered & quiet
  stable = spans(ok, 20)
  f = stable[0][0] if stable else None
  depart = spans(valid & ~ok)
  after = [i for i, _ in depart if f is not None and i >= f + 20]

  def ms(i):
    return i * 5 if i is not None else None

  return dict(
    entry_ms=ms(first(entered)),
    quiet_ms=ms(first(quiet)),
    stable_ms=ms(f),
    settled=bool(stable) if valid.any() else None,
    exit_count=len(after) if stable else None,
    exit_ms=ms(after[0]) if after else None,
    final_in_band=bool(ok[-1]) if len(ok) and valid[-1] else None,
  )


def recover(ref, actual, mask, start, end, moving=False, tau=0.0):
  if end <= start or not mask[start:end].any():
    return dict(status="no_exposure")
  i = slice(start, end)
  ok = mask[i]
  x = ref if moving else np.tile(ref[start], (len(ref), 1))
  e, r = diff(actual, x)
  v, w = vel(actual)
  if moving:
    y, z = vel(x)
    v -= y
    w -= z
  p, d = norm(e[i]), norm(r[i])
  result = stability(p, d, norm(v[i]), norm(w[i]), ok)
  result.update(
    status="stable" if result["settled"] else "unsettled",
    initial_mm=p[0] if ok[0] else None,
    initial_deg=d[0] if ok[0] else None,
    max_mm=p[ok].max(),
    max_deg=d[ok].max(),
    total_ms=result["stable_ms"] + tau if result["settled"] else None,
    exposed=int(ok.sum()),
  )
  for key, channel in [("mm", 0), ("deg", 1)]:
    a = max(0, start - 20)
    u = diff(ref[start : start + 1], ref[a : a + 1])[channel][0]
    if norm(u) > 1.0e-5:
      vals = diff(actual[i], np.repeat(ref[start : start + 1], end - start, axis=0))[
        channel
      ][ok] @ (u / norm(u))
      result["overshoot_" + key] = max(0.0, vals.max())
  return result


def turn(ref, actual, mask, k, axis, channel, tau, left=0, right=None):
  a = max(k - 20, left)
  b = min(k + 50, len(actual), right if right is not None else len(actual))
  if b <= a or not mask[a:b].any():
    return dict(status="no_exposure", start=a, end=b)
  v = vel(actual)[channel][a:b] @ axis
  good = pairs(mask)[a:b]
  band = 2 if channel else 10
  signs = np.where(good & (v > band), 1, np.where(good & (v < -band), -1, 0))
  start = first(signs == 1)
  rev = spans((signs < 0) & (np.arange(len(v)) > (len(v) if start is None else start)))
  confirmed = [i for i, j in rev if j - i >= 5]
  first_rev = rev[0][0] if rev else None
  i = confirmed[0] if confirmed else None

  def offset(j):
    return None if j is None else (j + a - k) * 5

  x = diff(actual[a:b], np.tile(ref[k], (b - a, 1)))[channel] @ axis
  dx = np.diff(v) * 200
  ok = pairs(good)[1:]
  post = (np.arange(len(v)) >= (first_rev or 0)) & good
  back = max(0.0, v[post].max()) if first_rev is not None and post.any() else None
  return dict(
    start=a,
    end=b,
    status="confirmed" if i is not None else "missed",
    first_ms=offset(first_rev),
    confirm_ms=offset(i),
    confirm_end_ms=offset(i + 4) if i is not None else None,
    minus_tau_ms=offset(i) - tau if i is not None else None,
    extra_reversals=max(len(rev) - 1, 0),
    cut=max(0.0, -x[good].max()) if good.any() else None,
    overshoot=max(0.0, x[good].max()) if good.any() else None,
    rebound=back,
    impact=max(abs(dx[ok]), default=None),
  )


def joint_diffs(v, ok):
  for gap in (1, 6):
    m = 2 * gap
    full = np.full(v.shape, np.nan)
    if len(v) > m:
      mask = np.lib.stride_tricks.sliding_window_view(ok, m + 1).all(1)
      z = (v[m:] - 2 * v[gap:-gap] + v[:-m]) / (0.005**2 if gap == 1 else 1)
      full[m:][mask] = z[mask]
    yield full
