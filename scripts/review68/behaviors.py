"""Identical source windows for tracking, slow motion, holding and reversals."""

from collections import defaultdict

import numpy as np
from scipy.spatial.transform import Rotation

from mjlab.tasks.mz2603_teleop.standard_motion.metrics import (
  angle,
  norm,
  rms,
  stopping,
  velocity,
)

from .shared import SIDES
from .targets import spans


def local_delay(target, fk, a, b, c):
  """A diagnostic on long moving windows, never used to align any result."""
  if (b - a) * 5 < c["duration_ms"] or b + 30 >= len(fk):
    return None, "short"
  ref = target[a:b:4, :3]
  if norm(np.ptp(ref, axis=0)) * 1000 < c["excursion_mm"]:
    return None, "unexcited"
  x = fk[:, :3]
  costs = []
  for k in range(31):
    residual = x[a + k : b + k : 4] - ref
    costs.append((residual**2).sum())
    if k < 30:
      v = x[a + k + 1 : b + k + 1 : 4] - x[a + k : b + k : 4]
      f = np.arange(1, 5) / 5
      costs.extend(costs[-1] + 2 * f * (residual * v).sum() + f**2 * (v**2).sum())
  i = int(np.argmin(costs))
  if i in (0, 150):
    return None, "edge"
  if (
    np.min(np.array(costs)[abs(np.arange(151) - i) >= c["separation_ms"]])
    <= costs[i] * (1 + c["relative"]) + 1e-12
  ):
    return None, "flat_or_multimodal"
  return i, "identified"


def turn_result(v, points, origin, axis, a, k, c):
  """Require forward evidence, then a reverse crossing, then persistent reverse."""
  x = v @ axis
  band = c["turn_deadband_mm_s"]
  sign = np.where(x > band, 1, np.where(x < -band, -1, 0))
  nonzero = np.flatnonzero(sign)
  crossing = nonzero[1:][np.diff(sign[nonzero]) != 0]
  reverse = crossing[sign[crossing] < 0]
  first = int(reverse[0]) if len(reverse) else None
  confirm = c["turn_confirm_ms"] // 5
  stable = [i for i, _ in spans(sign < 0, confirm) if first is not None and i >= first]
  offset = (points - origin) @ axis * 1000
  return dict(
    first_reverse_ms=(a + first + 1 - k) * 5 if first is not None else None,
    confirmed_reverse_ms=(a + stable[0] + confirm - k) * 5 if stable else None,
    missed_turn=int(not stable),
    extra_crossings=int(np.sum(crossing > first)) if first is not None else None,
    rebound_mm=max(0, float(offset.max())),
    cut_mm=max(0, float(-offset.max())),
    impact_mm_s2=float(np.max(abs(np.diff(x))) * 200) if len(x) > 1 else None,
  )


def holding(ref, fk, v, w):
  p = fk[:, :3] * 1000
  mean = Rotation.from_quat(fk[:, 3:]).mean().as_quat()
  return dict(
    bias_mm=norm((p - ref[:, :3] * 1000).mean(0)),
    jitter_mm=rms(norm(p - p.mean(0))),
    jitter_deg=rms(angle(fk[:, 3:], np.tile(mean, (len(p), 1)))),
    drift_mm=norm(p[-1] - p[0]),
    drift_deg=angle(fk[:1, 3:], fk[-1:, 3:])[0],
    hand_speed_mm_s=norm(v).mean(),
    hand_spin_deg_s=w.mean(),
  )


def project(v, unit, desired):
  along = (v * unit).sum(1)
  lateral = norm(v - along[:, None] * unit)
  return along, dict(
    along_mm_s=along.mean(),
    lateral_rms_mm_s=rms(lateral),
    along_bias_mm_s=(along - desired).mean(),
    along_std_mm_s=along.std(),
    along_error_std_mm_s=(along - desired).std(),
    along_error_rms_mm_s=rms(along - desired),
    displacement_ratio=along.sum() / desired.sum() if desired.sum() > 0 else None,
  )


def near_stops(mask, below, v, unit, hand, flags, c):
  """Chase direction is frozen at the last near-stop interval."""
  for a, b in spans(mask & below, c["near_stop_ms"] // 5):
    j = min(len(mask), b + c["chase_ms"] // 5)
    following = v[b:j]
    forward = following @ unit[b - 1]
    speed = norm(following)
    turn = hand["labels"]["turn"][a:j].any()
    pause = hand["labels"]["linear_still"][a:j].any()
    guard = flags["guard"][a:j].any()
    missing = flags["refused"][a:j].any()
    yield dict(
      start_ms=a * 5,
      end_ms=b * 5,
      duration_ms=(b - a) * 5,
      follow_ms=(j - b) * 5,
      forward_peak_mm_s=forward.max() if len(forward) else None,
      speed_peak_mm_s=speed.max() if len(speed) else None,
      forward_at_ms=(b + 1 + int(forward.argmax())) * 5 if len(forward) else None,
      speed_at_ms=(b + 1 + int(speed.argmax())) * 5 if len(speed) else None,
      turn=bool(turn),
      pause=bool(pause),
      guard=bool(guard),
      refused=bool(missing),
      clean=not (guard or missing or pause or turn),
    )


def spans_for(hand, group, mask):
  if group == "after_stop":
    yield from ((a, b, d, None) for a, b, d in hand["stops"])
  elif group == "turn":
    yield from ((a, b, d, k) for k, a, b, d in hand["turns"])
  else:
    yield from ((a, b, None, None) for a, b in spans(mask))


def episodes(rec, target, hand, h, group, mask, v, w, c):
  """Event windows cannot bridge invalid gaps or move their own stop time."""
  for a, b, d, k in spans_for(hand, group, mask):
    if not mask[a:b].all() or b > rec["last"]:
      continue
    p = rec["fk"][a : b + 1, h]
    v1 = v[a:b]
    ref = target[a : b + 1, h]
    err = rec["error"][a + 1 : b + 1, h]
    if not np.isfinite(err).all():
      continue
    result = dict(
      start_ms=a * 5,
      end_ms=b * 5,
      position_mm=err[:, 0].mean(),
      angle_deg=err[:, 1].mean(),
      aligned_mm=err[:, 2].mean(),
      aligned_deg=err[:, 3].mean(),
      lag_ms=rec["lag"][h],
      yaw_range_rad=np.ptp(rec["w"]["body_state"][a : b + 1, 0]),
      pitch_range_rad=np.ptp(rec["w"]["body_state"][a : b + 1, 1]),
    )
    if group in ("hold", "held_hand", "transition"):
      result.update(holding(ref, p, v1, w[a:b]))
      if group == "held_hand":
        other = rec["error"][a + 1 : b + 1, 1 - h]
        result.update(
          moving_mm=other[:, 0].mean(),
          moving_deg=other[:, 1].mean(),
          moving_aligned_mm=other[:, 2].mean(),
        )
    elif group == "slow_steady":
      _, metrics = project(v1, hand["unit"][a:b], hand["linear"][a:b])
      result.update(metrics)
    elif group == "after_stop":
      result.update(stopping(ref[0], p, d, c["settle"])[0])
      if result["stop_status"] == "short":
        result["not_settled"] = None
    elif group == "turn":
      result.update(turn_result(v1, p[:, :3], target[k, h, :3], d, a, k, c))
      result["turn_ms"] = k * 5
      result["turn_j5"] = rms(rec["signals"][2][max(1, a) : b])
      result["short"] = a > k - c["turn_pre_ms"] // 5 or b < k + c["turn_post_ms"] // 5
    yield result


def analyze_hand(row, poses, h, hand, rec, common, c):
  base = dict(
    id=row["id"],
    session=row["session"],
    hand=SIDES[h],
    controller=rec["meta"]["controller"],
  )
  groups = []
  details = []
  stalls = []
  lags = []
  n = min(len(poses) - 1, rec["last"])
  if not n:
    return groups, details, stalls, lags
  fk = rec["fk"][:, h]
  v, w = velocity(fk[: n + 1])
  err = rec["error"][1 : n + 1, h]
  along = np.sum(v * hand["unit"][:n], axis=1)
  for mode in ("raw", "common"):
    ok = np.isfinite(err).all(1)
    if mode == "common":
      ok &= common[1 : n + 1, h] & common[:n, h]
    for key, target_mask in hand["labels"].items():
      mask = ok & target_mask[:n]
      if mode == "common" and key in ("held_hand", "moving_hand"):
        mask &= common[1 : n + 1, 1 - h] & common[:n, 1 - h]
      if not mask.any():
        continue
      tag = dict(base, group=key, scope=mode)
      values = err[mask]
      d = dict(
        tag,
        ticks=int(mask.sum()),
        segments=len(spans(mask)),
        lag_ms=rec["lag"][h],
        position_mm=values[:, 0].mean(),
        angle_deg=values[:, 1].mean(),
        aligned_mm=values[:, 2].mean(),
        aligned_deg=values[:, 3].mean(),
        actual_mm_s=norm(v[mask]).mean(),
        target_mm_s=hand["linear"][:n][mask].mean(),
      )
      if key in ("slow_steady", "legacy_move"):
        for definition, below in (
          ("absolute", norm(v) < c["old_absolute_mm_s"]),
          ("relative", along < c["relative_ratio"] * hand["linear"][:n]),
        ):
          if key == "legacy_move" and definition != "absolute":
            continue
          events = list(near_stops(mask, below, v, hand["unit"], hand, rec["flags"], c))
          stalls.extend(dict(tag, definition=definition, **x) for x in events)
          d[definition + "_n"] = len(events)
          d[definition + "_ms"] = sum(x["duration_ms"] for x in events)
          d[definition + "_longest_ms"] = max(
            (x["duration_ms"] for x in events), default=0
          )
      if key == "slow_steady":
        d.update(project(v[mask], hand["unit"][:n][mask], hand["linear"][:n][mask])[1])
      if key in (
        "hold",
        "transition",
        "held_hand",
        "moving_hand",
        "slow_steady",
        "after_stop",
        "turn",
      ):
        details.extend(
          dict(tag, **x) for x in episodes(rec, poses, hand, h, key, mask, v, w, c)
        )
      if key in ("steady", "slow_steady", "hold") and mode == "raw":
        for a, b in spans(mask):
          if key == "steady" and (b - a) * 5 < c["local"]["duration_ms"]:
            continue
          lag, status = local_delay(poses[:, h], fk, a, b, c["local"])
          lags.append(
            dict(
              tag,
              start_ms=a * 5,
              end_ms=b * 5,
              local_ms=lag,
              status=status,
              track_lag_ms=rec["lag"][h],
            )
          )
      groups.append(d)
  return groups, details, stalls, lags


DETAIL_METRICS = (
  "bias_mm",
  "jitter_mm",
  "jitter_deg",
  "drift_mm",
  "drift_deg",
  "hand_speed_mm_s",
  "hand_spin_deg_s",
  "moving_mm",
  "moving_deg",
  "moving_aligned_mm",
  "yaw_range_rad",
  "pitch_range_rad",
  "overshoot_mm",
  "first_in_band_ms",
  "first_quiet_ms",
  "first_dwell_ms",
  "settled_ms",
  "not_settled",
  "re_exits",
  "band_exits",
  "first_reverse_ms",
  "confirmed_reverse_ms",
  "missed_turn",
  "extra_crossings",
  "rebound_mm",
  "cut_mm",
  "impact_mm_s2",
  "turn_j5",
  "along_std_mm_s",
  "along_error_std_mm_s",
  "displacement_ratio",
)
WEIGHTED = (
  "position_mm",
  "angle_deg",
  "aligned_mm",
  "aligned_deg",
  "actual_mm_s",
  "target_mm_s",
  "along_mm_s",
  "along_bias_mm_s",
  "along_error_rms_mm_s",
  "lateral_rms_mm_s",
)


def aggregate(coverage, models, groups, details, stalls, total, c):
  bygroup = defaultdict(list)
  bywindow = defaultdict(list)
  bystall = defaultdict(list)

  def key(d):
    return d["hand"], d["group"], d["controller"], d["scope"]

  for r in groups:
    bygroup[key(r)].append(r)
  for r in details:
    bywindow[key(r)].append(r)
  for r in stalls:
    bystall[key(r)].append(r)
  for g in coverage:
    for model in models:
      for mode in ("raw", "common"):
        d = dict(hand=g["hand"], group=g["group"], controller=model, scope=mode)
        rows = bygroup[key(d)]
        wins = bywindow[key(d)]
        weights = np.array([r["ticks"] for r in rows])
        n = weights.sum()
        seconds = n * 0.005
        sessions = len({r["session"] for r in rows})
        d.update(
          trajectories=len(rows),
          sessions=sessions,
          segments=sum(r["segments"] for r in rows),
          seconds=seconds,
          fraction=n / total,
          episodes=len(wins),
          target_seconds=g["seconds"],
          status="NA"
          if not n
          else (
            "sparse"
            if sessions < c["sparse_sessions"] or seconds < c["sparse_seconds"]
            else "ok"
          ),
        )
        if n:
          for k in WEIGHTED:
            if k in rows[0]:
              a = np.array([r[k] for r in rows])
              d[k] = (
                np.sqrt(np.average(a * a, weights=weights))
                if "rms" in k
                else np.average(a, weights=weights)
              )
          for k in DETAIL_METRICS:
            samples = [
              r[k] for r in wins if r.get(k) is not None and not r.get("short")
            ]
            if samples:
              d[k] = np.mean(samples)
              d[k + "_n"] = len(samples)
          if g["group"] == "after_stop":
            d["short_n"] = sum(w["stop_status"] == "short" for w in wins)
          for definition in ("absolute", "relative"):
            prefix = definition + "_"
            if prefix + "n" not in rows[0]:
              continue
            events = [x for x in bystall[key(d)] if x["definition"] == definition]
            d[prefix + "n"] = len(events)
            d[prefix + "clean_n"] = sum(x["clean"] for x in events)
            d[prefix + "per_min"] = len(events) * 60 / seconds
            d[prefix + "ms"] = sum(x["duration_ms"] for x in events)
            d[prefix + "longest_ms"] = max(
              (x["duration_ms"] for x in events), default=0
            )
            for field in ("forward_peak_mm_s", "speed_peak_mm_s"):
              d[prefix + field] = max(
                (x[field] for x in events if x[field] is not None), default=None
              )
        yield d
