"""Target-only offline segmentation. Masks index transitions (i,i+1], never tail."""

from collections import defaultdict

import numpy as np
from mz2603_rl_smooth import intervals, norm, velocity, windows
from scipy.ndimage import uniform_filter1d

from .shared import SIDES, input_data, read, save, sealed, sha, table

SPEED = ("still", "slow", "medium", "fast")
DIRECTIONS = ("x+", "y+", "z+", "x-", "y-", "z-")


def spans(mask, minimum=1):
  return [(int(i), int(j)) for i, j in intervals(mask, minimum)]


def sustained(mask, minimum):
  out = np.zeros(len(mask), bool)
  for i, j in spans(mask, minimum):
    out[i:j] = True
  return out


def schmitt(x, cuts, hysteresis, dwell):
  """Retrodate a transition only after a sustained crossing of the band."""
  out = np.zeros(len(x), np.int8)
  for threshold in cuts:
    rise = x >= threshold * (1 + hysteresis)
    fall = x < threshold * (1 - hysteresis)
    switch = np.zeros(len(x), int)
    for k, mask in ((1, rise), (-1, fall)):
      for a, _ in spans(mask, dwell):
        switch[a] = k
    if not switch[0]:
      switch[0] = 1 if np.median(x[:dwell]) >= threshold else -1
    index = np.maximum.accumulate(np.where(switch != 0, np.arange(len(x)), 0))
    out += switch[index] > 0
  return out


def steady(v, speed, width, coherence, minimum):
  total = windows(v, width)
  distance = windows(speed, width)
  valid = (windows((speed > minimum).astype(int), width) == width) & (
    norm(total) > coherence * distance
  )
  valid[: width - 1] = False
  return valid


def target_hand(p, c):
  dt = c["dt_ms"]

  def t(k):
    return c[k] // dt

  def smooth(a):
    return uniform_filter1d(a, c["smoothing_ticks"], axis=0, mode="nearest")

  v, omega = velocity(p.astype(float))
  v *= 1000
  speed = norm(v)
  linear = np.maximum(0, smooth(speed))
  angular = np.maximum(0, smooth(np.degrees(omega)))
  vec = smooth(v)
  unit = vec / np.maximum(norm(vec)[:, None], 1e-12)
  a = schmitt(linear, c["speed_mm_s"], c["hysteresis"], t("dwell_ms"))
  b = schmitt(angular, c["spin_deg_s"], c["hysteresis"], t("dwell_ms"))
  labels = {f"linear_{key}": a == i for i, key in enumerate(SPEED)}
  labels.update({f"angular_{key}": b == i for i, key in enumerate(SPEED)})
  quiet = (a == 0) & (b == 0)
  active = sustained((a >= 2) | (b >= 2), t("direction_ms"))
  labels["pure_rotation"] = sustained((a == 0) & (b >= 2), t("direction_ms"))
  for key in ("transition", "hold", "start", "deceleration", "after_stop", "turn"):
    labels[key] = np.zeros(len(a), bool)
  stops = []
  for i, j in spans(quiet, t("dwell_ms")):
    if j - i >= t("static_ms"):
      labels["transition"][i : i + t("transition_ms")] = True
      labels["hold"][i + t("transition_ms") : j] = True
    back = max(0, i - t("decel_ms"))
    if i - back == t("decel_ms") and linear[back:i].max() > c["stop_entry_mm_s"]:
      labels["deceleration"][back:i] = True
      labels["after_stop"][i:j] = True
      stops.append((i, j, vec[back:i].mean(0)))
    if (
      j + t("start_ms") <= len(a)
      and linear[j : j + t("start_ms")].max() > c["stop_entry_mm_s"]
    ):
      labels["start"][j : j + t("start_ms")] = True
  width = t("direction_ms")
  coherent = norm(windows(v, width)) > c["coherence"] * windows(speed, width)
  coherent[: width - 1] = False
  stable = (
    coherent & (linear >= c["slow_min_mm_s"]) & (norm(vec) >= linear * c["coherence"])
  )
  labels["steady"] = sustained(stable, t("dwell_ms"))
  labels["slow_steady"] = sustained(stable & (a == 1), t("slow_dwell_ms"))
  labels["legacy_move"] = steady(v, speed, width, c["coherence"], c["slow_min_mm_s"])
  # Two non-overlapping target velocities around each turn, clustered around
  # the maximum change. Only the target decides the time and projection axis.
  width = t("turn_half_ms")
  sumv = np.vstack((np.zeros(3), v.cumsum(0)))
  avg = (sumv[width:] - sumv[:-width]) / width
  before, after = avg[:-width], avg[width:]
  cos = (before * after).sum(1) / np.maximum(norm(before) * norm(after), 1e-12)
  turns = []
  for i, j in spans(
    (cos <= c["turn_cos"])
    & (norm(before) > c["slow_min_mm_s"])
    & (norm(after) > c["slow_min_mm_s"])
  ):
    k = i + int(cos[i:j].argmin())
    center = k + width
    if turns and center - turns[-1][0] < t("turn_pre_ms"):
      continue
    lo = max(0, center - t("turn_pre_ms"))
    hi = min(len(v), center + t("turn_post_ms"))
    labels["turn"][lo:hi] = True
    turns.append((center, lo, hi, before[k] / norm(before[k])))
  axis = np.argmax(abs(vec), axis=1)
  direction = axis + 3 * (vec[np.arange(len(v)), axis] < 0)
  for i, key in enumerate(DIRECTIONS):
    labels[key] = sustained((direction == i) & (a > 0), t("dwell_ms"))
  for key, x, cut in (
    (("near", "far"), 1000 * norm(p[1:, :2]), c["workspace_xy_mm"]),
    (("low", "high"), 1000 * p[1:, 2], c["workspace_z_mm"]),
  ):
    band = schmitt(x, [cut], c["hysteresis"] / 4, t("dwell_ms"))
    labels[key[0]] = band == 0
    labels[key[1]] = band == 1
  return dict(
    labels=labels,
    linear=linear,
    angular=angular,
    v=v,
    unit=unit,
    active=active,
    turns=turns,
    stops=stops,
  )


def label(poses, c):
  hands = [target_hand(p, c) for p in poses.transpose(1, 0, 2)]
  for h, d in enumerate(hands):
    other = hands[1 - h]
    masks = d["labels"]
    for name, mask in (
      ("held_hand", masks["hold"] & other["active"]),
      ("moving_hand", d["active"] & other["labels"]["hold"]),
      ("both_move", d["active"] & other["active"]),
    ):
      masks[name] = sustained(mask, c["dwell_ms"] // c["dt_ms"])
  return hands


def coverage(rows, c):
  counts = defaultdict(list)
  values = []
  for row in rows:
    poses = input_data(row)["poses"]
    for side, hand in zip(SIDES, label(poses, c), strict=True):
      values.append(np.stack((hand["linear"], hand["angular"]), axis=1))
      for key, mask in hand["labels"].items():
        counts[side, key].append(
          (row["id"], row["session"], len(spans(mask)), int(mask.sum()))
        )
  total = sum(r["samples"] - 1 for r in rows)
  result = []
  for (side, key), items in counts.items():
    ids, sessions, episodes, n = zip(*items, strict=True)
    seconds = sum(n) * 0.005
    ns = len({s for s, k in zip(sessions, n, strict=True) if k})
    result.append(
      dict(
        hand=side,
        group=key,
        trajectories=sum(i > 0 for i in n),
        sessions=ns,
        segments=sum(episodes),
        seconds=seconds,
        fraction=sum(n) / total,
        sparse=ns < c["sparse_sessions"] or seconds < c["sparse_seconds"],
        ids=" ".join(str(i) for i, k in zip(ids, n, strict=True) if k),
      )
    )
  return result, np.percentile(
    np.concatenate(values), [1, 5, 25, 50, 75, 95, 99], axis=0
  )


if __name__ == "__main__":
  import sys
  from pathlib import Path

  from .shared import HERE

  root = Path(sys.argv[1])
  path = HERE / "thresholds.json"
  rows = sealed(root / "manifest.json")["rows"]
  result, percentiles = coverage(rows, read(path))
  table(root / "target_coverage.csv", result)
  save(
    root / "target_freeze.json",
    dict(
      config=sha(path),
      implementation=sha(__file__),
      percentiles=percentiles,
      p=[1, 5, 25, 50, 75, 95, 99],
      coverage=sha(root / "target_coverage.csv"),
    ),
  )
