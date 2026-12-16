"""Measured movement audit on complete frozen E3 waves. Never adjusts the score."""

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import uniform_filter1d

DT = 5_000_000
AXES = np.r_[0:2, 3:17]
HZ = 200
HANDS = ("left", "right")


def read(path):
  return json.loads(Path(path).read_text())


def verify(path, digest):
  with Path(path).open("rb") as f:
    if hashlib.file_digest(f, "sha256").hexdigest() != digest:
      raise ValueError(f"Changed evidence: {path}")
  return path


def intervals(mask, length):
  edges = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(int)))
  return [(int(i), int(j)) for i, j in edges.reshape(-1, 2) if j - i >= length]


def norm(x):
  return np.linalg.norm(x, axis=-1)


def rms(x):
  return float(np.sqrt(np.mean(np.square(x), dtype=float))) if x.size else None


def velocity(pose):
  quat = pose[:, 3:]
  unit = quat / np.maximum(norm(quat)[:, None], 1e-9)
  dot = np.sum(unit[1:] * unit[:-1], axis=1)
  return np.diff(pose[:, :3], axis=0) * HZ, 2 * HZ * np.arccos(np.clip(abs(dot), 0, 1))


def windows(a, width):
  cs = np.cumsum(np.concatenate((np.zeros_like(a[:1]), a)), axis=0)
  out = np.zeros_like(a)
  out[width - 1 :] = cs[width:] - cs[:-width]
  return out


def target_masks(clock, target, guard, side):
  """Assign intervals to control ticks from source stamps; never join two packets across gaps."""
  time = target["target_stamp_ns"] - target["target_available_ns"][0]
  x = target["poses"][:, side].astype(float)
  raw_v, raw_w = velocity(x)
  # Map the latest complete source interval to the state endpoint. This is
  # offline classification only. Network input is determined by host arrival.
  tick = np.searchsorted(clock[1:], time[1:])
  ok = (time[1:] > 0) & (tick < len(guard)) & (np.diff(time) == DT)
  ok &= np.isfinite(x[1:]).all(1) & np.isfinite(x[:-1]).all(1)
  ok &= (norm(x[1:, 3:]) > 1e-8) & (norm(x[:-1, 3:]) > 1e-8)
  idx = tick[ok]
  if len(np.unique(idx)) != len(idx):
    raise ValueError("Ambiguous source clock")
  v = np.zeros((len(guard), 3))
  w = np.zeros(len(guard))
  valid = np.zeros(len(guard), bool)
  v[idx] = raw_v[ok]
  w[idx] = raw_w[ok]
  valid[idx] = True
  valid &= ~guard
  speed = norm(v)
  coherent = norm(windows(v, 16)) > 0.93 * windows(speed, 16)
  move = (windows((valid & (speed > 0.08)).astype(int), 16) == 16) & coherent
  back = windows(v, 10) / 10
  future = np.zeros_like(v)
  future[:-10] = back[10:]
  flip = (
    (np.sum(back * future, axis=1) < 0) & (norm(back) > 0.08) & (norm(future) > 0.08)
  )
  full = windows(valid.astype(int), 20) == 20
  flip[:-10] &= full[10:]
  flip[-10:] = False
  still = valid & (speed < 0.035) & (w < 0.15)
  hold = np.zeros(len(guard), bool)
  stops = []
  for i, j in intervals(still, 24):
    hold[i + 16 : j] = True
    if i >= 20 and valid[i - 20 : i].all() and speed[i - 20 : i].max() > 0.15:
      stops.append((i, j))
  return (
    dict(
      hold=hold,
      slow=valid & (speed >= 0.035) & (speed < 0.2),
      cruise=valid & (speed >= 0.2) & (speed < 0.8),
      fast=valid & (speed >= 0.8),
      reversal=flip,
      missing_or_guard=~valid,
    ),
    move,
    stops,
  )


def joint_signals(clock, state):
  if (
    clock[0] != 0 or not (np.diff(clock) == DT).all() or state.shape != (len(clock), 59)
  ):
    raise ValueError("Expected a complete 5 ms trajectory")
  if not np.isfinite(state).all():
    raise ValueError("Non-finite measured feedback")
  v = state[:, 19 + AXES].astype(float)
  a = np.diff(v, axis=0) * HZ
  jerk = np.diff(a, axis=0) * HZ
  high = (v - uniform_filter1d(v, 9, axis=0))[4:-4]
  return v[1:], a, jerk, high


def events(x):
  return dict(
    n=len(x),
    total_ms=sum(i["ms"] for i in x),
    longest_ms=max((i["ms"] for i in x), default=0),
    peak_after_m_s=max((i["peak_after_m_s"] for i in x), default=None),
  )


def hand_report(clock, state, guard, target, side, v, a, jerk, pool):
  masks, move, stops = target_masks(clock, target, guard, side)
  pose = state[:, 38 + 7 * side : 45 + 7 * side].astype(float)
  vel, omega = velocity(pose)
  speed = norm(vel)
  high = norm(vel - uniform_filter1d(vel, 9, axis=0))
  arm = slice(2 + 7 * side, 9 + 7 * side)
  p = pose[1:, :3]
  stall = []
  for i, j in intervals(move & (speed < 0.035), 5):
    stall.append(
      dict(
        t_s=i / HZ,
        ms=(j - i) * 5,
        peak_after_m_s=float(speed[j : j + 30].max(initial=0)),
      )
    )
  settling = []
  for i, j in stops:
    runs = intervals((speed[i:j] < 0.05) & (omega[i:j] < 0.25), 6)
    settling.append(
      dict(
        t_s=i / HZ,
        length_ms=(j - i) * 5,
        first_quiet_ms=runs[0][0] * 5 if runs else None,
        excursion_mm=float(1000 * norm(p[i:j] - p[i]).max()),
      )
    )
  # Velocity changes and early stopping can cancel at the wrist. Retain both.
  group = {}
  for name, mask in masks.items():
    tick = np.flatnonzero(mask)
    tick = tick[(tick >= 4) & (tick < len(speed) - 4)]
    j = jerk[tick - 1, arm]
    rest = name == "hold"
    stats = dict(
      n=len(tick),
      speed=rms(speed[tick]),
      omega=rms(omega[tick]),
      arm_jerk=rms(j),
      high_v=rms(high[tick]),
      arm_v=rms(v[tick, arm]),
      arm_a=rms(a[tick, arm]),
    )
    if rest:
      stats["waist_v"] = rms(v[tick, :2])
    group[name] = stats
    pool.setdefault(name, []).append(stats)
  hp = p - uniform_filter1d(p, 9, axis=0)
  return dict(
    stalls=stall,
    move_ticks=int(move.sum()),
    stops=settling,
    strata=group,
    max_speed=float(speed.max()),
    max_omega=float(omega.max()),
    peak_high_mm=float(norm(hp[4:-4]).max() * 1000),
  )


def norm_report(parts):
  x = np.concatenate(parts)
  return dict(
    rms=rms(x),
    p95=float(np.percentile(x, 95)),
    p99=float(np.percentile(x, 99)),
    peak=float(x.max()),
  )


def pooled(records):
  n = sum(x["n"] for x in records)
  y = dict(n=n)
  for k in records[0]:
    if k != "n":
      y[k] = (
        float(np.sqrt(sum(x["n"] * (x[k] or 0) ** 2 for x in records) / n))
        if n
        else None
      )
  return y


def analyze(rows, tag, root, controls, teacher):
  raw = {}
  detail: list[dict[str, Any]] = []
  strata = {}
  stalls = []
  stops = []
  for row in rows:
    idx = row["id"]
    if tag == "Teacher":
      meta = teacher[idx]
      path = meta["path"]
    else:
      meta = read(root / tag / f"{idx}.json")
      if not meta["complete"] or meta["failure"] or meta["dagger"]:
        raise ValueError("Incomplete run")
      path = meta["pack"]
    with np.load(verify(path, meta["sha256"])) as wave:
      clock = wave["body_state_ns"]
      state = wave["body_state"]
      v, a, jerk, high = joint_signals(clock, state)
      if len(v) != row["ticks"]:
        raise ValueError("Truncated measurement")
      with np.load(controls / "H50" / f"{idx}.npz") as base:
        guard = base["host"][:, 3].astype(bool)
      # Keep the reference windows common. Report a candidate's different
      # host decisions separately, never excise these from the raw statistics.
      guard_delta = (
        int(np.count_nonzero(guard != (wave["host"][:, 3] != 0)))
        if "host" in wave
        else None
      )
      with np.load(verify(row["input"], row["input_sha256"])) as inp:
        hands = {
          h: hand_report(clock, state, guard, inp, i, v, a, jerk, strata)
          for i, h in enumerate(HANDS)
        }
    for name, hand in hands.items():
      stalls.extend(dict(id=idx, hand=name, **e) for e in hand["stalls"])
      stops.extend(hand["stops"])
    rec = dict(
      id=idx,
      source=str(path),
      guard_difference_ticks=guard_delta,
      ticks=len(v),
      hands=hands,
      low=int(((state[1:, 1] >= 0) & (state[1:, 1] < 0.025)).sum()),
    )
    for part, sl in [("arms", slice(2, 16)), ("waist", slice(0, 2))]:
      for kind, array in [("a", a), ("jerk", jerk), ("v", v), ("hf_v", high)]:
        k = part + "_" + kind
        arr = abs(array[:, sl])
        raw.setdefault(k, []).append(arr.astype(np.float32).ravel())
        t, j = np.unravel_index(np.argmax(arr), arr.shape)
        rec[k] = dict(
          rms=rms(arr),
          peak=float(arr[t, j]),
          axis=int(j + sl.start),
          t_s=float(t + dict(a=1, jerk=2, v=1, hf_v=4)[kind]) / HZ,
        )
    detail.append(rec)
  result = {k: norm_report(x) for k, x in raw.items()}
  settled = [s["first_quiet_ms"] for s in stops if s["first_quiet_ms"] is not None]
  result.update(
    stalls=events(stalls),
    move_ticks=sum(h["move_ticks"] for r in detail for h in r["hands"].values()),
    ticks=sum(x["ticks"] for x in detail),
    low=sum(x["low"] for x in detail),
    stops=dict(
      n=len(stops),
      settled=len(settled),
      median_ms=float(np.median(settled)) if settled else None,
    ),
    strata={k: pooled(x) for k, x in strata.items()},
  )
  return dict(summary=result, recordings=detail)


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("e3", type=Path)
  p.add_argument("dest", type=Path)
  p.add_argument("--h50-e3", type=Path)
  p.add_argument("--protocol", required=True, type=Path)
  p.add_argument("--tags", nargs="+")
  args = p.parse_args()
  rows = read(args.e3 / "recipe.json")
  controls = args.h50_e3 or args.e3
  if rows["rows"] != read(controls / "recipe.json")["rows"]:
    raise ValueError("Different replay sets")
  protocol = read(args.protocol)["validation"]
  teacher = {x["id"]: x["A0"] for group in protocol.values() for x in group}
  args.dest.mkdir(exist_ok=True, parents=True)
  for tag in args.tags or ["Teacher", *rows["models"]]:
    report = {}
    for g, n in (("fixed", 31), ("new", 29)):
      group = [x for x in rows["rows"] if x["cohort"] == g]
      if len(group) != n:
        raise ValueError("Incomplete Validation")
      report[g] = analyze(group, tag, args.e3, controls, teacher)
      res = report[g]["summary"]
      print(
        tag,
        g,
        *(round(res[k]["rms"], 2) for k in ("arms_jerk", "waist_jerk")),
        res["stalls"],
        res["stops"],
        res["strata"]["hold"]["n"],
        flush=True,
      )
    with (args.dest / f"{tag}.json").open("x") as f:
      json.dump(report, f, allow_nan=False, indent=2)


if __name__ == "__main__":
  main()
