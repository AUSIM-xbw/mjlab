"""Deterministic Cartesian targets. Distances in mm, times in seconds."""

import numpy as np

from mjlab.tasks.mz2603_teleop.standard_motion.cases import ramp

from .space import HZ, Outside


def window(a, b):
  return [round(HZ * a), round(HZ * b)]


def clock(duration):
  return np.arange(round(HZ * duration) + 1) / HZ


def smooth(x):
  u = np.clip(x, 0, 1)
  return u**3 * (10 + u * (-15 + 6 * u))


def excursion(t, start, duration, stay):
  return smooth((t - start) / duration) - smooth(
    (t - start - duration - stay) / duration
  )


def case(suite, kind, label, xyz, windows, waist=None, **params):
  xyz = np.array(xyz, dtype=float)
  xyz[0] = xyz[-1] = 0
  if waist is None:
    waist = np.zeros((len(xyz), 2))
  return dict(
    suite=suite,
    scenario=kind,
    pair=f"{kind}_{label}",
    windows=windows,
    parameters=params,
    xyz=xyz,
    waist=waist,
  )


def calibrations(seed):
  for j in range(4):
    rng = np.random.default_rng(seed + j)
    t = clock(6)
    u = (t - 0.6)[:, None]
    freq = rng.uniform(0.55, 0.85, 3)
    y = np.sin(
      2 * np.pi * (freq * u + u * u * rng.uniform(0.034, 0.056, 3))
      + rng.uniform(-3, 3, 3)
    )
    envelope = smooth(u / 0.7) * smooth((5.4 - t[:, None]) / 0.7)
    d = envelope * (np.array([40, 25, 34]) + np.array([42, 46, 40]) * y)
    yield case(
      "Calibration8",
      "chirp",
      str(j + 1),
      d,
      {"active": window(0.6, 5.4)},
      seed=seed + j,
    )


def standards():
  # All motion envelopes start and end at rest, with an uninterrupted control history.
  for label, pt, hip in [
    ("near", [60, 40, 20], [0, 0]),
    ("outer", [40, 320, 120], [0, 0.1]),
    ("high", [200, 40, 320], [0, 0]),
    ("low", [120, 60, -100], [0, 0.2]),
    ("inner", [180, -180, 140], [-0.1, 0.1]),
    ("back", [-200, 40, 20], [0, 0]),
    ("forward", [400, 20, 0], [-0.2, 0.3]),
  ]:
    t = clock(8)
    u = excursion(t, 0.5, 1.75, 3.5)[:, None]
    yield case(
      "B2", "S01", label, u * pt, {"hold": window(3, 5.6)}, u * hip, region=label
    )

  for k, axis in enumerate("XYZ"):
    for speed in (20, 50, 100):
      # Integrated half-cosine acceleration, two steady windows, equal distance.
      a = 0.3
      b = min(2.5, 115 / speed - a)
      span = b + 2 * a
      t = clock(2 * span + 2)

      x = speed * (ramp(t - 0.5, a, b, a) - ramp(t - 1.5 - span, a, b, a))
      yield case(
        "B2",
        "S02",
        f"{axis}_{speed}",
        x[:, None] * np.eye(3)[k],
        {
          "cruise_out": window(0.5 + a, 0.5 + a + b),
          "cruise_back": window(1.5 + span + a, 1.5 + span + a + b),
        },
        speed_mm_s=speed,
        axis=axis,
      )
    for hz in (0.25, 0.5, 1.0, 2.0):
      end = 1.5 + 3 / hz
      t = clock(end + 1.5)
      y = (
        24 * np.sin(2 * np.pi * hz * (t - 1.5)) * smooth(t - 0.5) * smooth(end + 1 - t)
      )
      yield case(
        "B2",
        "S03",
        f"{axis}_{hz:g}",
        y[:, None] * np.eye(3)[k],
        {"cycles": window(1.5, end)},
        hz=hz,
        axis=axis,
      )

  for label, ramp_s in [("soft", 1.8), ("fast", 0.8)]:
    t = clock(2 * ramp_s + 4)
    u = excursion(t, 0.5, ramp_s, 3)[:, None]
    yield case(
      "B2",
      "S04",
      label,
      u * [100, 60, 70],
      {"hold": window(0.5 + ramp_s, 3.5 + ramp_s)},
      ramp_s=ramp_s,
    )
  for hz in (0.5, 1.25):
    end = 1.5 + 3 / hz
    t = clock(end + 1.5)
    y = smooth(t - 0.5) * smooth(end + 1 - t) * np.sin(2 * np.pi * hz * (t - 1.5))
    reversals = [round(HZ * (1.5 + (0.25 + i / 2) / hz)) for i in range(6)]
    yield case(
      "B2",
      "S05",
      f"{hz:g}",
      y[:, None] * [40, 20, -15],
      {"active": window(1.5, end)},
      reversals=reversals,
      channel="p",
      hz=hz,
    )

  for label, d in [
    ("arc", [75, 75, 0]),
    ("curve", [80, 75, 50]),
    ("fine", [14, 9, 12]),
  ]:
    t = clock(7)
    u = 2 * np.pi * smooth((t - 1) / 5)
    y = np.stack([1 - np.cos(u), np.sin(u), np.sin(2 * u)], axis=1) * d
    yield case("B2", "S06", label, y, {"active": window(1, 6)}, control="S01_control")

  for label, pt, hip in [
    ("far", [500, 0, 0], [-0.436332313, 0.41887902]),
    ("outer", [0, 440, 0], [0.1, 0.2]),
    ("down", [140, 120, -120], [0, 0.2]),
    ("cross", [320, -280, 80], [-0.25, 0.15]),
    ("diagonal", [300, 320, 220], [0, 0.2]),
  ]:
    t = clock(8)
    u = excursion(t, 0.5, 2.75, 1.5)[:, None]
    yield case(
      "B2",
      "S07",
      label,
      u * pt,
      {"active": window(0.5, 7.5), "dwell": window(3.6, 4.7)},
      u * hip,
      control="S01_control",
      region=label,
    )

  # Recovery from real tracking error after an in-domain manoeuvre. No artificial jump.
  for label, duration in [("soft", 1.2), ("brisk", 0.6)]:
    t = clock(5 + 2 * duration)
    u = excursion(t, 0.5, duration, 3.5)[:, None]
    yield case(
      "B2",
      "S08",
      label,
      u * [90, 60, 80],
      {"recovery": window(0.5 + duration, 4 + duration)},
      ramp_s=duration,
    )


def regions(space, count=64):
  """Farthest-first sampling over the shared, reachable two-sided grid."""
  select = space.allowed.all(axis=0)
  xyz = space.grid[select].astype(float)
  ids = np.flatnonzero(select)
  score = np.sum(xyz**2, axis=1)
  chosen = []
  for _ in range(count):
    j = score.argmax()
    chosen.append(ids[j])
    score = np.minimum(score, ((xyz - xyz[j]) ** 2).sum(axis=1))
  yield from enumerate(chosen)


def sweep(space, k, i):
  # Use the same speed pair and waist choices on both sides. No model in the loop.
  unit = space.grid[i].astype(float)
  for scale in (1.0, 0.9, 0.78, 0.65, 0.5, 0.4):
    target = space.step * np.rint(unit * scale / space.step)
    offsets = [0, 100, 180, 240] if unit[1] < -160 and unit[0] < 100 else [0]
    for shift in offsets:
      yield from variants(space, k, unit, target + [shift, 0, 0], scale)


def variants(space, k, unit, target, scale):
  direction = np.roll(target, 1) * np.array([-1, 1, -1])
  direction = direction / max(np.linalg.norm(direction), 1)
  try:
    idx = space.cells(np.array([target]), 0)[0]
  except Outside:
    return
  hips = space.hips[space.valid[:, 0, idx]]
  order = np.argsort(np.linalg.norm(hips, axis=1), kind="stable")
  # Smoothly bend the outbound and return paths in opposite directions.
  bends = [(min(np.linalg.norm(target) * 0.25, 85), 0)]
  if target[1] < -100 and target[0] < 160:
    bends += [(0, 150)]
  bends.append((0, 0))
  for bend, detour in bends:
    duration = 2.5
    t = clock(7)
    u = excursion(t, 0.5, duration, 1)[:, None]
    curve = u
    d = u * target + np.sin(curve * np.pi) * (
      bend * direction * np.sign(3.5 - t[:, None]) + [detour, 0, 0]
    )
    try:
      space.cells(d, 0)
      space.cells(d, 1)
    except Outside:
      continue
    for w in hips[order[:4]]:
      yield case(
        "B3",
        "sweep",
        f"{k:02d}",
        d,
        {"out": window(0.5, 3), "dwell": window(3.25, 4), "return": window(4, 6.5)},
        u * w,
        target_mm=target,
        proposal_mm=unit,
        scale=scale,
        bend_mm=bend,
        detour_mm=detour,
      )
  # Alternatives are tried until one matched pair passes the geometric checks.


def faster(base):
  # Exact every-other-sample geometry. Speed doubles, including the approach.
  return dict(
    base,
    pair=base["pair"] + "_fast",
    xyz=base["xyz"][::2],
    waist=base["waist"][::2],
    windows={k: [a // 2, b // 2] for k, (a, b) in base["windows"].items()},
    parameters=dict(base["parameters"], speed_of=base["pair"], time_scale=2),
  )


def continuous(seed):
  for k in range(3):
    duration = 24 + 6 * k
    t = clock(duration)
    rng = np.random.default_rng(seed + 100 + k)
    xyz = np.zeros((len(t), 3))
    waist = np.zeros((len(t), 2))
    wins = {}
    for j in range(4 + k):
      pt = np.array([[95, 40, 70], [30, 110, 70], [100, -60, 40], [-40, 60, -30]])[
        (k + j) % 4
      ]
      phase = rng.uniform(-np.pi, np.pi, 3)
      u = (t - 0.5 - 6 * j) / 5
      a = smooth(u * 3) * smooth((1 - u) * 3)
      y = a[:, None] * (
        pt + np.sin(2 * np.pi * u[:, None] * [1, 2, 3] + phase) * [26, 35, 26]
      )
      xyz += y
      wins[f"segment_{j + 1}"] = window(0.5 + 6 * j, 5.5 + 6 * j)
    wins["first_half"] = window(0, duration / 2)
    wins["second_half"] = window(duration / 2, duration)
    yield case("B5", "continuous", str(duration), xyz, wins, waist, seed=seed + 100 + k)
