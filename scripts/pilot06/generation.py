"""Synthetic-only D2/D3/D4. The generator has no controller inputs or scores."""

import argparse
import multiprocessing as mp
import subprocess
import time
from collections import Counter

import numpy as np
import torch
from benchmark_v1.common import angle, checked, load, norm, read, save, sha, table
from benchmark_v1.generate import (
  AXES,
  Geometry,
  boundary_check,
  certify,
  grid,
  move,
  ramp,
  smooth,
  span,
)

from .bank import fk
from .base import BINS, BV, COUNTS, KINDS, ROOT, SEED, STAMPS, TAIL, N, T, identity


def unit(x):
  return np.asarray(x) / norm(np.asarray(x))


def signfix(p):
  z = p[..., 3:]
  z /= norm(z)[..., None]
  z[1:] *= np.cumprod(np.where((z[1:] * z[:-1]).sum(2) < 0, -1.0, 1.0), axis=0)[
    ..., None
  ]
  return p


def write(root, item, q, p, n=N):
  p = signfix(p[:n].copy())
  assert np.isfinite(p).all() and p.shape == (n, 3, 7)
  jump = float(norm(np.diff(p[:, :2, :3], axis=0)).max() * 1000)
  assert jump <= 22.5 + 1e-9, jump
  f = root / "targets" / (item["id"] + ".npz")
  f.parent.mkdir(parents=True, exist_ok=True)
  np.savez_compressed(
    f, poses=p, stamp_ns=STAMPS[:n], available_ns=STAMPS[:n], q0=q, v0=np.zeros_like(q)
  )
  return dict(
    item,
    input=str(f.relative_to(root)),
    input_sha256=sha(f),
    q0=q,
    samples=n,
    ticks=n + TAIL,
    max_jump_mm=jump,
    target_digest=digest_pose(p),
    v0=[0.0] * 19,
  )


def digest_pose(p):
  import hashlib

  return hashlib.sha256(np.ascontiguousarray(p[:, :2]).tobytes()).hexdigest()


def smoke():
  g = Geometry()
  root = ROOT / "smoke"
  cases = []
  for i, name in enumerate(["hold", "turn", "C6a", "C6b", "far"]):
    q = g.neutral.copy()
    q[:2] = [-0.026, 0.153]
    p = np.tile(g.fk(q), (1200, 1, 1))
    x = np.zeros(len(T))
    t = T[:1200]
    if name == "turn":
      x = 0.045 * span((t - 0.45) / 0.9, (t - 1.35) / 0.9)
    if name == "far":
      x = 0.63 * span((t - 0.3) / 1.45, (t - 2.3) / 1.5)
    if name.startswith("C6"):
      x = 0.055 * ramp(t - 0.25, 0.4, 1.5, 0.4)
      if name == "C6b":
        x -= 0.08 * ramp(t - 1.2, 0.4, 0.7, 0.4)
    p[:, 0, 0] += x[: len(t)]
    cases.append(
      write(
        root,
        dict(id="smoke_" + name, suite="D4" if i == 4 else "D3", kind=name, hand=0),
        q,
        p,
        len(t),
      )
    )
  save(root / "manifest.json", dict(cases=cases))
  save(root / "freeze.json", dict(sha256=sha(root / "manifest.json")))
  print("smoke ready", flush=True)


PAIRS = [
  ["hold", "linear", "curve", "curve", "sine", "pose"],
  ["linear", "linear", "stop", "curve", "sine", "pose"],
  ["hold", "linear", "rotate", "rotate", "pose", "pose"],
  ["linear", "linear", "stop", "turn", "curve", "rotate"],
  [("hold", "rotate")] * 2 + [("linear", "pose")] * 4,
  [("linear", "stop")] * 3 + [("linear", "turn")] * 3,
]


def plan():
  units = []
  for i in range(108):
    units.append(("D2", f"D2_{i + 1:03}", i, ["joint"], ""))
  index = 0
  for kind, count in zip(KINDS, [16, 21, 25, 17, 14, 17, 24, 10], strict=True):
    for i in range(count):
      index += 1
      units.append(("D3", f"D3_{index:03}", i, [kind], ""))
  for j, a in enumerate(PAIRS, 1):
    for i, p in enumerate(a):
      units.append(
        ("D3", f"C{j}_{i + 1:02}", i, [p, p] if isinstance(p, str) else p, f"C{j}")
      )
  for i, k in enumerate(
    ["reach"] * 8
    + ["orient"] * 8
    + ["conflict"] * 8
    + ["compressed"] * 6
    + ["offset"] * 6
  ):
    units.append(("D4", f"D4_{i + 1:03}", i, [k], ""))
  return units


def choose(rng, suite, i, h, trial, paired):
  b = bank
  ext = b["extreme"]
  near = b["margin"][:, 2:].min(1) < 0.046
  pitch = b["q"][:, 1]
  cross = b["pose"][:, h, 1] * (1 - 2 * h) < -0.015
  x = b["pose"][:, h, 0]
  z = b["pose"][:, h, 2]
  masks = [
    pitch < 0.025,
    cross,
    z > 0.55,
    z < 0.10,
    x > 0.72,
    x < 0.34,
    near,
    pitch > 0.42,
    abs(b["q"][:, 0]) > 0.37,
    ext,
  ]
  pool = (~ext) & (b["margin"][:, 2:].min(1) > 0.032)
  if suite == "D4" or trial > 5:
    pool = b["compact"] & (pitch > 0.05) & (pitch < 0.30)
  elif trial < 3 and not paired:
    m = i % len(masks)
    wanted = masks[m] & (~ext if m != 9 else ext)
    if wanted.any():
      pool = wanted
  elif paired and trial < 3:
    pool &= pitch > 0.045
  ids = np.flatnonzero(pool)
  w = b["weight"][ids, h]
  return int(rng.choice(ids, p=w / w.sum()))


def d2(c, q, rng, i, trial):
  scale = 0.70 ** (trial % 6)
  a = np.r_[0.23, 0.13, np.tile([0.36, 0.25, 0.31, 0.33, 0.45, 0.32, 0.46], 2)]
  a *= rng.uniform(0.45, 1, 16) * scale
  a = np.minimum(
    a,
    0.86 * np.minimum(q[AXES] - geo.lim.lower.numpy(), geo.lim.upper.numpy() - q[AXES]),
  )
  f = rng.uniform(0.055, 0.49 if i % 3 else 0.82, 16)
  phase = rng.uniform(-np.pi, np.pi, 16)
  t = T[:, None]
  env = smooth((t - 1) / 1.5) * smooth((17 - t) / 1.5)
  if i % 4 == 0:
    env *= 1 - span((t - 6) / 1.4, (t - 10) / 1.4)
  y = np.tile(q, (N, 1))
  y[:, AXES] += (
    a
    * env
    * (
      0.69 * np.sin(2 * np.pi * t * f + phase)
      + 0.31 * np.cos(2 * np.pi * t * 0.46 * f - phase)
    )
  )
  ix = np.arange(N)
  proof = certify(geo, ix, y)
  if not proof["timed_witness"]:
    raise ValueError("joint dynamics " + str(proof))
  p = np.stack([fk(geo, j) for j in y])
  c.update(
    moving=[0, 1],
    relation="waist_arms",
    windows=dict(active=[200, 3400], hold=[3400, N]),
    parameters=dict(
      amplitude_rad=a, frequency_hz=f, phase_rad=phase, mid_rest=i % 4 == 0
    ),
    proof=proof,
  )
  return p, ix, y


def params(rng, i, kind, pair, trial):
  d = unit(rng.normal(size=3))
  if i % 4 != 3 and kind not in ("curve", "pose"):
    d = np.eye(3)[i % 4] * (-1 if (i // 4) % 2 else 1)
  axis = (np.eye(3)[i % 4] if i % 4 < 3 else unit(rng.normal(size=3))) * (
    -1 if (i // 4) % 2 else 1
  )
  u = unit(np.cross(d, rng.normal(size=3)))
  mode = (
    "single"
    if pair
    else ["single", "same", "opposite", "single", "async", "rigid", "single"][i % 7]
  )
  if kind == "hold":
    mode = "fixed"
  if mode == "rigid" and kind in ["pose", "rotate", "sine"]:
    mode = "same"
  scale = 0.74 ** (trial // 3)
  v = [
    2.4,
    8,
    19.6,
    20.4,
    53,
    112,
    238,
    385,
    612,
    903,
    1240,
    1600,
    33,
    4.9,
    75,
    290,
    860,
    1560,
    137,
    20,
    61,
  ][i % 21]
  if kind not in ["linear", "stop", "turn"]:
    v = 65
  if kind == "turn":
    v = [28, 62, 95, 132, 180, 244, 365, 12][i % 8]
  if pair:
    v = [28, 42, 54, 69, 75, 83][i]
  return dict(
    mode=mode,
    direction=d,
    second=u,
    axis=axis,
    speed_mm_s=v * scale,
    scale=scale,
    angular_deg_s=[4, 10, 24, 45, 80, 108, 165, 196][i % 8] * scale,
    freq=(
      [
        0.1,
        0.15,
        0.2,
        0.25,
        0.34,
        0.45,
        0.6,
        0.75,
        0.95,
        1.2,
        1.5,
        2,
        2.5,
        3,
        4,
        5,
        0.1,
      ][i % 17]
      if not pair
      else 0.55
    ),
    sweep=kind == "sine" and i in (5, 11, 16) and not pair,
    channel=("r" if i % 2 else "p"),
    phase=(i % 4) * np.pi / 2,
    amplitude=0.035 * scale,
    ordinal=i,
  )


def signal(t, k, a, pair, alt):
  # t is seconds relative to the common onset.
  i = a["ordinal"]
  v = a["speed_mm_s"] / 1000
  d, u, axis = a["direction"], a["second"], a["axis"]
  A = a["amplitude"]
  win = {}
  rev = []
  x = r = np.zeros((N, 3))
  end = 0.0
  if pair == "C6":
    cruise = 1.18 if alt else 2.12
    duration = 0.46 * 2 + cruise
    y = ramp(t, 0.46, cruise, 0.46)
    win["cruise"] = [0.46, cruise + 0.46]
    end = duration
    if alt and k == "turn":
      rev = [duration]
      y -= ramp(t - duration, 0.46, 0.89, 0.46)
      end += 1.81
    x = np.outer(v * y, d)
  elif k in ["linear", "stop", "turn"] or pair == "C5" and i >= 2:
    up = min(0.53, 0.054 / max(v, 0.001)) * (0.78 if k == "stop" else 1.0)
    cruise = min(10.0, (0.106 if k == "turn" else 0.137) / max(v, 0.001))
    duration = up * 2 + cruise
    count = 1
    if k == "turn":
      count = min(2 + 2 * (i % 2), max(2, int(15 / duration)))
    if count * duration > 15:
      cruise = 15 / count - up * 2
      duration = up * 2 + cruise
    y = sum((-1) ** j * ramp(t - j * duration, up, cruise, up) for j in range(count))
    if k == "turn":
      rev = [j * duration for j in range(1, count)]
    end = duration * count
    x = np.outer(v * y, d)
    win["cruise"] = [up, up + cruise]
  elif k == "curve":
    end = 6.0 + i % 4
    theta = smooth(t / end) * np.pi * [1, 1.5, 2, 3][i % 4] * (-1 if i % 2 else 1)
    radius = A * (1 + 0.3 * (i % 3))
    x = radius * (
      np.outer(np.sin(theta), d)
      + np.outer(1 - np.cos(theta), u)
      + np.outer(np.sin(2 * theta), np.cross(d, u)) * 0.38 * (i % 2)
    )
  elif k == "sine":
    end = 16.0
    f = a["freq"]
    chirp = (5 - f) / end if a["sweep"] else 0.0
    theta = 2 * np.pi * t * (f + 0.5 * chirp * t)
    amp = (
      smooth(t / 1.25)
      * smooth((end - t) / 1.25)
      * np.sin(theta)
      / np.maximum(1, (np.maximum(0, f + chirp * t) / 0.9) ** 1.55)
    )
    if a["channel"] == "p":
      x = np.outer(A * amp, d)
    else:
      r = np.outer(amp * 9 * a["scale"], axis)
    win["cycles"] = [1.25, 14.75]
  elif k == "rotate":
    vrot = a["angular_deg_s"]
    up = min(0.45, 7 / vrot)
    flat = min(4.5, 12 / vrot)
    period = 2 * up + flat
    y = ramp(t, up, flat, up) - ramp(t - period - 0.8, up, flat, up)
    end = 2 * period + 0.8
    r = np.outer(y * vrot, axis)
    win["cruise"] = [up, up + flat]
  elif k == "pose":
    end = 10.0
    t0 = 2 * np.pi * t / (3 + i % 3)
    env = smooth(t / 1.5) * smooth((end - t) / 1.5)
    x = A * env[:, None] * (np.outer(np.sin(t0), d) + 0.55 * np.outer(np.cos(t0), u))
    r = np.outer(10 * a["scale"] * env * np.sin(t0 + a["phase"]), axis)
  if pair == "C5" and alt:
    end = end or 5.0
    r = np.outer(14 * a["scale"] * smooth(t / end), axis)
  return x, r, end, win, rev


def d3(c, q, a, pair, alt):
  h = c["hand"]
  k = c["kind"]
  p = np.tile(geo.fk(q), (N, 1, 1))
  td = 1.44 if pair == "C2" and alt else 1.0
  t = (T - 1) * td
  x, r, end, win, rev = signal(t, k, a, pair, alt)
  move(p, h, x, r)
  moving = [] if k == "hold" else [h]
  mode = a["mode"]
  if pair == "C4" and alt:
    move(
      p,
      1 - h,
      np.outer(
        0.051 * a["scale"] * span((t - 0.05) / 0.58, (t - 2.1) / 1.4), a["second"]
      ),
      np.outer(8 * a["scale"] * smooth(t / 2.0), a["axis"]),
    )
    mode = "interference"
    end = max(end, 3.5)
    moving.append(1 - h)
  elif mode in ("same", "opposite", "async", "rigid"):
    if mode == "async":
      x, r, _, _, _ = signal((t - 0.31) * 1.21, k, a, pair, alt)
      end = max(end, 0.31 + end / 1.21)
    s = -1 if mode == "opposite" else 1
    move(p, 1 - h, s * x, s * r)
    moving.append(1 - h)

  def tick(z):
    return int(np.ceil((1 + z / td) * 200 - 1e-8))

  wins = {key: [tick(lo), tick(hi)] for key, (lo, hi) in win.items()}
  wins.update(active=[200, tick(end)], hold=[tick(end), N])
  c.update(
    moving=moving,
    relation=mode,
    windows=wins,
    reversals=list(map(tick, rev)),
    parameters=dict(a, time_scale=td),
  )
  return p


def d4(c, q, rng, i, trial):
  h = c["hand"]
  k = c["kind"]
  p = np.tile(geo.fk(q), (N, 1, 1))
  d = unit(rng.normal(size=3))
  v = unit([1, 0.13 * d[0], d[2] * 0.4])
  amount = 0.0
  moving = [h]
  w = dict(
    active=[200, 2600],
    enter=[200, 1000],
    dwell=[1000, 1800],
    back=[1800, 2600],
    recovery=[2600, N],
    hold=[2600, N],
  )
  s = span((T - 1) / 4, (T - 9) / 4)
  if k == "reach":
    amount = rng.uniform(0.24, 0.49)
    move(p, h, np.outer(amount * s, v))
  elif k == "orient":
    amount = rng.uniform(118, 178)
    move(p, h, r=np.outer(amount * s, d))
  elif k == "conflict":
    m = p[0, :2, :3].mean(0) + d * 0.064
    for j in (0, 1):
      move(p, j, np.outer(s, m - p[0, j, :3]))
    moving = [0, 1]
  elif k == "compressed":
    amount = 0.072
    hz = 3.6 + 0.36 * (i - 24)
    sig = smooth((T - 1) / 4) * smooth((13 - T) / 4) * np.cos(2 * np.pi * hz * (T - 5))
    move(p, h, np.outer(amount * sig, d), np.outer(11 * sig, v))
  elif k == "offset":
    # Locked real zero-velocity physical snapshot. The target alone starts offset.
    amount = [0.037, 0.046, 0.059, 0.071, 0.083, 0.091][i - 30]
    w.update(enter=[0, 1], active=[0, 2600], dwell=[1, 1800])
    move(p, h, np.outer(amount * (1 - smooth((T - 9) / 4)), d))
  home = geo.home
  geo.home = geo.fk(q)
  try:
    proof = boundary_check(geo, p, dict(windows=w), q)
  finally:
    geo.home = home
  if i % 2:
    move(p, h, np.outer(0.034 * span((T - 13) / 1.8, (T - 15.2) / 1.8), d))
    w.update(hold=[3400, N], moving_return=[2600, 3400])
  # Independently witness the post-stress recovery target.
  ix, y = grid(geo, q, p[2600:], step=5)
  ix += 2600
  test = certify(geo, ix, y)
  if not test["timed_witness"]:
    raise ValueError("recovery " + str(test))
  if k in ["compressed", "offset"]:
    try:
      xi, yy = grid(geo, q, p, step=2)
      proof["stress_path"] = certify(geo, xi, yy)
      ix, y = xi, yy
    except ValueError:
      proof["stress_path"] = "unknown"
  proof.update(recovery=test)
  c.update(
    moving=moving,
    relation="boundary",
    windows=w,
    parameters=dict(
      direction=d,
      outward=v,
      displacement_m_or_deg=amount,
      hz=hz if k == "compressed" else None,
      offset_origin="measured initial q0 with stationary v0; source displaced from FK before first dispatch"
      if k == "offset"
      else None,
    ),
    proof=proof,
  )
  return p, ix, y


def group(spec, trial):
  suite, key, i, kinds, pair = spec
  seed = SEED + 100 * plan().index(spec) + trial + 1
  rng = np.random.default_rng(seed)
  h = (i + int(pair[-1]) if pair else plan().index(spec) + i // 4 * 2) % 2
  if not pair and suite == "D3":
    h = (i + (i // 2) % 2 + KINDS.index(kinds[0])) % 2
  idx = choose(rng, suite, i, h, trial, pair)
  start = bank["q"][idx].copy()
  a = params(rng, i, kinds[0], pair, trial)
  both = []
  for alt, k in enumerate(kinds):
    uid = key + ("_B" if alt else "_A") if pair else key
    q = start.copy()
    c = dict(
      id=uid,
      family_id=key,
      pair_id=key if pair else "",
      role=("variant" if alt else "base") if pair else "independent",
      pair=pair,
      seed=seed,
      attempt=trial,
      suite=suite,
      kind=k,
      hand=h,
      bank_index=idx,
      extreme=bool(bank["extreme"][idx]),
      reversals=[],
    )
    if suite == "D2":
      p, ix, y = d2(c, q, rng, i, trial)
    elif suite == "D4":
      p, ix, y = d4(c, q, rng, i, trial)
    else:
      p = d3(c, q, a, pair, alt)
      if alt and pair == "C1":
        shift = 0.055 * a["second"]
        p[:, :2, :3] += shift
        q = geo.solve(q, p[0])
        c["parameters"]["shift_m"] = shift
      if alt and pair == "C3":
        q[0] += 0.065 * (1 if q[0] < 0 else -1)
        q[1] += 0.046 * (1 if q[1] < 0.4 else -1)
        q = geo.solve(q, p[0])
        c["parameters"]["change_rad"] = q[:2] - start[:2]
      step = (
        2
        if k in ("linear", "stop", "rotate", "turn")
        and (a["speed_mm_s"] > 370 or a["angular_deg_s"] > 120)
        or k == "sine"
        else 5
      )
      ix, y = grid(geo, q, p, step=step)
      proof = certify(geo, ix, y)
      if not proof["continuous_witness"]:
        raise ValueError("no continuous witness " + str(proof))
      c.update(proof=proof)
    c["difficulty"] = (
      "boundary"
      if suite == "D4"
      else "timed"
      if c["proof"]["timed_witness"]
      else "pending"
    )
    init = geo.fk(q)[:2]
    c["initial_mm"] = norm(init[:, :3] - p[0, :2, :3]) * 1000
    c["initial_deg"] = angle(init[:, 3:], p[0, :2, 3:])
    if k != "offset":
      assert max(c["initial_mm"]) < 0.001 and max(c["initial_deg"]) < 0.001
    if norm(np.diff(p[:, :2, :3], axis=0)).max() > 0.0225:
      raise ValueError("jump")
    both.append((c, q, p, ix, y))
  return both


def generate(spec):
  key = spec[1]
  f = ROOT / "built" / (key + ".json")
  if f.exists():
    assert read(f)["code"] == identity()
    return key
  fails = []
  for trial in range(40):
    try:
      data = group(spec, trial)
    except ValueError as e:
      fails.append(
        dict(
          family=key,
          suite=spec[0],
          seed=SEED + 100 * plan().index(spec) + trial + 1,
          trial=trial,
          reason=str(e).replace("\n", " ")[:610],
        )
      )
      continue
    items = []
    for c, q, p, ix, y in data:
      witness = ROOT / "witness" / (c["id"] + ".npz")
      np.savez_compressed(witness, ticks=ix, q=y)
      c.update(witness=str(witness.relative_to(ROOT)), witness_sha256=sha(witness))
      items.append(write(ROOT, c, q, p))
    save(f, dict(cases=items, failures=fails, code=identity()))
    return key
  save(ROOT / "rejected" / (key + ".json"), fails)
  return key + " rejected"


def freeze():
  allcases = []
  fails = []
  ids = set()
  old = read(
    checked(
      BV / "manifests/manifest.json", read(BV / "manifests/freeze.json")["sha256"]
    )
  )["cases"]
  legacy = {c.get("input_sha256") for c in old}
  seeds = {c.get("seed") for c in old}
  used = {}
  for spec in plan():
    f = read(ROOT / "built" / (spec[1] + ".json"))
    assert f["code"] == identity()
    fails.extend(f["failures"])
    for c in f["cases"]:
      assert (
        c["id"] not in ids
        and c["input_sha256"] not in legacy
        and c["seed"] not in seeds
      )
      ids.add(c["id"])
      raw = load(checked(ROOT / c["input"], c["input_sha256"]))
      assert np.array_equal(raw["stamp_ns"], STAMPS) and np.array_equal(
        raw["available_ns"], STAMPS
      )
      p = raw["poses"]
      assert not raw["v0"].any() and raw["q0"][2] == 0
      assert (
        np.max(abs(norm(p[:, :, 3:]) - 1)) < 1.0e-10
        and np.min((p[1:, :, 3:] * p[:-1, :, 3:]).sum(2)) > 0
      )
      h = digest_pose(p)
      assert h == c["target_digest"]
      if h in used:
        assert c["pair"] == "C3" and c["family_id"] == used[h]
      used[h] = c["family_id"]
      checked(ROOT / c["witness"], c["witness_sha256"])
      allcases.append(c)
  assert Counter(c["suite"] for c in allcases) == dict(D2=108, D3=216, D4=36)
  counts = Counter(c["kind"] for c in allcases if c["suite"] == "D3")
  assert counts == dict(zip(KINDS, COUNTS, strict=True)), counts
  pairs = Counter(c["pair_id"] for c in allcases if c["pair_id"])
  assert len(pairs) == 36 and set(pairs.values()) == {2}
  assert Counter(k[:2] for k in pairs) == {f"C{j}": 6 for j in range(1, 7)}
  table(ROOT / "generation_failures.csv", fails)
  record = dict(
    master=SEED,
    samples=N,
    main_ticks=len(allcases) * N,
    seconds=len(allcases) * 20,
    tail=TAIL,
    dt_ns=5000000,
    d3=counts,
    code=identity(),
    bank=sha(ROOT / "configs.npz"),
    convention="base_link m, xyzw, rad, ns, 200 Hz; [lo,hi), source=available",
    bins=BINS,
    source="independent synthetic 06; no D1/Validation/Test or benchmark input files read; metadata SHA/seed comparison only",
    benchmark_index=sha(BV / "manifests/manifest.json"),
    git_base=subprocess.check_output(
      ["git", "rev-parse", "26b1866aa2"], text=True
    ).strip(),
    cases=allcases,
  )
  save(ROOT / "manifest.json", record)
  save(
    ROOT / "freeze.json",
    dict(
      sha256=sha(ROOT / "manifest.json"),
      code=identity(),
      bank=record["bank"],
      unique_poses=len(used),
      legacy_count=len(old),
      generation_failures=len(fails),
      time=time.strftime("%FT%T%z"),
    ),
  )
  print(
    "FROZEN",
    len(allcases),
    counts,
    Counter(c["difficulty"] for c in allcases),
    len(fails),
    flush=True,
  )


def main():
  global bank, geo
  ap = argparse.ArgumentParser()
  ap.add_argument("--case")
  ap.add_argument("--workers", default=12, type=int)
  args = ap.parse_args()
  torch.set_num_threads(1)
  bank = load(checked(ROOT / "configs.npz", read(ROOT / "bank.json")["sha256"]))
  geo = Geometry()
  if args.case:
    from .base import frozen

    c = next(v for v in frozen() if v["id"] == args.case)
    spec = next(s for s in plan() if s[1] == c["family_id"])
    _, q, p, ix, y = group(spec, c["attempt"])[int(c["role"] == "variant")]
    assert digest_pose(signfix(p)) == c["target_digest"]
    assert np.array_equal(q, c["q0"])
    np.testing.assert_allclose(load(ROOT / c["witness"])["q"], y, atol=1.0e-10, rtol=0)
    print("reproduced", c["id"], c["target_digest"])
    return
  assert not (ROOT / "freeze.json").exists()
  (ROOT / "witness").mkdir(exist_ok=True)
  (ROOT / "built").mkdir(exist_ok=True)
  with mp.get_context("fork").Pool(args.workers) as pool:
    for i, key in enumerate(pool.imap_unordered(generate, plan(), chunksize=1)):
      print(time.strftime("%T"), i + 1, key, flush=True)
  freeze()


if __name__ == "__main__":
  main()
