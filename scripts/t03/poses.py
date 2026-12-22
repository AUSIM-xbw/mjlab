"""Offline witnesses for E1 and E3-G. Never enter either benchmark or training."""

import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from review68.shared import (
  check,
  fingerprint,
  load,
  read_table,
  save,
  seal,
  sealed,
  sha,
  table,
)
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from mjlab.asset_zoo.robots.mz2603 import PUBLIC_JOINT_NAMES
from mjlab.tasks.mz2603_distillation.commands import AXES, FRAME_NAMES
from mjlab.tasks.mz2603_distillation.dataset import read_npz
from mjlab.tasks.mz2603_teleop import t03
from mjlab.tasks.mz2603_teleop.standard_motion.cases import Geometry
from mjlab.tasks.mz2603_teleop.standard_motion.inputs import SOURCE, load_synthetic

from .layout import DONOR, REF, parent

SNIPPETS = [
  (1600000, "left", 27000),
  (1030000, "left", 26000),
  (1250000, "right", 62500),
  (2500000, "right", 30000),
]
WARM_MS = 600
STOP_MS = 1100


def error(a, b):
  xyz = (a[:2, :3] - b[:2, :3]) * 1000
  rot = (
    Rotation.from_quat(a[:2, 3:]) * Rotation.from_quat(b[:2, 3:]).inv()
  ).magnitude()
  return np.linalg.norm(xyz, axis=1), np.degrees(rot)


def penetration(g, q):
  g.fk(q)
  mj.mj_fwdPosition(g.model, g.data)
  return max(0.0, -float(np.min(g.data.contact.dist, initial=0)) * 1000)


def solve(g, seed, goal, other=None):
  """Bounded redundant IK, yaw and pitch fixed, regularize toward the paired arm."""
  q = seed.copy()
  ix = AXES[2:]
  aim = seed[ix] if other is None else other[ix]
  frames = g.ids[1:3]
  desired = Rotation.from_quat(goal[:2, 3:])
  jac = np.zeros((6, g.model.nv))
  lo = g.lim.lower.numpy()[2:] + 1e-5
  hi = g.lim.upper.numpy()[2:] - 1e-5

  def residual(x):
    q[ix] = x
    now = g.fk(q)[:2]
    angle = (Rotation.from_quat(now[:, 3:]) * desired.inv()).as_rotvec()
    return np.r_[
      np.c_[now[:, :3] - goal[:2, :3], 0.35 * angle].ravel(), (x - aim) * 0.0001
    ]

  def gradient(x):
    q[ix] = x
    g.fk(q)
    rows = []
    for body in frames:
      mj.mj_jacBody(g.model, g.data, jac[:3], jac[3:], body)
      mat = jac[:, g.dofs[ix]].copy()
      mat[3:] *= 0.35
      rows.append(mat)
    return np.vstack([*rows, np.eye(14) * 0.0001])

  fit = least_squares(
    residual,
    q[ix].clip(lo, hi),
    jac=gradient,
    bounds=(lo, hi),
    max_nfev=100,
    ftol=1e-12,
    xtol=1e-12,
    gtol=1e-12,
  )
  q[ix] = fit.x
  pos, angle = error(g.fk(q), goal)
  collision = penetration(g, q)
  record = dict(
    q=q.tolist(),
    fk_mm=pos.tolist(),
    fk_deg=angle.tolist(),
    penetration_mm=collision,
    margin_rad=float(np.minimum(fit.x - lo, hi - fit.x).min() + 1e-5),
    valid=bool(max(pos) < 0.08 and max(angle) < 0.04 and collision == 0),
    iterations=fit.nfev,
  )
  return q, record


def entry(file, q, v, n, **meta):
  return dict(
    id=file.stem,
    input=str(file),
    input_sha256=sha(file),
    samples=n,
    ticks=n - 1 + 60,
    q0=q.tolist(),
    v0=v.tolist(),
    **meta,
  )


def offsets(g, run, folder):
  s = parent(run, REF) / "standard"
  records = sealed(s / "manifest.json")["cases"]
  reference = next(x for x in records if x["id"] == "S08_0mm")
  ep = load_synthetic(check(s / reference["input"], reference["input_sha256"]))
  goal = ep.poses[0]
  np.testing.assert_array_equal(ep.poses, np.broadcast_to(goal, ep.poses.shape))
  out = []
  for mm in (0, -20, 20, -60, 60):
    target = goal.copy()
    target[0, 1] += mm / 1000
    q = g.solve(ep.q0, target)
    pos, angle = error(g.fk(q), target)
    signed = 1000 * (g.fk(q)[:2, :3] - goal[:2, :3])
    margin = np.minimum(q[AXES] - g.lim.lower.numpy(), g.lim.upper.numpy() - q[AXES])
    contact = penetration(g, q)
    if max(pos) > 0.01 or max(angle) > 0.01 or contact > 0 or margin.min() < 0:
      raise ValueError((mm, pos, angle, contact))
    np.testing.assert_allclose(signed, [[0, mm, 0], [0, 0, 0]], rtol=0, atol=0.01)
    np.testing.assert_array_equal(q[:3], ep.q0[:3])
    f = folder / f"E1_{mm:+03d}mm.npz"
    np.savez(
      f,
      stamp_ns=ep.stamp_ns,
      available_ns=ep.available_ns,
      poses=ep.poses,
      q0=q,
      v0=ep.v0,
      source=SOURCE,
    )
    if mm >= 0:
      check(f, next(x for x in records if x["id"] == f"S08_{mm}mm")["input_sha256"])
    out.append(
      entry(
        f,
        q,
        ep.v0,
        len(ep.stamp_ns),
        split="synthetic",
        kind="E1",
        mm=mm,
        delta_mm=signed.tolist(),
        fk_deg=angle.tolist(),
        reference=reference["input_sha256"],
        target=fingerprint(ep.poses),
        penetration_mm=contact,
        margin_rad=float(margin.min()),
      )
    )
  return out


def matched(g, seed, goal, idx):
  direction = np.sign(goal[:2, 1].mean()) or 1
  results = []
  choices = []
  for pitch in dict.fromkeys(
    [float(np.clip(seed[1], 0.025, 0.8)), 0.025, 0.12, 0.2, 0.3, 0.06, 0.4]
  ):
    q = seed.copy()
    q[1:3] = [pitch, 0]
    center = None
    for kind, options in (
      ("center", [0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]),
      ("outer", [0.80, 0.75, 0.70, 0.65, 0.60, 0.55, 0.51, 0.48, 0.45, 0.40]),
    ):
      if kind == "outer" and center is None:
        break
      for value in options:
        q[0] = direction * value
        trial, rec = solve(g, q, goal, center)
        results.append(dict(id=idx, kind=kind, pitch=pitch, yaw=q[0], **rec))
        # Null-space search for a collision-free elbow with both wrists fixed.
        if not rec["valid"] and rec["penetration_mm"] > 0:
          for offset in (0.35, -0.35, 0.7, -0.7, 1.0, -1.0, 1.4):
            reroot = q.copy()
            reroot[4] += offset
            reroot[5] += offset
            free, check_fk = solve(g, reroot, goal)
            results.append(
              dict(
                id=idx, kind=kind, pitch=pitch, yaw=q[0], seed_offset=offset, **check_fk
              )
            )
            if check_fk["valid"]:
              trial, rec = free, check_fk
              break
        if not rec["valid"]:
          continue
        if kind == "center":
          center = trial
          break
        if center is None:
          raise ValueError("Missing center")
        pos, ang = error(g.fk(trial), g.fk(center))
        if max(pos) > 0.2 or max(ang) > 0.1:
          continue
        delta = float(np.linalg.norm((trial - center)[AXES[2:]]))
        choices.append(
          (abs(center[0]) + 0.8 - abs(trial[0]), delta, center, trial, pos, ang)
        )
        break
    if choices and choices[-1][0] < 1e-10:
      break
  if choices:
    _, diff, a, b, mm, deg = min(choices, key=lambda x: x[:2])
    return (
      (a, b),
      dict(
        id=idx,
        paired=True,
        fk_mm=mm.tolist(),
        fk_deg=deg.tolist(),
        arm_delta_l2=diff,
        yaw_center=a[0],
        yaw_outer=b[0],
        pitch=a[1],
      ),
      results,
    )
  return (
    (),
    dict(id=idx, paired=False, reason="No collision-free paired IK witness"),
    results,
  )


def motion(g, folder):
  v = DONOR / "validation68"
  recorded = sealed(v / "manifest.json")
  clips = read_table(v / "report/clips.csv")
  out = []
  attempts = []
  pairs = []
  for idx, hand, start in SNIPPETS:
    row = next(x for x in recorded["rows"] if x["id"] == idx)
    ep = read_npz(check(row["input"], row["input_sha256"]))
    i0 = (start - WARM_MS) // 5
    end = (start + STOP_MS) // 5 + 1
    target = ep.poses[i0:end, :2].copy()
    t = ep.stamp_ns[i0:end] - ep.stamp_ns[i0]
    np.testing.assert_array_equal(
      t, np.arange(1 + (WARM_MS + STOP_MS) // 5) * 5_000_000
    )
    np.testing.assert_array_equal(ep.available_ns[i0:end], ep.stamp_ns[i0:end])
    meta = sealed(v / "physical.json")["records"]["baseline"][str(idx)]
    wave = load(check(v / f"waves/baseline/{idx}.npz", meta["sha256"]))
    seed = wave["body_state"][i0, :19].astype(float)
    seed[2] = 0
    qpair, pair, trials = matched(g, seed, target[0], idx)
    pair.update(
      hand=hand,
      start_ms=start,
      end_ms=start + 500,
      session=row["session"],
      source_sha256=row["input_sha256"],
      seed_wave_sha256=meta["sha256"],
      warmup_ms=WARM_MS,
      source_events=sorted(
        {
          c["event_id"]
          for c in clips
          if c["id"] == str(idx) and c["hand"] == hand and c["start_ms"] == str(start)
        }
      ),
    )
    print(pair, flush=True)
    pairs.append(pair)
    attempts.extend(trials)
    for kind, q in zip(("center", "outer"), qpair, strict=False):
      file = folder / f"G_{idx}_{kind}.npz"
      epoch = 1_000_000_000
      np.savez(
        file,
        target_stamp_ns=t + epoch,
        target_available_ns=t + epoch,
        poses=target,
        joint_names=PUBLIC_JOINT_NAMES,
        frame_names=FRAME_NAMES[:2],
        frame_id="base_link",
        initial_stamp_ns=epoch,
        availability_source="T03 diagnostic window",
        q0=q,
        v0=g.zero,
      )
      e = read_npz(file)
      np.testing.assert_array_equal(e.q0, q)
      np.testing.assert_array_equal(e.poses[:, :2], target)
      out.append(
        entry(
          file,
          q,
          g.zero,
          len(t),
          split="diagnostic",
          kind="E3-G",
          pair=idx,
          hand=hand,
          side=kind,
          start_ms=start,
          target=fingerprint(target),
          source=row["input_sha256"],
          session=row["session"],
        )
      )
  table(folder / "ik_attempts.csv", attempts)
  table(folder / "fk_pairs.csv", pairs)
  return out, pairs


def generate(run):
  if t03.profile.PHYSICS != "P1":
    raise ValueError("Expected P1")
  folder = run / "special/inputs"
  folder.mkdir(parents=True, exist_ok=True)
  g = Geometry()
  first = offsets(g, run, folder)
  second, pairs = motion(g, folder)
  spec = folder / "manifest.json"
  save(
    spec,
    dict(
      cases=first + second,
      pairs=pairs,
      attempts=sha(folder / "ik_attempts.csv"),
      code=sha(Path(__file__)),
      profile="P1",
      train=False,
      benchmark=False,
    ),
  )
  seal(spec)
  print(len(first), len(second), sha(spec))


if __name__ == "__main__":
  generate(Path(sys.argv[1]))
