"""Deterministic public development cases. No controller in the construction loop."""

import os
import re
from collections import Counter
from pathlib import Path

import mujoco as mj
import numpy as np
import torch
from scipy.spatial.transform import Rotation as Rot

from mjlab.asset_zoo.robots.mz2603.kinematics import WaistKinematics
from mjlab.tasks.mz2603_distillation.commands import AXES, JOINT_NAMES
from mjlab.tasks.mz2603_teleop.standard_motion.cases import Geometry, ramp, smooth

from .common import (
  B1,
  DT,
  HERE,
  SOURCE,
  SUITES,
  angle,
  digest,
  episode,
  norm,
  read,
  save,
  sha,
  table,
)


def ticks(t):
  return round(t * 200)


def clock(s):
  return np.arange(ticks(s) + 1) / 200


def copies(p, t):
  return np.repeat(p[None], len(t), axis=0)


def move(p, h, x=None, r=None):
  if x is not None:
    p[:, h, :3] += x
  if r is not None:
    p[:, h, 3:] = (
      Rot.from_rotvec(np.deg2rad(r)) * Rot.from_quat(p[:, h, 3:])
    ).as_quat()


def interval(a, b):
  return [ticks(a), ticks(b)]


def normed(x):
  return np.array(x) / np.linalg.norm(x)


axes = dict(X=np.eye(3)[0], Y=np.eye(3)[1], Z=np.eye(3)[2], XYZ=normed([1, 2, -1]))


def span(a, b):
  return smooth(a) - smooth(b)


def grid(g, q, p, waist=None, step=4):
  js = []
  ix = np.r_[np.arange(0, len(p) - 1, step), len(p) - 1]
  for i in ix:
    if waist is not None:
      q = q.copy()
      q[:2] = waist[i]
    q = g.solve(q, p[i])
    js.append(q.copy())
  return ix, np.stack(js)


def certify(g, ix, qs):
  """Sampled necessary checks plus an inverse-dynamics witness. Not a reachability proof."""
  lim = g.lim
  dt = ix / 200
  v = np.gradient(qs, dt, axis=0, edge_order=2)
  a = np.gradient(v, dt, axis=0, edge_order=2)
  q = qs[:, AXES]
  margin = np.minimum(q - lim.lower.numpy(), lim.upper.numpy() - q)
  speed = abs(v[:, AXES]) / lim.vmax.numpy()
  acc = abs(a[:, AXES]) / lim.amax.numpy()
  kin = WaistKinematics("cpu")
  qp = torch.tensor(qs[:, 1:3])
  motors, ok = kin.ik(qp)
  jac = kin.jacobian(qp).numpy()
  motorv = np.gradient(motors.numpy(), dt, axis=0, edge_order=2)
  motora = np.gradient(motorv, dt, axis=0, edge_order=2)
  m, d = g.model, g.data
  ids = [m.joint("tendon_motor_" + h).qposadr[0] for h in ("left", "right")]
  dofs = [m.joint("tendon_motor_" + h).dofadr[0] for h in ("left", "right")]
  limits = m.actuator_forcerange[:, 1]
  force = {
    int(j): x for j, x in zip(m.actuator_trnid[:, 0], limits, strict=True) if x > 0
  }
  jt = [m.joint("tendon_motor_" + h).id for h in ("left", "right")]
  caps = np.array(
    [force[m.joint(j).id] for j in JOINT_NAMES if j != "Waist2_Joint"]
    + [force[j] for j in jt]
  )
  contact = []
  torque = []
  for i, s in enumerate(qs):
    d.qpos[g.ix] = s
    d.qpos[ids] = motors[i].numpy()
    d.qvel[g.dofs] = v[i]
    d.qvel[dofs] = motorv[i]
    d.qacc[g.dofs] = a[i]
    d.qacc[dofs] = motora[i]
    mj.mj_inverse(m, d)
    contact.append(min(d.contact.dist, default=0))
    tau = d.qfrc_inverse
    motor = np.linalg.solve(jac[i].T, tau[g.dofs[1:3]]) + tau[dofs]
    torque.append(np.r_[tau[g.dofs[AXES[0]]], tau[g.dofs[AXES[2:]]], motor])
  ratio = abs(np.stack(torque)) / caps
  good = (margin.min(1) >= -1e-8) & ok.numpy() & (np.array(contact) >= -1.0e-6)
  timed = good & (speed.max(1) <= 1) & (acc.max(1) <= 1) & (ratio.max(1) <= 1)
  return dict(
    samples=len(ix),
    max_step_ms=int(np.diff(ix).max()) * 5,
    position_min_rad=margin.min(),
    velocity_ratio=speed.max(),
    acceleration_ratio=acc.max(),
    inverse_effort_ratio=ratio.max(),
    contact_min_mm=min(contact) * 1000,
    point_valid=int(good.sum()),
    continuous_witness=bool(good.all()),
    timed_witness=bool(timed.all()),
    first_issue_tick=int(ix[np.argmax(~timed)]) if not timed.all() else None,
    last_issue_tick=int(ix[np.flatnonzero(~timed)[-1]]) if not timed.all() else None,
  )


def calibration(g):
  for i, kind in enumerate(("translation", "rotation", "pose", "async")):
    for j in range(2):
      t = clock(10)
      p = copies(g.home, t)
      seed = 62000 + i * 2 + j
      rng = np.random.default_rng(seed)
      for h in (0, 1):
        s = t - (0.37 * h if i == 3 else 0)

        def signal(s=s, rng=rng):
          f = rng.uniform(0.45, 0.80, 3)
          phase = rng.uniform(0, 6, 3)
          u = (s - 1)[:, None]
          return (smooth(s - 1) * smooth(9 - s))[:, None] * np.sin(
            phase + 2 * np.pi * u * (f + u * rng.uniform(0.035, 0.060, 3))
          )

        move(
          p,
          h,
          0.045 * signal() if i != 1 else None,
          10.5 * signal() if i != 0 else None,
        )
      yield (
        dict(
          id=f"C{i * 2 + j + 1:02d}_{kind}",
          scenario=kind,
          seed=seed,
          windows={"active": interval(1, 9.4)},
          moving=[0, 1],
          parameters=dict(chirp=True, kind=kind, async_offset_ms=370 if i == 3 else 0),
        ),
        g.neutral,
        p,
      )


def standard(g):
  q = g.neutral
  for sign in (-1, 1):
    t = clock(5)
    p = copies(g.home, t)
    for h in (0, 1):
      move(p, h, r=np.tile([12 * sign, 6, (-1) ** h * 8], (len(t), 1)))
    yield (
      dict(id=f"S01_wrist{sign:+d}", moving=[], windows=dict(hold=interval(1, 5))),
      g.solve(q, p[0]),
      p,
    )
  yield (
    dict(id="S01_control", moving=[], windows=dict(hold=interval(1, 5))),
    q,
    copies(g.home, clock(5)),
  )
  for channel, speeds in [("p", [20, 50, 100]), ("r", [5, 15, 30])]:
    for speed in speeds:
      t = clock(1 + 3 * 2.4 + 2)
      p = copies(g.home, t)
      windows = {}
      excite = {}
      for i, a in enumerate("XYZ"):
        start = 1 + i * 2.4
        y = ramp(t - start, 0.2, 0.65, 0.2) - ramp(t - start - 1.2, 0.2, 0.65, 0.2)
        for j in range(2):
          name = "cruise_" + a + ("neg" if j else "pos")
          windows[name] = interval(start + 0.2 + j * 1.2, start + 0.85 + j * 1.2)
          excite[name] = dict(axis=a, direction=(-1) ** j, channel=channel, speed=speed)
        for h in (0, 1):
          d = np.outer(y, axes[a]) * speed
          move(
            p, h, d / 1000 if channel == "p" else None, d if channel == "r" else None
          )
      yield (
        dict(
          id=f"S02_{channel}{speed}",
          moving=[0, 1],
          windows=windows,
          parameters=dict(excite=excite, channel=channel, speed=speed),
        ),
        q,
        p,
      )
  for channel in ("p", "r", "coupled", "offset"):
    for a in [*"XYZ", "XYZ"] if channel in ("p", "r") else ["XYZ"]:
      for f in (0.25, 0.5, 1.0, 2.0):
        stop = 2 + 3 / f
        t = clock(stop + 2)
        p = copies(g.home, t)
        envelope = smooth(t - 1) * smooth(stop + 1 - t)
        for h in (0, 1):
          phase = 2 * np.pi * f * (t - 2)
          y = envelope * np.sin(phase)
          z = envelope * np.sin(phase + (np.pi / 2 if channel == "offset" else 0))
          move(
            p,
            h,
            np.outer(y * 0.017, axes[a]) if channel != "r" else None,
            np.outer(z * 3.5, axes[a]) if channel != "p" else None,
          )
        yield (
          dict(
            id=f"S03_{channel}_{a}_{f:g}Hz",
            moving=[0, 1],
            windows=dict(cycles=interval(2, stop), active=interval(1, stop + 1)),
            parameters=dict(
              hz=f, channel=channel, axis=a, phase_deg=90 if channel == "offset" else 0
            ),
          ),
          q,
          p,
        )
  for channel in ("r", "pose"):
    for suffix, down in [("soft", 0.4), ("fast", 0.08)]:
      run = 0.6 - (0.24 + down) / 2
      stop = 1 + 0.24 + run + down
      t = clock(stop + 2.5)
      p = copies(g.home, t)
      y = ramp(t - 1, 0.24, run, down)
      for h in (0, 1):
        move(
          p,
          h,
          np.outer(y, [0.075, 0.06 * (-1) ** h, 0]) if channel == "pose" else None,
          np.outer(y, axes["XYZ"] * 25),
        )
      yield (
        dict(
          id=f"S04_{channel}_{suffix}",
          moving=[0, 1],
          windows=dict(active=interval(1, stop), hold=interval(stop, stop + 2.5)),
          parameters=dict(stop_s=stop, down=down, channel=channel),
        ),
        q,
        p,
      )
  for f in (0.5, 1.25):
    stop = 2 + 3 / f
    t = clock(stop + 2)
    p = copies(g.home, t)
    y = smooth(t - 1) * smooth(stop + 1 - t) * np.sin(2 * np.pi * f * (t - 2))
    for h in (0, 1):
      move(p, h, r=np.outer(y, [0, 0, 10 * (-1) ** h]))
    yield (
      dict(
        id=f"S05_rot_{f:g}Hz",
        moving=[0, 1],
        windows=dict(cycles=interval(2, stop)),
        parameters=dict(
          hz=f,
          channel="r",
          axis="Z",
          reversals=[ticks(2 + (0.25 + 0.5 * i) / f) for i in range(6)],
        ),
      ),
      q,
      p,
    )
  for h, side in enumerate("LR"):
    for name in ("S06_rot", "S06_pose", "S07_cross", "S07_reach_rot", "S07_cross_rot"):
      t = clock(5)
      p = copies(g.home, t)
      sy = (-1) ** h
      y = span((t - 1) / 1.2, (t - 2.6) / 1.2)
      x = {
        "S06_rot": None,
        "S06_pose": [0.05, 0.048 * sy, 0.017],
        "S07_cross": [0.016, -0.29 * sy, 0],
        "S07_reach_rot": [0.18, 0, -0.16],
        "S07_cross_rot": [0.05, -0.28 * sy, -0.08],
      }[name]
      move(
        p,
        h,
        np.outer(y, x) if x else None,
        np.outer(y, [10 * sy, -8, 8 * sy]) if name != "S07_cross" else None,
      )
      waist = copies(q[:2], t)
      if name.startswith("S07"):
        waist += np.outer(
          y, [-0.25 * sy, 0.11] if "cross" in name else [-0.12 * sy, 0.26]
        )
      yield (
        dict(
          id=f"{name}_{side}",
          moving=[h],
          windows=dict(
            active=interval(1, 3.8),
            reach=interval(1, 2.2),
            dwell=interval(2.2, 2.6),
            back=interval(2.6, 3.8),
          ),
          parameters=dict(vector_m=x, control="S01_control"),
          waist=waist,
        ),
        q,
        p,
      )
  for h, side in enumerate("LR"):
    for kind in ("rot", "pose", "continuous100"):
      t = clock(4)
      p = copies(g.home, t)
      start = 0
      if kind == "continuous100":
        start = ticks(1.05)
        move(p, h, np.outer(smooth((t - 1) / 0.05), [0, 0.1 * (-1) ** h, 0]))
        u = q
      else:
        pose = g.home.copy()
        pose[h, 3:] = (
          Rot.from_rotvec(np.deg2rad([0, 20 if kind == "rot" else 14, 0]))
          * Rot.from_quat(pose[h, 3:])
        ).as_quat()
        if kind == "pose":
          pose[h, 1] += 0.054 * (-1) ** h
        u = g.solve(q, pose)
      yield (
        dict(
          id=f"S08_{kind}_{side}",
          moving=[h],
          windows=dict(recovery=[start, ticks(4)]),
          parameters=dict(exposure=start, kind=kind),
        ),
        u,
        p,
      )


def general(g):
  for i in range(8):
    h = i % 2
    s = (-1) ** h
    kind = i // 2
    name = f"B3_{i + 1:02d}"
    q = g.neutral.copy()
    q[:2] = [s * (0.035 + 0.035 * kind), [0.06, 0.19, 0.245, 0.13][kind]]
    home = g.fk(q)
    for variant in ("base", "workspace", "speed", "posture"):
      speed = 1.6 if variant == "speed" else 1.0
      t = clock(8 / speed) * speed
      p = copies(home, t)
      y = span((t - 1) / 1.5, (t - 4.6) / 1.7)
      z = np.sin(t * 1.8) * y
      if kind == 0:
        move(
          p,
          h,
          np.stack([0.055 * y, 0.05 * z * s, 0.054 * y], 1),
          np.outer(y, [8 * s, 0, 6]),
        )
      elif kind == 1:
        for j in (0, 1):
          move(p, j, np.stack([-0.05 * y, 0.052 * z * s, 0.08 * y], 1))
      elif kind == 2:
        for j in (0, 1):
          sign = (-1) ** j
          move(
            p,
            j,
            np.stack(
              [0.062 * y, -sign * y * (0.362 if j == h else -0.06), 0.02 * sign * z], 1
            ),
            np.outer(y, [0, -8, 3 * sign]),
          )
      else:
        for j in (0, 1):
          u = t * (1 if j == h else 0.67)
          val = np.sin(2.6 * u) * smooth(7.9 - t)
          move(
            p,
            j,
            np.stack([0.025 * val, 0.04 * y * (-1) ** j, 0.032 * z], 1),
            np.outer(val, [4, 3 * s, 2]),
          )
      offset = np.zeros(3)
      u = q.copy()
      if variant == "workspace":
        offset = np.array(
          [
            [-0.06, 0, 0.145],
            [0.041, 0, -0.125],
            [0.023, 0, 0.055],
            [0.066, 0, -0.043],
          ][kind]
        )
        p[:, :2, :3] += offset
        u = g.solve(q, p[0])
      elif variant == "posture":
        u[5] += 0.32
        u[12] -= 0.32
        u[0] += 0.044 * s
        u = g.solve(u, p[0])
      wa = copies(u[:2], t)
      if kind == 2:
        wa[:, 0] -= 0.47 * s * y
      if kind == 3:
        v = (g.solve(u, p[1]) - u) * 200
      else:
        v = g.zero
      yield (
        dict(
          id=name + "_" + variant,
          pair=name,
          scenario=["single", "relative", "cross", "async"][kind],
          moving=[h] if not kind else [0, 1],
          windows=dict(active=[0, len(t) - 1]),
          parameters=dict(
            variant=variant,
            speed=speed,
            offset=offset,
            delta_q=u - q,
            velocity="tangent" if kind == 3 else "rest",
          ),
          waist=wa,
          initial_v=v,
        ),
        u,
        p,
      )
  for i in range(8):
    seed = 73100 + i
    rng = np.random.default_rng(seed)
    q = g.neutral.copy()
    s = (-1) ** i
    q[0] = s * rng.uniform(0.12, 0.48)
    q[1] = [0.05, 0.16, 0.3, 0.44][i // 2]
    q[3:10] += np.array([-0.08, 0.04, 0.08, 0.17, 0, 0, 0]) * s
    q[10:17] -= np.array([-0.08, 0.04, 0.08, 0.17, 0, 0, 0]) * s
    t = clock(20)
    js = copies(q, t)
    windows = {}
    prev = np.zeros_like(q)
    for j, kind in enumerate(
      (
        "approach",
        "rotate",
        "curve",
        "speedup",
        "trim",
        "reverse",
        "together",
        "hold",
        "leave",
      )
    ):
      a, b = [
        (0.4, 2.6),
        (2.6, 5.2),
        (5.2, 7.4),
        (7.4, 8.7),
        (8.7, 10.6),
        (10.6, 12.6),
        (12.6, 15.6),
        (15.6, 17.6),
        (17.6, 19.8),
      ][j]
      windows[kind] = interval(a, b)
      new = prev.copy()
      amp = np.array([0.115, 0.035] + [0.17, 0.11, 0.18, 0.22, 0.16, 0.16, 0.2] * 2)
      new[AXES] = rng.uniform(-1, 1, len(AXES)) * amp
      if j == 1:
        # Cartesian rotation about both FK origins with smooth inverse continuation.
        target = g.fk(q + prev)
        for k in (0, 1):
          target[k, 3:] = (
            Rot.from_rotvec(rng.uniform(-0.10, 0.10, 3)) * Rot.from_quat(target[k, 3:])
          ).as_quat()
        new = g.solve(q + prev, target) - q
      if j == 4:
        new = prev + new * 0.11
      if j == 5:
        new = -prev
      if j == 6:
        new[10:17] = -new[3:10]
      if j == 7:
        new = prev
      if j == 8:
        new = q * 0
      js += np.outer(smooth((t - a) / (b - a)), new - prev)
      if j == 2:
        js[:, 0] += 0.06 * np.sin(np.clip((t - a) / (b - a), 0, 1) * np.pi) ** 4
      prev = new
    p = np.stack([g.fk(z) for z in js])
    # Exact origin during the pure-rotation phase, using independent geometric IK.
    a, b = windows["rotate"]
    u = js[a]
    for j in range(a + 1, b):
      p[j, :2, :3] = p[a, :2, :3]
      js[j] = u = g.solve(u, p[j])
      p[j] = g.fk(u)
    yield (
      dict(
        id=f"B3_random{i + 1}",
        seed=seed,
        pair=f"FK{i}",
        moving=[0, 1],
        scenario="continuous_FK",
        windows=windows,
        witness=js,
        parameters=dict(source="joint path FK", seconds=20),
      ),
      q,
      p,
    )


def boundary(g):
  q = g.neutral
  for h, side in enumerate("LR"):
    sy = (-1) ** h
    for kind in ("far", "high", "twist", "fold", "conflict"):
      t = clock(9)
      p = copies(g.home, t)
      y = span((t - 1) / 1.5, (t - 5) / 1.6)
      z = 0.06 * span((t - 3) / 1.1, (t - 5) / 1.6)
      axis = {
        "far": [0.69, 0, 0.04],
        "high": [0.22, 0, 0.96],
        "conflict": [0, -0.257 * sy, 0],
      }.get(kind, [0.135, 0, 0])
      r = {"twist": [0, 0, 168 * sy], "fold": [0, 166, 0]}.get(kind)
      for j in [0, 1] if kind == "conflict" else [h]:
        x = np.outer(y, axis)
        x[:, 2] += z * sy
        if kind == "conflict":
          x[:, 1] = y * (0.045 * sy - g.home[j, 1])
        move(p, j, x, None if r is None else np.outer(y, r))
      yield (
        dict(
          id=f"B4_{kind}_{side}",
          pair=kind,
          moving=[0, 1] if kind == "conflict" else [h],
          scenario=kind,
          windows=dict(
            enter=interval(1, 2.5),
            dwell=interval(2.5, 3),
            edge=interval(3, 5),
            back=interval(5, 6.6),
            recovery=interval(6.6, 9),
          ),
          parameters=dict(
            planned_return=ticks(6.6),
            boundary_candidate=True,
            axis=axis,
            rotation_deg=r,
          ),
        ),
        q,
        p,
      )
    for speed in ("control", "stress"):
      duration = 1.3 if speed == "control" else 0.075
      t = clock(6)
      p = copies(g.home, t)
      y = span((t - 1) / duration, (t - 2.6) / duration)
      move(p, h, np.outer(y, [0.018, 0.12 * sy, 0.008]), np.outer(y, [0, 0, 10 * sy]))
      end = ticks(2.6 + duration)
      yield (
        dict(
          id=f"B4_dynamic_{side}_{speed}",
          pair=f"dynamic_{side}",
          scenario="dynamic",
          moving=[h],
          windows=dict(
            enter=interval(1, 1 + duration),
            dwell=interval(1 + duration, 2.6),
            back=interval(2.6, 2.6 + duration),
            recovery=[end, len(t) - 1],
          ),
          parameters=dict(planned_return=end, duration_s=duration, speed=speed),
        ),
        q,
        p,
      )
    t = clock(4)
    p = copies(g.home, t)
    u = g.home.copy()
    u[h, 0] -= 0.06
    u[h, 1] += 0.04 * sy
    u[h, 3:] = (
      Rot.from_rotvec([0.21 * sy, 0, 0.26]) * Rot.from_quat(u[h, 3:])
    ).as_quat()
    yield (
      dict(
        id="B4_initial_" + side,
        scenario="initial",
        moving=[h],
        pair="initial",
        windows=dict(recovery=interval(0, 4)),
        parameters=dict(planned_return=0),
      ),
      g.solve(q, u),
      p,
    )


def boundary_check(g, p, c, q):
  """Find a sufficient return witness using a backward path from the known end."""
  a, b = c["windows"]["back"]
  path = []
  ix = []
  seed = q
  for j in range(b, a - 1, -2):
    try:
      u = g.solve(seed, p[j])
    except ValueError:
      break
    if (u[AXES] < g.lim.lower.numpy()).any() or (u[AXES] > g.lim.upper.numpy()).any():
      break
    seed = u
    ix.append(j)
    path.append(u)
  early = b
  if len(path) >= 3:
    check = certify(g, np.flip(ix), np.flip(path, axis=0).copy())
    early = ix[-1] if check["timed_witness"] else min(b, check["last_issue_tick"] + 2)
  evidence = {}
  for label, hands in [("left", [0]), ("right", [1]), ("joint", [0, 1])]:
    temp = g.home.copy()
    temp[hands] = p[c["windows"]["dwell"][0], hands]
    found = False
    for yaw in (0, 0.42, -0.42, 0.78, -0.78):
      for pitch in (0.12, 0.36, 0.02, 0.62):
        u = q.copy()
        u[:2] = [yaw, pitch]
        try:
          u = g.solve(u, temp)
        except ValueError:
          continue
        if certify(g, np.array([0, 1, 2]), np.tile(u, (3, 1)))["continuous_witness"]:
          found = True
          break
      if found:
        break
    evidence[label + "_dwell_witness"] = found
  return dict(
    return_tick=early,
    backward_start=ix[-1] if ix else None,
    method="backward 10 ms, confirmed rest fallback",
    **evidence,
  )


def new_case(g, folder, suite, c, q, p):
  params = c.setdefault("parameters", {})
  name = c["id"]
  c.setdefault("scenario", name[:3])
  c.setdefault("seed", 42)
  c.setdefault("pair", c["scenario"])
  if name.startswith(("S06", "S07")):
    params["control"] = "S01_control"
  v = c.pop("initial_v", g.zero)
  j = c.pop("witness", None)
  waist = c.pop("waist", None)
  if params.get("boundary_candidate"):
    proof = boundary_check(g, p, c, q)
    c["status"] = "boundary_candidate"
  else:
    try:
      if j is None:
        ix, qs = grid(
          g, q, p, waist, step=1 if c["scenario"] in ("dynamic", "S08") else 4
        )
      else:
        ix = np.arange(len(p))
        qs = j
      proof = certify(g, ix, qs)
      if c["scenario"] == "dynamic":
        proof["return_tick"] = min(
          c["windows"]["recovery"][0] + 2,
          (proof["last_issue_tick"] or c["windows"]["recovery"][0] - 1) + 1,
        )
    except ValueError as exc:
      proof = dict(unknown=str(exc))
    c["status"] = "sampled_valid" if proof.get("timed_witness") else "pending"
    if suite == "Calibration8":
      assert proof.get("timed_witness"), proof
  n = len(p)
  t = np.arange(n) * DT
  f = folder / "inputs" / (name + ".npz")
  f.parent.mkdir(exist_ok=True, parents=True)
  np.savez_compressed(f, stamp_ns=t, available_ns=t, poses=p, q0=q, v0=v)
  c.update(
    input=str(f.relative_to(folder)),
    input_sha256=sha(f),
    samples=n,
    ticks=n + 59,
    q0=q,
    v0=v,
    suite=suite,
    split="development",
    feasibility=proof,
    source="V1 synthetic",
  )
  print(name, c["status"], proof if c["status"] == "pending" else "", flush=True)
  return c


def isolation(cases):
  index = read(SOURCE.parents[1] / "inventory.json")["training_rows"]
  hrows = [
    x
    for x in read(Path(os.environ["MZ2603_H50_ROOT"]) / "freeze/sources.json")
    if x["split"] == "train"
  ]
  pattern = re.compile(r"\d{12}_[0-9A-Fa-f]{8}")
  sessions = {
    s
    for r in index + hrows
    for s in pattern.findall(r.get("input", r.get("source", "")))
  }
  inputs = {r.get("input_sha256") for r in index}
  sources = {r["source_sha256"] for r in index + hrows}
  val = [c for c in cases if c["suite"] == "B1"]
  assert (
    len({c["session"] for c in val})
    == len({c["input_sha256"] for c in val})
    == len(val)
    == len({c["source_sha256"] for c in val})
  )
  overlap = [
    c["id"]
    for c in cases
    if c.get("session") in sessions
    or c["input_sha256"] in inputs
    or c.get("source_sha256") in sources
  ]
  assert not overlap, overlap
  return dict(
    training_rows=len(index),
    H50_train_index=len(hrows),
    known_train_sessions=len(sessions),
    overlap=overlap,
    Test_opened=False,
    blind=False,
    limitations="仅核对可见训练清单的会话、源摘要、文件摘要。不能排除 H50 历史派生样本或类似运动。所有对照家族及组合整体留开发集。",
  )


def generate(folder):
  if (folder / "freeze.json").exists():
    raise ValueError("Frozen. Choose a fresh output root.")
  g = Geometry()
  old = read(SOURCE / "standard/manifest.json")
  validation = read(SOURCE / "validation68/manifest.json")["rows"]
  cases: list[dict] = []
  for suite, fn in zip(
    SUITES, [calibration, None, standard, general, boundary], strict=True
  ):
    if suite == "B1":
      for k in B1:
        row = next(r for r in validation if r["id"] == k)
        assert [row[i] for i in ("session", "samples", "input_sha256")] == read(
          HERE / "validation10.json"
        )[str(k)]
        cases.append(
          dict(
            row,
            id=str(k),
            pair=str(k),
            source="T03/P1 Validation68",
            scenario="logistics",
            suite=suite,
            moving=[0, 1],
            parameters={},
            windows={"record": [0, row["samples"] - 1]},
            status="recorded",
          )
        )
      continue
    if suite == "B2":
      for r in old["cases"]:
        c: dict = dict(
          r,
          input=str(SOURCE / "standard" / r["input"]),
          suite=suite,
          source="T03/P1 standard",
          pair=r["scenario"],
          seed=old["seed"],
          status="inherited",
        )
        if c["scenario"] in ("S06", "S07"):
          c["parameters"]["control"] = "S01_control"
        cases.append(c)
    assert fn is not None
    for args in fn(g):
      cases.append(new_case(g, folder, suite, *args))
  task = []
  combos = []
  base = {}
  for c in cases:
    e = episode(folder, c)
    assert np.array_equal(e.stamp_ns, np.arange(c["samples"]) * DT) and np.array_equal(
      e.stamp_ns, e.available_ns
    )
    p = e.poses[:, :2]
    assert np.isfinite(p).all()
    jump = norm(np.diff(p[:, :, :3], axis=0)).max() * 1000
    if c["suite"] != "B1":
      assert jump <= 22.5, (c["id"], jump)
    else:
      with np.load(c["input"]) as z:
        if "original_poses" in z:
          np.testing.assert_array_equal(z["original_poses"], e.poses[::4, :2])
    first = g.fk(e.q0)[:2]
    c.update(
      origin_ns=e.origin_ns,
      initial_stamp_ns=e.initial_stamp_ns,
      initial_mm=norm(first[:, :3] - p[0, :, :3]) * 1000,
      initial_deg=angle(first[:, 3:], p[0, :, 3:]),
      max_jump_mm=jump,
      target_digest=digest(p),
      hand_roles=["moving" if h in c["moving"] else "holding" for h in (0, 1)],
    )
    if c["suite"] == "B3" and "variant" in c["parameters"]:
      k = c["pair"]
      v = c["parameters"]["variant"]
      if v == "base":
        base[k] = p
      u = base[k][::8] if v == "speed" else base[k]
      w = p[::5] if v == "speed" else p
      delta = norm(w[..., :3] - u[..., :3] - c["parameters"]["offset"]).max() * 1000
      deg = angle(w[..., 3:], u[..., 3:]).max()
      assert delta < 0.001 and deg < 0.001
      c.update(path_check_mm=delta, path_check_deg=deg)
    task.append(
      {
        k: c.get(k)
        for k in (
          "suite",
          "id",
          "source",
          "seed",
          "pair",
          "scenario",
          "hand_roles",
          "parameters",
          "status",
          "feasibility",
          "initial_mm",
          "initial_deg",
          "samples",
          "max_jump_mm",
          "input",
          "input_sha256",
        )
      }
    )
    for win, (a, b) in c["windows"].items():
      assert 0 <= a < b < len(p)
      for h in range(2):
        z = p[a : b + 1, h]
        rv = (Rot.from_quat(z[:, 3:]) * Rot.from_quat(z[0, 3:]).inv()).as_rotvec()
        combos.append(
          dict(
            id=c["id"],
            suite=c["suite"],
            hand=["left", "right"][h],
            role=c["hand_roles"][h],
            window=win,
            start=a,
            end=b,
            **dict(
              zip(
                ["x_mm", "y_mm", "z_mm", "rx_deg", "ry_deg", "rz_deg"],
                np.r_[np.ptp(z[:, :3], 0) * 1000, np.rad2deg(np.ptp(rv, 0))],
                strict=True,
              )
            ),
          )
        )
  assert len({c["id"] for c in cases}) == len(cases)
  sizes = Counter(c["suite"] for c in cases)
  assert [sizes[s] for s in ("Calibration8", "B1", "B3", "B4")] == [8, 10, 40, 16]
  L1 = [
    "570000",
    "730000",
    "S01_control",
    "S02_p20",
    "S02_r15",
    "S03_r_Z_1Hz",
    "S05_1.25Hz",
    "S08_100mm",
    "B3_01_base",
    "B3_01_posture",
    "B3_05_speed",
    "B3_random1",
    "B4_dynamic_L_stress",
    "B4_far_R",
  ]
  assert set(L1) <= {c["id"] for c in cases}
  meta = dict(
    version="1.0.2",
    calibration_revision="Calibration8 only. V1.0.1 insufficient lag excitation. 23→45 mm, 5→10.5 deg; chirp f0 [0.22,0.55]→[0.45,0.80] and sweep [0.023,0.047]→[0.035,0.060]. Same seeds and identifiability rule.",
    revision="B3 05/06 geometric preflight: 6 paths with sampled collisions. x 18→62mm, cross 310→362mm, workspace dx −45→23mm, witness yaw 0.23→0.47rad. No performance results used.",
    units="base_link, left/right Arm09, m xyzw, rad, ns; spatial SO(3)",
    axes=JOINT_NAMES,
    limits={
      k: old[k]
      for k in ("q_lower_rad", "q_upper_rad", "velocity_rad_s", "acceleration_rad_s2")
    },
    physics_ns=1_000_000,
    reset="P1 measured q,v projected, locked roll; native A1, H50 measured nominal q and zero command velocity/acceleration, held history seeded at reset",
    clock="decision t -> feedback t+5ms; tail 300ms, support [0, samples-1]; window [a,b)",
    native_preview="A1 t−25..t−10; H50 current and history plus t−25",
    comparison="P1 common arrival clock; unequal native access, cannot strictly attribute",
    isolation=isolation(cases),
    protocol=read(HERE / "protocol.json"),
    L1=L1,
    L2=sizes,
    cases=cases,
  )
  table(folder / "coverage.csv", combos)
  table(folder / "tasks.csv", task)
  save(folder / "manifest.json", meta)
  save(
    folder / "freeze.json",
    dict(
      sha256=sha(folder / "manifest.json"),
      protocol=digest(meta["protocol"]),
      generator=sha(Path(__file__)),
      inputs=len(cases),
    ),
  )
  print("FROZEN", sizes, flush=True)


if __name__ == "__main__":
  generate(Path(os.environ["RUN"]) / "manifests")
