"""Offline task-space design. No inverse-kinematic path leaves the generator."""

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from mjlab.asset_zoo.robots.mz2603.mz2603_constants import PUBLIC_JOINT_NAMES, get_spec
from mjlab.tasks.mz2603_distillation.commands import AXES, FRAME_BODIES
from mjlab.tasks.mz2603_distillation.dataset import default_initial_state
from mjlab.tasks.mz2603_distillation.unified.timed.integral import ConstrainedStep

HZ = 200
MODELS = ("A1", "H50", "Mirror_288")


def controller_names(manifest):
  ids = manifest["controllers"]
  candidate = ids.get("candidate")
  names = (*MODELS[:2], candidate["name"]) if candidate else MODELS
  if len(set(names)) != 3 or set(names) != set(ids["models"]):
    raise ValueError("Inconsistent standard replay roles")
  if candidate and ids["models"][names[2]] != candidate["sha256"]:
    raise ValueError("Inconsistent candidate digest")
  return names


def smooth(x):
  u = np.clip(x, 0, 1)
  return u**3 * (10 - 15 * u + 6 * u**2)


def ramp(t, up, cruise, down):
  """Integral of half-cosine speed ramps separated by uniform motion."""

  def start(x, duration):
    z = np.clip(x, 0, duration)
    return 0.5 * (z - duration / np.pi * np.sin(z * np.pi / duration)) + np.maximum(
      x - duration, 0
    )

  return start(t, up) - start(t - up - cruise, down)


class Geometry:
  def __init__(self):
    self.model = get_spec(hold_roll=True).compile()
    self.data = mj.MjData(self.model)
    self.ix = np.array([self.model.joint(j).qposadr[0] for j in PUBLIC_JOINT_NAMES])
    self.dofs = np.array([self.model.joint(j).dofadr[0] for j in PUBLIC_JOINT_NAMES])
    self.ids = [self.model.body(name).id for name in FRAME_BODIES]
    self.neutral, self.zero = default_initial_state()
    arm = np.array([-0.4, 0.30, 0, -1.62, 0, 0, 0])
    self.neutral[AXES] = np.r_[0, 0.12, arm, -arm]
    self.lim = ConstrainedStep()
    self.home = self.fk(self.neutral)

  def fk(self, q):
    d = self.data
    d.qpos[self.ix] = q
    mj.mj_kinematics(self.model, d)
    mj.mj_comPos(self.model, d)
    base, *hands = self.ids
    if not (np.allclose(d.xpos[base], 0) and np.allclose(d.xquat[base], [1, 0, 0, 0])):
      raise ValueError("Expected fixed base_link at origin")
    return np.c_[d.xpos[hands], d.xquat[hands][:, [1, 2, 3, 0]]]

  def solve(self, q, target):
    """Find a witness with prescribed waist, keeping both 6D wrist tasks."""
    q = q.copy()
    jac = np.empty((6, self.model.nv))
    desired = Rotation.from_quat(target[:2, 3:])
    for _ in range(24):
      actual = self.fk(q)[:2]
      rot = desired * Rotation.from_quat(actual[:, 3:]).inv()
      residual = np.c_[target[:2, :3] - actual[:, :3], rot.as_rotvec()]
      if np.max(abs(residual)) < 1e-8:
        return q
      for side, body in enumerate(self.ids[1:3]):
        js = AXES[2 + 7 * side : 9 + 7 * side]
        mj.mj_jacBody(self.model, self.data, jac[:3], jac[3:], body)
        update = np.linalg.lstsq(jac[:, self.dofs[js]], residual[side], rcond=1e-7)[0]
        q[js] += update / max(1, np.max(abs(update)) / 0.15)
    raise ValueError(f"Unreachable target at waist {q[:2]}: {residual}")

  def verify(self, q, poses, waist, stride=4):
    """Check sampling at 20 ms, including extrema and the final pose."""
    grid = np.unique(
      np.r_[
        np.arange(0, len(poses), stride),
        len(poses) - 1,
        poses[:, :2, :3].argmax(axis=0).ravel(),
        poses[:, :2, :3].argmin(axis=0).ravel(),
      ]
    )
    path = []
    for i in grid:
      q = q.copy()
      q[:2] = waist[i]
      q = self.solve(q, poses[i])
      path.append(q[AXES])
    path = np.stack(path)
    margin = np.minimum(path - self.lim.lower.numpy(), self.lim.upper.numpy() - path)
    speed = abs(np.diff(path, axis=0)) * HZ / np.diff(grid)[:, None]
    fraction = (speed / self.lim.vmax.numpy()).max()
    if margin.min() < 0 or fraction > 1:
      raise ValueError(f"Failed witness margin {margin.min()}, vmax ratio {fraction}")
    return dict(
      samples=len(grid),
      min_margin_rad=float(margin.min()),
      max_speed_ratio=float(fraction),
      waist_span_rad=np.ptp(waist, axis=0).tolist(),
    )


def motions(g, scale=1.0):
  """Window endpoints are source ticks. A reward interval ends on its right."""
  q, home = g.neutral, g.home

  def build(name, duration, windows, hands, **params):
    n = round(duration * HZ) + 1
    bounds = {k: [round(a * HZ), round(b * HZ)] for k, (a, b) in windows.items()}
    spec = dict(
      id=name, scenario=name[:3], moving=hands, windows=bounds, parameters=params
    )
    t = np.arange(n) / HZ
    return spec, t, np.tile(home, (n, 1, 1)), np.tile(q[:2], (n, 1))

  for label, mm in [("neutral", 0), ("reach", 80)]:
    spec, t, p, w = build(
      "S01_" + label, 4, dict(warmup=(0, 1), hold=(1, 4)), [], dx_mm=mm
    )
    p[:, :2, 0] += scale * mm / 1000
    yield spec, g.solve(q, p[0]), p, w

  for speed in (20, 50, 100):
    for h, side in enumerate("LR"):
      spec, t, p, w = build(
        f"S02_{side}{speed}",
        3.8,
        dict(warmup=(0, 1), active=(1, 2.6), cruise=(1.2, 2.4), hold=(2.6, 3.8)),
        [h],
        speed_mm_s=speed,
        ramp_s=0.2,
      )
      p[:, h, 1] += (1 - 2 * h) * scale * speed / 1000 * ramp(t - 1, 0.2, 1.2, 0.2)
      yield spec, q, p, w

  for f, angle in [(0.25, False), (0.5, False), (1, False), (2, False), (0.5, True)]:
    stop = 2 + 3 / f
    spec, t, p, w = build(
      "S03_" + ("roll" if angle else "x") + f"_{f}Hz",
      stop + 2,
      dict(
        warmup=(0, 1), active=(1, stop + 1), cycles=(2, stop), hold=(stop + 1, stop + 2)
      ),
      [0, 1],
      hz=f,
      cycles=3,
      amplitude=5 if angle else 28,
      unit="deg" if angle else "mm",
    )
    y = scale * smooth(t - 1) * smooth(stop + 1 - t) * np.sin(2 * np.pi * f * (t - 2))
    if angle:
      rotation = Rotation.from_rotvec(np.outer(y, [np.deg2rad(5), 0, 0]))
      for h in (0, 1):
        p[:, h, 3:] = (rotation * Rotation.from_quat(home[h, 3:])).as_quat()
    else:
      p[:, :2, 0] += 0.028 * y[:, None]
    yield spec, q, p, w

  for suffix, down in [("soft", 0.40), ("fast", 0.08)]:
    cruise = 0.6 - (0.24 + down) / 2
    stop = 1 + 0.24 + cruise + down
    spec, t, p, w = build(
      "S04_" + suffix,
      stop + 2.5,
      dict(
        warmup=(0, 1),
        active=(1, stop),
        brake=(stop - down, stop),
        hold=(stop, stop + 2.5),
      ),
      [0, 1],
      speed_mm_s=200,
      up_s=0.24,
      down_s=down,
      travel_mm=120,
    )
    p[:, :2, 1] += np.outer(scale * 0.2 * ramp(t - 1, 0.24, cruise, down), [1, -1])
    yield spec, q, p, w

  for f in (0.5, 1.25):
    stop = 2 + 3 / f
    flips = [round((2 + (0.25 + i * 0.5) / f) * HZ) for i in range(6)]
    spec, t, p, w = build(
      f"S05_{f}Hz",
      stop + 2,
      dict(
        warmup=(0, 1), active=(1, stop + 1), cycles=(2, stop), hold=(stop + 1, stop + 2)
      ),
      [0, 1],
      hz=f,
      amplitude_mm=55,
      reversals=flips,
    )
    y = scale * smooth(t - 1) * smooth(stop + 1 - t) * np.sin(2 * np.pi * f * (t - 2))
    p[:, :2, 1] += np.outer(0.055 * y, [1, -1])
    yield spec, q, p, w

  for h, side in enumerate("LR"):
    spec, t, p, w = build(
      "S06_" + side,
      5,
      dict(
        warmup=(0, 1),
        active=(1, 3.8),
        lateral=(1, 2.4),
        forward=(2.4, 3.8),
        hold=(3.8, 5),
      ),
      [h],
      lateral_mm=100,
      forward_mm=80,
    )
    p[:, h, 1] += (
      scale * (1 - 2 * h) * 0.1 * (smooth((t - 1) / 0.7) - smooth((t - 1.7) / 0.7))
    )
    p[:, h, 0] += scale * 0.08 * (smooth((t - 2.4) / 0.7) - smooth((t - 3.1) / 0.7))
    yield spec, q, p, w

    spec, t, p, w = build(
      "S07_" + side,
      5,
      dict(
        warmup=(0, 1),
        active=(1, 3.8),
        reach=(1, 2.2),
        dwell=(2.2, 2.6),
        back=(2.6, 3.8),
        hold=(3.8, 5),
      ),
      [h],
      forward_mm=210,
      down_mm=165,
    )
    y = scale * (smooth((t - 1) / 1.2) - smooth((t - 2.6) / 1.2))
    p[:, h, :3] += np.outer(y, [0.210, 0, -0.165])
    w += np.outer(y, [-0.12 * (1 - 2 * h), 0.26])
    yield spec, q, p, w

  for mm in (0, 20, 60, 100):
    spec, t, p, w = build(f"S08_{mm}mm", 3, dict(recovery=(0, 3)), [0], offset_mm=mm)
    offset = home.copy()
    offset[0, 1] += scale * mm / 1000
    yield spec, g.solve(q, offset), p, w
