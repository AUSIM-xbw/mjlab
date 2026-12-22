"""One causal path for teacher replay, interactive collection and benchmark."""

from collections import deque

import mujoco as mj
import numpy as np
from benchmark_v1.generate import Geometry
from scipy.spatial.transform import Rotation

from .base import AX, DEPS, DT, HI, LO, V


def encode(p):
  m = (
    Rotation.from_quat(p[..., 3:].reshape(-1, 4))
    .as_matrix()
    .reshape(*p.shape[:-1], 3, 3)
  )
  return np.concatenate(
    (p[..., :3], m.swapaxes(-2, -1)[..., :2, :].reshape(*p.shape[:-1], 6)), axis=-1
  )


class Kinematics:
  """World is base_link for the fixed, roll-locked P2. Angular rows are spatial."""

  def __init__(self):
    g = self.g = Geometry()
    self.cols = g.dofs[AX]
    self.pos = g.ix[AX]
    self.ids = np.array(g.ids[1:3])
    self.j = np.empty((2, 6, g.model.nv))
    self.col9 = self.cols[DEPS]

  def fk(self, q, nominal=False):
    g = self.g
    m, d = g.model, g.data
    d.qpos[self.pos] = q
    mj.mj_kinematics(m, d)
    mj.mj_comPos(m, d)
    for j, b in zip(self.j, self.ids, strict=True):
      mj.mj_jacBody(m, d, j[:3], j[3:], b)
    rot = d.xmat[self.ids].reshape(2, 3, 3).transpose(0, 2, 1)
    f = np.concatenate((d.xpos[self.ids], rot[:, :2, :].reshape(2, 6)), axis=1)
    jac = (
      self.j[:, :, self.cols]
      if not nominal
      else np.take_along_axis(self.j, self.col9[:, None, :], axis=2)
    )
    return f, jac


class Window:
  def __init__(self):
    self.prev = None
    self.trust = None
    self.arrival = None
    self.last = None
    self.buf = deque(maxlen=9)
    self.reason = "startup"
    self.sources = np.full(9, -1)
    self.initial = None
    self.held = None
    self.starts = 0

  def push(self, k, p, fk):
    # p is a packet delivered at this tick. The 06 and V1 manifests have grid times.
    if self.initial is None:
      self.initial = fk.copy()
      self.held = fk.copy()
    self.reason = "gap"
    if p is None:
      return None
    good = np.isfinite(p).all(1)
    if not good.any():
      return None
    if self.prev is not None:
      jump = (((p[:, :3] - self.prev[:, :3]) ** 2).sum(1) > 0.0225**2 + 1e-16) & good
      self.prev = p.copy()
      if jump.any():
        self.reason = "adjacent"
        return None
    else:
      self.prev = p.copy()
    assert self.held is not None
    if self.arrival is None or k <= self.arrival or k - self.arrival > 60:
      self.trust = None
    self.arrival = k
    ref = fk.copy() if self.trust is None else self.trust.copy()
    ref[~np.isfinite(ref).all(1)] = fk[~np.isfinite(ref).all(1)]
    x = p.copy()
    x[~good] = self.held[~good]
    d2 = np.square(x[:, :3] - ref[:, :3]).sum(1)
    a, b = ref[:, 3:6], ref[:, 6:9]
    u, v = x[:, 3:6], x[:, 6:9]
    # Trace(R1^T R2) from first two columns, using the Gram determinant.
    trace = (
      (a * u + b * v).sum(1)
      + (a * u).sum(1) * (b * v).sum(1)
      - (a * v).sum(1) * (b * u).sum(1)
    )
    if (((d2 > 0.0225**2) | (trace < 1 + 2 * np.cos(np.deg2rad(7.5)))) & good).any():
      self.reason = "trusted"
      return None
    self.reason = "accepted"
    self.held[good] = x[good]
    self.trust = p.copy()
    if self.last != k - 1:
      self.buf.clear()
    self.last = k
    self.buf.append(x)
    if len(self.buf) < 6:
      return None
    self.starts += int(len(self.buf) == 6)
    pad = 9 - len(self.buf)
    self.sources = np.maximum(np.arange(k - 8, k + 1), k - len(self.buf) + 1)
    return np.array([self.buf[0]] * pad + list(self.buf)).ravel()

  def bypass(self, k):
    return self.last is None or k - self.last >= 5


class Observer:
  def __init__(self, g):
    self.g = g
    self.window = Window()
    self.history = deque(maxlen=41)
    self.k = -1

  def step(self, packet, state, pre):
    self.k += 1
    q = state[AX]
    v = state[19 + AX]
    actual, J = self.g.fk(q)
    target = self.window.push(self.k, packet, actual)
    snap = np.concatenate((q, v, pre[2]))
    if not self.history:
      self.history.extend([snap] * 40)
    self.history.append(snap)
    if target is None:
      return None, None
    nominal, small = self.g.fk(pre[0], True)
    speed = J @ v
    x = np.concatenate(
      (
        target,
        q,
        v,
        actual.ravel(),
        speed.ravel(),
        pre.ravel(),
        nominal.ravel(),
        *(self.history[-1 - i] for i in (1, 2, 3, 4)),
        self.history[-13][:16],
        self.history[-41][:16],
      )
    )
    return x, small


def input_scale(s):
  center = np.zeros(514)
  scale = np.ones(514)
  for off in (162, 224, 290, 338, 386, 434, 482, 498):
    center[off : off + 16] = (HI + LO) / 2
    scale[off : off + 16] = (HI - LO) / 2
    if off < 482:
      scale[off + 16 : off + 32] = V
    if 224 <= off < 482:
      scale[off + 32 : off + 48] = 120
  scale[212:224] = np.repeat(s["speed"] * 2, 3)
  return center, scale


def packets(ep):
  assert np.array_equal(ep.stamp_ns, np.arange(len(ep.poses)) * DT)
  assert np.array_equal(ep.stamp_ns, ep.available_ns)
  p = ep.poses[:, :2].copy()
  bad = (~np.isfinite(p).all(2)) | (np.linalg.norm(p[..., 3:], axis=2) < 1e-8)
  p[bad] = np.array([0, 0, 0, 0, 0, 0, 1])
  x = encode(p)
  x[bad] = np.nan
  return x


def combine(x, y, j):
  return np.concatenate((x, y, j.reshape(len(x), 108)), axis=1).astype(np.float32)
