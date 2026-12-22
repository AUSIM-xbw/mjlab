"""Matched Jacobian and joint statistics. No scaling is applied to the data."""

import ctypes as C
from collections import defaultdict

import numpy as np
from p01.base import DEPS, JOINTS, A
from p01.features import Kinematics
from p01.prepare import scale

from .base import AX, ROOT
from .records import pre

EDGES = np.r_[0.0, np.geomspace(0.00001, 512.0, 512)]
FIELDS = ("raw", "adopted", "delta")


class Measures:
  def __init__(self):
    self.kin = Kinematics()
    self.task = C.CDLL(str(ROOT / "build/projection.so")).task_sums
    self.task.argtypes = [C.c_void_p, C.c_void_p, C.c_int] + [C.c_void_p] * 8
    self.task.restype = None
    self.addresses = [
      np.ascontiguousarray(z, "i4") for z in (self.kin.pos, self.kin.cols, self.kin.ids)
    ]
    self.audited = False
    self.hist = defaultdict(lambda: np.zeros((3, 16, len(EDGES) + 1), "i8"))
    self.stat = defaultdict(lambda: np.zeros((3, 16, 6)))
    self.sums = np.zeros(37)

  def observe(self, w, keys, nominal=None, student=False):
    mask = w["axis"]
    if not mask.any():
      return
    ok = w["hand"]
    ix = mask.any(1)
    q = pre(w)[:, 0] if nominal is None else nominal
    state = w["body_state"][:-1]
    x = [
      np.ascontiguousarray(z[ix], dt)
      for z, dt in [
        (q, "f8"),
        (state[:, np.r_[AX, AX + 19]], "f8"),
        (w["raw"], "f8"),
        (ok, "u1"),
      ]
    ]
    sums = np.zeros(4)
    self.task(
      self.kin.g.model._address,
      self.kin.g.data._address,
      len(x[0]),
      *[a.ctypes.data for a in self.addresses + x + [sums]],
    )
    if ok.any() and not self.audited:
      a = np.zeros(4)
      for q0, st, y, valid in zip(*x, strict=True):
        _, j = self.kin.fk(q0, True)
        _, v = self.kin.fk(st[:16])
        for h in np.flatnonzero(valid):
          a[:2] += np.square(j[h] @ y[DEPS[h]]).reshape(2, 3).sum(1)
          a[2:] += np.square(v[h] @ st[16:]).reshape(2, 3).sum(1)
      np.testing.assert_allclose(sums, a, rtol=2e-10, atol=1e-10)
      self.audited = True
    raw = w["raw"]
    applied = w["receipt"][:, 3]
    delta = applied - raw
    self.sums += np.r_[np.where(mask, raw**2, 0).sum(0), mask.sum(0), sums, ok.sum()]
    y = np.stack([raw, applied, delta])
    r = np.where(mask, y, 0.0)
    ab = abs(r)
    active = np.broadcast_to(mask, r.shape)
    modified = mask & (abs(delta) > 1e-5)
    limits = 120.0 if student else A
    stats = np.stack(
      [
        active.sum(1),
        r.sum(1),
        (r * r).sum(1),
        ab.sum(1),
        (ab >= limits - 1e-7).sum(1),
        np.broadcast_to(modified.sum(0), (3, 16)),
      ],
      -1,
    )
    width = len(EDGES) + 1
    codes = np.searchsorted(EDGES, ab) + np.arange(48).reshape(3, 1, 16) * width
    hist = np.bincount(codes[active], minlength=width * 48).reshape(3, 16, width)
    for key in keys:
      self.stat[key] += stats
      self.hist[key] += hist

  def payload(self):
    return dict(
      sums=self.sums,
      strata=np.array(list(self.hist)),
      stat=np.array(list(self.stat.values())),
      hist=np.array(list(self.hist.values())),
    )

  def merge(self, x):
    self.sums += x["sums"]
    for key, v, h in zip(x["strata"], x["stat"], x["hist"], strict=True):
      self.stat[key] += v
      self.hist[key] += h

  def report(self):
    out = []
    for key in sorted(self.hist):
      for i, f in enumerate(FIELDS):
        for j, axis in enumerate(JOINTS):
          n, s, sq, l1, sat, modified = self.stat[key][i, j]
          if n == 0:
            continue
          dist = self.hist[key][i, j].cumsum()
          assert n == dist[-1]
          q = np.searchsorted(dist, n * np.array([0.5, 0.9, 0.95, 0.99]))
          row = dict(
            stratum=key,
            field=f,
            axis=axis,
            n=int(n),
            mean=s / n,
            rms=np.sqrt(sq / n),
            mae=l1 / n,
            saturation=int(sat),
            modified=int(modified),
          )
          row.update(
            {
              f"abs_p{p}": EDGES[x] if x < len(EDGES) else ">512"
              for p, x in zip([50, 90, 95, 99], q, strict=True)
            }
          )
          out.append(row)
    return out, scale(self.sums)
