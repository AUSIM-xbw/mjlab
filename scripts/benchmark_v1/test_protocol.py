"""Analytic, controller-free acceptance tests for all public score families."""

import os
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

from .behavior import frequency, hold, joint_diffs, path, recover, stability, turn
from .common import HANDS, angle, save
from .delay import combine, costs, fit, interp, support


def test_lag():
  t = np.arange(700) * 0.005

  def signal(t):
    return np.column_stack(
      (
        0.15 * t,
        0.03 * np.sin(3 * t),
        t * 0.01,
        R.from_rotvec(np.outer(0.6 * t, [0.4, 0.2, 0.8])).as_quat(),
      )
    )

  ref = signal(t)
  fk = signal(np.arange(730) * 0.005 - 0.037)
  yes = np.ones(len(t), bool)
  fk[::2, 3:] *= -1
  loss = costs(ref, fk)
  for i in range(2):
    assert fit(loss, ref, yes, i)[0]["ms"] == 37
    assert fit(loss, ref, yes, i, periodic=True)[0]["status"].startswith("periodic")
    assert fit(loss, np.tile(ref[0], (700, 1)), yes, i)[0]["ms"] is None
    assert fit(loss, ref, ~yes, i)[0]["ms"] is None
  assert angle(interp(fk, len(ref), 37)[:, 3:], ref[:, 3:]).max() < 0.00001
  assert (
    fit(costs(ref, signal(np.arange(730) * 0.005 + 0.037)), ref, yes, 0)[0]["status"]
    == "edge"
  )
  other = signal(np.arange(730) * 0.005 - 0.085)
  assert fit(costs(ref, other), ref, yes, 0)[0]["ms"] == 85
  pure = ref.copy()
  pure[:, :3] = 0
  assert (
    fit(loss, pure, yes, 0)[0]["status"] == "unexcited"
    and fit(loss, pure, yes, 1)[0]["ms"] == 37
  )
  missing = yes.copy()
  missing[40] = False
  assert fit(loss, ref, missing, 0, local=True)[0]["status"] == "gap"
  repeated = loss.copy()
  repeated[:, 117] = loss[:, 37]
  assert fit(repeated, ref, yes, 0)[0]["status"] == "flat_or_multimodal"
  agg = combine(
    [
      dict(hand=h, channel=k, ms=v)
      for h, p in zip(HANDS, [(37, 39), (85, 46)], strict=True)
      for k, v in zip("pr", p, strict=True)
    ]
  )
  assert agg["tau_ms"] == 51.75
  assert (
    np.max(abs(interp(fk, 700, 51.75)[:, 0] - ref[:, 0] - 0.01475 * 0.15)) < 1.0e-10
  )


def test_q():
  m = np.ones(500, bool)
  t = np.arange(len(m)) * 0.005
  vt = np.tile([20.0, 0, 0], (500, 1))
  va = vt.copy()
  va[:, 2] = 3
  va[30:35, 0] = 4
  va[35, 0] = 50
  err = np.tile([0, 5, 0], (500, 1))
  for angular in (False, True):
    y, events = path(err, vt, va, m, m, angular)
    assert (
      y["near_ms"] == 25
      and events[0]["peak"] == 50
      and y["cross_mean"] == 5
      and y["cross_speed_rms"] == 3
    )
  va[31, 0] = 5
  assert not path(err, vt, va, m, m)[1]
  p = np.tile([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], (len(t), 1))
  q = p.copy()
  q[::2, 1] = 0.006
  q[1::2, 1] = 0.004
  assert abs(hold(p, q, m)["vibration_mm"] - 1) < 1.0e-8
  assert abs(hold(p, q, m)["bias_mm"] - hold(p, p, m)["bias_mm"] - 5) < 1.0e-8
  x = np.ones(500)
  ok = stability(x * 10, x * 3, x * 20, x * 10, m)
  assert ok["stable_ms"] == 0
  assert stability(x * 10.001, x * 3, x * 20, x * 10, m)["stable_ms"] is None
  y = p.copy()
  y[:80, 0] = np.linspace(-0.08, 0, 80)
  z = y.copy()
  z[85:91, 0] = 0.018
  z[160:163, 0] = 0.02
  u = recover(y, z, m, 80, len(y))
  assert u["exit_count"] == 1 and abs(u["overshoot_mm"] - 20) < 1.0e-10
  y[:, 0] = np.sin(2 * np.pi * 2 * t) * 0.03
  z[:, 0] = np.sin(2 * np.pi * 2 * (t - 0.037)) * 0.024
  a = frequency(y, z, m, 0, 2)
  assert abs(a["phase_ms"] - 37) < 0.001 and abs(a["gain"] - 0.8) < 1.0e-7
  z[:, 0] = np.cumsum(np.where(t < 0.55, 0.001, -0.001))
  z[123:130, 0] += np.arange(7) * 0.003
  a = turn(y, z, m, 100, np.eye(3)[0], 0, 37)
  assert a["rebound"] > 0 and a["extra_reversals"] >= 1 and a["confirm_ms"] == 50
  v = np.ones((500, 16))
  js = list(joint_diffs(v, m))
  assert (
    np.isnan(js[0][:2]).all()
    and np.isnan(js[1][:12]).all()
    and np.nanmax(abs(js[0])) == 0
  )
  v[100:] = 75
  m[100] = False
  for z in joint_diffs(v, m):
    assert np.nanmax(abs(z)) == 0 and np.isnan(z[100:103]).all()
  assert np.isnan(list(joint_diffs(v[:9], m[:9]))[1]).all()


def test_partial():
  def valid(n):
    yes = np.ones(n, bool)
    return support(
      dict(
        body_state=np.zeros((n + 1, 59)),
        admitted=yes,
        bypass=~yes,
        guard=~yes,
        failed=~yes,
      ),
      400,
    )

  a, b = valid(460), valid(229)
  assert len(a) == 400 and len(b) == 200 and sum(a[: len(b)] & b) / 400 == 0.5
  x = np.array([0.7, 1.55])
  assert x.mean() < 1.25 and not (x <= 1.25).all()
  assert len(valid(21)) == 0


def run_checks(out):
  for f in [test_lag, test_q, test_partial]:
    f()
  save(
    out / "analytic.json",
    dict(
      lag_ms=[37, 85],
      locked_ms=51.75,
      phase_ms=37,
      partial=0.5,
      passed=[
        "interpolation",
        "sign",
        "quaternion double cover",
        "unexcited",
        "periodic",
        "multiple minima",
        "missing",
        "two hands",
        "Q1-Q9",
        "thresholds",
        "reset",
        "partial failure",
      ],
    ),
  )
  print("Analytic protocol passed")


if __name__ == "__main__":
  run_checks(Path(os.environ["RUN"]) / "verification")
