"""Fixed-input regression, including independent feedback and command-state force semantics."""

import os
import sys
from pathlib import Path

import numpy as np
from benchmark_v1.common import DT, load, read, save, table
from pilot06.base import ROOT
from scipy.spatial.transform import Rotation

Z = Path(os.environ["Z"])
sys.path.insert(0, str(Z / "release"))
from teacher_a2 import PoseEvent, open_teacher  # noqa: E402 (isolated release path)


def main():
  case = load(ROOT / "targets/D2_001.npz")
  w = load(ROOT / "waves/A2/D2/D2_001.npz")
  q, v, p = case["q0"], case["v0"], case["poses"][0, :2]
  summary = {}
  traces = []
  with open_teacher() as (tc, ex):
    for k in range(256):
      s = w["body_state"][k]
      t = k * DT
      tick = tc.teacher_tick(
        t, s[:19], s[19:38], (PoseEvent(k, t, t, case["poses"][k]),)
      )
      rec = ex.execute(tick, tick.acceleration)
      tc.commit(rec)
      assert np.all(tick.feedback_stamp_ns == t)
      np.testing.assert_array_equal(w["raw"][k], tick.acceleration)
      np.testing.assert_array_equal(
        np.stack([rec.position, rec.velocity, rec.effort, rec.acceleration]),
        w["receipt"][k],
      )
      if k >= 5:
        assert (tick.reference_count == 4).all()
        assert (tick.reference_stamp_ns[:, :4] == np.arange(k - 5, k - 1) * DT).all()
    summary["replay"] = dict(
      ticks=256,
      ref_nodes=[-5, -4, -3, -2],
      max_error=0,
      step_ns=DT,
      playback_ns=tc.playback_delay_ns,
    )
  for name, mm, deg in [
    ("short", 20, 0),
    ("long", 24, 0),
    ("orient_ok", 0, 7),
    ("orient_bad", 0, 8),
    ("single", 0, 0),
    ("bad_stream", 25, 0),
    ("gap", 0, 0),
  ]:
    with open_teacher() as (tc, ex):
      n = 145 if name in ("bad_stream", "gap") else 8
      result = []
      for k in range(n):
        t = k * DT
        a = p.copy()
        send = True
        if k > 0:
          a[0, 0] += mm / 1000
          a[0, 3:] = (
            Rotation.from_rotvec([np.deg2rad(deg), 0, 0]) * Rotation.from_quat(p[0, 3:])
          ).as_quat()
          if name == "gap":
            if k == 1:
              a[0, 0] += 0.02
            elif 2 <= k < 70:
              send = False
            else:
              a[0, 0] -= 0.02
          if name == "bad_stream" and k >= 130:
            a = p.copy()
        ev = PoseEvent.hands(k, t, a[0], None if name == "single" and k else a[1])
        tick = tc.teacher_tick(t, q, v, (ev,) if send else ())
        rec = ex.execute(tick, tick.acceleration)
        tc.commit(rec)
        e = tick.ik_events[0] if send else None
        received = bool(
          e
          and e.reason
          not in ["ik_feedback_or_target_unavailable", "invalid_dual_hand_target"]
        )
        result.append(received)
        traces.append(
          dict(
            test=name,
            tick=k,
            source_ns=t if send else None,
            arrival_ns=t if send else None,
            admitted=received,
            result=e.result if e else None,
            reason=e.reason if e else None,
            status=tick.status[0],
            refs=tick.reference_count[0],
            sequence=tick.sequence,
            applied=rec.acceleration[0],
          )
        )
      print(name, result[:4], sum(result), result[-2:])
      summary[name] = dict(ticks=n, received=sum(result))
  table(Z / "review/input_events.csv", traces)
  with open_teacher() as (_, ex):
    caps = read(ROOT / "bank.json")
    a = np.array(caps["amax"])
    pos = q[caps["axes"]].copy()
    prior = np.zeros(16)
    rows = []
    for j in range(16):
      for sign in (-1, 1):
        req = np.zeros(16)
        req[j] = sign * 240
        rec = ex.integrate(req, pos, prior, 0, sequence=1)
        assert abs(rec.acceleration[j] - sign * a[j]) < 1e-9
        assert np.isfinite(rec.effort).all()
        row = dict(
          joint=j,
          sign=sign,
          acceleration=rec.acceleration[j],
          max_effort=np.abs(rec.effort).max(),
        )
        if j in [5, 12]:
          start = pos.copy()
          bound = caps["upper" if sign > 0 else "lower"][j]
          start[j] = bound - sign * 0.0001
          rec = ex.integrate(req, start, prior, 0, sequence=1)
          assert (
            sign * (rec.position[j] - bound) <= 1e-9 and abs(rec.acceleration[j]) < a[j]
          )
          row.update(
            bound=bound,
            start=start[j],
            end=rec.position[j],
            stopped_acceleration=rec.acceleration[j],
          )
        rows.append(row)
    table(Z / "review/single_axis.csv", rows)
  summary["single_axis_steps"] = len(rows)
  assert all(summary[x]["received"] == 8 for x in ["short", "orient_ok", "single"])
  assert all(summary[x]["received"] == 1 for x in ["long", "orient_bad"])
  assert summary["bad_stream"]["received"] == 16 and summary["gap"]["received"] == 77
  save(Z / "review/engineering.json", summary)


if __name__ == "__main__":
  main()
