"""Prefix replay of original requests on an independent P1 student plant (no learning)."""

import numpy as np
from benchmark_v1.behavior import spans
from benchmark_v1.common import save, table
from benchmark_v1.runtime import configure
from pilot06.base import ROOT
from pilot06.signals import data

from .base import AX, DT, HI, JOINTS, LO, OUT, REVIEW, A, N, V, manifest
from .plant import assets, executor
from .runner import run

H = 0.005


def interval(q, v, j, amax):
  def face(distance, speed):
    gap = distance + 1e-10 - 0.5 * H * speed
    n = np.floor(np.sqrt(0.25 + max(gap, 0) * 2 / (H * H * amax)) - 0.5)
    allowed = gap / (H * (n + 1)) + 0.5 * n * amax * H if gap >= 0 else 2 * gap / H
    return (allowed - speed) / H

  return max(-amax, (-V[j] - v) / H, -face(q - LO[j], -v)), min(
    amax, (V[j] - v) / H, face(HI[j] - q, v)
  )


def check(all_assets):
  with executor(all_assets) as ex:
    q = (LO + HI) / 2
    v = np.zeros(16)
    for direction in [-1, 1]:
      req = np.full(16, direction * 190.0)
      rec = ex.integrate(req, q, v, 0, sequence=1)
      np.testing.assert_allclose(rec.acceleration, direction * 120, atol=1e-9, rtol=0)
      np.testing.assert_allclose(rec.velocity, direction * 0.6, atol=1e-10, rtol=0)
      np.testing.assert_allclose(
        rec.position, q + direction * 0.0015, atol=1e-10, rtol=0
      )
      assert np.isfinite(rec.effort).all() and rec.effort.any()
    q[1] = HI[1] - 0.0015
    v[1] = 0.55
    a = ex.preview(req, q, v, 0)
    assert a.acceleration[1] < 0 and a.position[1] <= HI[1] + 1e-9
    return dict(
      limit_min=-120,
      limit_max=120,
      both_signs_axes=16,
      pitch_start=q[1],
      velocity=v[1],
      request=req[1],
      applied=a.acceleration[1],
      q_end=a.position[1],
      effort_peak=abs(rec.effort).max(),
    )


def main():
  configure()
  files = assets()
  probe = check(files)
  cases = [c for c in manifest() if c["id"] in ("D2_055", "D2_073")]
  original = [data(c)[1] for c in cases]
  lanes = run(
    ROOT, cases, None, steps=3110, action=lambda i, k, _: original[i]["raw"][k]
  )
  rows = []
  details = []
  for c, w, lane in zip(cases, original, lanes, strict=True):
    uid = c["id"]
    s = lane.w
    np.savez_compressed(OUT / (uid + "-constrained.npz"), **s)
    n = len(s["request"])
    app = w["receipt"][:N, 3]
    q, v = w["pre"][:N, 0], w["pre"][:N, 1]
    req = w["raw"][:N]
    assert np.max(abs(w["receipt"][:N, 0] - (q + H * v + 0.5 * H * H * app))) < 1e-9
    assert np.max(abs(w["receipt"][:N, 1] - (v + H * app))) < 1e-9
    np.testing.assert_allclose(req, app, rtol=0, atol=1e-6)
    cm = w["receipt"][:N, 0]
    meas = w["body_state"][1 : N + 1, AX]
    sm = s["receipt"][:, 0]
    sq0, sv0 = s["pre"][:, 0], s["pre"][:, 1]
    correction = (abs(s["request"] - s["receipt"][:, 3]) > 1e-6).any(1)
    post = s["body_state"][1:, AX]
    for j in range(16):
      command = np.maximum(LO[j] - cm[:, j], cm[:, j] - HI[j])
      real = np.maximum(LO[j] - meas[:, j], meas[:, j] - HI[j])
      bad = (command > 1e-6) | (real > 1e-6)
      if not bad.any():
        continue
      for left, right in spans(bad):
        rows.append(
          dict(
            id=uid,
            j=j,
            axis=JOINTS[j],
            slot=AX[j],
            onset=left,
            end_exclusive=right,
            cmd_over=max(0, command[left:right].max()),
            cmd_k=left + int(command[left:right].argmax()),
            meas_over=max(0, real[left:right].max()),
            meas_k=left + int(real[left:right].argmax()),
            student_replay_ticks=n,
            student_stop=lane.reason or "end_prefix",
            corrections=correction.sum(),
            student_cmd_viol=((sm < LO - 1e-6) | (sm > HI + 1e-6)).any(1).sum(),
            student_meas_viol=((post < LO - 1e-6) | (post > HI + 1e-6)).any(1).sum(),
          )
        )
      near = np.convolve(bad.astype(int), np.ones(81), mode="same") > 0
      assert AX[j] in range(19)
      for k in np.flatnonzero(near):
        lo, hi = interval(q[k, j], v[k, j], j, A[j])
        row = dict(
          id=uid,
          k=k,
          j=j,
          slot=AX[j],
          axis=JOINTS[j],
          lower=LO[j],
          upper=HI[j],
          vmax=V[j],
          amax=A[j],
          q_start=q[k, j],
          v_start=v[k, j],
          feedback=w["body_state"][k, AX[j]],
          prev_a=w["pre"][k, 2, j],
          valid=w["valid"][k, j],
          request=req[k, j],
          app=app[k, j],
          status=w["status"][k, j],
          brake_lower_if_enabled=lo,
          brake_upper_if_enabled=hi,
          infeasible=lo > hi,
          teacher_stopping=False,
          effort=w["receipt"][k, 2, j],
          q_end=cm[k, j],
          v_end=w["receipt"][k, 1, j],
          post_q=meas[k, j],
          post_v=w["body_state"][k + 1, 19 + AX[j]],
          cmd_margin=-command[k],
          meas_margin=-real[k],
        )
        if k < n:
          low, high = interval(sq0[k, j], sv0[k, j], j, 120)
          row.update(
            student_q=sq0[k, j],
            student_v=sv0[k, j],
            s_min=low,
            s_max=high,
            s_req=s["request"][k, j],
            s_app=s["receipt"][k, 3, j],
            s_effort=s["receipt"][k, 2, j],
            s_flags=s["flags"][k, j],
            s_q_end=sm[k, j],
            s_v_end=s["receipt"][k, 1, j],
            s_measured=post[k, j],
          )
        details.append(row)
    with executor(files) as ex:
      for k in np.flatnonzero(correction)[:100]:
        a = ex.preview(s["request"][k], sq0[k], sv0[k], (k - 5) * DT)
        np.testing.assert_array_equal(a.acceleration, s["receipt"][k, 3])
    assert ((sm <= HI + 1e-6) & (sm >= LO - 1e-6)).all()
    print(uid, n, correction.sum(), lane.reason)
  table(REVIEW / "limit_intervals.csv", rows)
  table(REVIEW / "limit_trace.csv.gz", details)
  save(REVIEW / "constraint_test.json", probe)


if __name__ == "__main__":
  main()
