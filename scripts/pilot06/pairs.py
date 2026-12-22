"""Controlled differences, not a counterfactual estimate of causal effect."""

import json

import numpy as np
from benchmark_v1.behavior import first
from benchmark_v1.common import angle, norm, read, table
from scipy.spatial.transform import Rotation, Slerp

from .base import DT, HANDS, ROOT, N, frozen
from .signals import OUT, data, measure

TOL_Q = 1.0e-7
TOL_V = 1.0e-6
TOL_A = 1.0e-5


def peak(x):
  return abs(x.reshape(len(x), -1)).max(1)


def vec(x):
  return json.dumps(x.tolist(), separators=(",", ":"))


def ref_delta(a, b, n):
  def expand(w, k, m):
    count = w["reference_count"][:n]
    vals = w[k][:n]
    grid = np.arange(m) < count[:, :, None]
    x = np.zeros((n, 16, m), dtype=vals.dtype)
    x[:, :, : vals.shape[-1]] = vals
    x[~grid] = 0
    return x

  m = max(a["reference_stamp_ns"].shape[-1], b["reference_stamp_ns"].shape[-1])

  def diff(k):
    return expand(b, k, m) - expand(a, k, m)

  sd = peak(diff("reference_stamp_ns"))
  qd = peak(diff("reference_position"))
  vd = peak(diff("reference_velocity"))
  diffmask = (
    (sd > 0)
    | (a["reference_count"][:n] != b["reference_count"][:n]).any(1)
    | (qd > 1.0e-9)
    | (vd > 1.0e-8)
  )
  return diffmask, qd, vd


def preview(key, a, b, diff, n, summary, windows):
  src = first(diff)
  if src is None:
    raise ValueError(key)
  q = a["body_state"][:n, :38] - b["body_state"][:n, :38]
  dp = a["pre"][:n] - b["pre"][:n]
  req = b["raw"][:n] - a["raw"][:n]
  app = b["receipt"][:n, 3] - a["receipt"][:n, 3]
  dq, dv = peak(q[:, :19]), peak(q[:, 19:])
  pq, pv, pa = [peak(dp[:, k]) for k in range(3)]
  conf = (dq > TOL_Q) | (dv > TOL_V) | (pq > TOL_Q) | (pv > TOL_V) | (pa > TOL_A)
  ra, rb = peak(req), peak(app)
  ref, qd, vd = ref_delta(a, b, n)
  common = min(src, n)
  admitted = a["admitted"][:n] & b["admitted"][:n]

  def differs(k, indices):
    ids = k + np.asarray(indices)
    ix = ids[(ids >= 0) & (ids < n)]
    return int((diff[ix] & admitted[ix]).any())

  t = np.arange(n)
  student = first(diff[:n] & admitted)
  playback = t - 5
  in_a1 = first(np.array([differs(k, [-5, -4, -3, -2]) for k in t], bool))
  qindex = first(ra > TOL_A)
  aindex = first(rb > TOL_A)
  reference = first(ref)

  def dirty(k):
    return bool(conf[k]) if k is not None else None

  summary.update(
    source_tick=src,
    available_tick=src,
    first_both_received=student,
    student9_tick=student,
    shared_slots_tick=in_a1,
    A2_ref_tick=reference,
    request_tick=qindex,
    applied_tick=aindex,
    feedback_or_integrator_tick=first(conf),
    prefix_n=common,
    prefix_q=dq[:common].max(initial=0),
    prefix_v=dv[:common].max(initial=0),
    prefix_pre=peak(dp)[:common].max(initial=0),
    prefix_req=ra[:common].max(initial=0),
    prefix_app=rb[:common].max(initial=0),
    prefix_ok=bool(
      not conf[:common].any()
      and not (ra[:common] > TOL_A).any()
      and not (rb[:common] > TOL_A).any()
    ),
    confounded_ref=dirty(reference),
    confounded_req=dirty(qindex),
    confounded_common=dirty(in_a1),
    no_req=not (ra > TOL_A).any(),
    request_max=ra.max(),
    app_max=rb.max(),
  )
  for k in range(max(0, src - 10), min(n, src + 36)):
    slots = [j * 5 for j in range(-3, 6) if differs(k, [j - 5])]
    shared = [j for j in slots if 0 <= j <= 15]
    only = bool(slots and min(slots) > 15)
    row = dict(
      pair_id=key,
      tick=k,
      ms=k * 5,
      playback_ms=int(playback[k]) * 5,
      source_diff=diff[k],
      both_received=admitted[k],
      student_diff_slots_ms=vec(np.asarray(slots)),
      student_only=only,
      common_10_15=bool(shared and min(shared) >= 10),
      confounded=conf[k],
      q=dq[k],
      v=dv[k],
      pre_q=pq[k],
      pre_v=pv[k],
      prev_a=pa[k],
      ref_changed=ref[k],
      ref_q=qd[k],
      ref_v=vd[k],
      req=ra[k],
      app=rb[k],
      axis_req=vec(req[k]),
      axis_app=vec(app[k]),
      axis_q=vec(-q[k, :19]),
      axis_v=vec(-q[k, 19:]),
      axis_prev_app=vec(-dp[k, 2]),
    )
    for w, name in ((a, "base"), (b, "variant")):
      slots = (
        w["reference_stamp_ns"][k][
          np.arange(w["reference_stamp_ns"].shape[2]) < w["reference_count"][k, :, None]
        ]
        // DT
      )
      row[name + "_refs"] = vec(np.unique(slots))
      row[name + "_contains_fork"] = bool((slots == src).any())
      row[name + "_ik"] = w["ik_result"][k]
      row[name + "_valid"] = w["valid"][k].sum()
    windows.append(row)


def remap(t, y):
  return np.c_[
    np.column_stack([np.interp(t, np.arange(len(y)), u) for u in y[:, :3].T]),
    Slerp(np.arange(len(y)), Rotation.from_quat(y[:, 3:]))(t).as_quat(),
  ]


def main():
  cases = frozen()
  tau = read(ROOT / "calibrate/calibration/A2.json")["tau_ms"]
  windows = []
  pairs = []
  for i, a in enumerate(cases):
    if a["role"] != "base":
      continue
    b = cases[i + 1]
    key = a["pair_id"]
    assert key == b["pair_id"]
    x, u, m1 = data(a)
    y, v, m2 = data(b)
    h = a["hand"]
    n = min(m1["ticks"], m2["ticks"], N)
    A = measure(x, u, tau)
    B = measure(y, v, tau)
    common = min(len(A[2]), len(B[2]))
    ratio = b["parameters"]["time_scale"]
    t = np.arange(common)
    if a["pair"] == "C2":
      t = t[(t >= 200) & (t < a["windows"]["active"][1])]
    out = dict(
      pair_id=key,
      category=a["pair"],
      base=a["id"],
      variant=b["id"],
      hand=HANDS[h],
      task_a=a["kind"],
      task_b=b["kind"],
      comparable=len(t),
      first=int(t[0]) if len(t) else None,
      end=int(t[-1]) + 1 if len(t) else None,
      scale=ratio,
      common_main=n,
      base_end=m1["reason"] or "full",
      variant_end=m2["reason"] or "full",
      q0_delta=peak(np.array([np.subtract(b["q0"], a["q0"])]))[0],
      yaw_change=b["q0"][0] - a["q0"][0],
      pitch_change=b["q0"][1] - a["q0"][1],
      elbow0_delta=vec(v["elbow"][0] - u["elbow"][0]),
      ik_init_q_delta=peak(np.array([v["ik_q"][0] - u["ik_q"][0]]))[0],
      target_first=first(peak(y - x) > 1.0e-10),
      initial_measured_mm=norm((B[1][0] - A[1][0])[:, :3]).max() * 1000,
      initial_measured_deg=angle(A[1][0, :, 3:], B[1][0, :, 3:]).max(),
      base_first_mismatch_mm=max(a["initial_mm"]),
      variant_first_mismatch_mm=max(b["initial_mm"]),
    )
    for j, name in [(h, "primary"), (1 - h, "other")]:
      if not len(t):
        continue
      tb = 200 + (t - 200) / ratio
      rb = remap(tb, y[:, j])
      ra = x[t, j]
      dr = (rb[:, :3] - ra[:, :3]) * 1000
      out.update(
        {
          name + "_offset_mm": vec(dr[0]),
          name + "_max_target_mm": norm(dr).max(),
          name + "_shape_residual_mm": norm(dr - dr[0]).max(),
          name + "_max_target_deg": angle(ra[:, 3:], rb[:, 3:]).max(),
        }
      )
      for z, var in [(0, "mm"), (1, "deg")]:
        left = A[-1][t, j, z]
        right = np.interp(tb, np.arange(len(B[-1])), B[-1][:, j, z])
        out.update(
          {
            name + "_err_A_" + var: left.mean(),
            name + "_err_B_" + var: right.mean(),
            name + "_delta_" + var: (right - left).mean(),
          }
        )
      out[name + "_both_full"] = int(
        (u["valid"][t].all(1) & v["valid"][np.rint(tb).astype(int)].all(1)).sum()
      )
    if a["pair"] == "C6":
      preview(key, u, v, peak(y - x) > 1.0e-10, n, out, windows)
    pairs.append(out)
  assert len(pairs) == 36
  table(OUT / "pairs.csv", pairs)
  table(OUT / "preview_windows.csv", windows)
  print("pairs", len(pairs), "windows", len(windows))


if __name__ == "__main__":
  main()
