"""Audit the raw state/receipt stream before computing any comparisons."""

import hashlib
from collections import Counter

import numpy as np

from mjlab.tasks.mz2603_distillation.commands import AXES, CONTROL_NS
from mjlab.tasks.mz2603_distillation.teacher import ik_diagnostics

from .metrics import MS, norm, rms, runs
from .scoring import dynamics, rescore


def prefix(w):
  """Return only consecutive valid transitions. Retain all evidence on disk."""
  n = len(w["receipt"])
  state = w["body_state"]
  if (
    len(state) != n + 1
    or not np.array_equal(w["body_state_ns"], np.arange(n + 1) * CONTROL_NS)
    or not np.array_equal(w["decision_ns"], np.arange(n) * CONTROL_NS)
  ):
    raise ValueError("Missing feedback frame or boundary mismatch")
  for name in (
    "body_state",
    "receipt",
    "raw_acceleration",
    "waist_effort_nm",
    "contact",
  ):
    x = w[name]
    bad = np.flatnonzero(~np.isfinite(x).reshape(len(x), -1).all(1)) if len(x) else []
    if len(bad):
      n = min(n, max(0, int(bad[0]) - int(name == "body_state")))
  return {
    key: v[: n + int(key in ("body_state", "body_state_ns"))] for key, v in w.items()
  }


def diagnostics(ep, w, rule, manifest, config):
  state = w["body_state"]
  n = len(state) - 1
  m = min(n, len(ep.stamp_ns))
  target = ep.poses[:, :2]
  cmd = w["receipt"]
  amax = np.asarray(manifest["acceleration_rad_s2"])
  vmax = np.asarray(manifest["velocity_rad_s"])
  teacher = "status" in w
  raw = w["raw_acceleration"]
  extra = {}
  if teacher:
    np.testing.assert_array_equal(ep.stamp_ns[:m], w["ik_stamp"])
    accepted = w["ik_admitted"].astype(bool)
    guard = (w["status"] == 3).any(1)
    extra.update(ik_diagnostics(w, m))
    extra.update(
      ik_reasons=str(dict(Counter(str(x) for x in w["ik_reason"] if x))),
      hold_ticks=int((w["status"] == 2).any(1).sum()),
      tracking_ticks=int((w["status"] == 1).any(1).sum()),
      reused_ticks=int((w["status"] == 4).any(1).sum()),
    )
    pre = np.column_stack(
      [w[key] for key in ("position_start", "velocity_start", "previous_acceleration")]
    )
  else:
    host = w["host"]
    accepted = host[:m, 0] == np.arange(m)
    if np.any(host[:, 0] > np.arange(n)) or np.any(host[m:, 0] >= 0):
      raise ValueError("Noncausal host")
    guard = host[:, 3].astype(bool)
    extra.update(
      reseeds=int(host[:, 2].sum()),
      host_reasons=str(dict(Counter(map(int, host[:m, 1])))),
      flag_ticks=int((w["constraint_flags"] != 0).any(1).sum()),
      overrides=int(
        (abs(w["selected_acceleration"] - raw) > config["correction_rad_s2"])
        .any(1)
        .sum()
      ),
    )
    pre = w["pre"]
    np.testing.assert_array_equal(w["selected_acceleration"][~guard], raw[~guard])
    np.testing.assert_allclose(
      w["selected_acceleration"][guard], -pre[guard, 16:32] / 0.005
    )
  expected = np.vstack(
    (np.r_[state[0, AXES], np.zeros(32)], cmd[:-1, [0, 1, 3]].reshape(n - 1, 48))
  )
  init_error = float(abs(pre[0] - expected[0]).max())
  history_error = float(abs(pre - expected).max())
  if init_error > 1e-6:
    raise ValueError("Initial nominal state inconsistent with physics")
  actual = state[:, AXES].astype(float)
  tol = config["position_limit_tolerance_rad"]

  def outside(q):
    return ((q < rule.lower - tol) | (q > rule.upper + tol)).any(1)

  exceed = config["command_tolerance"]
  detach = rule.axis_mask(cmd[:, 0], cmd[:, 1], actual[1:])
  pitch = actual[1:, 1]
  lo, hi = config["trust_pitch_rad"]
  corrected = abs(raw - cmd[:, 3])
  contact = w["contact"] > 0
  missing = np.zeros(n, bool)
  missing[:m] = ~accepted
  flags = dict(
    guard=guard,
    not_admitted=missing,
    contact=contact,
    state_limit=outside(actual[1:]),
    command_limit=outside(cmd[:, 0]),
    command_overspeed=(abs(cmd[:, 1]) > vmax + exceed).any(1),
    command_overacceleration=(abs(cmd[:, 3]) > amax + exceed).any(1),
    detached=detach.any(1),
    sustained=rule.sustained(detach).any(1),
    corrected=(corrected > config["correction_rad_s2"]).any(1),
    low_pitch=(pitch >= 0) & (pitch < lo),
    negative_pitch=pitch < 0,
  )
  if teacher:
    flags["ik_failure"] = np.r_[w["ik_result"] == 3, np.zeros(n - m, bool)]
  ok = ~np.stack(
    [
      flags[k]
      for k in (
        "state_limit",
        "command_limit",
        "command_overspeed",
        "command_overacceleration",
        "sustained",
      )
    ]
  ).any(axis=0)
  trusted = (pitch >= lo) & (pitch <= hi)
  fk = state[:, 38:52].reshape(-1, 2, 7).astype(float)
  init = 1000 * norm(fk[0, :, :3] - target[0, :, :3])
  info = dict(
    steps=n,
    packets=m,
    accepted=int(accepted.sum()),
    dropped=int((~accepted).sum()),
    initial_left_mm=init[0],
    initial_right_mm=init[1],
    nominal_reset_max=init_error,
    nominal_history_max=history_error,
    roll_abs_rad=abs(state[:, 2]).max(),
    correction_rms_rad_s2=rms(corrected),
    correction_max_rad_s2=corrected.max(),
    penetration_max_mm=w["contact"].max(),
    **extra,
  )
  score = rescore(ep, w, rule, amax)
  residual = abs(score["residual"]).max()
  if residual > config["b0_atol"]:
    raise ValueError(f"B0 mismatch {residual}")
  if n >= len(target) and (score["ref"][len(target) - 1 :, :, 7] != 0).any():
    raise ValueError("Reward targets leaked into the tail")
  info["max_b0_residual"] = residual
  info["first_feedback_sha256"] = hashlib.sha256(state[0].tobytes()).hexdigest()
  return dict(
    w=w,
    fk=fk,
    q=actual,
    score=score,
    info=info,
    flags=flags,
    safe=ok,
    trusted=trusted,
    signals=dynamics(w["body_state_ns"], state),
  )


def status_intervals(record, base):
  for flag, values in record["flags"].items():
    for i, j in runs(values):
      yield dict(
        base,
        event=flag,
        start_ms=i * MS,
        end_ms=j * MS,
        duration_ms=(j - i) * MS,
        phase="tail" if i >= base["source_ticks"] else "source",
      )


def operating(record, a, b, trusted):
  data = record["w"]
  q = record["q"][a : b + 1]
  tau = data["waist_effort_nm"][a:b, :2]
  common = trusted[a:b]
  raw = data["raw_acceleration"][a:b]
  mismatch = raw - data["receipt"][a:b, 3]
  return dict(
    yaw_span_rad=np.ptp(q[:, 0]),
    pitch_span_rad=np.ptp(q[:, 1]),
    yaw_rms_nm=rms(tau[:, 0]),
    pitch_rms_nm=rms(tau[:, 1]),
    trusted_n=int(common.sum()),
    trusted_fraction=common.mean(),
    common_yaw_rms_nm=rms(tau[common, 0]),
    common_pitch_rms_nm=rms(tau[common, 1]),
    low_pitch_fraction=record["flags"]["low_pitch"][a:b].mean(),
    correction_rms_rad_s2=rms(mismatch),
    correction_max_rad_s2=abs(mismatch).max(),
    **{k + "_ticks": int(v[a:b].sum()) for k, v in record["flags"].items()},
  )
