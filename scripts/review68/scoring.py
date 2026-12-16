"""Official source-knot scores and unshifted feedback health on the 5 ms grid."""

from types import SimpleNamespace

import numpy as np
from mz2603_rl_validation_score import error, measure_grid
from scipy.spatial.transform import Rotation, Slerp

from mjlab.tasks.mz2603_distillation.commands import AXES
from mjlab.tasks.mz2603_distillation.teacher import ik_diagnostics
from mjlab.tasks.mz2603_teleop.standard_motion.audit import prefix
from mjlab.tasks.mz2603_teleop.standard_motion.metrics import joint_window, rms
from mjlab.tasks.mz2603_teleop.standard_motion.scoring import dynamics, rescore

from .shared import DT, METRICS, PAIRS, SIDES, identity
from .targets import spans

FLAGS = (
  "guard",
  "refused",
  "corrected",
  "contact",
  "state_limit",
  "command_limit",
  "overspeed",
  "overacceleration",
  "detached",
  "sustained",
  "low_pitch",
  "negative_pitch",
  "ik_failure",
  "failure",
)
GROUPS = {"waist": slice(0, 2), "left": slice(2, 9), "right": slice(9, 16)}


def valid_mask(flags):
  return ~np.stack(
    [
      flags[key]
      for key in (
        "state_limit",
        "command_limit",
        "overspeed",
        "overacceleration",
        "sustained",
        "failure",
        "refused",
        "ik_failure",
      )
    ]
  ).any(axis=0)


def health(w, row, c, rule, caps):
  n = len(w["receipt"])
  samples = min(row["samples"], n)
  state = w["body_state"].astype(float)
  q = state[:, AXES]
  cmd = w["receipt"]
  if "teacher" in w:
    np.testing.assert_array_equal(w["ik_stamp"], np.arange(samples) * DT)
    admitted = w["ik_admitted"].astype(bool)
    status = w["teacher"][:, 64:80]
    guard = (status == 3).any(1)
    ik = w["ik_result"] == 3
    extra = ik_diagnostics(w, samples)
    for i, label in enumerate(("tracking", "hold", "braking", "reused"), 1):
      extra[label] = int((status[: row["samples"] - 1] == i).any(1).sum())
  else:
    host = w["host"]
    admitted = host[:samples, 0] == np.arange(samples)
    if (host[:, 0] > np.arange(n)).any() or (host[samples:, 0] >= 0).any():
      raise ValueError("Noncausal actor input")
    guard = host[:, 3].astype(bool)
    ik = np.zeros(samples, bool)
    extra = dict(
      reseeds=int(host[:, 2].sum()),
      constraints=int((w["constraint_flags"][: row["samples"] - 1] != 0).any(1).sum()),
    )
    np.testing.assert_array_equal(
      w["selected_acceleration"][~guard], w["raw_acceleration"][~guard]
    )
    np.testing.assert_allclose(
      w["selected_acceleration"][guard], -w["pre"][guard, 16:32] / 0.005
    )
  rejected = np.zeros(n, bool)
  rejected[:samples] = ~admitted
  miss = np.zeros(n, bool)
  miss[:samples] = ik
  before = np.vstack(
    (np.r_[q[0], np.zeros(32)], cmd[:-1, [0, 1, 3]].reshape(n - 1, 48))
  )
  discrepancy = abs(before - w["pre"])
  diff = abs(cmd[:, 3] - w["raw_acceleration"])
  detach = rule.axis_mask(cmd[:, 0], cmd[:, 1], q[1:])
  tolerance = c["position_tolerance_rad"]

  def outside(x):
    return ((x < rule.lower - tolerance) | (x > rule.upper + tolerance)).any(1)

  pitch = q[1:, 1]
  lo, hi = c["trust_pitch"]
  flags = dict(
    guard=guard,
    refused=rejected,
    corrected=(diff > c["correction_rad_s2"]).any(1),
    contact=w["contact"] > 0,
    state_limit=outside(q[1:]),
    command_limit=outside(cmd[:, 0]),
    overspeed=(abs(cmd[:, 1]) > caps.vmax.numpy() + c["command_tolerance"]).any(1),
    overacceleration=(abs(cmd[:, 3]) > caps.amax.numpy() + c["command_tolerance"]).any(
      1
    ),
    detached=detach.any(1),
    sustained=rule.sustained(detach).any(1),
    low_pitch=(pitch >= 0) & (pitch < lo),
    negative_pitch=pitch < 0,
    ik_failure=miss,
    failure=w["failed"],
  )
  m = min(row["samples"] - 1, n)
  info = dict(
    packets=samples,
    accepted=int(admitted.sum()),
    rejected=int((~admitted).sum()),
    history_max=discrepancy.max(),
    init_max=discrepancy[0].max(),
    roll_max_rad=abs(state[: m + 1, 2]).max(),
    correction_rms=rms(diff[:m]),
    correction_max=diff[:m].max(),
    contact_max_mm=w["contact"][:m].max(),
    gap_rad=abs(q[1 : m + 1] - cmd[:m, 0]).max(),
    yaw_range_rad=np.ptp(q[: m + 1, 0]),
    pitch_range_rad=np.ptp(q[: m + 1, 1]),
    **extra,
  )
  info.update({key + "_ticks": int(x[:m].sum()) for key, x in flags.items()})
  return (
    flags,
    info,
    np.r_[~outside(q[:1]), valid_mask(flags)],
    (pitch >= lo) & (pitch <= hi),
  )


def shifted(fk, lag, n):
  out = np.full((n, 7), np.nan)
  if lag is None or len(fk) < 2:
    return out
  x = np.arange(n) + lag / 5
  ok = x <= len(fk) - 1
  a = np.floor(x[ok]).astype(int)
  b = np.ceil(x[ok]).astype(int)
  out[ok, :3] = fk[a, :3] + (x[ok] - a)[:, None] * (fk[b, :3] - fk[a, :3])
  out[ok, 3:] = Slerp(np.arange(len(fk)), Rotation.from_quat(fk[:, 3:]))(
    x[ok]
  ).as_quat()
  return out


def position_scores(target, fk):
  n = len(target)
  lag = None
  errors = np.full((n, 4), np.nan)
  count = min(len(fk), n)
  errors[:count, :2] = error(target[:count], fk[:count])
  if len(fk) >= n + 30:
    lag, knots, _ = measure_grid(target, fk)
    aligned = shifted(fk, lag, n)
    errors[:, 2:] = error(target, aligned)
    np.testing.assert_allclose(errors[::4], knots, atol=1e-9)
    errors[::4] = knots
  return lag, errors


def lane(w, meta, row, poses, c, rule, caps):
  w = prefix(w)
  n = len(w["receipt"])
  masks = np.zeros(row["samples"] + 60, bool)
  failure = np.flatnonzero(w["failed"])
  last = int(failure[0]) if failure.size else n
  fk = w["body_state"][: last + 1, 38:52].astype(float).reshape(-1, 2, 7)
  lag, err = zip(
    *(position_scores(poses[:, h], fk[:, h]) for h in range(2)), strict=True
  )
  record = dict(
    meta=meta, w=w, lag=lag, error=np.stack(err, axis=1), fk=fk, valid=masks, last=last
  )
  if not n:
    record.update(
      flags={}, health={}, trusted=np.array([], bool), score=None, signals=None
    )
    return record
  flags, info, ok, trusted = health(w, row, c, rule, caps)
  masks[: last + 1] = ok[: last + 1]
  ep = SimpleNamespace(poses=poses, stamp_ns=np.arange(len(poses)) * DT)
  score = rescore(ep, w, rule, caps.amax.numpy())
  info["reward_residual"] = abs(score["residual"]).max()
  if info["reward_residual"] > 2e-6 or score["ref"][row["samples"] - 1 :, :, 7].any():
    raise ValueError("B0 decomposition or tail")
  signals = dynamics(w["body_state_ns"], w["body_state"])
  record.update(flags=flags, health=info, trusted=trusted, score=score, signals=signals)
  return record


def common_masks(records, n):
  # A fractional FK needs BOTH valid bracketing feedback samples. An invalid
  # time on one controller removes the same source timestamp for all three.
  raw = np.stack([r["valid"][:n] for r in records]).all(0)
  common = np.tile(raw[:, None], (1, 2))
  trusted = raw[1:].copy()
  for r in records:
    x = r["trusted"][: n - 1]
    trusted[: len(x)] &= x
    trusted[len(x) :] = False
    for h, lag in enumerate(r["lag"]):
      if lag is None:
        common[:, h] = False
        continue
      a, b = lag // 5, (lag + 4) // 5
      common[:, h] &= r["valid"][a : a + n] & r["valid"][b : b + n]
  return raw, common, trusted


def describe(values):
  result = {"frames": len(values)}
  for i, k in enumerate(METRICS[:4]):
    x = values[:, i]
    result.update(
      {
        k: x.mean() if len(x) else None,
        "rms_" + k: rms(x),
        "peak_" + k: x.max() if len(x) else None,
        "p95_" + k: np.percentile(x, 95) if len(x) else None,
        "p99_" + k: np.percentile(x, 99) if len(x) else None,
      }
    )
  return result


def tracks(row, rec, common):
  info = rec["meta"]
  e = rec["error"]
  for mode, base in (("official", np.ones_like(common)), ("common", common)):
    for key, idx in (("left", [0]), ("right", [1]), ("both", [0, 1])):
      block = e[:, idx]
      valid = base[:, idx] & np.isfinite(block).all(2)
      dense = block[valid]
      good = valid[::4]
      knots = block[::4][good]
      lags = [rec["lag"][h] for h in idx if rec["lag"][h] is not None]
      item = dict(
        identity(row),
        hand=key,
        controller=info["controller"],
        scope=mode,
        seconds=(len(e) - 1) * 0.005,
        complete=info["complete"],
        failure=info["failure"],
        coverage=len(knots) / good.size,
        delay_ms=np.mean(lags) if len(knots) else None,
        dense_frames=len(dense),
        dense_mm=dense[:, 0].mean() if len(dense) else None,
        dense_deg=dense[:, 1].mean() if len(dense) else None,
        **describe(knots),
      )
      for i, k in enumerate(METRICS[:4]):
        if len(knots):
          a, h = np.argwhere(good)[knots[:, i].argmax()]
          item["at_" + k] = int(a) * 20
          item["side_" + k] = SIDES[idx[h]]
      yield item


def pair_rows(rows, keys, metrics, models):
  lookup = {tuple(row[k] for k in keys) + (row["controller"],): row for row in rows}
  for row in rows:
    if row["controller"] != models[0]:
      continue
    base = {k: row[k] for k in keys}
    for a, b in PAIRS:
      first, second = [lookup[(*base.values(), models[j])] for j in (a, b)]
      out = dict(base, first=models[a], second=models[b])
      out["failed"] = not (first.get("complete", True) and second.get("complete", True))
      for k in metrics:
        x, y = first.get(k), second.get(k)
        out[k] = None if x is None or y is None else x - y
      yield out


def joint_scores(row, rec, labels, width):
  if rec["signals"] is None:
    return
  n = min(row["samples"] - 1, rec["last"])
  for key, v, skip in (("J5", rec["signals"][2], 1), ("B30", rec["signals"][3], 11)):
    for group, sl in GROUPS.items():
      x = v[skip:n, sl]
      if not x.size:
        continue
      yield dict(
        identity(row),
        controller=rec["meta"]["controller"],
        metric=key,
        group=group,
        **joint_window(x, labels[sl], skip + 1, width),
      )


def system_events(rec, n):
  for flag, mask in rec["flags"].items():
    if flag == "ik_failure" and "teacher" not in rec["w"]:
      continue
    for i, j in spans(mask[:n]):
      yield flag, i, j
