"""Score all locked Validation68 trajectories using only actual measured feedback."""

import argparse
from pathlib import Path

import numpy as np
from mz2603_mlp_score import HANDS, physical, summarize
from mz2603_rl_smooth import hand_report, intervals, joint_signals, norm, target_masks

from mjlab.tasks.mz2603_distillation.detachment import DetachmentRule
from mjlab.tasks.mz2603_distillation.unified.timed.corpus import dump, read
from mjlab.tasks.mz2603_distillation.unified.timed.integral import ConstrainedStep
from mjlab.tasks.mz2603_teleop.commands import checked
from mjlab.tasks.mz2603_teleop.validation import NAME, prepare


def unit(q):
  n = norm(q)[:, None]
  if np.any(n < 1e-8) or not np.isfinite(q).all():
    raise ValueError("Invalid orientation")
  return q / n


def error(target, observed):
  """Endpoint distance in mm and orientation geodesic in degrees."""
  a, b = unit(target[:, 3:]), unit(observed[:, 3:])
  b[(a * b).sum(1) < 0] *= -1
  angle = 4 * np.arctan2(norm(a - b), norm(a + b))
  return np.column_stack(
    (norm(target[:, :3] - observed[:, :3]) * 1000, np.degrees(angle))
  )


def measure_grid(target, fk):
  """Same least-squares delay as mz2603_mlp_score.measure on the 20 ms knots.

  For the four fractional delays in each 5 ms bin, squared displacement is
  quadratic. Evaluate its three coefficients once per bin. Use that same
  fitted delay and short-arc SLERP for aligned orientation.
  """
  if len(target) % 4 != 1 or len(fk) < len(target) + 30:
    raise ValueError("Incomplete grid or missing delay tail")
  n = len(target)
  raw = error(target, fk[:n])
  knots = target[::4]
  costs = np.empty(151)
  for i in range(31):
    a = fk[i : i + n : 4, :3]
    d = a - knots[:, :3]
    costs[5 * i] = np.sum(d * d)
    if i < 30:
      v = fk[i + 1 : i + 1 + n : 4, :3] - a
      u = np.arange(1, 5) * 0.2
      costs[5 * i + 1 : 5 * i + 5] = (
        costs[5 * i] + 2 * u * np.sum(v * d) + u**2 * np.sum(v * v)
      )
  lag = int(np.argmin(costs))
  i, j = divmod(lag, 5)
  sampled = fk[i : i + n : 4].copy()
  if j:
    f = j / 5
    end = fk[i + 1 : i + 1 + n : 4]
    sampled[:, :3] += f * (end[:, :3] - sampled[:, :3])
    a, b = unit(sampled[:, 3:]), unit(end[:, 3:])
    b[(a * b).sum(1) < 0] *= -1
    theta = np.arccos(np.clip((a * b).sum(1), 0, 1))[:, None] / np.pi
    sampled[:, 3:] = unit(
      (1 - f) * np.sinc((1 - f) * theta) * a + f * np.sinc(f * theta) * b
    )
  return lag, np.column_stack((raw[::4], error(knots, sampled))), raw


def movement(wave, state, clock, target):
  """No extrapolated tail in motion, effort, posture, guard or hold metrics."""
  m = len(target["poses"]) - 1
  clock, state = clock[: m + 1], state[: m + 1]
  v, a, jerk, high = joint_signals(clock, state)
  pitch = state[1:, 1]
  motor = wave["waist_effort_nm"][:m, :2].astype(float)
  if not np.isfinite(motor).all():
    raise ValueError("Nonfinite motor torque")
  if "teacher" in wave:
    status = wave["teacher"][:m, 64:80]
    guard = (status == 3).any(1)
    missing = np.zeros(m, bool)
  else:
    host = wave["host"][:m]
    guard = host[:, 3].astype(bool)
    missing = host[:, 0] != np.arange(m)
  raw = wave["raw_acceleration"][:m].astype(float)
  applied = wave["receipt"][:m, 3]
  if not np.isfinite(raw).all():
    raise ValueError("Nonfinite policy action")
  out = dict(
    samples=m + 1,
    intervals=m,
    guard_active=int(guard.sum()),
    not_admitted=int(missing.sum()),
    low=int(((pitch >= 0) & (pitch < 0.025)).sum()),
    negative=int((pitch < 0).sum()),
    below_pct=100 * float(((pitch >= 0) & (pitch < 0.025)).mean()),
    yaw_rms=float(np.sqrt(np.mean(motor[:, 0] ** 2))),
    pitch_rms=float(np.sqrt(np.mean(motor[:, 1] ** 2))),
    corrected_ticks=int(np.any(abs(applied - raw) > 1e-5, axis=1).sum()),
    correction_rms=float(np.sqrt(np.mean((applied - raw) ** 2))),
    isolated_n=0,
    isolated_sum_mm=0.0,
    isolated_speed_squares=0.0,
    stalls_n=0,
  )
  for label, s in (("waist", slice(0, 2)), ("arms", slice(2, None))):
    out[label + "_jerk_rms"] = float(np.sqrt(np.mean(jerk[:, s] ** 2)))
    out[label + "_hf_v_rms"] = float(np.sqrt(np.mean(high[:, s] ** 2)))
  poses = target["poses"]
  for h, side in enumerate(HANDS):
    # Common target-only masks. A controller cannot make a difficult target
    # disappear from the comparison by triggering a guard or brake.
    mask = np.zeros(m, bool)
    info = hand_report(clock, state, mask, target, h, v, a, jerk, {})
    hold = target_masks(clock, target, mask, h)[0]["hold"]
    moving = norm(np.diff(poses[:, 1 - h, :3], axis=0)) * 200 >= 0.2
    keep = hold & moving
    keep[:4] = keep[-4:] = False
    xyz = state[:, 38 + h * 7 : 41 + h * 7]
    speed = norm(np.diff(xyz, axis=0)[keep]) * 200000
    disp = norm((xyz[1:] - poses[1:, h, :3])[keep]) * 1000
    out["isolated_n"] += len(disp)
    out["isolated_sum_mm"] += float(disp.sum())
    out["isolated_speed_squares"] += float(np.sum(speed**2))
    out["stalls_n"] += len(info["stalls"])
    out[side] = info
  return out


def evaluate_model(dest, rows, tag, digest):
  rule, caps = DetachmentRule.from_config(), ConstrainedStep()
  records = []
  all_errors = {h: [] for h in HANDS}
  for r in rows:
    k = dest / tag / str(r["id"])
    meta = read(k.with_suffix(".json"))
    if not (
      meta["complete"]
      and not meta["failure"]
      and meta["model"] == tag
      and meta["model_sha256"] == digest
      and meta["input_sha256"] == r["input_sha256"]
      and meta["source_sha256"] == r["source_sha256"]
      and meta["ticks"] == r["ticks"]
    ):
      raise ValueError(f"Unmatched or incomplete replay {k}")
    with (
      np.load(checked(r["input"], r["input_sha256"])) as target,
      np.load(checked(k.with_suffix(".npz"), meta["sha256"])) as wave,
    ):
      state, clock, health = physical(wave, rule, caps)
      if len(clock) != r["ticks"] + 1 or len(target["poses"]) != r["samples"]:
        raise ValueError("Missing samples")
      if ("teacher" in wave) != (tag == "Teacher"):
        raise ValueError("Teacher and policy lanes mixed")
      if tag == "Teacher":
        if meta["processed"] != r["samples"]:
          raise ValueError("Unprocessed input")
        health.update(ik_admitted=meta["admitted"], ik_total=meta["processed"])
      motion = movement(wave, state, clock, target)
      record = dict(
        id=r["id"], sha256=meta["sha256"], health=health, motion=motion, hands={}
      )
      poses = target["poses"].astype(float)
      for j, hand in enumerate(HANDS):
        fk = state[:, 38 + 7 * j : 45 + 7 * j]
        lag, source, raw = measure_grid(poses[:, j], fk)
        all_errors[hand].append(source)
        peak = int(source[:, 0].argmax())
        runs = intervals(raw[:, 0] > 100, 1)
        record["hands"][hand] = dict(
          summarize(source),
          delay_ms=lag,
          peak_mm=float(source[peak, 0]),
          peak_s=peak / 50,
          dense_mm=float(raw[:, 0].mean()),
          dense_deg=float(raw[:, 1].mean()),
          over100=int((source[:, 0] > 100).sum()),
          worst_run_ms=5 * max((j - i for i, j in runs), default=0),
        )
      records.append(record)
  totals = {}
  for hand in HANDS:
    totals[hand] = dict(
      summarize(np.concatenate(all_errors[hand])),
      delay_ms=float(np.mean([r["hands"][hand]["delay_ms"] for r in records])),
    )
  totals["both"] = dict(
    summarize(np.concatenate([a for arrays in all_errors.values() for a in arrays])),
    delay_ms=float(np.mean([totals[h]["delay_ms"] for h in HANDS])),
  )
  return dict(metrics=totals, records=records, model=tag, model_sha256=digest)


def score_run(dest, rows=None):
  if rows is None:
    rows = prepare()
  recipe = read(dest / "recipe.json")
  if (
    recipe["rows"] != rows or len(rows) != 68 or any(r["cohort"] != NAME for r in rows)
  ):
    raise ValueError("Not an exact Validation68 replay")
  if recipe.get("dagger") or recipe.get("test_opened"):
    raise ValueError("Unexpected run mode")
  folder = dest / "scores"
  folder.mkdir(exist_ok=True)
  for tag, model in recipe["models"].items():
    report = evaluate_model(dest, rows, tag, model["sha256"])
    file = folder / f"{tag}.json"
    if file.exists():
      if read(file) != report:
        raise ValueError(f"Refusing to replace scores {file}")
    else:
      dump(file, report)
    d = report["metrics"]["both"]
    print(
      tag,
      "mm",
      round(d["position_mm"], 4),
      "delay_ms",
      round(d["delay_ms"], 3),
      flush=True,
    )


if __name__ == "__main__":
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("dest", type=Path)
  score_run(p.parse_args().dest.resolve())
