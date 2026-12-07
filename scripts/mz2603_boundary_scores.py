"""Score frozen boundary windows with causal receipts, common clocks and explicit censoring."""

import argparse
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from mz2603_boundary_recovery import read, runs, save
from scipy.spatial.transform import Rotation, Slerp

from mjlab.tasks.mz2603_distillation.commands import (
  AXES,
  CONTROL_NS,
  JOINT_NAMES,
  PLAYBACK_NS,
)
from mjlab.tasks.mz2603_distillation.detachment import DetachmentRule


def first_run(mask, length=10):
  for a, b in runs(mask):
    if b - a >= length:
      return int(a)
  return None


def boundary_signals(joint, side, command, state, rule):
  j = JOINT_NAMES.index(joint)
  q = command[:, j, 0]
  ms = state[:, AXES[j]]
  bound = rule.upper[j] if side == 1 else rule.lower[j]
  over = side * (q - bound)
  gap = side * (q - ms)
  physical = side * (ms - bound)
  severe = rule.sustained(
    rule.axis_mask(command[:, :, 0], command[:, :, 1], state[:, AXES])
  )[:, j]
  return over, gap, physical, severe


def window_metrics(signals, start, end, contact=None):
  over, gap, physical, severe = [val[start:end] for val in signals]
  if not len(over):
    return None
  near = np.flatnonzero(physical >= -0.03)
  release = None
  if len(near):
    t = first_run(physical[near[0] :] <= -0.06)
    if t is not None:
      release = (int(near[0]) + t) * 5
  normal = (over <= 0.03) & (abs(gap) <= 0.05)
  recovery = first_run(normal)
  return dict(
    ticks=len(over),
    severe_ticks=int(severe.sum()),
    positive_nominal_overrun_integral_rad_s=float(np.maximum(0, over).sum() * 0.005),
    max_nominal_overrun_rad=float(max(0, over.max())),
    max_absolute_nominal_measured_gap_rad=float(abs(gap).max()),
    final_nominal_overrun_rad=float(max(0, over[-1])),
    final_directed_gap_rad=float(gap[-1]),
    start_within_recovery_tolerance=bool(normal[0]),
    entered_near=bool(len(near)),
    first_sustained_physical_release_ms=release,
    first_sustained_nominal_restoration_ms=None if recovery is None else recovery * 5,
    restored_on_last_10_ticks=bool(len(normal) >= 10 and normal[-10:].all()),
    contact_ticks=None if contact is None else int((contact[start:end] > 0).sum()),
    max_contact_mm=None if contact is None else float(contact[start:end].max()),
  )


def score_frozen_boundary_cases(plan, recording_id, command, state, contact=None):
  """Score the same R8 source-clock windows on any full independently acting candidate."""
  rule = DetachmentRule.from_config()
  rows = []
  for spec in plan["cases"]:
    if spec["recording_id"] != recording_id:
      continue
    signals = boundary_signals(spec["joint"], spec["side"], command, state, rule)
    for phase, k in spec["stages"].items():
      if k + 200 > len(command):
        raise ValueError("Incomplete one-second boundary comparison")
      rows.append(
        dict(
          recording_id=recording_id,
          joint=spec["joint"],
          side=spec["side"],
          phase=phase,
          decision_tick=k,
          **window_metrics(signals, k, k + 200, contact),
        )
      )
  return rows


def load_trace(path):
  data = defaultdict(list)
  for p in sorted(path.glob("trace_*.npz")):
    with np.load(p) as z:
      for k in (
        "decision_ns",
        "body_cmd",
        "body_state",
        "body_state_next",
        "selected_acceleration",
        "applied_acceleration",
        "student_acceleration",
        "acceleration",
        "label_valid",
        "contact_penetration_mm",
        "position_start",
        "velocity_start",
        "previous_acceleration",
        "status",
      ):
        data[k].append(z[k])
      clock = z["decision_ns"]
      ref = z["reference_stamp_ns"]
      mask = (ref == clock[:, None, None] - PLAYBACK_NS) & (
        np.arange(ref.shape[2]) < z["reference_count"][:, :, None]
      )
      slot = mask.argmax(2)[:, :, None]
      for k, key in [("q_ref", "reference_position"), ("v_ref", "reference_velocity")]:
        data[k].append(
          np.where(
            mask.any(2), np.take_along_axis(z[key], slot, axis=2)[:, :, 0], np.nan
          )
        )
  return {k: np.concatenate(v) for k, v in data.items()}


def pose_metrics(state, stamps, poses, begin, end):
  # Raw event timestamps are integers. All branches see the same valid targets.
  # Interpolate measured endpoints at event+80ms, as for the primary evaluation.
  sample = (stamps + PLAYBACK_NS) / CONTROL_NS - 1
  take = (sample >= begin) & (sample < end - 1)
  raw = poses[take]
  x = sample[take]
  a = np.floor(x).astype(int)
  f = x - a
  vals = state[:, 38:].reshape(-1, 3, 7)
  res = {}
  for hand, name in enumerate(("left", "right")):
    valid = np.isfinite(raw[:, hand]).all(axis=1) & (
      np.linalg.norm(raw[:, hand, 3:], axis=1) > 1e-8
    )
    target = raw[valid, hand]
    i = a[valid]
    alpha = f[valid, None]
    if not len(i):
      res[name] = None
      continue
    lower_pose = vals[i, hand].astype(float)
    upper_pose = vals[i + 1, hand].astype(float)
    p = lower_pose[:, :3] * (1 - alpha) + upper_pose[:, :3] * alpha
    clock = np.arange(begin, end, dtype=float)
    measured = Slerp(clock, Rotation.from_quat(vals[begin:end, hand, 3:]))(x[valid])
    erra = np.rad2deg((Rotation.from_quat(target[:, 3:]).inv() * measured).magnitude())
    errp = 1000 * np.linalg.norm(p - target[:, :3], axis=1)
    res[name] = dict(
      samples=len(i),
      position_mean_mm=float(errp.mean()),
      orientation_mean_deg=float(erra.mean()),
    )
  return res


def branch_case(root, spec):
  folder = root / f"{spec['recording_id']}_{spec['joint']}"
  base = load_trace(folder / "D0")
  rule = DetachmentRule.from_config()
  j = JOINT_NAMES.index(spec["joint"])
  side = spec["side"]
  N = len(base["decision_ns"])
  assert N == spec["common_stop"]
  rows = []
  with np.load(folder / "D0/targets.npz") as z:
    target_stream = {k: z[k] for k in z.files if k not in ("q0", "v0")}
  stamps, poses = target_stream["stamp_ns"], target_stream["poses"]
  with np.load(spec["baseline_waveform"]) as z:
    orig_q = z["student_state"][:N, AXES]
    orig_a = z["student_applied_a"][:N]
  base_sig = boundary_signals(
    spec["joint"], side, base["body_cmd"], base["body_state_next"], rule
  )
  pairs = {}
  baseline_events = runs(base_sig[-1])
  nearby = [
    (int(a), int(b))
    for a, b in baseline_events
    if a < spec["severe_end"] + 20 and b > spec["severe_begin"] - 20
  ]
  for x in spec["branches"][1:]:
    case = load_trace(folder / x["name"])
    start = x["start"]
    received = target_stream["available_ns"] <= start * CONTROL_NS
    with np.load(folder / x["name"] / "targets.npz") as z:
      if not all(
        np.array_equal(value[received], z[k][received], equal_nan=True)
        for k, value in target_stream.items()
      ):
        raise ValueError(f"Target histories diverged before {x['name']}")
    duration = x["ticks"]
    off = start + duration
    sig = boundary_signals(
      spec["joint"], side, case["body_cmd"], case["body_state_next"], rule
    )
    assert len(case["decision_ns"]) == N
    same_keys = (
      "body_state",
      "position_start",
      "velocity_start",
      "previous_acceleration",
    )
    pre = {k: float(np.max(abs(base[k][start] - case[k][start]))) for k in same_keys}
    row: dict[str, Any] = dict(
      name=x["name"],
      phase=x["phase"],
      actor=x["axis"],
      start_tick=start,
      identical_target_events_by_entry=int(received.sum()),
      intervention_ms=duration * 5,
      common_entry_max_abs=pre,
      physical_entry_q_max_rad=float(
        abs(base["body_state"][start, AXES] - case["body_state"][start, AXES]).max()
      ),
      physical_entry_velocity_max_rad_s=float(
        abs(
          base["body_state"][start, 19 + AXES] - case["body_state"][start, 19 + AXES]
        ).max()
      ),
    )
    for k in (
      "body_state_next",
      "applied_acceleration",
      "student_acceleration",
      "body_cmd",
    ):
      row["prefix_max_abs_" + k] = float(
        np.max(abs(case[k][:start] - base[k][:start]), initial=0)
      )
    for label, (begin, end) in {
      "during": (start, off),
      "after_0p5s": (off, off + 100),
      "after_1s": (off, off + 200),
      "combined": (start, min(N, off + 200)),
    }.items():
      key = f"{start}:{off}:{label}"
      if key not in pairs:
        pairs[key] = {
          **window_metrics(base_sig, begin, end, base["contact_penetration_mm"]),
          "target_80ms": pose_metrics(
            base["body_state_next"], stamps, poses, begin, end
          ),
        }
      row[label] = {
        **window_metrics(sig, begin, end, case["contact_penetration_mm"]),
        "target_80ms": pose_metrics(case["body_state_next"], stamps, poses, begin, end),
      }
      row[label]["D0"] = pairs[key]
    region = slice(start, off)
    valid = case["label_valid"][region, j]
    a = case["acceleration"][region, j]
    ap = case["applied_acceleration"][region, j]
    raw = case["student_acceleration"][region, j]
    vref = case["v_ref"][region, j]
    all_tracking = case["label_valid"][region].all(axis=1)
    row["all_axis_tracking_ticks"] = int(all_tracking.sum())
    if x["axis"] == "same_joint":
      retained = np.arange(len(JOINT_NAMES)) != j
      untouched = (
        case["selected_acceleration"][region][all_tracking][:, retained]
        - case["student_acceleration"][region][all_tracking][:, retained]
      )
      row["unchanged_15_selected_vs_network_max_abs_when_tracking"] = float(
        np.max(abs(untouched), initial=0.0)
      )
    else:
      row["all_axis_executed_vs_teacher_max_abs"] = float(
        abs(case["applied_acceleration"][region] - case["acceleration"][region]).max()
      )
    row["teacher_tracking_fraction"] = float(valid.mean())
    row["axis_action_max_abs_applied_minus_teacher"] = float(np.max(abs(ap - a)))
    row["teacher_inward_mean_rad_s2"] = float(np.mean(-side * a))
    row["network_inward_mean_rad_s2"] = float(np.mean(-side * raw))
    row["ref_inward_fraction_of_valid"] = (
      float(np.mean(side * vref[np.isfinite(vref)] < -0.02))
      if np.isfinite(vref).any()
      else None
    )
    bound = rule.upper[j] if side == 1 else rule.lower[j]
    for tag, tr in [("D0", base), ("acting_branch", case)]:
      qr = tr["q_ref"][region, j]
      vr = tr["v_ref"][region, j]
      known = np.isfinite(qr) & np.isfinite(vr)
      qr = qr[known]
      vr = vr[known]
      q0 = tr["position_start"][region, j][known]
      row["reference_" + tag] = {
        "valid_ticks": int(known.sum()),
        "fraction_at_least_0p06rad_inside": float(np.mean(side * (bound - qr) >= 0.06))
        if len(qr)
        else None,
        "fraction_demanding_inward_velocity": float(np.mean(side * vr < -0.02))
        if len(vr)
        else None,
        "median_inward_position_error_rad": float(np.median(side * (q0 - qr)))
        if len(qr)
        else None,
        "network_proposals_recorded_during_takeover": int(
          np.isfinite(tr["student_acceleration"][region]).all(1).sum()
        ),
      }
    row["entry"] = {
      k: float(case[k][start, j]) if np.isfinite(case[k][start, j]) else None
      for k in (
        "q_ref",
        "v_ref",
        "position_start",
        "velocity_start",
        "student_acceleration",
        "acceleration",
        "applied_acceleration",
      )
    }
    row["entry"]["actual_q"] = float(case["body_state"][start, AXES[j]])
    row["entry"]["actual_v"] = float(case["body_state"][start, 19 + AXES[j]])
    rows.append(row)
  return dict(
    recording_id=spec["recording_id"],
    joint=spec["joint"],
    side=side,
    official_severe_interval=[spec["severe_begin"], spec["severe_end"]],
    D0_confirmed_intervals=baseline_events.tolist(),
    D0_reproduced_selected_severe_within_100ms=bool(nearby),
    actual_D0_nearby_severe_intervals=nearby,
    D0_max_abs_q_vs_original=float(
      abs(orig_q - base["body_state_next"][:, AXES]).max()
    ),
    D0_max_abs_a_vs_original=float(abs(orig_a - base["applied_acceleration"]).max()),
    D0_mean_abs_a_vs_original=float(abs(orig_a - base["applied_acceleration"]).mean()),
    branches=rows,
  )


def paired_branches(cases):
  groups = defaultdict(list)
  for c in cases:
    if not c["D0_reproduced_selected_severe_within_100ms"]:
      continue
    for b in c["branches"]:
      groups[b["phase"], b["actor"], b["intervention_ms"]].append((c, b))
  rows = []
  for (phase, actor, ms), pairs in groups.items():
    item = {
      "phase": phase,
      "actor": actor,
      "duration_ms": ms,
      "matched_cases": len(pairs),
    }
    for interval in ("during", "after_1s", "combined"):
      comp: dict[str, Any] = {}
      for k in (
        "severe_ticks",
        "positive_nominal_overrun_integral_rad_s",
        "max_absolute_nominal_measured_gap_rad",
        "contact_ticks",
      ):
        d = np.array([b[interval][k] - b[interval]["D0"][k] for _, b in pairs])
        comp[k] = {
          "difference_mean": float(d.mean()),
          "difference_median": float(np.median(d)),
          "lower_cases": int(sum(d < -1e-7)),
          "greater_cases": int(sum(d > 1e-7)),
          "baseline_sum": float(sum(b[interval]["D0"][k] for _, b in pairs)),
          "intervention_sum": float(sum(b[interval][k] for _, b in pairs)),
        }
      comp["pose_difference_from_D0"] = {}
      for hand in ("left", "right"):
        v = {}
        for mag in ("position_mean_mm", "orientation_mean_deg"):
          val = [
            (n[mag] - old[mag], n["samples"])
            for _, b in pairs
            if (n := b[interval]["target_80ms"][hand])
            and (old := b[interval]["D0"]["target_80ms"][hand])
          ]
          v[mag] = (
            float(np.average([x for x, _ in val], weights=[n for _, n in val]))
            if val
            else None
          )
        comp["pose_difference_from_D0"][hand] = v
      item[interval] = comp
    item["nominal_restored_by_intervention_end"] = sum(
      b["during"]["restored_on_last_10_ticks"] for _, b in pairs
    )
    item["severe_after_switchback_cases"] = sum(
      b["after_1s"]["severe_ticks"] > 0 for _, b in pairs
    )
    item["D0_severe_after_same_time_cases"] = sum(
      b["after_1s"]["D0"]["severe_ticks"] > 0 for _, b in pairs
    )
    rows.append(item)
  return rows


if __name__ == "__main__":
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--plan", type=Path, required=True)
  p.add_argument("--physical", type=Path, required=True)
  p.add_argument("--out", type=Path, required=True)
  a = p.parse_args()
  data = read(a.plan)
  cases = [branch_case(a.physical, c) for c in data["cases"]]
  save(
    a.out,
    dict(
      definition="Student and same-state native teacher consume true executed receipts at every 5ms. D1 substitutes just implicated axis, D2 executes all 16 native outputs. Physical release requires a visit within 0.03rad followed by 10 consecutive ticks at least 0.06rad inside. Restoration requires command overrun <=0.03rad AND absolute nominal-measured gap <=0.05rad for 10 ticks. Timing measured to first tick of qualifying streak. Initial normal state can yield zero restoration delay; no event or right censor is null. Numeric baseline attached to every common interval. Additional endpoint errors are 80ms-aligned event-weighted means, using only measured finite source hands in the common interval.",
      cases=cases,
      paired=paired_branches(cases),
    ),
  )
