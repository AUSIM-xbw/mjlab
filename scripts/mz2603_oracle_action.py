"""Score candidate and native-executable actions on identical recorded histories."""

import argparse
import json
from pathlib import Path

import numpy as np
from mz2603_collect import ASSET_URDF, CONTROLLER_CONFIG, EXECUTOR_LIBRARY

from mjlab.tasks.mz2603_distillation.commands import (
  AXES,
  CONTROL_NS,
  JOINT_NAMES,
  TargetPoseBuffer,
)
from mjlab.tasks.mz2603_distillation.executor_native import NativeAccelerationExecutor
from mjlab.tasks.mz2603_distillation.oracle import MODES
from mjlab.tasks.mz2603_distillation.rollout import RawTargetSchedule
from mjlab.tasks.mz2603_distillation.sequence_dataset import TraceEpisode


def action_moments(pred, label, selected):
  p, y = pred.astype(float), label.astype(float)
  keep = selected & np.isfinite(p) & np.isfinite(y)
  nz = keep & (np.abs(y) > 0.1)
  return np.stack(
    (
      keep.sum(0),
      np.where(keep, p - y, 0).sum(0),
      np.where(keep, (p - y) ** 2, 0).sum(0),
      np.where(keep, p * p, 0).sum(0),
      np.where(keep, y * y, 0).sum(0),
      np.where(keep, p * y, 0).sum(0),
      nz.sum(0),
      (nz & (np.sign(p) == np.sign(y))).sum(0),
    )
  )


def describe(s):
  count, bias, sq, pp, yy, py, nn, dd = s

  def ratio(a, b, root=False):
    v = np.divide(a, b, out=np.full(np.shape(a), np.nan, dtype=float), where=b != 0)
    if root:
      v = np.sqrt(v)
    if v.ndim == 0:
      return float(v) if np.isfinite(v) else None
    return [float(x) if np.isfinite(x) else None for x in v]

  return {
    "axis_labels": count.astype(int).tolist(),
    "signed_mean_rad_s2": ratio(bias, count),
    "action_rmse_rad_s2": ratio(sq, count, True),
    "proposal_rms_rad_s2": ratio(pp, count, True),
    "teacher_rms_rad_s2": ratio(yy, count, True),
    "correction_gain": ratio(py, yy),
    "nonzero_direction_labels": nn.astype(int).tolist(),
    "direction_agreement": ratio(dd, nn),
  }


def actual_modes(ep, clock, velocity):
  schedule = RawTargetSchedule()
  target = TargetPoseBuffer(ep.stamps, ep.arrivals, ep.poses)
  modes = []
  for t, v in zip(clock, velocity, strict=True):
    for ev in target.advance(int(t)):
      schedule.observe(ev, int(t))
    modes.append(schedule.mode(int(t), v))
  return np.array(modes)


def recording(role, candidate, parent, root, k, executor):
  ep = TraceEpisode(candidate)
  d = ep.read(
    0,
    ep.ticks,
    (
      "decision_ns",
      "position_start",
      "velocity_start",
      "integration_start_ns",
      "body_state",
      "acceleration",
      "label_valid",
      "applied_acceleration",
    ),
  )
  if role == "R8":
    extras = ep.read(
      0,
      ep.ticks,
      ("student_mode", "teacher_executable_acceleration", "student_acceleration"),
    )
    modes = extras["student_mode"]
    target_executable = extras["teacher_executable_acceleration"]
  else:
    modes = actual_modes(ep, d["decision_ns"], d["velocity_start"])
    target_executable = d["applied_acceleration"]
  teacher_feedback = TraceEpisode(parent).read(0, ep.ticks, ("body_state",))[
    "body_state"
  ]
  nominal_gap = np.sqrt(
    np.mean((d["position_start"] - d["body_state"][:, AXES]) ** 2, axis=1)
  )
  physical_gap = np.sqrt(
    np.mean((teacher_feedback[:, AXES] - d["body_state"][:, AXES]) ** 2, axis=1)
  )
  cohorts = {
    "all": np.ones(ep.ticks, bool),
    "nominal_feedback_below_0p1rad": nominal_gap < 0.1,
    "nominal_feedback_at_least_0p1rad": nominal_gap >= 0.1,
    "physical_teacher_state_below_0p1rad": physical_gap < 0.1,
    "physical_teacher_state_at_least_0p1rad": physical_gap >= 0.1,
  }
  stats = {}
  parity = None
  for mode in MODES:
    with np.load(root / "same_state" / role / mode / f"{k}.npz") as f:
      raw = f["policy_a"]
    executed = np.empty_like(raw, dtype=np.float64)
    for t, (q, v, start, command, actor) in enumerate(
      zip(
        d["position_start"],
        d["velocity_start"],
        d["integration_start_ns"],
        raw,
        modes,
        strict=True,
      )
    ):
      if actor == "hold":
        v = np.zeros(16)
        command = np.zeros(16)
      elif actor == "braking":
        command = -v / (CONTROL_NS / 1e9)
      executed[t] = executor.integrate(
        command, q, v, start, sequence=t + 1
      ).acceleration
    if mode == "B0":
      dest = root / "action_waveforms" / role
      dest.mkdir(parents=True, exist_ok=True)
      np.savez_compressed(
        dest / f"{k}.npz",
        decision_ns=d["decision_ns"],
        tracking=d["label_valid"],
        student_raw_a=raw,
        student_executable_a=executed,
        teacher_candidate_a=d["acceleration"],
        teacher_executable_a=target_executable,
        actual_committed_a=d["applied_acceleration"],
        nominal_feedback_rms_rad=nominal_gap,
        physical_teacher_rms_rad=physical_gap,
      )
    if role == "R8" and mode == "B0":
      raw_delta = raw - extras["student_acceleration"]
      act_delta = executed - d["applied_acceleration"]
      parity = {
        "network_vs_recorded_output_max_abs": float(np.max(np.abs(raw_delta))),
        "network_vs_recorded_output_rmse": float(np.sqrt(np.mean(raw_delta**2))),
        "native_vs_recorded_applied_max_abs": float(np.max(np.abs(act_delta))),
        "native_vs_recorded_applied_rmse": float(np.sqrt(np.mean(act_delta**2))),
      }
    for cohort, rows in cohorts.items():
      keep = rows[:, None] & d["label_valid"]
      for key, p, y in (
        ("raw_vs_candidate", raw, d["acceleration"]),
        ("applied_vs_teacher_applied", executed, target_executable),
        ("raw_to_own_applied", raw, executed),
        ("teacher_candidate_to_teacher_applied", d["acceleration"], target_executable),
      ):
        stats[(mode, cohort, key)] = action_moments(p, y, keep)
  return stats, parity, {name: int(x.sum()) for name, x in cohorts.items()}


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--manifest", type=Path, required=True)
  p.add_argument("--root", type=Path, required=True)
  p.add_argument("--ids", type=int, nargs="+", required=True)
  p.add_argument("--role", choices=("Teacher", "R8"), required=True)
  a = p.parse_args()
  split = json.loads(a.manifest.read_text())
  paths = dict(zip(split["groups"]["validation"], split["validation"], strict=True))
  sums = {}
  recordings = []

  def pack(stats, per_axis):
    out = {}
    for (mode, cohort, key), value in stats.items():
      field = {"pooled": describe(value.sum(1))}
      if per_axis and cohort == "all":
        field["per_axis"] = describe(value)
      out.setdefault(mode, {}).setdefault(cohort, {})[key] = field
    return out

  with NativeAccelerationExecutor(
    EXECUTOR_LIBRARY, CONTROLLER_CONFIG, ASSET_URDF
  ) as executor:
    for k in a.ids:
      parent = a.manifest.parent / paths[k]
      ep = parent if a.role == "Teacher" else a.root / "B0" / str(k)
      stats, parity, cohorts = recording(a.role, ep, parent, a.root, k, executor)
      for key, val in stats.items():
        sums[key] = sums.get(key, 0) + val
      recordings.append(
        {
          "id": k,
          "ticks_by_cohort": cohorts,
          "B0_replay_parity": parity,
          "scoring": pack(stats, False),
        }
      )
      print(a.role, k, flush=True)
  (a.root / f"action_{a.role}.json").write_text(
    json.dumps(
      {
        "joint_order": JOINT_NAMES,
        "normal_deviation_threshold_rad": 0.1,
        "cohort_metric": "RMS across 16 joints, pre-decision; scoring mask is native Teacher tracking per axis",
        "score": pack(sums, True),
        "recordings": recordings,
      },
      indent=2,
      allow_nan=False,
    )
    + "\n"
  )


if __name__ == "__main__":
  main()
