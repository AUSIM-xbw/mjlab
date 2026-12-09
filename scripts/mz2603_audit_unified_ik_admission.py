"""Audit an existing Unified Kinematic Validation replay without changing its gate."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from mz2603_collect import digest

from mjlab.tasks.mz2603_distillation.unified.dataset import load_episode
from mjlab.tasks.mz2603_distillation.unified.export import load_policy
from mjlab.tasks.mz2603_distillation.unified.observation import (
  DT,
  IK_FRAMES,
  JOINT_NAMES,
  SLICES,
  N,
)
from mjlab.tasks.mz2603_distillation.unified.runtime import TIMEOUT_NS

PERCENTILES = [0, 25, 50, 90, 95, 99, 100]


def previous_state(trace, data, event, decision):
  source, arrival = data["source_ns"], data["target_arrival_ns"]
  previous = np.vstack((data["state_q"][0], trace["student_held_q"][:-1]))
  reset = data["reseed"].copy()
  initializing = np.zeros(len(event), bool)
  elapsed = np.full(len(event), DT, np.float32)
  rejection_runs = []
  last = None
  run = 0
  for i, now in enumerate(decision):
    reset[i] |= last is not None and now - arrival[last] > TIMEOUT_NS
    if reset[i]:
      last = None
      previous[i] = data["state_q"][i]
    initializing[i] = last is None
    if event[i] and last is not None:
      if source[i] <= source[last]:
        raise ValueError("Candidate source clock went backwards")
      elapsed[i] = (source[i] - source[last]) * 1e-9
    if trace["admitted"][i]:
      last = i
      if run:
        rejection_runs.append(run)
      run = 0
    elif event[i]:
      run += 1
  if run:
    rejection_runs.append(run)
  return previous, reset, initializing, elapsed, np.asarray(rejection_runs)


def audit_episode(trace, data, lower, upper, v_max):
  for key in ("decision_ns", "source_ns"):
    if not np.array_equal(trace[key], data[key]):
      raise ValueError(f"Recorded {key} differs from the stimulus pack")
  n = len(data["decision_ns"])
  event = data["event_present"] & data["feedback_fresh"]
  decision = data["decision_ns"] + data["target_origin_ns"]
  admitted = trace["admitted"]
  if (admitted & ~event).any():
    raise ValueError("Replay admitted a candidate without an eligible target")
  previous, reset, initializing, elapsed, runs = previous_state(
    trace, data, event, decision
  )
  candidate = trace["student_candidate_q"]
  max_jump = np.maximum(
    v_max * elapsed[:, None], np.where(initializing[:, None], 0.60, 0.15)
  ).astype(np.float32)
  lower, upper = lower - 1e-6, upper + 1e-6
  candidate_delta = np.abs(candidate - previous)
  continuity_fail = ~(candidate_delta <= max_jump)
  position_fail = ~((candidate >= lower) & (candidate <= upper))
  continuity = continuity_fail.any(1)
  position = position_fail.any(1)
  if (admitted & (continuity | position)).any():
    raise ValueError("Reconstructed gate disagrees with recorded admissions")
  obs = data["observation"]
  teacher_q = obs[:, SLICES["ik_q"]].reshape(n, IK_FRAMES, N)[:, -1]
  teacher_dt = obs[:, SLICES["ik_dt"]][:, :1]
  teacher_initializing = obs[:, SLICES["initializing"]].astype(bool)
  teacher_max_jump = np.maximum(
    v_max * teacher_dt, np.where(teacher_initializing, 0.60, 0.15)
  )
  valid = trace["valid"] & event[:, None]
  target = trace["target_q"]
  label_delta = np.abs(target - teacher_q)
  label_jumps = valid & (label_delta > teacher_max_jump)
  forced_delta = np.abs(trace["teacher_forced_q"] - teacher_q)
  label_available = valid.any(1)
  masks = {
    "slots_with_target": data["event_present"],
    "eligible_events": event,
    "admitted": admitted,
    "rejected_position_only": event & position & ~continuity,
    "rejected_continuity_only": event & continuity & ~position,
    "rejected_both": event & position & continuity,
    "rejected_after_passing_position_and_continuity": (
      event & ~admitted & ~position & ~continuity
    ),
    "measured_seed_events": event & initializing,
    "admitted_from_measured_seed": admitted & initializing,
    "timeout_or_input_reseeds": reset,
    "native_label_present": label_available,
    "native_label_exceeds_own_predecessor_continuity": label_jumps.any(1),
    "native_label_exceeds_student_predecessor_continuity": (
      valid & (np.abs(target - previous) > max_jump)
    ).any(1),
    "native_label_outside_policy_ik_bounds": (
      valid & ((target < lower) | (target > upper))
    ).any(1),
    "teacher_forced_student_exceeds_continuity": (
      event & (forced_delta > teacher_max_jump).any(1)
    ),
  }
  stats = {
    "max_abs_autonomous_candidate_minus_previous_accepted_rad": (
      candidate_delta.max(1)[event]
    ),
    "max_abs_native_label_minus_previous_teacher_accepted_rad": (
      np.where(valid, label_delta, 0).max(1)[label_available]
    ),
    "max_abs_teacher_forced_candidate_minus_previous_teacher_accepted_rad": (
      forced_delta.max(1)[event]
    ),
    "time_since_previous_accepted_ms": elapsed[event] * 1e3,
    "source_to_arrival_ms": (
      data["target_arrival_ns"][event] - data["source_ns"][event]
    )
    * 1e-6,
    "arrival_to_decision_ms": (decision[event] - data["target_arrival_ns"][event])
    * 1e-6,
    "consecutive_rejected_events": runs,
  }
  axis_masks = {
    "continuity_failing_axes": continuity_fail & event[:, None],
    "position_failing_axes": position_fail & event[:, None],
    "native_label_continuity_failing_axes": label_jumps,
  }
  return (
    {key: int(mask.sum()) for key, mask in masks.items()},
    stats,
    {key: mask.sum(0) for key, mask in axis_masks.items()},
  )


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--history", type=Path, required=True)
  parser.add_argument(
    "--packs", type=Path, required=True, help="Validation pack directory"
  )
  parser.add_argument("--checkpoint", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args()
  summary = json.loads((args.history / "metrics.json").read_text())
  checkpoint_hash = digest(args.checkpoint)
  if checkpoint_hash != summary["checkpoint_sha256"]:
    parser.error("The checkpoint must be the one from the audited replay")
  policy = load_policy(args.checkpoint, "cpu")
  limits = tuple(t.detach().numpy() for t in (policy.q_min, policy.q_max, policy.v_max))
  counts, all_stats, all_axes, episodes = Counter(), {}, {}, []
  for row in summary["per_recording"]:
    name = row["recording"]
    episode = load_episode(args.packs / name)
    if episode.split != "validation":
      raise ValueError(f"Expected a frozen Validation recording in {episode.path}")
    path = args.history / name
    with np.load(path, allow_pickle=False) as f:
      one, stats, axes = audit_episode(dict(f), episode.arrays, *limits)
    counts.update(one)
    for key, value in stats.items():
      all_stats.setdefault(key, []).append(value)
    for key, value in axes.items():
      all_axes.setdefault(key, np.zeros_like(value))
      all_axes[key] += value
    episodes.append(
      {
        "stimulus": name,
        "history_sha256": digest(path),
        "pack_sha256": digest(episode.path),
        **one,
      }
    )
  if (
    counts["admitted"] != summary["student_admitted"]
    or counts["slots_with_target"] != summary["eligible_pose_events"]
  ):
    raise ValueError("Audit does not reproduce the original replay event totals")
  output = {
    "checkpoint_sha256": checkpoint_hash,
    "counts": counts,
    "per_episode": episodes,
    "percentile_order": PERCENTILES,
    "percentiles": {},
    "axis_counts": {
      key: dict(zip(JOINT_NAMES, value.tolist(), strict=True))
      for key, value in all_axes.items()
    },
  }
  for key, chunks in all_stats.items():
    values = np.concatenate(chunks)
    finite = values[np.isfinite(values)]
    output["percentiles"][key] = {
      "finite_count": len(finite),
      "nonfinite_count": int(len(values) - len(finite)),
      "values": np.percentile(finite, PERCENTILES).tolist() if len(finite) else [],
    }
  with args.out.open("x") as out:
    out.write(json.dumps(output, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
  main()
