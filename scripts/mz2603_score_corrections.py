"""Replay a completed E3 on its actual receipts to measure corrective action error."""

import argparse
import json
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
from mz2603_collect import (
  ASSET_URDF,
  CONTROLLER_CONFIG,
  EXECUTOR_LIBRARY,
  IK_CONFIG,
  TEACHER_LIBRARY,
  digest,
)

from mjlab.tasks.mz2603_distillation.commands import (
  AXES,
  CONTROL_NS,
  JOINT_NAMES,
  PLAYBACK_NS,
  TargetPoseBuffer,
)
from mjlab.tasks.mz2603_distillation.executor_native import NativeAccelerationExecutor
from mjlab.tasks.mz2603_distillation.native import (
  ExecutionReceipt,
  NativeController,
  Status,
)
from mjlab.tasks.mz2603_distillation.rollout import StudentRunner, predict_batch
from mjlab.tasks.mz2603_distillation.training import load_policy


def replay(path, episode, *, model=None, initial_difference=0.0):
  """Keep both the labeling teacher and any comparison policy on the recorded history."""
  meta = json.loads((episode / "meta.json").read_text())
  with np.load(path, allow_pickle=False) as data:
    if "student_initial_feedback" in data:
      initial_state = data["student_initial_feedback"]
    elif initial_difference == 0:
      with np.load(episode / "trace_000000.npz", allow_pickle=False) as initial:
        initial_state = initial["body_state"][0]
    else:
      raise ValueError("Missing the actual physical reset feedback")
    state = data["student_state"]
    command, applied = data["student_cmd"], data["student_applied_a"]
    clock = data["clock_ns"]
    targets = TargetPoseBuffer(
      data["target_stamp"], data["target_available"], data["student_effective"]
    )
    raw_targets = TargetPoseBuffer(
      data["target_stamp"], data["target_available"], data["raw_target"]
    )
    q_difference = state[:, AXES] - data["teacher_state"][:, AXES]
    teacher_cmd = data["teacher_cmd"]
    teacher_applied = data["teacher_applied_a"]
  speed = np.sqrt(np.mean(np.square(teacher_cmd[..., 1]), axis=1))
  teacher_action = np.empty_like(applied)
  scored = applied.copy()
  valid = np.zeros(applied.shape, dtype=bool)
  with ExitStack() as stack:
    teacher = stack.enter_context(
      NativeController(
        TEACHER_LIBRARY,
        IK_CONFIG,
        CONTROLLER_CONFIG,
        ASSET_URDF,
        origin_ns=meta["origin_ns"],
      )
    )
    teacher.reset()
    runner = None
    if model is not None:
      executor = stack.enter_context(
        NativeAccelerationExecutor(EXECUTOR_LIBRARY, CONTROLLER_CONFIG, ASSET_URDF)
      )
      runner = StudentRunner(model, executor, initial_state)
    for i, end_ns in enumerate(clock):
      now = int(end_ns) - CONTROL_NS
      fb = initial_state if i == 0 else state[i - 1]
      events = targets.advance(now)
      tick = teacher.teacher_tick(now, fb[:19], fb[19:38], events)
      if i and not (
        np.array_equal(tick.position_start, command[i - 1, :, 0])
        and np.array_equal(tick.velocity_start, command[i - 1, :, 1])
        and np.array_equal(tick.previous_acceleration, applied[i - 1])
      ):
        raise ValueError("Shadow teacher lost the executed nominal state")
      teacher_action[i] = tick.acceleration
      valid[i] = tick.command_valid & (tick.status == Status.TRACKING)
      receipt = ExecutionReceipt(
        tick.sequence,
        command[i, :, 0],
        command[i, :, 1],
        np.empty(0),
        applied[i],
        np.full(len(JOINT_NAMES), int(end_ns) - PLAYBACK_NS, dtype=np.int64),
      )
      if runner is not None:
        inputs = runner.prepare(now, fb, raw_targets.advance(now))
        for expected, observed in zip(events, inputs[2], strict=True):
          if not np.array_equal(expected.pose, observed.pose, equal_nan=True):
            raise ValueError("FK anchor replay differs from the recorded acting state")
        proposed = predict_batch([runner], now, [inputs])[0]
        alternative, _ = runner.execute(now, proposed)
        scored[i] = alternative.acceleration
        runner.accept(now, receipt)
      teacher.commit(receipt, independent_student=True)
  return (
    clock,
    q_difference,
    speed,
    scored,
    teacher_action,
    valid,
    applied,
    teacher_applied,
  )


def summarize(error, prediction, label, valid, qerr, selection):
  keep = valid & selection[:, None]
  axis_counts = keep.sum(axis=0)
  squared = np.where(keep, error**2, 0).sum(axis=0)
  wanted = label[keep]
  proposed = prediction[keep]
  energy_teacher = np.sum(wanted**2)
  energy_proposal = np.sum(proposed**2)
  product = np.sum(wanted * proposed)
  norm = np.sqrt(energy_teacher * energy_proposal)
  nonzero = keep & (np.abs(label) > 0.1)
  direction = (np.sign(prediction) == np.sign(label)) & nonzero
  return {
    "ticks": int(selection.sum()),
    "valid_axis_labels": int(axis_counts.sum()),
    "action_rmse_rad_s2": float(np.sqrt(squared.sum() / axis_counts.sum()))
    if axis_counts.any()
    else None,
    "teacher_action_rms_rad_s2": float(np.sqrt(energy_teacher / len(wanted)))
    if len(wanted)
    else None,
    "proposal_rms_rad_s2": float(np.sqrt(energy_proposal / len(proposed)))
    if len(proposed)
    else None,
    "correction_gain": float(product / energy_teacher) if energy_teacher else None,
    "cosine": float(product / norm) if norm else None,
    "action_rmse_by_axis_rad_s2": [
      float(np.sqrt(s / n)) if n else None
      for s, n in zip(squared, axis_counts, strict=True)
    ],
    "nonzero_direction_labels": int(nonzero.sum()),
    "direction_agreement": float(direction.sum() / nonzero.sum())
    if nonzero.any()
    else None,
    "visited_state_q_rmse_rad": float(np.sqrt(np.mean(qerr[selection] ** 2)))
    if selection.any()
    else None,
  }


@torch.inference_mode()
def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--e3", nargs="+", type=Path, required=True)
  parser.add_argument("--recording-ids", nargs="+", type=int, required=True)
  parser.add_argument("--speed-quartiles", nargs=3, type=float, required=True)
  parser.add_argument(
    "--checkpoint", type=Path, help="Counterfactual policy on identical recorded states"
  )
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args()
  model = load_policy(args.checkpoint, "cpu")[0].eval() if args.checkpoint else None
  selections = {}
  hashes = set()
  for report in args.e3:
    doc = json.loads(report.read_text())
    if doc["level"] not in ("E3", "E4"):
      raise ValueError("Expected a physical execution")
    hashes.add(doc["checkpoint_sha256"])
    for i, episode, row in zip(
      doc["recording_ids"], doc["recording_directories"], doc["episodes"], strict=True
    ):
      if i in args.recording_ids:
        if i in selections or row["episode"] != Path(episode).name:
          raise ValueError("Physical recordings must be unique and match their report")
        selections[i] = (
          Path(row["waveform"]),
          Path(episode),
          row["initial_projection_difference"],
        )
  if set(selections) != set(args.recording_ids) or len(hashes) != 1:
    raise ValueError(
      "Require all requested physical runs from a single acting checkpoint"
    )
  results = []
  for i in args.recording_ids:
    waves, episode, delta = selections[i]
    results.append(replay(waves, episode, model=model, initial_difference=delta))
  clock, qerr, speed, prediction, label, valid, _, _ = map(
    np.concatenate, zip(*results, strict=True)
  )
  error = prediction - label
  elapsed = clock / 1e9
  masks = {
    "all": np.ones(len(elapsed), dtype=bool),
    "first_0.5s": elapsed <= 0.5,
    "0.5_to_5s": (elapsed > 0.5) & (elapsed <= 5),
    "after_5s": elapsed > 5,
  }
  quartile = np.searchsorted(args.speed_quartiles, speed, side="right")
  masks.update({f"teacher_speed_Q{i + 1}": quartile == i for i in range(4)})
  output = {
    "acting_checkpoint_sha256": hashes.pop(),
    "scored_checkpoint_sha256": digest(args.checkpoint)
    if args.checkpoint is not None
    else None,
    "source": "new proposal on the recorded pre-action state"
    if model is not None
    else "recorded executed acceleration",
    "recording_ids": args.recording_ids,
    "joint_names": JOINT_NAMES,
    "teacher_speed_quartiles_rad_s": args.speed_quartiles,
    "groups": {
      name: summarize(error, prediction, label, valid, qerr, mask)
      for name, mask in masks.items()
    },
    "state_q_rmse_by_axis_rad": np.sqrt(
      np.mean(qerr.astype(float) ** 2, axis=0)
    ).tolist(),
    "mean_absolute_executed_jerk_rad_s3": {
      role: float(
        np.mean(np.abs(np.concatenate([np.diff(r[index], axis=0) for r in results])))
        / (CONTROL_NS / 1e9)
      )
      for role, index in (("student", 6), ("teacher", 7))
    },
  }
  args.out.parent.mkdir(parents=True, exist_ok=True)
  args.out.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
  main()
