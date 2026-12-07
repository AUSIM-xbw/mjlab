"""Measure local feedback matrices and matched native control on frozen R8 visits."""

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
)
from mz2603_root_cause_baseline import FIXED, STAGE, validation_inputs
from mz2603_root_cause_native import DIAGNOSTIC_LIBRARY

from mjlab.tasks.mz2603_distillation.commands import (
  AXES,
  CONTROL_NS,
  JOINT_NAMES,
  PLAYBACK_NS,
  TargetPoseBuffer,
)
from mjlab.tasks.mz2603_distillation.detachment import DetachmentRule
from mjlab.tasks.mz2603_distillation.diagnostic_native import (
  NativeDiagnosticController,
  NativeMpcProbe,
)
from mjlab.tasks.mz2603_distillation.executor_native import NativeAccelerationExecutor
from mjlab.tasks.mz2603_distillation.native import (
  ExecutionReceipt,
  NativeController,
  Status,
)
from mjlab.tasks.mz2603_distillation.observations import EVENT_DIM
from mjlab.tasks.mz2603_distillation.oracle import OracleValues
from mjlab.tasks.mz2603_distillation.policy import PolicyState
from mjlab.tasks.mz2603_distillation.rollout import StudentRunner, predict_batch_output
from mjlab.tasks.mz2603_distillation.training import load_policy

N = len(JOINT_NAMES)
PERTURBATIONS = (("q", 0.005), ("q", 0.01), ("v", 0.05), ("v", 0.1))


def select_states(command, state, rule, count):
  """Sample by pre-step geometry only, with a fixed temporal separation."""
  error = np.sqrt(np.mean((command[:, :, 0] - state[:, AXES]) ** 2, axis=-1))
  clearance = np.minimum(state[:, AXES] - rule.lower, rule.upper - state[:, AXES])
  boundary = (clearance < 0.03).any(axis=-1)
  prev = np.roll(error, 20)
  bins = {
    "normal": (error < 0.04) & ~boundary,
    "small_deviation": (0.04 <= error) & (error < 0.10) & ~boundary,
    "large_deviation": (error >= 0.10) & ~boundary,
    "recovering": (prev >= 0.06) & (prev - error > 0.015),
    "boundary": boundary,
  }
  # Position and command here are from the *preceding* endpoint.
  selected = {}
  for mode, mask in bins.items():
    choices = np.flatnonzero(mask[99:-1]) + 100
    for k in np.linspace(0.05, 0.95, count):
      if not len(choices):
        break
      choice = int(choices[round(k * (len(choices) - 1))])
      selected.setdefault(choice, []).append(mode)
      choices = choices[np.abs(choices - choice) >= 100]
  return selected


def repeat_prior(state, count):
  return PolicyState(
    state.kinematic.expand(count, -1),
    state.control.expand(count, -1),
    state.nodes.expand(count, -1, -1),
    *(
      np.repeat(getattr(state, key), count, axis=0)
      for key in ("stamps", "arrivals", "occupied", "last_arrival")
    ),
  )


def student_responses(model, runner, inputs, tick, now):
  control, event_observation, events = inputs
  # 1 baseline and 4 batches of positive/negative coordinate directions.
  rows = np.repeat(control[None], 1 + 2 * N * len(PERTURBATIONS), axis=0)
  for i, (field, delta) in enumerate(PERTURBATIONS):
    start = 0 if field == "q" else N
    base = 1 + 2 * N * i
    rows[base : base + N, start : start + N] += np.eye(N) * delta
    rows[base + N : base + 2 * N, start : start + N] -= np.eye(N) * delta
  count = len(rows)
  e = np.asarray(event_observation, dtype=np.float32).reshape(len(events), EVENT_DIM)
  e = np.repeat(e[None], count, axis=0)
  stamp, arrival = (
    np.tile([getattr(x, name) for x in events], (count, 1)).astype(np.int64)
    for name in ("stamp_ns", "available_ns")
  )
  args = (
    torch.from_numpy(rows),
    torch.from_numpy(e),
    stamp,
    arrival,
    np.ones(stamp.shape, dtype=bool),
    np.full(count, now, dtype=np.int64),
    repeat_prior(runner.state, count),
  )
  standard = model(*args)[0].acceleration.numpy()
  oracle = OracleValues.from_ticks("B2", now, [events] * count, [tick] * count, "cpu")
  correct = oracle.forward(model, *args)[0].acceleration.numpy()
  return np.stack([standard, correct])


def native_responses(probe, tick):
  # Each Native MPC axis solves a separate QP. Simultaneously perturbing
  # all coordinates yields the same diagonal as 16 separate calls.
  base = probe.solve(tick)
  sides = [
    [
      probe.solve(
        tick,
        q=tick.position_start + (sign * delta if field == "q" else 0),
        v=tick.velocity_start + (sign * delta if field == "v" else 0),
      )
      for sign in (1, -1)
    ]
    for field, delta in PERTURBATIONS
  ]
  solved = np.array([base, *[a for pair in sides for a in pair]])
  return solved


def action_comparison(raw, label, mask):
  valid = mask & np.isfinite(raw) & np.isfinite(label)
  a, b = raw[valid], label[valid]
  engaged = valid & (np.abs(label) > 0.1)
  return {
    "axis_samples": int(valid.sum()),
    "score_ticks": int(valid.any(axis=-1).sum()),
    "rmse_rad_s2": float(np.sqrt(np.mean((a - b) ** 2))) if len(a) else None,
    "gain": float(a @ b / (b @ b)) if len(a) and np.any(b) else None,
    "direction": float(np.mean(np.sign(raw[engaged]) == np.sign(label[engaged])))
    if engaged.any()
    else None,
  }


def replay(source, model, output, state_count, limit):
  origin = json.loads((source["episode"] / "meta.json").read_text())["origin_ns"]
  with np.load(source["waveform"], allow_pickle=False) as w:
    clock = w["clock_ns"][:limit]
    state, cmd = w["student_state"][:limit], w["student_cmd"][:limit]
    applied, initial = w["student_applied_a"][:limit], w["student_initial_feedback"]
    targets = TargetPoseBuffer(
      w["target_stamp"], w["target_available"], w["raw_target"]
    )
    effective = w["student_effective"]
  selections = select_states(cmd, state, DetachmentRule.from_config(), state_count)
  feedback_trials, native_trials, categories, positive = [], [], [], []
  compare = np.full((len(clock), 6, N), np.nan)
  eligible = np.zeros((len(clock), N), dtype=bool)
  with ExitStack() as stack:
    teacher = stack.enter_context(
      NativeController(
        TEACHER_LIBRARY, IK_CONFIG, CONTROLLER_CONFIG, ASSET_URDF, origin_ns=origin
      )
    )
    crossed = [
      stack.enter_context(
        NativeDiagnosticController(
          DIAGNOSTIC_LIBRARY, IK_CONFIG, CONTROLLER_CONFIG, ASSET_URDF, origin_ns=origin
        )
      )
      for _ in (1, 2)
    ]
    probe = stack.enter_context(
      NativeMpcProbe(DIAGNOSTIC_LIBRARY, CONTROLLER_CONFIG, ASSET_URDF)
    )
    executor = stack.enter_context(
      NativeAccelerationExecutor(EXECUTOR_LIBRARY, CONTROLLER_CONFIG, ASSET_URDF)
    )
    runner = StudentRunner(model, executor, initial)
    for i, end in enumerate(clock):
      now = int(end) - CONTROL_NS
      body = initial if i == 0 else state[i - 1]
      inputs = runner.prepare(now, body, targets.advance(now))
      events = inputs[2]
      if not all(
        np.array_equal(e.pose, effective[e.index], equal_nan=True) for e in events
      ):
        raise RuntimeError("Target completion did not reproduce the recorded history")
      tick = teacher.teacher_tick(now, body[:19], body[19:38], events)
      if i and not (
        np.array_equal(tick.position_start, cmd[i - 1, :, 0])
        and np.array_equal(tick.velocity_start, cmd[i - 1, :, 1])
        and np.array_equal(tick.previous_acceleration, applied[i - 1])
      ):
        raise RuntimeError("Teacher candidate was scored against another receipt")
      if i in selections:
        trials = native_responses(probe, tick)
        if np.any((trials[0]["status"] == 0) & (tick.status == Status.TRACKING)):
          feedback_trials.append(student_responses(model, runner, inputs, tick, now))
          native_trials.append(trials)
          categories.append((i, selections[i]))
          positive.append(tick.acceleration)
      pred = predict_batch_output([runner], now, [inputs])
      q_ik = pred.ik_position[0].numpy()
      q_ref, v_ref = (
        pred.reference_position[0].numpy(),
        pred.reference_velocity[0].numpy(),
      )
      t1 = crossed[0].diagnostic_tick(now, body[:19], body[19:38], events, ik_q=q_ik)
      t2 = crossed[1].diagnostic_tick(
        now,
        body[:19],
        body[19:38],
        events,
        ik_q=q_ik,
        ref_q=q_ref,
        ref_v=v_ref,
      )
      for t in (t1, t2):
        if (
          not np.array_equal(t.position_start, tick.position_start)
          or not np.array_equal(t.velocity_start, tick.velocity_start)
          or not np.array_equal(t.previous_acceleration, tick.previous_acceleration)
        ):
          raise RuntimeError("Cross-over lost matched nominal inputs")
      selected = pred.acceleration[0].numpy()
      alternate = [executor.execute(t, t.acceleration) for t in (tick, t1, t2)]
      q, v = cmd[i].T
      receipt = ExecutionReceipt(
        tick.sequence,
        q,
        v,
        np.empty(0),
        applied[i],
        np.full(N, int(end) - PLAYBACK_NS, dtype=np.int64),
      )
      for context in (teacher, *crossed):
        context.commit(receipt, independent_student=True)
      runner.accept(now, receipt)
      compare[i] = [
        tick.acceleration,
        t1.acceleration,
        t2.acceleration,
        selected,
        alternate[0].acceleration,
        receipt.acceleration,
      ]
      eligible[i] = (tick.status == Status.TRACKING) & tick.command_valid
  np.savez_compressed(
    output.with_suffix(".npz"),
    student=np.asarray(feedback_trials),
    native=np.asarray(native_trials),
    positive=np.asarray(positive),
    native_chain=compare,
    eligible=eligible,
  )
  output.with_suffix(".json").write_text(
    json.dumps(
      {
        "perturbations": PERTURBATIONS,
        "recording_states": categories,
        "requested_states": len(selections),
        "axis_order": JOINT_NAMES,
        "native_chain_columns": [
          "X0",
          "X1",
          "X2",
          "X3_raw",
          "X0_executable",
          "X3_applied",
        ],
        "same_state_native_action": {
          name: action_comparison(compare[:, c], compare[:, 0], eligible)
          for c, name in enumerate(("X0", "X1", "X2", "X3_raw"))
        },
      },
      indent=2,
      allow_nan=False,
    )
    + "\n"
  )


@torch.inference_mode()
def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--ids", type=int, nargs="+", default=list(FIXED))
  parser.add_argument("--states-per-category", type=int, default=6)
  parser.add_argument("--limit", type=int)
  parser.add_argument("--out", type=Path, default=STAGE / "root_cause/feedback")
  args = parser.parse_args()
  args.out.mkdir(parents=True, exist_ok=True)
  model = load_policy(STAGE / "training/round8/latest.pt", "cpu")[0].eval()
  inputs = validation_inputs()
  for recording in args.ids:
    dest = args.out / str(recording)
    if not dest.with_suffix(".json").exists():
      replay(inputs[recording], model, dest, args.states_per_category, args.limit)
    print(f"Recorded response and same-state cross-over for {recording}", flush=True)


if __name__ == "__main__":
  main()
