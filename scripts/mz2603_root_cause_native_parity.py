"""Positive control for the Native MPC external reference boundary."""

import argparse
import json
from contextlib import ExitStack

import numpy as np
from mz2603_collect import ASSET_URDF, CONTROLLER_CONFIG, IK_CONFIG, TEACHER_LIBRARY
from mz2603_root_cause_baseline import STAGE, validation_inputs
from mz2603_root_cause_native import DIAGNOSTIC_LIBRARY

from mjlab.tasks.mz2603_distillation.commands import (
  CONTROL_NS,
  PLAYBACK_NS,
  TargetPoseBuffer,
)
from mjlab.tasks.mz2603_distillation.diagnostic_native import NativeDiagnosticController
from mjlab.tasks.mz2603_distillation.native import (
  REFERENCE_NODES,
  ExecutionReceipt,
  NativeController,
  Status,
)


def verify(source, count):
  origin = json.loads((source["episode"] / "meta.json").read_text())["origin_ns"]
  with np.load(source["waveform"], allow_pickle=False) as w:
    state = w["teacher_state"][:count]
    initial = w["teacher_initial_feedback"]
    cmd, applied = w["teacher_cmd"][:count], w["teacher_applied_a"][:count]
    clocks = w["clock_ns"][:count]
    targets = TargetPoseBuffer(
      w["target_stamp"], w["target_available"], w["teacher_effective"]
    )
  flags, diffs = [], []
  with ExitStack() as stack:
    teacher = stack.enter_context(
      NativeController(
        TEACHER_LIBRARY, IK_CONFIG, CONTROLLER_CONFIG, ASSET_URDF, origin_ns=origin
      )
    )
    diag = stack.enter_context(
      NativeDiagnosticController(
        DIAGNOSTIC_LIBRARY, IK_CONFIG, CONTROLLER_CONFIG, ASSET_URDF, origin_ns=origin
      )
    )
    for i, end in enumerate(clocks):
      now = int(end) - CONTROL_NS
      body = initial if i == 0 else state[i - 1]
      events = targets.advance(now)
      tick = teacher.teacher_tick(now, body[:19], body[19:38], events)
      q, v = np.full((2, REFERENCE_NODES, 16), np.nan)
      steps = tick.reference_stamp_ns - (now - PLAYBACK_NS)
      indexes = steps // CONTROL_NS
      valid = (
        (np.arange(REFERENCE_NODES) < tick.reference_count[:, None])
        & (steps % CONTROL_NS == 0)
        & (indexes >= 0)
        & (indexes < REFERENCE_NODES)
      )
      axis, node = valid.nonzero()
      rows = indexes[axis, node]
      q[rows, axis], v[rows, axis] = (
        tick.reference_position[axis, node],
        tick.reference_velocity[axis, node],
      )
      candidate = diag.diagnostic_tick(
        now, body[:19], body[19:38], events, ref_q=q, ref_v=v
      )
      identical_refs = (
        (tick.reference_count >= 2)
        & (valid.sum(axis=1) == tick.reference_count)
        & (candidate.reference_count == tick.reference_count)
        & ((candidate.reference_position == tick.reference_position) | ~valid).all(
          axis=1
        )
        & ((candidate.reference_velocity == tick.reference_velocity) | ~valid).all(
          axis=1
        )
      )
      both = (
        identical_refs
        & (tick.status == Status.TRACKING)
        & (candidate.status == Status.TRACKING)
      )
      flags.append(
        [
          int(identical_refs.sum()),
          int(both.sum()),
          int((tick.status != candidate.status).sum()),
        ]
      )
      diffs.append(candidate.acceleration[both] - tick.acceleration[both])
      receipt = ExecutionReceipt(
        tick.sequence,
        cmd[i, :, 0],
        cmd[i, :, 1],
        np.empty(0),
        applied[i],
        np.full(16, int(end) - PLAYBACK_NS, dtype=np.int64),
      )
      for context in (teacher, diag):
        context.commit(receipt, independent_student=True)
  errors = np.concatenate(diffs)
  refs, both, modes = np.sum(flags, axis=0)
  return {
    "ticks": len(clocks),
    "identical_grid_axes": int(refs),
    "identical_grid_with_tracking_both": int(both),
    "status_changed_axes": int(modes),
    "paired_action_rmse_rad_s2": float(np.sqrt(np.mean(errors**2))),
    "paired_action_peak_difference_rad_s2": float(np.max(np.abs(errors))),
  }


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--ids", type=int, nargs="+", default=[809, 106, 595])
  parser.add_argument("--ticks", type=int, default=1600)
  args = parser.parse_args()
  episodes = validation_inputs()
  results = {str(i): verify(episodes[i], args.ticks) for i in args.ids}
  output = STAGE / "root_cause/native_reference_parity.json"
  output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
  main()
