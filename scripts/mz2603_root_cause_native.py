"""Run the original native MPC with changed kinematic/reference inputs."""

import argparse
import json
from pathlib import Path

import numpy as np
from mz2603_diagnostic_rollout import run_diagnostic
from mz2603_root_cause_baseline import FIXED, STAGE, validation_inputs

from mjlab.tasks.mz2603_distillation.commands import CONTROL_NS, PLAYBACK_NS
from mjlab.tasks.mz2603_distillation.diagnostic_native import NativeDiagnosticController
from mjlab.tasks.mz2603_distillation.native import REFERENCE_NODES, Status
from mjlab.tasks.mz2603_distillation.rollout import predict_batch_output

DIAGNOSTIC_LIBRARY = STAGE / "root_cause/native/libmz2603_distillation_native.so"
MODES = ("X0", "X1", "X2")


class CrossedController:
  def __init__(self, mode):
    self.mode = mode

  def before_teacher(self, runners, now, inputs, indices, rollouts):
    del rollouts
    self.out = predict_batch_output(runners, now, inputs)
    self.lanes = dict(zip(indices, range(len(indices)), strict=True))
    self.ik = self.out.ik_position.cpu().numpy()
    self.q_ref = self.out.reference_position.cpu().numpy()
    self.v_ref = self.out.reference_velocity.cpu().numpy()

  def teacher_tick(self, world, rollout, now, feedback, events):
    controller = rollout.pipeline.teacher
    b = self.lanes[world]
    if self.mode == "X0":
      return controller.teacher_tick(now, feedback[:19], feedback[19:38], events)
    return controller.diagnostic_tick(
      now,
      feedback[:19],
      feedback[19:38],
      events,
      ik_q=self.ik[b, : len(events)],
      ref_q=self.q_ref[b] if self.mode == "X2" else None,
      ref_v=self.v_ref[b] if self.mode == "X2" else None,
    )

  def predict(self, runners, now, inputs, ticks):
    return self.out.acceleration.cpu().numpy(), self.out

  def execute(self, world, runner, now, raw_action, tick, output, batch_index):
    receipt = runner.executor.execute(tick, tick.acceleration)
    mode = (
      "braking"
      if np.any(tick.status == Status.BRAKING)
      else ("tracking" if np.any(tick.status == Status.TRACKING) else "hold")
    )
    return receipt, mode, tick.acceleration

  def fields(self, world, now, tick, output, b):
    del world, output
    expected = now - PLAYBACK_NS + CONTROL_NS * np.arange(REFERENCE_NODES)
    slots = np.searchsorted(expected, tick.reference_stamp_ns).clip(
      0, REFERENCE_NODES - 1
    )
    live = np.arange(REFERENCE_NODES) < tick.reference_count[:, None]
    fully_matched = (
      (tick.reference_count >= 2)
      & ((expected[slots] == tick.reference_stamp_ns) | ~live).all(axis=1)
      & np.isin(tick.status, (Status.TRACKING, Status.BRAKING))
    )
    if self.mode == "X2":
      axes = np.arange(self.q_ref.shape[-1])[:, None]
      q, v = self.q_ref[b, slots, axes], self.v_ref[b, slots, axes]
      matched = fully_matched & (
        ((q == tick.reference_position) & (v == tick.reference_velocity)) | ~live
      ).all(axis=1)
    else:
      matched = np.zeros_like(fully_matched)
    return {
      "diagnostic_grid_matched": matched,
      "diagnostic_grid_eligible": fully_matched,
      "diagnostic_events": len(tick.ik_events),
      "diagnostic_admitted": sum(e.admitted for e in tick.ik_events),
      "diagnostic_published": sum(e.result in (1, 2) for e in tick.ik_events),
      "diagnostic_ref_q": self.q_ref[b],
      "diagnostic_ref_v": self.v_ref[b],
    }


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--mode", choices=MODES, required=True)
  parser.add_argument("--ids", nargs="+", type=int, default=list(FIXED))
  parser.add_argument("--batch", type=int, default=8)
  parser.add_argument("--limit", type=int)
  parser.add_argument("--out", type=Path, default=STAGE / "root_cause/native_trials")
  args = parser.parse_args()
  sources = validation_inputs()
  directory = args.out / args.mode
  directory.mkdir(parents=True, exist_ok=True)
  for k in range(0, len(args.ids), args.batch):
    ids = args.ids[k : k + args.batch]
    run_diagnostic(
      [sources[i]["episode"] for i in ids],
      directory,
      STAGE / "training/round8/latest.pt",
      CrossedController(args.mode),
      names=[str(i) for i in ids],
      stop_ticks=[args.limit] * len(ids),
      teacher_library=DIAGNOSTIC_LIBRARY,
      teacher_factory=NativeDiagnosticController,
    )
  (directory / "run.json").write_text(
    json.dumps(
      {
        "mode": args.mode,
        "ids": args.ids,
        "limit_ticks": args.limit,
        "batch": args.batch,
      },
      indent=2,
    )
    + "\n"
  )


if __name__ == "__main__":
  main()
