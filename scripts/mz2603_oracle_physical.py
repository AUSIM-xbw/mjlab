"""Run one explicit-channel R8 oracle on a fixed, independently simulated validation cohort."""

import argparse
import json
from pathlib import Path

import torch
from mz2603_collect import digest
from mz2603_diagnostic_rollout import run_diagnostic

from mjlab.tasks.mz2603_distillation.oracle import MODES, predict_oracle_batch


class OracleIntervention:
  def __init__(self, mode):
    self.mode = mode
    self.teacher_applied = {}

  def predict(self, runners, now, inputs, ticks):
    return predict_oracle_batch(runners, now, inputs, ticks, self.mode)

  def execute(self, i, runner, now, action, tick, output, lane):
    # The native executor takes explicit starting q/v and does not keep an
    # integrated history. Only the Student receipt below is committed.
    self.teacher_applied[i] = runner.executor.execute(
      tick, tick.acceleration
    ).acceleration
    receipt, mode = runner.execute(now, action)
    return receipt, mode, runner.selected_acceleration

  def fields(self, i, now, tick, output, lane):
    return {"teacher_executable_acceleration": self.teacher_applied[i]}


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--mode", choices=MODES, required=True)
  parser.add_argument("--manifest", type=Path, required=True)
  parser.add_argument("--checkpoint", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument("--ids", nargs="+", type=int, required=True)
  parser.add_argument("--max-ticks", type=int)
  parser.add_argument("--device", default="cuda:0")
  args = parser.parse_args()
  torch.set_num_threads(1)
  split = json.loads(args.manifest.read_text())
  selected = dict(zip(split["groups"]["validation"], split["validation"], strict=True))
  episodes = [args.manifest.parent / selected[k] for k in args.ids]
  stops = [json.loads((e / "meta.json").read_text())["ticks"] for e in episodes]
  if args.max_ticks is not None:
    stops = [min(n, args.max_ticks) for n in stops]
  run_diagnostic(
    episodes,
    args.out,
    args.checkpoint,
    OracleIntervention(args.mode),
    names=list(map(str, args.ids)),
    stop_ticks=stops,
    device=args.device,
  )
  (args.out / ("group_" + "_".join(map(str, args.ids)) + ".json")).write_text(
    json.dumps(
      {
        "mode": args.mode,
        "recordings": args.ids,
        "ticks": stops,
        "checkpoint_sha256": digest(args.checkpoint),
        "manifest_sha256": digest(args.manifest),
      },
      indent=2,
    )
    + "\n"
  )


if __name__ == "__main__":
  main()
