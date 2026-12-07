"""Measure real boundary releases under joint-only and full native-teacher takeovers."""

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from mz2603_diagnostic_rollout import run_diagnostic

from mjlab.tasks.mz2603_distillation.commands import AXES, CONTROL_NS, JOINT_NAMES
from mjlab.tasks.mz2603_distillation.detachment import DetachmentRule

JOINTS = ("Larm4_Joint", "Rarm4_Joint", "Waist1_Joint", "Waist2_Joint")


def read(path):
  return json.loads(Path(path).read_text())


def save(path, obj):
  path = Path(path)
  path.parent.mkdir(parents=True, exist_ok=True)
  temp = path.with_suffix(".tmp")
  temp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
  temp.replace(path)


def runs(mask):
  return np.flatnonzero(np.diff(np.r_[False, mask, False].astype(np.int8))).reshape(
    -1, 2
  )


def val_sources(evaluation):
  paths = [
    *sorted((evaluation / "round8").glob("E3_*.json")),
    *sorted((evaluation / "final_validation").glob("E3_*.json")),
  ]
  result = {}
  for p in paths:
    doc = read(p)
    for rid, ep, row in zip(
      doc["recording_ids"], doc["recording_directories"], doc["episodes"], strict=True
    ):
      if row["complete"]:
        result.setdefault(rid, (Path(ep), Path(row["waveform"])))
  assert len(result) == 31
  return result


def plan(evaluation):
  rule = DetachmentRule.from_config()
  events: dict[str, list[dict[str, Any]]] = {s: [] for s in JOINTS}
  for rid, (source, wave) in val_sources(evaluation).items():
    with np.load(wave) as z:
      cmd = z["student_cmd"]
      q = z["student_state"][:, AXES]
    mask = rule.sustained(rule.axis_mask(cmd[..., 0], cmd[..., 1], q))
    for joint in JOINTS:
      j = JOINT_NAMES.index(joint)
      for a, b in runs(mask[:, j]):
        side = 1 if cmd[a, j, 0] > rule.upper[j] else -1
        gap = side * (cmd[:, j, 0] - q[:, j])
        past = np.flatnonzero(gap[:a] <= 0.05)
        low = int(past[-1]) + 1 if len(past) else 0
        first = np.flatnonzero(gap[low : a + 1] > 0.10)
        onset = low + int(first[0]) if len(first) else int(a)
        stages = {
          "before": max(0, low - 20),
          "onset": onset,
          "sustained": int(min(a + 20, b - 1)),
        }
        events[joint].append(
          dict(
            recording_id=rid,
            source=str(source),
            baseline_waveform=str(wave),
            joint=joint,
            side=side,
            severe_begin=int(a),
            severe_end=int(b),
            severity_ticks=int(b - a),
            stages=stages,
            common_stop=min(len(cmd), max(stages.values()) + 600),
          )
        )
  chosen: list[dict[str, Any]] = []
  for joint in JOINTS:
    by_record: dict[int, dict[str, Any]] = {}
    for v in sorted(events[joint], key=lambda e: -e["severity_ticks"]):
      by_record.setdefault(v["recording_id"], v)
    chosen.extend(list(by_record.values())[: 2 if joint == "Larm4_Joint" else 1])
  for spec in chosen:
    spec["branches"] = [dict(name="D0", axis=None, start=0, ticks=0, phase="none")]
    for phase, start in spec["stages"].items():
      for axis, durations in [("same_joint", (20, 40)), ("all", (20, 40, 400))]:
        for ticks in durations:
          spec["branches"].append(
            dict(
              name=f"{phase}_{axis}_{ticks}",
              axis=axis,
              start=start,
              ticks=ticks,
              phase=phase,
            )
          )
  return {
    "clock": "0-based decision tick; state after decision k is endpoint k+1. Stage changes apply before action at start.",
    "selection": "Longest existing severe Validation bout per axis, plus second independent Larm4 recording. before=100ms before last crossing of directional gap 0.05rad; onset=following first gap >0.10rad; sustained=up to 100ms into confirmed bout. Predetermined 2s full-teacher plus at least another 1s on Student after sustained phase.",
    "cases": chosen,
  }


class Takeover:
  def __init__(self, joint, branches):
    self.j = JOINT_NAMES.index(joint)
    self.branches = branches

  def execute(self, world, runner, now, raw, tick, out, batch_index):
    case = self.branches[world]
    k = now // CONTROL_NS
    if not case["start"] <= k < case["start"] + case["ticks"]:
      return None
    if case["axis"] == "all":
      receipt = runner.executor.execute(tick, tick.acceleration)
      return receipt, "diagnostic_all", tick.acceleration
    # Use the actual standalone schedule on the 15 unchanged joints. The
    # full feedforward is recomputed once for the combined nominal state.
    _, mode = runner.execute(now, raw)
    selected = runner.selected_acceleration.copy()
    teacher = runner.executor.execute(tick, tick.acceleration)
    selected[self.j] = teacher.acceleration[self.j]
    v = runner.v.copy()
    if mode == "hold":
      v.fill(0.0)
      v[self.j] = runner.v[self.j]
    receipt = runner.executor.integrate(
      selected, runner.q, v, runner.endpoint, sequence=runner.sequence + 1
    )
    return receipt, "diagnostic_joint", selected


def run_case(spec, out, checkpoint):
  jobs = spec["branches"]
  root = out / f"{spec['recording_id']}_{spec['joint']}"
  root.mkdir(parents=True, exist_ok=True)
  run_diagnostic(
    [Path(spec["source"])] * len(jobs),
    root,
    checkpoint,
    Takeover(spec["joint"], jobs),
    names=[x["name"] for x in jobs],
    stop_ticks=[spec["common_stop"]] * len(jobs),
  )


if __name__ == "__main__":
  p = argparse.ArgumentParser(description=__doc__)
  sub = p.add_subparsers(dest="action", required=True)
  pars = sub.add_parser("plan")
  pars.add_argument("--evaluation", type=Path, required=True)
  pars.add_argument("--out", type=Path, required=True)
  pars = sub.add_parser("run")
  pars.add_argument("--plan", type=Path, required=True)
  pars.add_argument("--case", type=int, required=True)
  pars.add_argument("--out", type=Path, required=True)
  pars.add_argument("--checkpoint", type=Path, required=True)
  args = p.parse_args()
  torch.set_num_threads(1)
  if args.action == "plan":
    save(args.out, plan(args.evaluation))
  if args.action == "run":
    run_case(read(args.plan)["cases"][args.case], args.out, args.checkpoint)
