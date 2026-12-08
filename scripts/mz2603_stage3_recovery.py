"""Collect independent natural Train approaches, teacher recoveries and Student releases."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import yaml
from mz2603_collect import CONTROLLER_CONFIG, SCENE
from mz2603_data_quality import AXES as QC_AXES
from mz2603_data_quality import (
  DEFAULT_CONFIG,
  QualityConfig,
  evaluate_episode,
  read_joint_limits,
)
from mz2603_diagnostic_rollout import run_diagnostic
from mz2603_root_cause_training import STAGE, digest, read, write
from mz2603_stage3_evaluate import MANIFEST, MANIFEST_SHA256
from mz2603_stage3_train import CONFIG, STUDY

from mjlab.tasks.mz2603_distillation.commands import AXES, CONTROL_NS, JOINT_NAMES
from mjlab.tasks.mz2603_distillation.detachment import DetachmentRule
from mjlab.tasks.mz2603_distillation.sequence_dataset import TraceEpisode

PHASES = ("severe", "deviation", "near_limit")
ACTOR = STAGE / "training/round7/latest.pt"


def train_parents():
  if digest(MANIFEST) != MANIFEST_SHA256:
    raise ValueError("The Train membership manifest has changed")
  index = read(MANIFEST)
  return {
    rid: (MANIFEST.parent / path).resolve()
    for rid, path in zip(index["groups"]["train"], index["train"], strict=True)
  }


def plan(settings, actor=ACTOR):
  parents = train_parents()
  sha = digest(actor)
  phases = {name: [] for name in PHASES}
  end_padding = (
    settings["maximum_teacher_ticks"] + settings["minimum_student_release_ticks"]
  )
  catalog = STAGE / "root_cause/boundary/event_catalog"
  for path in sorted(catalog.glob("*/events.json")):
    record = read(path)
    if record["dataset"] != "DAgger_R8":
      continue
    rid = record["recording_id"]
    trace = read(Path(record["source_path"]) / "meta.json")
    parent = parents[rid]
    if trace["provenance"]["checkpoint_sha256"] != sha:
      raise ValueError(
        "Supplied actor differs from the one in the archived Train prefixes"
      )
    if Path(trace["bc_parent"]).resolve() != parent:
      raise ValueError("Catalog recovery candidate has a different Train source")
    tf = read(parent / "meta.json")["ticks"]
    warmup = trace["student_start_tick"]
    for event in record["events"]:
      if event["severe_ticks"]:
        phase, anchor = "severe", event["anchor_ticks"][4]
      elif event["directed_gap_max"] >= 0.09:
        phase, anchor = "deviation", event["begin"]
      elif event["hold"] and event["inward_reference_ticks"] > 0:
        phase, anchor = "near_limit", event["begin"]
      else:
        continue
      if anchor is None or not warmup + 40 <= anchor < tf - end_padding - 1:
        continue
      margin = settings["search_margin_ticks"]
      start, limit = (
        max(warmup + 40, anchor - margin),
        min(tf - end_padding, anchor + margin),
      )
      phases[phase].append(
        {
          "recording_id": rid,
          "catalog_event": {
            "axis": event["axis"],
            "side": event["side"],
            "anchor": anchor,
          },
          "parent": str(parent),
          "teacher_prefix_ticks": warmup,
          "search_ticks": [start, limit],
          "stop_tick": limit + end_padding,
          "requested_phase": phase,
          "archive_directed_gap_rad": event["directed_gap_max"],
          "archive_confirmed_severe_ticks": event["severe_ticks"],
        }
      )
  chosen, used = [], set()
  for choices in phases.values():
    axis_coverage = Counter()
    for _ in range(settings["events_per_phase"]):
      available = [row for row in choices if row["recording_id"] not in used]
      if not available:
        break
      best = min(
        available,
        key=lambda row: (
          axis_coverage[row["catalog_event"]["axis"]],
          -row["archive_directed_gap_rad"],
          row["recording_id"],
          row["catalog_event"]["anchor"],
        ),
      )
      axis_coverage[best["catalog_event"]["axis"]] += 1
      used.add(best["recording_id"])
      chosen.append(best)
  if not chosen:
    raise ValueError("No independent Train boundary episodes were available")
  return {
    "actor": str(actor.resolve()),
    "actor_sha256": sha,
    "train_manifest_sha256": MANIFEST_SHA256,
    "settings": settings,
    "cases": chosen,
  }


class RecoveryTakeover:
  """Trigger on live Student states, then release without resetting the history."""

  def __init__(self, cases, settings):
    self.cases = cases
    self.settings = settings
    self.rule = DetachmentRule.from_config()
    self.lanes = [dict(phase="warmup", stable=0, severe=0) for _ in cases]

  def before_teacher(self, runners, now, inputs, indices, rollouts):
    k = now // CONTROL_NS
    for i, runner, (control, _, _) in zip(indices, runners, inputs, strict=True):
      case, lane = self.cases[i], self.lanes[i]
      meta = rollouts[i].meta
      if k < case["teacher_prefix_ticks"] or lane["phase"] == "released":
        continue
      axis = JOINT_NAMES.index(case["catalog_event"]["axis"])
      side = case["catalog_event"]["side"]
      bound = (self.rule.upper if side > 0 else self.rule.lower)[axis]
      measured = control[48:64]
      q, v = runner.q[axis], runner.v[axis]
      gap = side * (q - measured[axis])
      clearance = side * (bound - measured[axis])
      severe = self.rule.axis_mask(runner.q, runner.v, measured)[axis]
      lane["severe"] = lane["severe"] + 1 if severe else 0
      if lane["phase"] == "teacher_recovery":
        begin, _ = meta["teacher_recovery_ticks"]
        exited = (
          clearance > self.settings["near_limit_rad"]
          and abs(gap) < self.settings["exit_gap_rad"]
        )
        lane["stable"] = lane["stable"] + 1 if exited else 0
        done = lane["stable"] >= self.settings["release_stability_ticks"]
        if k - begin >= self.settings["minimum_teacher_ticks"] and (
          done or k - begin >= self.settings["maximum_teacher_ticks"]
        ):
          meta["teacher_recovery_ticks"][1] = k
          meta["recovery_release_reason"] = "left_boundary" if done else "time_budget"
          lane["phase"] = "released"
        continue
      lane["phase"] = "approach"
      phase = case["requested_phase"]
      threshold = (
        lane["severe"] >= self.rule.sustained_ticks
        if phase == "severe"
        else gap >= self.settings["early_gap_rad"]
        if phase == "deviation"
        else clearance <= self.settings["near_limit_rad"]
        and (gap > 0.025 or side * v > 0.02)
      )
      if threshold and case["search_ticks"][0] <= k < case["search_ticks"][1]:
        lane["phase"] = "teacher_recovery"
        meta["teacher_recovery_ticks"] = [k, k + self.settings["maximum_teacher_ticks"]]
        meta["supervision_start_tick"] = max(
          case["teacher_prefix_ticks"], k - self.settings["supervised_approach_ticks"]
        )
        meta["recovery_trigger"] = {
          "phase": phase,
          "signed_nominal_feedback_gap_rad": float(gap),
          "measured_clearance_rad": float(clearance),
          "consecutive_severe_ticks": int(lane["severe"]),
        }

  def execute(self, world, runner, now, raw, tick, output, batch_index):
    if self.lanes[world]["phase"] != "teacher_recovery":
      return None
    receipt = runner.executor.execute(tick, tick.acceleration)
    return receipt, runner.schedule.mode(now, runner.v), tick.acceleration

  def fields(self, world, now, tick, output, batch_index):
    phase = self.lanes[world]["phase"]
    actor = "teacher" if phase in ("warmup", "teacher_recovery") else "student"
    return {"execution_actor": actor, "recovery_phase": phase}


def collect(spec, directory, partition, device):
  cases = spec["cases"]
  actor = Path(spec["actor"])
  if (
    digest(actor) != spec["actor_sha256"]
    or spec["train_manifest_sha256"] != MANIFEST_SHA256
  ):
    raise ValueError("Recovery collection inputs have changed")
  settings = spec["settings"]
  size = settings["study_batch_size"]
  part = cases[partition * size : (partition + 1) * size]
  parents = train_parents()
  if not part or any(
    Path(r["parent"]).resolve() != parents[r["recording_id"]] for r in part
  ):
    raise ValueError("Recovery must be collected on the original Train episodes")
  hook = RecoveryTakeover(part, settings)
  try:
    run_diagnostic(
      [row["parent"] for row in part],
      directory,
      actor,
      hook,
      names=[f"recovery_{row['recording_id']:04d}" for row in part],
      stop_ticks=[row["stop_tick"] for row in part],
      lane_metadata=[
        {
          "data_source": "dagger",
          "student_start_tick": row["teacher_prefix_ticks"],
          "student_stop_tick": row["stop_tick"],
          "recovery_train_recording_id": row["recording_id"],
          "recovery_requested_axis": row["catalog_event"]["axis"],
          "recovery_requested_side": row["catalog_event"]["side"],
        }
        for row in part
      ],
      device=device,
    )
  except RuntimeError as error:
    if not str(error).startswith("Incomplete diagnostic lanes"):
      raise


def audit(directory, out, settings):
  parents = train_parents()
  limits = read_joint_limits(CONTROLLER_CONFIG, SCENE, QC_AXES)
  quality = QualityConfig.load(DEFAULT_CONFIG)
  rule = DetachmentRule.from_config()
  cfg_sha, scene_sha = digest(CONTROLLER_CONFIG), digest(SCENE)
  rows, accepted = [], []
  for meta_file in sorted(directory.glob("*/meta.json")):
    meta = read(meta_file)
    rid = meta["recovery_train_recording_id"]
    if parents[rid] != Path(meta["bc_parent"]).resolve():
      raise ValueError("Collected recovery episode lost its Train parent")
    limits_ticks = meta.get("teacher_recovery_ticks")
    row = {
      "recording_id": rid,
      "episode": meta_file.parent.name,
      "trigger": meta.get("recovery_trigger"),
      "release_reason": meta.get("recovery_release_reason"),
      "complete": meta["result"] == "complete",
    }
    if not (row["complete"] and limits_ticks and row["release_reason"]):
      rows.append(
        row | {"result": "invalid", "reason": "no_complete_approach_takeover_release"}
      )
      continue
    begin, end = limits_ticks
    start = meta["supervision_start_tick"]
    row.update(
      approach_ticks=begin - start,
      teacher_ticks=end - begin,
      release_ticks=meta["ticks"] - end,
    )
    if row["release_ticks"] < settings["minimum_student_release_ticks"]:
      rows.append(
        row | {"result": "invalid", "reason": "insufficient_student_release_history"}
      )
      continue
    try:
      qa = evaluate_episode(meta_file.parent, limits, quality, cfg_sha, scene_sha)
    except (ValueError, KeyError, IndexError, OSError) as error:
      rows.append(row | {"result": "invalid", "reason": str(error)})
      continue
    episode = TraceEpisode(meta_file.parent)
    raw = episode.read(
      0,
      episode.ticks,
      (
        "body_state",
        "body_state_next",
        "decision_ns",
        "recovery_phase",
        "label_valid",
        "body_cmd",
      ),
    )
    clock = raw["decision_ns"] // CONTROL_NS
    phase = np.select(
      (clock < meta["student_start_tick"], clock < begin, clock < end),
      ("warmup", "approach", "teacher_recovery"),
      default="released",
    )
    if not (
      np.array_equal(raw["body_state"][1:], raw["body_state_next"][:-1])
      and np.array_equal(raw["recovery_phase"], phase)
    ):
      rows.append(
        row | {"result": "invalid", "reason": "physical_or_phase_discontinuity"}
      )
      continue
    result = qa["result"]
    if result != "invalid":
      accepted.append(row["episode"])
    axis = JOINT_NAMES.index(meta["recovery_requested_axis"])
    measured = raw["body_state_next"][:, AXES]
    cmd = raw["body_cmd"]
    severe = rule.sustained(rule.axis_mask(cmd[..., 0], cmd[..., 1], measured))
    rows.append(
      row
      | {
        "result": result,
        "axis": meta["recovery_requested_axis"],
        "side": meta["recovery_requested_side"],
        "valid_tracking_labels": int(raw["label_valid"][start:].sum()),
        "hard_issues": qa["hard_issues"],
        "nominal_gap_rad_at_takeover": float(
          abs(cmd[begin - 1, axis, 0] - measured[begin - 1, axis])
        ),
        "nominal_gap_rad_at_release": float(
          abs(cmd[end - 1, axis, 0] - measured[end - 1, axis])
        ),
        "severe_axis_ticks_after_release": int(severe[end:, axis].sum()),
      }
    )
  write(
    out,
    {
      "schema_version": 2,
      "input": str(directory.resolve()),
      "train_manifest_sha256": MANIFEST_SHA256,
      "usable_episodes": accepted,
      "counts": dict(Counter(row["result"] for row in rows)),
      "episodes": rows,
    },
  )


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("command", choices=("plan", "collect", "audit"))
  p.add_argument("--config", type=Path, default=CONFIG)
  p.add_argument("--out", type=Path, default=STUDY / "recovery")
  p.add_argument("--partition", type=int, default=0)
  p.add_argument("--device", default="cuda:0")
  args = p.parse_args()
  args.out.mkdir(parents=True, exist_ok=True)
  torch.set_num_threads(1)
  plan_file = args.out / "plan.json"
  directory = args.out / "traces"
  if args.command == "plan":
    write(plan_file, plan(yaml.safe_load(args.config.read_text())["recovery"]))
  elif args.command == "collect":
    collect(read(plan_file), directory, args.partition, args.device)
  else:
    audit(directory, args.out / "quality.json", read(plan_file)["settings"])


if __name__ == "__main__":
  main()
