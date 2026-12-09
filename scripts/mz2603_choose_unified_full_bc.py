"""Freeze a full-corpus training choice from independent Validation E3 evidence."""

import argparse
import math
from pathlib import Path

from mz2603_collect import digest
from mz2603_compare_unified_eval import (
  HANDS,
  parse_run,
  read_evaluation,
  require,
  same_cohort,
  summarize_group,
)
from mz2603_unified_acceptance import (
  assets_for,
  fingerprint,
  frozen_cohort,
  inputs_for,
  json_read,
  record,
  teacher_evidence,
  utc_now,
  verify_e3,
)

CRITERION = (
  "All frozen Validation episodes must have completed with paired Teacher scores. "
  "Prefer fewer actual physical limit ticks, then fewer severe detachment axis-ticks. "
  "Rank by the average of both fixed 50 ms position MAEs, then orientation MAE "
  "and tracking fraction. Use the label to break exact ties."
)
JOINT_GUARD = (
  "Promote a joint candidate only if fixed 50 ms position error improves and "
  "actual limit ticks, severe detachment, nominal limit duration, and "
  "self-collision ticks do not increase relative to the modular baseline."
)


def scored_run(run, results, label):
  health = results["health_all_available_episodes"]
  hands = results["endpoint_matched_complete"]["student"]
  complete = results["completed"] == results["teacher_completed"] == len(run.episodes)
  fixed = {side: hands[side]["errors"]["fixed_50_ms"] for side in HANDS}
  physical = health["physical_limit_gt_1_mrad_ticks"]["count"]
  detachment = health.get("severe_detachment_axis_ticks", {}).get("total")
  tracked = sum(row["run_mode"].get("tracking", 0) for row in run.episodes.values())
  fraction = tracked / results["executed_ticks"] if results["executed_ticks"] else 0.0
  errors = [
    fixed[side][metric].get("mean")
    for metric in ("position_mm", "orientation_deg")
    for side in HANDS
  ]
  score = None
  if (
    complete
    and physical is not None
    and detachment is not None
    and all(value is not None and math.isfinite(value) for value in errors)
  ):
    score = [
      physical,
      detachment,
      (errors[0] + errors[1]) / 2,
      (errors[2] + errors[3]) / 2,
      -fraction,
      label,
    ]
  return {
    "completed": results["completed"],
    "teacher_completed": results["teacher_completed"],
    "executed_ticks": results["executed_ticks"],
    "tracking_fraction": fraction,
    "health": health,
    "hands": hands,
    "ranking_key": score,
  }


def choose(args):
  cohort = frozen_cohort(args.frozen, args.frozen_sha256, full_bc=True)
  inputs = inputs_for(args.validation, cohort, "validation", external_prepared=True)
  entries = args.candidate + args.benchmark
  benchmarks = dict(args.benchmark)
  require(len(dict(entries)) == len(entries), "Validation run labels must be distinct")
  runs = {label: read_evaluation(path, False) for label, path in entries}
  same_cohort(runs)
  checks, evidence, ranking = {}, {}, []
  for label, run in runs.items():
    require(
      run.kind == "E3"
      and run.episodes.keys() == inputs.keys()
      and all(
        row["input_sha256"] == inputs[name]["sha256"]
        for name, row in run.episodes.items()
      ),
      f"{label}: the complete frozen Validation E3 identity is required",
    )
    metrics = run.directory / "metrics.json"
    saved = json_read(metrics)
    checkpoint = fingerprint(Path(saved["checkpoint"]))
    require(checkpoint["sha256"] == run.checkpoint, f"{label}: changed checkpoint")
    results = summarize_group({label: run})["runs"][label]
    checked = scored_run(run, results, label)
    evidence[label] = (saved, checkpoint)
    checks[label] = checked | {
      "metrics": {"path": str(metrics.resolve()), "sha256": run.metrics_sha256},
      "checkpoint": checkpoint,
      "benchmark": label in benchmarks,
    }
    if checked["ranking_key"] is not None and not checks[label]["benchmark"]:
      ranking.append(checked["ranking_key"])
  selected = None
  if ranking:
    label = min(ranking)[-1]
    saved, checkpoint = evidence[label]
    run = runs[label]
    assets = assets_for(run.directory, saved["asset_sha256"])
    executor = Path(assets["libmz2603_acceleration_executor.so"]["path"])
    teacher, teacher_files = teacher_evidence(args.teacher, inputs, executor)
    _, episodes = verify_e3(run.directory, inputs, checkpoint, assets, teacher)
    selected = checks[label] | {"label": label, "e3": episodes, "assets": assets}
  else:
    teacher_files = {"metrics": fingerprint(args.teacher / "metrics.json")}
  accepted_joint = None
  if args.joint_baseline is not None:
    require(args.joint_baseline in benchmarks, "Expected a modular E3 benchmark")
    base = checks[args.joint_baseline]
    require(base["ranking_key"] is not None, "Modular baseline must complete E3")
    guard = ("nominal_limit_gt_1_mrad_ticks", "self_collision_gt_1_mm_ticks")
    promotable = [
      score
      for score in ranking
      if score[0] <= base["ranking_key"][0]
      and score[1] <= base["ranking_key"][1]
      and score[2] < base["ranking_key"][2]
      and all(
        checks[score[-1]]["health"][name]["count"] <= base["health"][name]["count"]
        for name in guard
      )
    ]
    accepted_joint = {
      "baseline": args.joint_baseline,
      "criterion": JOINT_GUARD,
      "eligible": [score[-1] for score in sorted(promotable)],
      "preferred": min(promotable)[-1] if promotable else None,
    }
  return {
    "schema": "unified_full_bc_validation_choice_v1",
    "frozen_utc": utc_now(),
    "scope": "independent frozen Validation E3",
    "criterion": CRITERION,
    "frozen": {"path": str(args.frozen.resolve()), "sha256": digest(args.frozen)},
    "validation": fingerprint(args.validation),
    "teacher": teacher_files,
    "selected": selected,
    "joint_adoption": accepted_joint,
    "runs": checks,
  }


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--frozen", type=Path, required=True)
  parser.add_argument("--frozen-sha256", required=True)
  parser.add_argument("--validation", type=Path, required=True)
  parser.add_argument("--teacher", type=Path, required=True)
  parser.add_argument("--candidate", type=parse_run, action="append", required=True)
  parser.add_argument("--benchmark", type=parse_run, action="append", default=[])
  parser.add_argument(
    "--joint-baseline", help="Benchmark used to record joint adoption eligibility"
  )
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args()
  require(not args.out.exists(), f"Selection exists at {args.out}")
  report = choose(args)
  record(args.out, report, exclusive=True)
  require(
    args.joint_baseline is not None or report["selected"] is not None,
    "No candidate completed paired Validation",
  )


if __name__ == "__main__":
  main()
