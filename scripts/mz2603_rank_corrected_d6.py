"""Apply the frozen D6 decision rule to completed, independent E3 evidence."""

import argparse
from pathlib import Path

from mz2603_collect import digest
from mz2603_compare_joint_dagger_e3 import paired_delta
from mz2603_compare_unified_eval import read_evaluation
from mz2603_corrected_e3 import CASES, previous, read
from mz2603_prepare_corpus import write_json
from mz2603_select_corrected_d6 import J0, position, stable

PROTOCOL = Path("reports/mz2603_corrected_d6/E3_SELECTION_PROTOCOL.json")


def subset(run):
  return {key: value for key, value in run.items() if key != "episode_primary"} | {
    "health": {key: value for key, value in run["health"].items() if key != "episodes"}
  }


def compare(candidate, baseline, directory, name, reference, rule):
  eval_a = read_evaluation(directory / name, False)
  eval_b = read_evaluation(reference / J0, False)
  if set(eval_a.episodes) != set(eval_b.episodes):
    raise ValueError("Candidate and baseline must share the exact Validation cohort")
  for key, a in eval_a.episodes.items():
    b = eval_b.episodes[key]
    if (
      a["input_sha256"] != b["input_sha256"]
      or a["expected_ticks"] != b["expected_ticks"]
    ):
      raise ValueError(f"Different stimulus or clock at {key}")
  reasons = stable(candidate, baseline)
  delta = position(candidate) - position(baseline)
  if delta >= 0:
    reasons.append("no_same_time_position_improvement")
  interval = None
  if candidate["completed"] == baseline["completed"] == candidate["expected"]:
    for key in eval_a.episodes:
      a, b = [run.episodes[key]["endpoint"]["student"] for run in (eval_a, eval_b)]
      if any(a[hand]["samples"] != b[hand]["samples"] for hand in ("left", "right")):
        raise ValueError(f"Paired primary timestamp support differs at {key}")
    interval = paired_delta(eval_a, eval_b, sorted(eval_a.episodes), rule)
    if abs(interval["position_mm"]["candidate_minus_baseline"] - delta) > 1e-6:
      raise ValueError("Paired position delta differs from the raw primary aggregation")
  return subset(candidate) | {
    "same_time_position_delta_mm": delta,
    "paired_difference": interval,
    "disqualifications": reasons,
    "basis": str(directory / name),
  }


def cohort(directory, inputs, weights, rule, frozen):
  protocol = read(directory / "protocol.json")
  expected = {name: item["sha256"] for name, item in weights.items()}
  observed = {name: item["sha256"] for name, item in protocol["weights"].items()}
  native = next(
    sha
    for path, sha in protocol["assets"].items()
    if Path(path).name == "libmz2603_acceleration_executor.so"
  )
  if (
    protocol["inputs"] != inputs
    or protocol["settings"]["name"] != rule["mechanism"]
    or protocol["profiles_sha256"] != rule["mechanism_profile_sha256"]
    or native != frozen["executor_sha256"]
    or observed != expected
    or protocol["teacher_reference_only"] is not True
    or protocol["test_episodes"] != 0
    or protocol["optimizer_updates"] != 0
  ):
    raise ValueError(f"Unexpected cohort, weights, or execution setup at {directory}")
  results = read(directory / "E3_SUMMARY.json")
  if set(results) != set(weights):
    raise ValueError(f"Results don't match frozen model membership at {directory}")
  for name, entry in results.items():
    raw = read(directory / name / "metrics.json")
    if (
      digest(directory / name / "metrics.json") != entry["metrics_sha256"]
      or raw["checkpoint_sha256"] != expected[name]
    ):
      raise ValueError(f"Original E3 metrics differ for {name}")
  return results


def rank(args):
  study, root = args.study, args.study / "post-training"
  rule = read(args.protocol)
  frozen = read(study / "PARENT_SELECTION.json")
  if (
    frozen["parent"] != J0
    or rule["mechanism_profile_sha256"] != frozen["profiles_sha256"]
  ):
    raise ValueError("D6 needs the corrected J0 physical baseline")
  if rule["diagnostic_recording_ids"] != list(CASES):
    raise ValueError("The diagnostic stimulus set changed")
  prior, anchors, _, _, _ = previous(args.prior)
  training = read(study / "D6_TRAINING_AUDIT.json")
  weights = training["checkpoints"]
  names = [f"D6-{i:06d}" for i in rule["checkpoint_steps"]]
  if (
    training["verified_updates"] != 256
    or set(names) != set(weights)
    or anchors[J0]["sha256"] != frozen["parent_sha256"]
    or training["parent_sha256"] != frozen["parent_sha256"]
  ):
    raise ValueError("Checkpoint set differs from the completed D6 run")
  source = {row["id"]: row for row in prior["fixed_validation"]}
  diagnostic_path = root / "e3-diagnostic"
  diagnostic = cohort(
    diagnostic_path,
    [source[i] for i in rule["diagnostic_recording_ids"]],
    {J0: anchors[J0], **weights},
    rule,
    frozen,
  )
  comparisons = {
    name: compare(
      diagnostic[name], diagnostic[J0], diagnostic_path, name, diagnostic_path, rule
    )
    for name in names
  }
  advance = [name for name in names if not comparisons[name]["disqualifications"]]
  result = {
    "protocol_sha256": digest(args.protocol),
    "training_audit_sha256": digest(study / "D6_TRAINING_AUDIT.json"),
    "frozen_parent_selection_sha256": digest(study / "PARENT_SELECTION.json"),
    "parent_checkpoint_sha256": frozen["parent_sha256"],
    "mechanism": frozen["mechanism"],
    "diagnostic": {J0: subset(diagnostic[J0]), **comparisons},
    "advance_to_fixed": advance,
    "test_episodes": 0,
    "post_training_optimizer_updates": 0,
  }
  if args.stage == "diagnostic":
    return result
  base_root = Path(frozen["fixed_e3"])
  if digest(base_root / "protocol.json") != frozen["parent_e3_protocol_sha256"]:
    raise ValueError("Frozen 31-recording J0 protocol changed")
  base = cohort(
    base_root,
    prior["fixed_validation"],
    {name: anchors[name] for name in frozen["evaluated"]},
    rule,
    frozen,
  )
  if base[J0]["metrics_sha256"] != frozen["parent_e3_metrics_sha256"]:
    raise ValueError("Frozen corrected J0 metrics changed")
  fixed = (
    cohort(
      root / "e3-fixed",
      prior["fixed_validation"],
      {name: weights[name] for name in advance},
      rule,
      frozen,
    )
    if advance
    else {}
  )
  controls = {name: subset(item["old"]) for name, item in frozen["evaluated"].items()}
  finalists = {
    name: compare(entry, base[J0], root / "e3-fixed", name, base_root, rule)
    for name, entry in fixed.items()
  }
  inconclusive = [
    name
    for name, row in finalists.items()
    if not row["disqualifications"]
    and row["paired_difference"]["position_mm"]["paired_95_interval"][1] >= 0
  ]
  new = {}
  if inconclusive and (root / "e3-new" / "E3_SUMMARY.json").is_file():
    new_root = root / "e3-new"
    extended = cohort(
      new_root,
      prior["new_validation"],
      {J0: anchors[J0], **{name: weights[name] for name in inconclusive}},
      rule,
      frozen,
    )
    new = {J0: subset(extended[J0])}
    for name in inconclusive:
      row = compare(extended[name], extended[J0], new_root, name, new_root, rule)
      new[name] = row
      if row["disqualifications"]:
        finalists[name]["disqualifications"].append("not_confirmed_on_new_validation")
  pending = inconclusive if not new else []
  eligible = [name for name in finalists if not finalists[name]["disqualifications"]]
  winner = min(
    eligible,
    key=lambda name: (
      position(finalists[name]),
      finalists[name]["endpoint"]["bilateral_equal_hand"]["source_clock"][
        "orientation"
      ],
      name,
    ),
    default=J0,
  )
  proof = anchors[J0] if winner == J0 else weights[winner]
  return result | {
    "fixed_baseline_old_execution": controls,
    "fixed": {J0: subset(base[J0]), **finalists},
    "requires_new_validation": pending,
    "new_validation": new,
    "winner": None if pending else winner,
    "winner_checkpoint": None if pending else proof,
    "best_d6_diagnostic_by_primary": min(
      names, key=lambda name: position(comparisons[name])
    ),
  }


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("stage", choices=("diagnostic", "final"))
  parser.add_argument("--prior", type=Path, required=True)
  parser.add_argument("--study", type=Path, required=True)
  parser.add_argument("--protocol", type=Path, default=PROTOCOL)
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args()
  result = rank(args)
  write_json(args.out, result)
  print(f"Advance to fixed Validation: {result['advance_to_fixed']}", flush=True)
  if args.stage == "final":
    print(f"Selected: {result['winner']}", flush=True)


if __name__ == "__main__":
  main()
