"""Choose the smallest effective mechanism and freeze a fixed-Validation parent."""

import argparse
from pathlib import Path

from mz2603_collect import digest
from mz2603_compare_joint_dagger_e3 import paired_delta
from mz2603_compare_unified_eval import read_evaluation
from mz2603_corrected_e3 import PROFILES, previous, read, summarize_sweep
from mz2603_prepare_corpus import write_json

J0, B1 = "J0-000000", "B1-000512"
PAIRING = {"paired_interval": {"seed": 26031211, "replicates": 10_000}}


def position(entry):
  return entry["endpoint"]["bilateral_equal_hand"]["source_clock"]["position"]


def safety(candidate, baseline):
  x, b = candidate["health"], baseline["health"]
  reasons = []
  if candidate["completed"] != candidate["expected"]:
    reasons.append("incomplete_physical_episode")
  if x.get("physical_limit_ticks", 0) or x.get(
    "severe_integral_detachment_axis_ticks", 0
  ):
    reasons.append("physical_limit_or_severe_detachment")
  if x.get("nominal_limit_ticks", 0):
    reasons.append("nominal_excursion_above_1_mrad")
  if (
    x.get("contact_peak_mm", 0) > max(1.0, b.get("contact_peak_mm", 0)) + 0.1
    or x["contact_ticks_gt_1_mm"] > b["contact_ticks_gt_1_mm"] + 10
  ):
    reasons.append("increased_self_contact")
  return reasons


def stable(candidate, baseline):
  x, b = candidate["health"], baseline["health"]
  reasons = safety(candidate, baseline)
  if x["longest_ik_rejection_s"] > 7.110 or x["longest_hold_s"] > 7.110:
    reasons.append("long_rejection_or_hold_over_7_11_s")
  if x["tracking_fraction"] < b["tracking_fraction"] - 0.01:
    reasons.append("tracking_fraction_decreased")
  if x["ik_admission_fraction"] < b["ik_admission_fraction"] - 0.01:
    reasons.append("admission_fraction_decreased")
  return reasons


def screen(args):
  root = args.screen
  baseline = read(root / "R0/E3_SUMMARY.json")
  results = {}
  for profile in ("R2-0.5mrad", "R2-0.75mrad", "R2-1mrad", "R2-3mrad", "R2-5mrad"):
    path = root / profile / "E3_SUMMARY.json"
    if not path.is_file():
      continue
    candidate = read(path)
    per_model = {}
    if candidate.keys() != baseline.keys():
      raise ValueError(f"Different model membership in {profile} and R0")
    for name in baseline:
      entry, old = candidate[name], baseline[name]
      reasons = stable(entry, old)
      delta = position(entry) - position(old)
      if delta > 0.50:
        reasons.append("same_time_position_regressed_over_0_5_mm")
      x, b = entry["health"], old["health"]
      if not (
        delta < -0.25
        or x["longest_ik_rejection_s"] < b["longest_ik_rejection_s"] - 0.25
        or x.get("nominal_limit_ticks", 0) < b.get("nominal_limit_ticks", 0)
      ):
        reasons.append("no_physical_benefit")
      per_model[name] = {
        "failures": reasons,
        "delta_position_mm": delta,
        "same_time_orientation_deg": entry["endpoint"]["bilateral_equal_hand"][
          "source_clock"
        ]["orientation"],
        "health": {key: value for key, value in x.items() if key != "episodes"},
        "corrections": entry["counts"],
      }
    results[profile] = per_model
  selected = next(
    (
      profile
      for profile, values in results.items()
      if any(not item["failures"] for item in values.values())
    ),
    None,
  )
  write_json(
    args.out,
    {
      "mechanism": selected,
      "settings_sha256": digest(args.profiles),
      "profiles_in_priority_order": list(results),
      "safety_tolerance_for_contact_mm": 0.1,
      "safety_tolerance_for_contact_ticks": 10,
      "mechanism_is_provisional_until_fixed_validation": True,
      "screen": results,
    },
  )


def freeze(args):
  taken = read(args.provisional)
  if taken["mechanism"] is None or taken["settings_sha256"] != digest(args.profiles):
    raise ValueError("No verified mechanism passed the initial physical gate")
  protocol = read(args.fixed / "protocol.json")
  if (
    protocol["settings"]["name"] != taken["mechanism"]
    or protocol["profiles_sha256"] != taken["settings_sha256"]
  ):
    raise ValueError("Fixed E3 must use the screened version and limits")
  recipe, records, inherited, _, _ = previous(args.prior)
  if protocol["inputs"] != recipe["fixed_validation"]:
    raise ValueError("Expected frozen 31 Validation recordings")
  paths = {
    J0: args.prior / "post-training/e3-fixed/D0",
    B1: args.diagnosis / "full-fixed/B1-000512",
    "B1-004687": args.prior / "post-training/e3-fixed/B1",
  }
  candidate = read(args.fixed / "E3_SUMMARY.json")
  evidence, runs = {}, {}
  for name, entry in candidate.items():
    fixed = read_evaluation(args.fixed / name, False)
    old = read_evaluation(paths[name], False)
    names = {Path(row["input"]).name for row in protocol["inputs"]}
    if set(fixed.episodes) != names or set(old.episodes) != names:
      raise ValueError("Both executions need the same frozen full Validation cohort")
    if (
      fixed.checkpoint != records[name]["sha256"] or old.checkpoint != fixed.checkpoint
    ):
      raise ValueError(f"Checkpoint changed between execution mechanisms for {name}")
    old_stats = summarize_sweep(paths[name], names)
    reasons = stable(entry, old_stats)
    own = paired_delta(fixed, old, sorted(names), PAIRING)
    if own["position_mm"]["candidate_minus_baseline"] > 0.50:
      reasons.append("same_time_error_regressed_under_new_mechanism")
    if not (
      position(entry) < position(old_stats) - 0.25
      or entry["health"]["nominal_limit_total_s"]
      < old_stats["health"]["nominal_limit_total_s"]
    ):
      reasons.append("no_measured_mechanism_benefit")
    evidence[name] = {
      "old": old_stats,
      "new": entry,
      "own_paired_same_time": own,
      "disqualifications": reasons,
    }
    runs[name] = fixed
  j0 = candidate[J0]
  for name, result in evidence.items():
    if name == J0:
      continue
    delta = paired_delta(runs[name], runs[J0], sorted(runs[J0].episodes), PAIRING)
    result["versus_new_j0_paired_same_time"] = delta
    item = candidate[name]
    result["disqualifications"].extend(stable(item, j0))
    if position(item) >= position(j0):
      result["disqualifications"].append("no_same_time_gain_over_new_j0")
    if item["health"]["longest_ik_rejection_s"] > max(
      j0["health"]["longest_ik_rejection_s"] * 1.2,
      j0["health"]["longest_ik_rejection_s"] + 1.0,
    ):
      result["disqualifications"].append("longer_rejection_than_new_j0")
  # The frozen promotion rule only allows the named BC intermediate to
  # replace J0. Other historical models can be scored for comparison.
  parent = next(
    (name for name in (B1, J0) if not evidence[name]["disqualifications"]),
    None,
  )
  execution_asset = next(
    (
      sha
      for key, sha in protocol["assets"].items()
      if Path(key).name == "libmz2603_acceleration_executor.so"
    ),
    None,
  )
  if not execution_asset or not protocol["settings"]["stopping_constraints"]:
    raise ValueError("Missing constrained native executor identity")
  write_json(
    args.out,
    {
      "freeze_passed": parent is not None,
      "parent": parent,
      "parent_sha256": records[parent]["sha256"] if parent else None,
      "parent_path": records[parent]["path"] if parent else None,
      "mechanism": taken["mechanism"],
      "profiles_sha256": taken["settings_sha256"],
      "executor_sha256": execution_asset,
      "screen_fingerprint": digest(args.provisional),
      "parent_e3_protocol_sha256": digest(args.fixed / "protocol.json"),
      "parent_e3_metrics_sha256": candidate[parent]["metrics_sha256"]
      if parent
      else None,
      "fixed_e3": str(args.fixed.resolve()),
      "teacher_baseline_index_sha256": inherited["teacher_metrics_sha256"],
      "baseline_episodes": len(protocol["inputs"]),
      "test_episodes": 0,
      "optimizer_updates": 0,
      "evaluated": evidence,
    },
  )


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  commands = parser.add_subparsers(dest="mode", required=True)
  a = commands.add_parser("screen")
  a.add_argument("--screen", type=Path, required=True)
  b = commands.add_parser("freeze")
  for name in ("fixed", "prior", "diagnosis", "provisional"):
    b.add_argument(f"--{name}", type=Path, required=True)
  for command in (a, b):
    command.add_argument("--out", type=Path, required=True)
    command.add_argument("--profiles", type=Path, default=PROFILES)
  args = parser.parse_args()
  (screen if args.mode == "screen" else freeze)(args)


if __name__ == "__main__":
  main()
