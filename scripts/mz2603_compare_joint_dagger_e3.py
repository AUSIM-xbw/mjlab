"""Compare independent E3 at original source timestamps and freeze advancement."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from mz2603_audit_unified_e3_layers import pose_at, score_pose, stability
from mz2603_collect import digest
from mz2603_compare_unified_eval import HANDS, read_evaluation, summarize_group
from mz2603_prepare_corpus import write_json
from mz2603_teacher_acceptance import pose_valid

from mjlab.tasks.mz2603_distillation.detachment import DetachmentRule
from mjlab.tasks.mz2603_distillation.unified.observation import TICKS_NS
from mjlab.tasks.mz2603_distillation.unified.runtime import BODY_AXES

OFFSETS = ("source_clock", "fixed_50_ms", "fitted", "fitted_interior")


def read(path):
  return json.loads(path.read_bytes())


def baseline_fields(report, role):
  hands = report["endpoint_matched_complete"][role]
  keys = {
    "position": "position_mm",
    "orientation": "orientation_deg",
  }
  result = {}
  for hand in HANDS:
    results = hands[hand]["errors"]
    result[hand] = {
      "median_fitted_delay_ms": hands[hand][
        "interior_delay_ms_median_on_paired_interior"
      ],
      "fitted_interior_episodes": len(hands[hand]["score_groups"]["paired_interior"]),
      "paired_fitted_episodes": len(hands[hand]["score_groups"]["paired_fit"]),
      "fit_status": hands[hand]["all_reported_fit_status"],
      **{
        offset: {
          short: results[offset][metric].get("mean") for short, metric in keys.items()
        }
        | {"samples": results[offset]["position_mm"]["samples"]}
        for offset in OFFSETS
      },
    }
  result["bilateral_equal_hand"] = {
    offset: {
      kind: float(np.mean(values))
      if all(value is not None for value in values)
      else None
      for kind in keys
      for values in ([result[hand][offset][kind] for hand in HANDS],)
    }
    for offset in OFFSETS
  }
  return result


def verify_primary(wave, row, name, stats):
  """Prove the report used all physically scoreable original targets."""
  clock = wave["body_state_ns"]
  raw_time, raw_pose = wave["original_target_stamp_ns"], wave["original_target"]
  body = wave["body_state"][:, 2 * BODY_AXES :].reshape(-1, 3, 7)
  for i, hand in enumerate(HANDS):
    valid = pose_valid(raw_pose[:, i])
    supported = valid & (raw_time >= clock[0]) & (raw_time <= clock[-1])
    existing = row["endpoint"]["student"][hand]
    if int(supported.sum()) != existing["samples"]:
      raise ValueError(
        f"Primary score dropped supported original targets in {name}/{hand}"
      )
    stats[hand] += Counter(
      {
        "valid_original": int(valid.sum()),
        "before_first_physical_feedback": int((valid & (raw_time < clock[0])).sum()),
        "after_last_physical_feedback": int((valid & (raw_time > clock[-1])).sum()),
        "scored": int(supported.sum()),
      }
    )
    if existing["samples"] < 2:
      continue
    reconstructed = score_pose(
      pose_at(clock, body[:, i].astype(np.float64), raw_time[supported]),
      raw_pose[supported, i],
    )
    for field in ("position_mm", "orientation_deg"):
      if not np.isclose(
        reconstructed[field]["mean"],
        existing["source_clock"][field]["mean"],
        rtol=0,
        atol=1e-8,
      ):
        raise ValueError(
          f"Raw FK and reported same-time {field} differ in {name}/{hand}"
        )


def health_summary(run):
  total = Counter()
  modes = Counter()
  peaks = Counter()
  support = {hand: Counter() for hand in HANDS}
  bounds = DetachmentRule.from_config()
  per_trajectory = {}
  for name, row in run.episodes.items():
    health = row["health"]
    if not health or row["waveform_evidence"] is None:
      raise ValueError(f"Missing diagnostic waveform for {name}")
    with np.load(
      run.directory / Path(name).stem / "waveform.npz", allow_pickle=False
    ) as wave:
      trace = stability(
        wave["decision_ns"],
        wave["mode"],
        wave["target_available"],
        wave["ik_admitted"],
        wave["body_cmd"][..., 0],
        bounds,
      )
      modes.update(row["run_mode"])
      total["ik_admitted"] += int(wave["ik_admitted"].sum())
      total["ik_eligible_events"] += int(wave["target_available"].sum())
      if row["completed"]:
        verify_primary(wave, row, name, support)
    if (
      trace["nominal_limit_ticks_gt_1_mrad"] != health["nominal_limit_gt_1_mrad_ticks"]
      or trace["nominal_limit_max_rad"] != health["nominal_limit_max_rad"]
    ):
      raise ValueError(
        f"Nominal stability does not match original E3 metrics for {name}"
      )
    total["physical_limit_ticks"] += health["physical_limit_gt_1_mrad_ticks"]
    total["severe_integral_detachment_axis_ticks"] += sum(
      health["severe_detachment_axis_ticks"]
    )
    total["contact_ticks_gt_1_mm"] += health["self_collision_gt_1_mm_ticks"]
    total["nominal_limit_ticks"] += trace["nominal_limit_ticks_gt_1_mrad"]
    total["nominal_limit_excursions"] += trace[
      "nominal_limit_contiguous_intervals_gt_1_mrad"
    ]
    peaks["physical_limit_peak_rad"] = max(
      peaks["physical_limit_peak_rad"], health["physical_limit_max_rad"]
    )
    peaks["contact_peak_mm"] = max(
      peaks["contact_peak_mm"], health["self_collision_peak_mm"]
    )
    peaks["nominal_limit_peak_rad"] = max(
      peaks["nominal_limit_peak_rad"], trace["nominal_limit_max_rad"]
    )
    peaks["nominal_limit_longest_s"] = max(
      peaks["nominal_limit_longest_s"], trace["nominal_limit_longest_ns"] / 1e9
    )
    peaks["longest_ik_rejection_s"] = max(
      peaks["longest_ik_rejection_s"], trace["longest_ik_rejection_event_run_ns"] / 1e9
    )
    peaks["longest_ik_rejection_events"] = max(
      peaks["longest_ik_rejection_events"],
      trace["longest_consecutive_ik_rejected_events"],
    )
    peaks["longest_hold_s"] = max(
      peaks["longest_hold_s"], trace["longest_contiguous_hold_ns"] / 1e9
    )
    per_trajectory[name] = trace | {"health": health, "modes": row["run_mode"]}
  return (
    dict(total)
    | dict(peaks)
    | {
      "nominal_limit_total_s": total["nominal_limit_ticks"] * TICKS_NS / 1e9,
      "tracking_fraction": modes["tracking"] / sum(modes.values()),
      "ik_admission_fraction": total["ik_admitted"] / total["ik_eligible_events"],
      "mode_ticks": dict(modes),
      "original_score_support": support,
      "episodes": per_trajectory,
    }
  )


def paired_delta(first, baseline, names, protocol):
  config = protocol["paired_interval"]
  rng = np.random.default_rng(config["seed"])
  picks = rng.integers(0, len(names), (config["replicates"], len(names)))
  output = {}
  for quantity in ("position_mm", "orientation_deg"):
    counts, errors = [], []
    for hand in HANDS:
      paired = [
        (
          first.episodes[name]["endpoint"]["student"][hand],
          baseline.episodes[name]["endpoint"]["student"][hand],
        )
        for name in names
      ]
      n = np.asarray(
        [left["samples"] if left["samples"] >= 2 else 0 for left, _ in paired]
      )
      sums = np.asarray(
        [
          (
            left["source_clock"][quantity]["mean"]
            - right["source_clock"][quantity]["mean"]
          )
          * count
          if count
          else 0.0
          for count, (left, right) in zip(n, paired, strict=True)
        ]
      )
      counts.append(n)
      errors.append(sums)
    count, difference = np.asarray(counts), np.asarray(errors)
    draw_counts = count[:, picks].sum(-1)
    usable = (draw_counts > 0).all(0)
    boot = (difference[:, picks][:, usable].sum(-1) / draw_counts[:, usable]).mean(0)
    output[quantity] = {
      "candidate_minus_baseline": float((difference.sum(-1) / count.sum(-1)).mean()),
      "paired_95_interval": np.quantile(boot, (0.025, 0.975)).tolist(),
      "replicates": len(boot),
    }
  return output


def regressions(stats, baseline):
  x, b = stats["health"], baseline["health"]
  reasons = []
  if stats["completed"] != stats["expected_episodes"]:
    reasons.append("incomplete independent E3")
  for key, label in (
    ("physical_limit_ticks", "measured joint limit"),
    ("severe_integral_detachment_axis_ticks", "severe integral detachment"),
  ):
    if x[key] > b[key]:
      reasons.append(label)
  for key, label in (
    ("tracking_fraction", "tracking fraction"),
    ("ik_admission_fraction", "IK admission"),
  ):
    if x[key] < b[key] - 0.01:
      reasons.append(label)
  if (
    x["nominal_limit_total_s"] >= 2 * b["nominal_limit_total_s"]
    and x["nominal_limit_longest_s"] > b["nominal_limit_longest_s"] + 0.5
  ):
    reasons.append("sustained nominal joint-limit excursions")
  if x["longest_ik_rejection_s"] > max(
    b["longest_ik_rejection_s"] + 1, b["longest_ik_rejection_s"] * 1.2
  ):
    reasons.append("longer repeated IK rejection")
  if (
    x["contact_ticks_gt_1_mm"] >= 2 * b["contact_ticks_gt_1_mm"]
    and x["contact_peak_mm"] > b["contact_peak_mm"] + 1
  ):
    reasons.append("deeper sustained self-contact")
  return reasons


def summarize(args):
  plan = read(args.e3 / "plan.json")
  execution = read(args.e3 / "execution.json")
  protocol = read(args.protocol)
  cohorts = plan["inputs"]
  expected = {Path(row["input"]).name: row["sha256"] for row in cohorts}
  runs = {group: read_evaluation(args.e3 / group, False) for group in plan["groups"]}
  if "D0" not in runs or any(
    group not in execution or "error" in execution[group] for group in runs
  ):
    raise ValueError("All paired runs and D0 must be evaluated")
  for group, run in runs.items():
    if (
      run.checkpoint != plan["groups"][group]["sha256"]
      or run.metrics_sha256 != execution[group]["metrics_sha256"]
      or {name: row["input_sha256"] for name, row in run.episodes.items()} != expected
    ):
      raise ValueError(f"Incorrect weights or validation membership in {group}")
  paired = summarize_group(runs)
  names = paired["matched_complete_episode_ids"]
  if not names:
    raise ValueError("No complete common physical scoring window")
  if len(names) != len(cohorts):
    # Keep partial raw evidence without presenting paired survivors as a full score.
    complete = False
  else:
    complete = True
  result = {
    "cohort": plan["cohort"],
    "assets": paired["declared_asset_sha256"],
    "detachment_thresholds": paired["detachment_thresholds"],
    "evaluation_plan_sha256": digest(args.e3 / "plan.json"),
    "protocol_sha256": digest(args.protocol),
    "paired_complete_episodes": len(names),
    "expected_episodes": len(cohorts),
    "incomplete_episode_reasons": paired["excluded_from_aggregate"],
    "primary_scope": "original valid target timestamps with actual body feedback, all controller modes",
    "teacher": baseline_fields(paired["runs"]["D0"], "teacher"),
    "runs": {},
  }
  for group, run in runs.items():
    row = paired["runs"][group]
    result["runs"][group] = {
      "checkpoint_sha256": run.checkpoint,
      "metrics_sha256": run.metrics_sha256,
      "completed": row["completed"],
      "expected_episodes": len(cohorts),
      "scoring": baseline_fields(row, "student"),
      "health": health_summary(run),
      "per_recording_endpoint": {
        name: run.episodes[name]["endpoint"]["student"] for name in names
      },
    }
  comparisons = {}
  pairs = [
    ("D1", "B1"),
    *((name, "D1") for name in ("D2", "D3", "D4", "D5")),
    *((name, "D0") for name in runs if name != "D0"),
  ]
  for candidate, baseline in pairs:
    if candidate in runs and baseline in runs:
      comparisons[f"{candidate}_minus_{baseline}"] = paired_delta(
        runs[candidate], runs[baseline], names, protocol
      )
  result["paired_deltas"] = comparisons
  eligible = []
  for group, stats in result["runs"].items():
    if group == "D0":
      continue
    failures = regressions(stats, result["runs"]["D0"])
    delta = comparisons[f"{group}_minus_D0"]["position_mm"]
    stats["stability_regressions"] = failures
    stats["strict_primary_gain"] = bool(complete and delta["paired_95_interval"][1] < 0)
    if stats["strict_primary_gain"] and not failures:
      eligible.append(group)

  def ranking(group):
    score = result["runs"][group]["scoring"]
    source = score["bilateral_equal_hand"]["source_clock"]
    lag = [score[hand]["median_fitted_delay_ms"] for hand in HANDS]
    return (
      source["position"],
      source["orientation"],
      np.mean(lag) if all(value is not None for value in lag) else np.inf,
      score["bilateral_equal_hand"]["fixed_50_ms"]["position"],
      group,
    )

  result["advance"] = sorted(eligible, key=ranking)
  result["best_observed_candidate_by_primary_mae"] = min(
    (group for group in runs if group != "D0"),
    key=ranking,
  )
  write_json(args.out, result)
  print(
    json.dumps(
      {
        "cohort": result["cohort"],
        "advance": result["advance"],
        "best_candidate_by_primary": result["best_observed_candidate_by_primary_mae"],
        "scores": {
          name: row["scoring"]["bilateral_equal_hand"]["source_clock"]
          for name, row in result["runs"].items()
        },
      },
      indent=2,
    )
  )


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  for name in ("e3", "protocol", "out"):
    parser.add_argument(f"--{name}", type=Path, required=True)
  args = parser.parse_args()
  if args.out.exists():
    raise FileExistsError(args.out)
  summarize(args)


if __name__ == "__main__":
  main()
