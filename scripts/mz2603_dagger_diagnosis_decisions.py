"""Score B1 against frozen gates and audit what remains outside nominal limits."""

import argparse
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
from mz2603_collect import digest
from mz2603_compare_joint_dagger_e3 import (
  baseline_fields,
  health_summary,
  paired_delta,
  regressions,
)
from mz2603_compare_unified_eval import read_evaluation, summarize_group
from mz2603_dagger_diagnosis_data import runs
from mz2603_dagger_diagnosis_sweep import read
from mz2603_prepare_corpus import write_json

from mjlab.tasks.mz2603_distillation.detachment import DetachmentRule
from mjlab.tasks.mz2603_distillation.unified.dagger_supervision import archive
from mjlab.tasks.mz2603_distillation.unified.export import load_policy
from mjlab.tasks.mz2603_distillation.unified.observation import JOINT_NAMES, TICKS_NS
from mjlab.tasks.mz2603_distillation.unified.runtime import AXES, BODY_AXES


def case_health(candidate, reference, compare, protocol):
  checked = summarize_group({"candidate": candidate, "baseline": reference})
  common = checked["matched_complete_episode_ids"]
  if len(common) != len(reference.episodes):
    raise ValueError(
      "B1 selection needs all frozen recordings and matched scoring support"
    )
  roles = checked["runs"]
  report = {
    key: {
      "completed": roles[key]["completed"],
      "expected_episodes": len(reference.episodes),
      "health": health_summary(run),
      "scoring": baseline_fields(roles[key], "student"),
      "checkpoint_sha256": run.checkpoint,
      "metrics_sha256": run.metrics_sha256,
    }
    for key, run in (("candidate", candidate), ("baseline", reference))
  }
  delta = paired_delta(candidate, reference, common, protocol)
  reasons = regressions(report["candidate"], report["baseline"])
  gain = delta["position_mm"]["paired_95_interval"][1] < 0
  return {
    "comparators": report,
    "gate_failure": reasons,
    "paired_effect": delta,
    "advance": not reasons and gain,
    "matches_formal_stability": not reasons,
    "primary_statistically_better": gain,
    "scope": compare,
  }


def read_pass(path):
  return read_evaluation(path, allow_smoke=False)


def longest_rejection(run, health, policy):
  episode, summary = max(
    health["episodes"].items(),
    key=lambda item: item[1]["longest_ik_rejection_event_run_ns"],
  )
  duration = summary["longest_ik_rejection_event_run_ns"]
  if not duration:
    return None
  path = run.directory / Path(episode).stem / "waveform.npz"
  wave = archive(path)
  clock = wave["decision_ns"]
  available = np.flatnonzero(wave["target_available"])
  intervals = runs(~wave["ik_admitted"][available])
  begin, end = max(
    intervals, key=lambda ab: clock[available[ab[1] - 1]] - clock[available[ab[0]]]
  )
  selected = available[begin:end]
  if clock[selected[-1]] - clock[selected[0]] + TICKS_NS != duration:
    raise ValueError(f"Longest rejection does not match the waveform of {episode}")
  q = wave["predicted_ik"][selected]
  below = q < policy.q_min.numpy() - 1e-6
  above = q > policy.q_max.numpy() + 1e-6
  nonfinite = ~np.isfinite(q)
  return {
    "recording": episode,
    "waveform_sha256": digest(path),
    "begin_ns": int(clock[selected[0]]),
    "end_exclusive_ns": int(clock[selected[-1]] + TICKS_NS),
    "rejected_events": len(selected),
    "candidate_outside_position_gate_events": int(
      (below | above | nonfinite).any(1).sum()
    ),
    "below_by_axis": dict(zip(JOINT_NAMES, below.sum(0).tolist(), strict=True)),
    "above_by_axis": dict(zip(JOINT_NAMES, above.sum(0).tolist(), strict=True)),
    "nonfinite_by_axis": dict(zip(JOINT_NAMES, nonfinite.sum(0).tolist(), strict=True)),
    "nominal_limit_ticks_in_recording": summary["nominal_limit_ticks_gt_1_mrad"],
  }


def crosscheck(args):
  control = args.prior / "post-training"
  protocol = read(control / "e3-protocol.json")
  comparisons = {
    name: control / "e3-fixed" / group
    for name, group in {
      "J0-000000": "D0",
      "B1-004687": "B1",
      "D1-004687": "D1",
      "D4-004687": "D4",
    }.items()
  }
  comparisons.update(
    (path.parent.name, path.parent) for path in args.fixed.glob("B1-*/metrics.json")
  )
  checks = {}
  for name, directory in sorted(comparisons.items()):
    full, subset = read_pass(directory), read_pass(args.sweep / name)
    if subset.checkpoint != full.checkpoint:
      raise ValueError(f"Cohort check requires identical weights for {name}")
    full = replace(full, episodes={key: full.episodes[key] for key in subset.episodes})
    waveforms = {}
    for key in subset.episodes:
      path = Path(key).stem + "/waveform.npz"
      a = archive(subset.directory / path)
      b = archive(full.directory / path)
      if not np.array_equal(a["body_state_ns"], b["body_state_ns"]):
        raise ValueError(f"Different complete physical clocks in {name}/{key}")
      qv = a["body_state"] - b["body_state"]
      cmd = a["body_cmd"] - b["body_cmd"]
      waveforms[key] = {
        "measured_q_max_abs_delta_rad": float(np.abs(qv[:, AXES]).max()),
        "measured_v_max_abs_delta_rad_s": float(np.abs(qv[:, BODY_AXES + AXES]).max()),
        "body_cmd_max_abs_delta_q_v_effort": np.abs(cmd).max((0, 1)).tolist(),
        "ik_admission_differing_ticks": int(
          (a["ik_admitted"] != b["ik_admitted"]).sum()
        ),
        "tracking_mode_differing_ticks": int((a["mode"] != b["mode"]).sum()),
      }
    checks[name] = case_health(subset, full, "same_eight_recordings", protocol) | {
      "waveforms": waveforms,
      "execution_order": ["eight_recording_diagnostic", "full_fixed_validation"],
    }
  write_json(args.out, {"runs": checks, "optimizer_updates": 0})


def selection(args):
  sweep = read(args.sweep / "CHECKPOINT_SWEEP.json")
  baseline = read_pass(args.sweep / "J0-000000")
  control = args.prior / "post-training"
  protocol = read(control / "e3-protocol.json")
  subsets = {}
  for name in sorted(sweep["runs"]):
    if name.startswith("B1-") and not name.endswith("004687"):
      subsets[name] = case_health(
        read_pass(args.sweep / name), baseline, "diagnostic_subset", protocol
      )
  if not subsets:
    raise ValueError("No complete B1 intermediates")
  ordered = sorted(
    subsets,
    key=lambda name: (
      not subsets[name]["matches_formal_stability"],
      subsets[name]["paired_effect"]["position_mm"]["candidate_minus_baseline"],
    ),
  )
  fixed_baseline = read_pass(control / "e3-fixed/D0")
  baseline_weights = read(fixed_baseline.directory / "metrics.json")["checkpoint"]
  policy = load_policy(Path(baseline_weights), "cpu", test_only=False)
  full = {}
  for name in ordered:
    path = args.fixed / name
    if (path / "metrics.json").is_file():
      run = read_pass(path)
      full[name] = case_health(run, fixed_baseline, "31_fixed_validation", protocol)
      full[name]["longest_rejection"] = longest_rejection(
        run, full[name]["comparators"]["candidate"]["health"], policy
      )
  eligible = [name for name in ordered if name in full and full[name]["advance"]]
  best = min(
    eligible,
    key=lambda name: full[name]["paired_effect"]["position_mm"][
      "candidate_minus_baseline"
    ],
    default=None,
  )
  advance = None
  new_validation_status = (
    "pending_paired_rollouts" if best else "fixed_validation_gate_not_met"
  )
  if best and args.new is not None:
    fresh = args.new / best
    paired = args.new / "J0-000000"
    if (fresh / "metrics.json").is_file() and (paired / "metrics.json").is_file():
      advance = case_health(
        read_pass(fresh), read_pass(paired), "29_new_validation", protocol
      )
      new_validation_status = "evaluated"
  write_json(
    args.out,
    {
      "fixed_protocol_sha256": digest(control / "e3-protocol.json"),
      "subset_sweep_sha256": digest(args.sweep / "CHECKPOINT_SWEEP.json"),
      "subset_rank_order": ordered,
      "subset_screen": subsets,
      "fixed_validation": full,
      "best_research_candidate": best,
      "best_subset_candidate_full_fixed_evaluated": ordered[0] in full,
      "J0_disposition": "frozen and retained",
      "new_validation_status": new_validation_status,
      "new_validation": advance,
      "test_episodes_used": 0,
      "optimizer_updates": 0,
    },
  )


def nominal(args):
  bounds = DetachmentRule.from_config()
  prior = args.prior / "post-training/e3-fixed"
  records = {}
  for group in ("D0", "B1", "D1", "D2", "D3", "D4", "D5"):
    run = read_pass(prior / group)
    result = {}
    mode_total, axes_total = Counter(), Counter()
    candidates = []
    for name in run.episodes:
      file = run.directory / Path(name).stem / "waveform.npz"
      wave = archive(file)
      cmd = wave["body_cmd"]
      q, v = cmd[..., 0], cmd[..., 1]
      feedback = wave["body_state"][1:, AXES]
      excess = np.maximum(bounds.lower - q, q - bounds.upper).clip(0)
      outside = excess > 0.001
      stationary = np.abs(v) <= 1e-7
      edge = np.minimum(feedback - bounds.lower, bounds.upper - feedback) <= 0.03
      severe = bounds.sustained(bounds.axis_mask(q, v, feedback))
      details = []
      for i, axis in enumerate(JOINT_NAMES):
        axes_total[axis] += int(outside[:, i].sum())
        for start, end in runs(outside[:, i]):
          region = slice(start, end)
          event = wave["target_available"][region]
          admitted = wave["ik_admitted"][region]
          details.append(
            {
              "axis": axis,
              "first_decision_ns": int(wave["decision_ns"][start]),
              "end_endpoint_ns": int(wave["decision_ns"][end - 1] + TICKS_NS),
              "duration_ticks": int(end - start),
              "direction": "lower" if q[start, i] < bounds.lower[i] else "upper",
              "nominal_gap_peak_rad": float(excess[region, i].max()),
              "nominal_v_at_entry": float(v[start, i]),
              "nominal_v_last": float(v[end - 1, i]),
              "actual_feedback_range_rad": [
                float(func(feedback[region, i])) for func in (np.min, np.max)
              ],
              "actuator_nominal_stationary_ticks": int(stationary[region, i].sum()),
              "feedback_near_edge_ticks": int(edge[region, i].sum()),
              "mode_ticks": dict(Counter(wave["mode"][region].tolist())),
              "target_event_ticks": int(event.sum()),
              "admitted_event_ticks": int(admitted.sum()),
              "cancelled_old_rule_ticks": int(severe[region, i].sum()),
              "returned_within_1_mrad": bool(end < len(q)),
            }
          )
      candidates += [{"recording": name} | row for row in details]
      mode = Counter(wave["mode"][outside.any(1)].tolist())
      mode_total.update(mode)
      result[name] = {
        "waveform_sha256": digest(file),
        "nominal_excursions": details,
        "stationary_outside_axis_ticks": int((outside & stationary).sum()),
        "stationary_outside_ticks": int((outside & stationary).any(1).sum()),
        "old_rule_confirmed_axis_ticks": int(severe.sum()),
        "scoring_ticks_by_mode": mode,
      }
    records[group] = {
      "all_excursion_ticks_by_mode": mode_total,
      "all_excursion_axis_ticks": axes_total,
      "longest_excursions": sorted(
        candidates, key=lambda x: x["duration_ticks"], reverse=True
      )[:5],
      "largest_excursions": sorted(
        candidates, key=lambda x: x["nominal_gap_peak_rad"], reverse=True
      )[:5],
      "episodes": result,
    }
  write_json(
    args.out,
    {
      "period_ns": TICKS_NS,
      "threshold_rad": 0.001,
      "nominal_vs_actual_clock": "Receipt endpoint vs next physics feedback",
      "optimizer_updates": 0,
      "runs": records,
    },
  )


def first_span(mask, width):
  return next((int(a) for a, b in runs(mask) if b - a >= width), None)


def timeline(path, row):
  wave = archive(path)
  if digest(path) != row["sha256"]:
    raise ValueError(f"Counterfactual waveform changed at {path}")
  start = row["start"] or 0
  event = wave["target_available"]
  ready = wave["ik_admitted"]
  tracking = wave["mode"] == "tracking"
  outside = (wave["nominal_excess_rad"] > 0.001).any(1)
  grounded = (wave["teacher_status"] == 1) & wave["teacher_command_valid"][:, None]
  valid = wave["teacher_reference_valid"] & grounded[:, None, :]
  bad_q = (
    valid & (np.abs(wave["reference_q"] - wave["teacher_reference_q"]) > 0.030)
  ).any((1, 2))
  bad_v = (
    valid & (np.abs(wave["reference_v"] - wave["teacher_reference_v"]) > 0.5)
  ).any((1, 2))
  effective = np.arange(len(outside)) >= start
  teacher_controls = wave["teacher_exec_axes"].any(1)
  dwell = event & (wave["mode"] == "hold") & ~ready
  admitted_event_rows = np.flatnonzero(event & effective)
  first_accept = first_span(tracking[start:], 10)
  first_legal = first_span(~outside[start:], 10)
  after = row["handback_first_student_tick"]
  handback = None
  if after is not None:
    suffix = np.arange(len(outside)) >= after
    student = suffix & (wave["owner"] == "student")
    next_fallback = np.flatnonzero(student & ~tracking & event)
    next_takeover = np.flatnonzero(suffix & (wave["owner"] == "teacher_recovery"))
    handback = {
      "first_student_tick": after,
      "student_ticks": int(student.sum()),
      "student_event_rejections": int((student & event & ~ready).sum()),
      "student_nominal_excursion_ticks": int((student & outside).sum()),
      "first_reject_tick": int(next_fallback[0]) if len(next_fallback) else None,
      "first_retakeover_tick": int(next_takeover[0]) if len(next_takeover) else None,
    }
  return {
    "first_ref_q_delta_gt_30mrad_while_teacher_tracks": first_span(
      bad_q & tracking & effective, 1
    ),
    "first_ref_v_delta_gt_0p5rad_s_while_teacher_tracks": first_span(
      bad_v & tracking & effective, 1
    ),
    "first_eight_consecutive_live_rejections_tick": (
      int(admitted_event_rows[j])
      if (j := first_span(~ready[admitted_event_rows], 8)) is not None
      else None
    ),
    "first_10_tick_all_nominal_legal_offset_ms": first_legal * 5
    if first_legal is not None
    else None,
    "first_10_tick_tracking_offset_ms": first_accept * 5
    if first_accept is not None
    else None,
    "active_live_hold_rejections": int((dwell & effective).sum()),
    "nominal_outside_while_host_holds": int(
      (effective & outside & (wave["mode"] == "hold")).sum()
    ),
    "teacher_exec_axis_samples": int(wave["teacher_exec_axes"][effective].sum()),
    "nominal_corrective_ticks": int(
      (effective & (wave["applied_owner"] == "nominal_recovery")).sum()
    ),
    "corrected_ik_candidate_ticks": int(
      (effective & (wave["predicted_ik"] != wave["student_unmodified_ik"]).any(1)).sum()
    ),
    "teacher_applied_a_axis_rms_vs_requested": float(
      np.square(wave["applied_acceleration"] - wave["teacher_request_a"])[
        wave["teacher_exec_axes"]
      ].mean()
      ** 0.5
    )
    if teacher_controls.any()
    else None,
    "handback": handback,
  }


def combined_traces(args):
  result = {}
  for folder in args.inputs:
    index = folder / (
      "COUNTERFACTUAL_RECOVERY.json"
      if args.stage == "recovery"
      else "FIRST_FAILURE_TRACE.json"
    )
    report = read(index)
    if args.stage == "recovery":
      cases = {}
      for case, branch in report["runs"].items():
        hashes = {row["prefix_sha256"] for row in branch.values()}
        if len(hashes) != 1 or None in hashes:
          raise ValueError(f"Unmatched prefix in {case}")
        cases[case] = {
          name: row | {"timeline": timeline(folder / case / row["waveform"], row)}
          for name, row in branch.items()
        }
      report["runs"] = cases
    else:
      report["runs"] = {
        case: row | {"timeline": timeline(folder / row["waveform"], row)}
        for case, row in report["runs"].items()
      }
    result[folder.name] = report | {"source_report_sha256": digest(index)}
  write_json(args.out, {"runs": result, "optimizer_updates": 0})


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
    "stage", choices=("nominal", "selection", "recovery", "trace", "crosscheck")
  )
  for flag in ("prior", "out"):
    parser.add_argument(f"--{flag}", type=Path, required=True)
  for flag in ("sweep", "fixed", "new"):
    parser.add_argument(f"--{flag}", type=Path)
  parser.add_argument("--inputs", nargs="+", type=Path)
  args = parser.parse_args()
  if args.stage == "selection":
    selection(args)
  elif args.stage == "crosscheck":
    crosscheck(args)
  elif args.stage == "nominal":
    nominal(args)
  else:
    combined_traces(args)


if __name__ == "__main__":
  main()
