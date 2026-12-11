"""Compare complete independent E3 traces against the parent and D6 anchor."""

from argparse import Namespace
from dataclasses import replace
from functools import cache
from pathlib import Path

import numpy as np
from mz2603_collect import digest
from mz2603_compare_joint_dagger_e3 import baseline_fields, health_summary, paired_delta
from mz2603_compare_unified_eval import read_evaluation, same_cohort, summarize_group
from mz2603_corrected_e3 import read
from mz2603_evaluate_joint_dagger_diagnostics import evaluate_response
from mz2603_select_corrected_d6 import PAIRING, position, stable

from mjlab.tasks.mz2603_distillation.unified.ik_constraints import IKDecision
from mjlab.tasks.mz2603_distillation.unified.runtime import AXES

MIN_GAIN_MM = 0.25
QUICK_GAIN_MM = 0.10


@cache
def evaluation(root, name):
  return read_evaluation(root / name, allow_smoke=False)


@cache
def indicators(root, name, ids=()):
  run = evaluation(root, name)
  if ids:
    keep = {n for n in run.episodes if int(n.split("_", 1)[0]) in ids}
    if len(keep) != len(ids):
      raise ValueError(f"Expected diagnostic recordings {ids} in {root / name}")
    run = replace(run, episodes={k: v for k, v in run.episodes.items() if k in keep})
  report = summarize_group({"run": run})["runs"]["run"]
  completed = sum(row["completed"] for row in run.episodes.values())
  health = health_summary(run)
  return run, {
    "metrics_sha256": run.metrics_sha256,
    "completed": completed,
    "expected": len(run.episodes),
    "endpoint": baseline_fields(report, "student"),
    "teacher_endpoint_on_matched_support": baseline_fields(report, "teacher"),
    "health": {k: v for k, v in health.items() if k != "episodes"},
  }


def compare(candidate, baseline, ids=()):
  run_a, a = indicators(*candidate, ids)
  run_b, b = indicators(*baseline, ids)
  same_cohort({"candidate": run_a, "baseline": run_b})
  overlap = sorted(run_a.episodes)
  failures = stable(a, b)
  if a["completed"] != a["expected"] or b["completed"] != b["expected"]:
    return {"delta_mm": None, "paired": None, "gates": failures, "per_recording": {}}
  paired = paired_delta(run_a, run_b, overlap, PAIRING)
  delta = position(a) - position(b)
  if abs(delta - paired["position_mm"]["candidate_minus_baseline"]) > 1e-6:
    raise ValueError(
      "Paired uncertainty and score have different original-clock support"
    )
  rows = {}
  for key in overlap:
    aa, bb = [r.episodes[key]["endpoint"]["student"] for r in (run_a, run_b)]
    rows[key] = {
      hand: aa[hand]["source_clock"]["position_mm"]["mean"]
      - bb[hand]["source_clock"]["position_mm"]["mean"]
      for hand in ("left", "right")
      if aa[hand].get("samples", 0) >= 2 and bb[hand].get("samples", 0) >= 2
    }
  return {"delta_mm": delta, "paired": paired, "gates": failures, "per_recording": rows}


def validate_protocol(root, inputs, weights, frozen, teacher):
  protocol = read(root / "protocol.json")
  assets = {Path(p).name: sha for p, sha in protocol["assets"].items()}
  expected = {Path(p).name: sha for p, sha in frozen["physics_assets"].items()}
  if (
    protocol["inputs"] != inputs
    or protocol["settings"] != frozen["mechanism"]
    or protocol["profiles_sha256"] != frozen["profiles_sha256"]
    or assets != expected
    or {key: item["sha256"] for key, item in protocol["weights"].items()}
    != {key: item["sha256"] for key, item in weights.items()}
    or protocol["frozen_teacher_assets"] != frozen["teacher"]
    or protocol["teacher_metrics_sha256"] != digest(teacher / "metrics.json")
    or protocol["test_episodes"] != 0
    or protocol["optimizer_updates"] != 0
    or not protocol["teacher_reference_only"]
  ):
    raise ValueError(f"Independent E3 protocol deviates from freeze at {root}")
  summary = read(root / "E3_SUMMARY.json")
  if summary.keys() != weights.keys():
    raise ValueError("Unexpected model membership in E3 evidence")
  for name, weight in weights.items():
    file = root / name / "metrics.json"
    actual = read(file)
    if (
      actual["checkpoint_sha256"] != weight["sha256"]
      or digest(file) != summary[name]["metrics_sha256"]
      or {r["input"]: r["input_sha256"] for r in actual["episodes"]}
      != {Path(i["input"]).name: i["sha256"] for i in inputs}
    ):
      raise ValueError(f"Physical score evidence changed for {name}")


def assess(root, name, parent, anchor, ids=()):
  result = indicators(root, name, ids)[1]
  return result | {
    "vs_parent": compare((root, name), parent, ids),
    "vs_anchor": compare((root, name), anchor, ids),
    "evidence": str(root / name),
  }


def quick_pass(result, sentinel):
  delta = result["vs_parent"]["delta_mm"]
  return (
    delta is not None
    and delta < -QUICK_GAIN_MM
    and all(
      not row[key]["gates"]
      for row in (result, sentinel)
      for key in ("vs_parent", "vs_anchor")
    )
  )


def fixed_pass(result):
  a, b = result["vs_parent"], result["vs_anchor"]
  return (
    not a["gates"]
    and not b["gates"]
    and a["delta_mm"] is not None
    and a["delta_mm"] < -MIN_GAIN_MM
    and b["delta_mm"] is not None
    and b["delta_mm"] < -MIN_GAIN_MM
  )


def certain_gain(comparison):
  paired = comparison["paired"]
  return paired is not None and paired["position_mm"]["paired_95_interval"][1] < 0


def business_pass(result, fixed_result):
  a, b = result["vs_parent"], result["vs_anchor"]
  if any(
    x["gates"] or x["delta_mm"] is None or x["delta_mm"] > MIN_GAIN_MM for x in (a, b)
  ):
    return False
  return all(
    certain_gain(fixed_result[side]) or certain_gain(result[side])
    for side in ("vs_parent", "vs_anchor")
  )


def waist_boundary(root, name, lower, upper):
  """Trace Waist2 projection and persistent out-of-range episodes in raw E3."""
  rows = {}
  for wave_path in sorted((root / name).glob("*/waveform.npz")):
    with np.load(wave_path, allow_pickle=False) as wave:
      raw = wave["predicted_ik"][:, 1]
      measured = wave["body_state"][:-1, AXES[1]]
      nominal = wave["body_cmd"][:, 1, 0]
      used = wave["used_ik"][:, 1]
      time = wave["decision_ns"]
      available = wave["target_available"]
      decision = wave["projection_decision"]
      overrun = np.maximum(np.maximum(lower - raw, raw - upper), 0)
      out = available & (overrun > 0.0005) & (decision == IKDecision.OUTSIDE_REPAIR)
      when = np.flatnonzero(out)
      events = np.flatnonzero(available)
      outside = np.flatnonzero(out[events])
      group = np.split(outside, np.flatnonzero(np.diff(outside) > 1) + 1)
      longest = max(
        (events[span] for span in group),
        key=lambda ticks: int(time[ticks[-1]] - time[ticks[0]]) if len(ticks) else 0,
      )
      episode = {
        "waist2_range_rad": [float(measured.min()), float(measured.max())],
        "waist2_accepted_projections": int(
          ((decision == IKDecision.PROJECTED) & (overrun > 0)).sum()
        ),
        "waist2_outside_repair_events": len(when),
        "waist2_raw_max_overrun_mrad": float(overrun[available].max(initial=0)) * 1e3,
        "waist2_longest_consecutive_outside_repair_events": len(longest),
      }
      if len(longest):
        i = longest[0]
        episode["longest_start"] = {
          "decision_s": int(time[i]) * 1e-9,
          "raw_ik_rad": float(raw[i]),
          "used_ik_rad": float(used[i]),
          "measured_rad": float(measured[i]),
          "physical_receipt_rad": float(nominal[i]),
        }
        episode["waist2_longest_outside_repair_s"] = (
          int(time[longest[-1]] - time[i]) + 5_000_000
        ) * 1e-9
      rows[wave_path.parent.name] = episode
  return rows


def response(prior, out, weights):
  out.mkdir(parents=True, exist_ok=False)
  evaluate_response(Namespace(out=out), read(prior / "recipe.json"), weights)
  return read(out / "metrics.json")
