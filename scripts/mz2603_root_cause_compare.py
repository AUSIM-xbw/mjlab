"""Build a common-clock Validation comparison from all completed diagnostics."""

import argparse
import json
from pathlib import Path

import numpy as np
from mz2603_root_cause_baseline import FIXED, STAGE, validation_inputs

from mjlab.tasks.mz2603_distillation.commands import CONTROL_NS
from mjlab.tasks.mz2603_distillation.detachment import DetachmentRule
from mjlab.tasks.mz2603_distillation.root_cause_metrics import (
  HANDS,
  aggregate,
  paired_endpoints,
)
from mjlab.tasks.mz2603_distillation.stage2_evaluation import physical_diagnostics

TRACE_COLUMNS = (
  "decision_ns",
  "body_state_next",
  "body_cmd",
  "contact_penetration_mm",
)
CONTRASTS = {
  "explicit_ik": {"B1": 1, "B0": -1},
  "preview_qv": {"B2": 1, "B0": -1},
  "preview_validity": {"BV": 1, "B2": -1},
  "ik_preview_interaction": {"B3": 1, "B1": -1, "B2": -1, "B0": 1},
  "native_ik_substitution": {"X1": 1, "X0": -1},
  "native_preview_substitution": {"X2": 1, "X1": -1},
  "continuation_control": {"E0": 1, "R8": -1},
  "squared_action_loss": {"E1": 1, "E0": -1},
  "corrective_resampling": {"E2": 1, "E0": -1},
  "loss_resampling_interaction": {"E3": 1, "E1": -1, "E2": -1, "E0": 1},
}


def read_trace(directory):
  meta = json.loads((directory / "meta.json").read_text())
  if meta["result"] != "complete" or meta["ticks"] != meta["expected_ticks"]:
    raise ValueError(f"Incomplete physical trial in {directory.name}")
  chunks = {}
  slope = np.zeros(3)
  for path in sorted(directory.glob("trace_*.npz")):
    with np.load(path, allow_pickle=False) as w:
      if "diagnostic_grid_eligible" in w.files:
        # Compare actual native knots, including a shorter valid preview.
        stamps = w["reference_stamp_ns"]
        q, v = w["reference_position"], w["reference_velocity"]
        seconds = np.diff(stamps, axis=-1) / 1e9
        axis_nodes = np.arange(q.shape[-1] - 1)
        pairs = (
          w["diagnostic_grid_eligible"][..., None]
          & (axis_nodes < w["reference_count"][..., None] - 1)
          & (seconds > 0)
        )
        if directory.parent.name == "X2":
          pairs &= w["diagnostic_grid_matched"][..., None]
        if pairs.any():
          q_slope = np.diff(q, axis=-1)[pairs] / seconds[pairs]
          v_mid = (0.5 * (v[..., 1:] + v[..., :-1]))[pairs]
          residual = np.abs(q_slope - v_mid)
          slope += [len(residual), np.sum(residual), np.sum(residual**2)]
      for k in (*TRACE_COLUMNS, *(x for x in w.files if x.startswith("diagnostic_"))):
        if k != "diagnostic_ref_q" and k != "diagnostic_ref_v":
          chunks.setdefault(k, []).append(w[k])
  traces = {k: np.concatenate(v) for k, v in chunks.items()}
  if len(traces["decision_ns"]) != meta["ticks"]:
    raise ValueError(f"Physical trial rows differ from metadata in {directory.name}")
  with np.load(directory / "targets.npz", allow_pickle=False) as w:
    stamps, raw = w["stamp_ns"], w["poses"]
  clock = traces["decision_ns"] + CONTROL_NS
  state = traces["body_state_next"]
  covered = {}
  for k in (
    "diagnostic_grid_matched",
    "diagnostic_grid_eligible",
    "diagnostic_events",
    "diagnostic_admitted",
    "diagnostic_published",
  ):
    if k in traces:
      covered[k] = int(traces[k].sum())
  if slope[0]:
    covered["qv_slope_pairs"] = int(slope[0])
    covered["qv_slope_mismatch_mean_rad_s"] = float(slope[1] / slope[0])
    covered["qv_slope_mismatch_rmse_rad_s"] = float(np.sqrt(slope[2] / slope[0]))
  return {
    "clock": clock,
    "state": state,
    "command": traces["body_cmd"],
    "contact": traces["contact_penetration_mm"],
    "stamps": stamps,
    "raw": raw,
    "revision": meta["provenance"]["teacher_library"],
    "checkpoint_sha256": meta["provenance"]["checkpoint_sha256"],
    "coverage": covered,
  }


def e3_waveforms(directory):
  trials = {}
  for path in sorted(directory.glob("E3*.json")):
    report = json.loads(path.read_text())
    if report["level"] != "E3" or report["split"] != "validation":
      raise ValueError("Expected full physical Validation")
    for i, row in zip(report["recording_ids"], report["episodes"], strict=True):
      if i in trials or not row["complete"]:
        raise ValueError(f"Missing completed E3 for {i}")
      trials[i] = (
        Path(row["waveform"]),
        row["contact"]["student"],
        report["checkpoint_sha256"],
      )
  return trials


def physical_stats(command, state, contact, rule):
  scores = physical_diagnostics(command, state, rule)
  return {
    **scores,
    "contact_ticks": contact["positive_ticks"],
    "contact_peak_penetration_mm": contact["max_mm"],
    "ticks": len(state),
  }


def _sum_safety(records, role):
  rows = [r["physics"][role] for r in records if role in r["physics"]]
  n = sum(r["ticks"] for r in rows)
  return {
    "records": len(rows),
    "ticks": n,
    "severe_ticks": sum(r["severe_ticks"] for r in rows),
    "severe_tick_fraction": sum(r["severe_ticks"] for r in rows) / n,
    "contact_ticks": sum(r["contact_ticks"] for r in rows),
    "contact_tick_fraction": sum(r["contact_ticks"] for r in rows) / n,
    "hard_violation_ticks": sum(r["physical_hard_violation_ticks"] for r in rows),
  }


def tracking_contrasts(records):
  """Reduce paired per-record effects with the same target-sample weights."""
  result = {}
  rng = np.random.default_rng(26040833)
  for name, terms in CONTRASTS.items():
    if not terms.keys() <= records[0]["endpoints"].keys():
      continue
    contrast = {}
    for hand in HANDS:
      contrast[hand] = {}
      for alignment in ("own_fit", "teacher_fit"):
        effects, weights = [], []
        for row in records:
          endpoints = row["endpoints"]
          if any(alignment not in endpoints[g].get(hand, {}) for g in terms):
            continue
          cells = {g: endpoints[g][hand][alignment] for g in terms}
          samples = {cell["samples"] for cell in cells.values()}
          if len(samples) != 1:
            raise ValueError("A paired contrast received different valid target rows")
          weights.append(samples.pop())
          effects.append(
            [
              sum(cells[g][metric] * weight for g, weight in terms.items())
              for metric in ("position_mean_mm", "orientation_mean_deg")
            ]
          )
        if not effects:
          continue
        values, counts = np.asarray(effects), np.asarray(weights)
        ix = rng.integers(len(values), size=(4000, len(values)))
        draw_counts = counts[ix]
        draws = (values[ix] * draw_counts[..., None]).sum(axis=1) / draw_counts.sum(
          axis=1
        )[:, None]
        contrast[hand][alignment] = {
          "mean_delta_mm_deg": np.average(values, axis=0, weights=counts).tolist(),
          "recording_bootstrap_95pct_mm_deg": np.percentile(
            draws, (2.5, 97.5), axis=0
          ).T.tolist(),
          "recordings": len(effects),
          "targets": int(counts.sum()),
        }
    result[name] = contrast
  return result


def safety_contrasts(records):
  """Pair aggregate safety differences by recording and count changed episodes."""
  result = {}
  rng = np.random.default_rng(26040834)
  for name, terms in CONTRASTS.items():
    if not terms.keys() <= records[0]["physics"].keys():
      continue
    differences, counts = [], []
    for row in records:
      cells = {g: row["physics"][g] for g in terms}
      ticks = {values["ticks"] for values in cells.values()}
      if len(ticks) != 1:
        raise ValueError("Safety contrast must pair the same complete clock")
      counts.append(ticks.pop())
      differences.append(
        [
          sum(cells[g][metric] * weight for g, weight in terms.items())
          for metric in ("severe_ticks", "contact_ticks")
        ]
      )
    delta, n = np.asarray(differences), np.asarray(counts)
    indices = rng.integers(len(n), size=(4000, len(n)))
    pp = 100 * delta[indices].sum(axis=1) / n[indices].sum(axis=1)[:, None]
    result[name] = {
      "measure_order": ["severe", "contact"],
      "delta_ticks": delta.sum(axis=0).tolist(),
      "delta_percentage_points": (100 * delta.sum(axis=0) / n.sum()).tolist(),
      "recording_bootstrap_95pct_pp": np.percentile(pp, (2.5, 97.5), axis=0).T.tolist(),
      "negative_delta_recordings": (delta < 0).sum(axis=0).tolist(),
      "positive_delta_recordings": (delta > 0).sum(axis=0).tolist(),
    }
  return result


def compare(root, ids, trace_roles, trained_roles, training_seed):
  inputs = validation_inputs()
  rule = DetachmentRule.from_config()
  trials = {
    name: e3_waveforms(
      root / "training" / f"seed_{training_seed}" / name / "evaluation"
    )
    for name in trained_roles
  }
  records = []
  for recording in ids:
    source = inputs[recording]
    row = {"recording_id": recording, "physics": {}, "coverage": {}, "revision": {}}
    traces = {}
    with np.load(source["waveform"], allow_pickle=False) as original:
      stamps, raw = original["target_stamp"], original["raw_target"]
      clock = original["clock_ns"]
      for alias, role in (("teacher", "teacher"), ("R8", "student")):
        traces[alias] = (clock, original[f"{role}_state"])
        row["physics"][alias] = physical_stats(
          original[f"{role}_cmd"],
          traces[alias][1],
          source["score"]["contact"][role],
          rule,
        )
      for role in trace_roles:
        parent = "native_trials" if role.startswith("X") else "oracle"
        trace = read_trace(root / parent / role / str(recording))
        n = min(len(stamps), len(trace["stamps"]))
        if not (
          np.array_equal(stamps[:n], trace["stamps"][:n])
          and np.array_equal(raw[:n], trace["raw"][:n], equal_nan=True)
        ):
          raise ValueError(f"Source targets changed for {role}/{recording}")
        traces[role] = (trace["clock"], trace["state"])
        contact = {
          "positive_ticks": int(np.count_nonzero(trace["contact"] > 0)),
          "max_mm": float(trace["contact"].max()),
        }
        row["physics"][role] = physical_stats(
          trace["command"], trace["state"], contact, rule
        )
        row["coverage"][role] = trace["coverage"]
        row["revision"][role] = trace["revision"]
        if role == "B0":
          diff = original["student_state"][:, :38] - trace["state"][:, :38]
          row["baseline_b0_feedback_joint_rmse"] = float(np.sqrt(np.mean(diff**2)))
        if role == "X0":
          diff = original["teacher_cmd"] - trace["command"][..., :2]
          row["native_positive_control_q_rmse"] = float(
            np.sqrt(np.mean(diff[..., 0] ** 2))
          )
          row["native_positive_control_v_rmse"] = float(
            np.sqrt(np.mean(diff[..., 1] ** 2))
          )
      for role, by_recording in trials.items():
        path, contact, checkpoint = by_recording[recording]
        with np.load(path, allow_pickle=False) as evaluation:
          n = min(len(stamps), len(evaluation["target_stamp"]))
          if not (
            np.array_equal(stamps[:n], evaluation["target_stamp"][:n])
            and np.array_equal(raw[:n], evaluation["raw_target"][:n], equal_nan=True)
          ):
            raise ValueError(f"Source targets changed for {role}/{recording}")
          state = evaluation["student_state"]
          traces[role] = (evaluation["clock_ns"], state)
          row["physics"][role] = physical_stats(
            evaluation["student_cmd"], state, contact, rule
          )
          row["revision"][role] = checkpoint
      row["endpoints"] = paired_endpoints(
        stamps,
        raw,
        {
          k: (clocks, state[:, 38:].reshape(-1, 3, 7))
          for k, (clocks, state) in traces.items()
        },
      )
    records.append(row)
  return {
    "cohort": ids,
    "tracking": aggregate(records),
    "physics": {role: _sum_safety(records, role) for role in traces},
    "tracking_contrasts": tracking_contrasts(records),
    "safety_contrasts": safety_contrasts(records),
    "recordings": records,
  }


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--ids", type=int, nargs="+", default=list(FIXED))
  parser.add_argument(
    "--trace-roles", nargs="*", default=["B0", "B1", "B2", "B3", "BV", "X0", "X1", "X2"]
  )
  parser.add_argument("--training-roles", nargs="*", default=["E0", "E1", "E2", "E3"])
  parser.add_argument("--seed", type=int, default=26040801)
  parser.add_argument("--root", type=Path, default=STAGE / "root_cause")
  parser.add_argument("--output", default="physical_comparison.json")
  args = parser.parse_args()
  result = compare(
    args.root, args.ids, args.trace_roles, args.training_roles, args.seed
  )
  (args.root / args.output).write_text(
    json.dumps(result, indent=2, allow_nan=False) + "\n"
  )


if __name__ == "__main__":
  main()
