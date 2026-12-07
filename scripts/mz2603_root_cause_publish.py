"""Assemble measured attribution evidence for the public reports."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

from mz2603_root_cause_baseline import FIXED, R8_SHA, STAGE

ALTERNATIVES = ("B0", "B1", "B2", "B3", "BV", "X0", "X1", "X2", "F1")
TRAINED = ("E0", "E1", "E2", "E3")
BASE_REVISION = "3fa9cd5bfafe1bfa1818fa71ab8126772d664c04"
REPORTS = Path("reports/mz2603_policy_distillation")


def read(file):
  return json.loads(file.read_text())


def sha(path):
  with path.open("rb") as handle:
    return hashlib.file_digest(handle, "sha256").hexdigest()


def public_value(value):
  """Keep portable recording IDs, hashes and reported scores."""
  if isinstance(value, dict):
    return {
      k: public_value(v)
      for k, v in value.items()
      if not k.startswith("/") and k not in ("baseline_waveform", "source_path")
    }
  if isinstance(value, list):
    return [public_value(v) for v in value]
  if isinstance(value, str):
    return (
      None if value.startswith("/") or "/home/" in value or "/tmp/" in value else value
    )
  return value


def store(path, data):
  path.write_text(json.dumps(public_value(data), indent=2, allow_nan=False) + "\n")


def training_outputs(root, seed, groups):
  outcomes = {}
  for role in groups:
    d = root / "training" / f"seed_{seed}" / role
    result, scores = read(d / "result.json"), read(d / "evaluation/summary.json")
    common = read(d / "evaluation/stored_b0_candidate.json")
    digest = sha(d / "latest.pt")
    if digest != result["checkpoint_sha256"] or digest != scores["checkpoint_sha256"]:
      raise ValueError(f"Inconsistent checkpoint for {seed}/{role}")
    if (
      result["initial_checkpoint_sha256"] != R8_SHA
      or result["optimizer_updates"] != 400
      or result["model_update"] != 9867
      or len(result["normalizer_tensors_equal"]) != 6
      or {name: stream["updates"] for name, stream in result["streams"].items()}
      != {"bc": 240, "dagger": 88, "dagger_latest": 72}
    ):
      raise ValueError(f"Continuation controls changed for {seed}/{role}")
    if scores["common_state_r8_sha256"] != R8_SHA:
      raise ValueError("Training-group correction scores are not on common R8 visits")
    if (
      common["acting_r8_b0_sha256"] != R8_SHA
      or common["checkpoint_sha256"] != digest
      or tuple(common["recording_ids"]) != FIXED
      or common["cohorts"]["all"]["pooled"]["axis_labels"] != 1674296
    ):
      raise ValueError(f"Raw actions for {seed}/{role} are not on the common B0 cohort")
    if tuple(scores["groups"]["fixed_8"]["recording_ids"]) != FIXED:
      raise ValueError(f"Fixed Validation cohort changed for {role}")
    outcomes[role] = {
      "training": result,
      "actual_sampling": read(d / "sampling.json"),
      "evaluation": scores,
      "same_state_raw_common": common,
    }
  for a, b in (("E0", "E1"), ("E2", "E3")):
    if (
      a in outcomes
      and b in outcomes
      and (
        outcomes[a]["training"]["actual_sample_order_sha256"]
        != outcomes[b]["training"]["actual_sample_order_sha256"]
      )
    ):
      raise ValueError(
        f"Paired loss treatments changed the sample order for seed {seed}"
      )
  return outcomes


def principal_table(physical, raw_actions, drift, adaptation, training):
  raw = {
    mode: record["all"]["raw_vs_candidate"]["pooled"]["action_rmse_rad_s2"]
    for mode, record in raw_actions["R8"]["score"].items()
  }
  raw["R8"] = raw["B0"]
  raw.update(
    {
      role: score["rmse_rad_s2"]
      for role, score in drift["same_state_native_action_fixed_8"].items()
    }
  )
  raw["F1"] = adaptation["pooled"]["F1"]["rmse_rad_s2"]
  raw.update(
    {
      role: row["same_state_raw_common"]["cohorts"]["all"]["pooled"][
        "action_rmse_rad_s2"
      ]
      for role, row in training.items()
    }
  )
  table = {}
  for role, tracking in physical["tracking"].items():
    row = {}
    for side, values in tracking.items():
      fitted = values.get("own_fit", {})
      row[side] = {
        "lag_ms": values["lag_mean_ms"],
        "own_fit_position_mm": fitted.get("position_mean_mm"),
        "own_fit_orientation_deg": fitted.get("orientation_mean_deg"),
        "fitted_samples": fitted.get("samples"),
      }
    row["same_state_action_rmse_rad_s2"] = raw.get(role)
    safe = physical["physics"][role]
    row["severe_tick_fraction"] = safe["severe_tick_fraction"]
    row["contact_tick_fraction"] = safe["contact_tick_fraction"]
    table[role] = row
  return table


def package(root, report_dir, seed, confirm_seed, confirm_groups):
  cohort = read(root / "baseline.json")
  if cohort["checkpoint_sha256"] != R8_SHA or len(cohort["recordings"]) != 31:
    raise ValueError("Expected all frozen R8 Validation physical records")
  drift = read(root / "feedback/response.json")
  required = set(FIXED) | set(cohort["supplementary_validation"].values())
  if not required <= set(drift["recording_ids"]):
    raise ValueError("Missing feedback experiment on a required Validation recording")
  physical = read(root / "physical_comparison.json")
  if (
    tuple(physical["cohort"]) != FIXED
    or not set(("teacher", "R8", *ALTERNATIVES, *TRAINED))
    <= physical["tracking"].keys()
  ):
    raise ValueError("Missing a registered physical comparison on the fixed cohort")
  for group in physical["physics"].values():
    if group["records"] != 8 or group["ticks"] != 104690:
      raise ValueError("Incomplete fixed physical trial")
  natural_train = read(root / "boundary/natural_training.json")
  natural_val = read(root / "boundary/natural_validation.json")
  recover = read(root / "boundary/takeover.json")
  if (
    len(recover["cases"]) != 5
    or sum(len(x["branches"]) for x in recover["cases"]) != 75
    or not all(
      x["D0_reproduced_selected_severe_within_100ms"] for x in recover["cases"]
    )
  ):
    raise ValueError("Incomplete boundary intervention series")
  oracle = root / "oracle"
  layer = {role: read(oracle / f"layers_{role}.json") for role in ("Teacher", "R8")}
  action = {role: read(oracle / f"action_{role}.json") for role in ("Teacher", "R8")}
  continuation = training_outputs(root, seed, TRAINED)
  adaptation_scores = read(root / "control_adaptation/same_state.json")
  confirmation = (
    training_outputs(root, confirm_seed, confirm_groups) if confirm_seed else None
  )
  confirmed_physical = (
    read(root / "confirmation_physical_comparison.json") if confirm_seed else None
  )
  if (
    confirmed_physical
    and not set(confirm_groups) <= confirmed_physical["tracking"].keys()
  ):
    raise ValueError(
      "Missing a registered confirmation group in the paired physical comparison"
    )
  lock = {
    "baseline_revision": BASE_REVISION,
    "diagnostic_revision": subprocess.check_output(
      ("git", "rev-parse", "HEAD"), text=True
    ).strip(),
    "baseline_checkpoint_sha256": R8_SHA,
    "validation_only": True,
    "runtime_sha256": read(STAGE / "runtime_contract.json"),
    "selection_manifest_sha256": sha(
      STAGE.parent / "stage1_stage2/training/frozen_training_split.json"
    ),
    "training_indices_sha256": sha(root / "training/catalog.json"),
    "resampling_weights_sha256": sha(root / "training/window_weights.json"),
    "intervention_plan_sha256": sha(root / "boundary/plan.json"),
    "adaptation_checkpoint_sha256": sha(root / "control_adaptation/diagnostic.pt"),
  }
  static_segments = {}
  for i, parts in cohort["slow_recording_segments"].items():
    problematic = [
      p
      for p in parts
      if any(
        h["fit"]["status"] != "identified"
        for role in p["endpoints"].values()
        for h in role.values()
      )
    ]
    static_segments[i] = {"segments": len(parts), "weak_or_boundary_fits": problematic}
  cohort["slow_recording_segments"] = static_segments
  metrics = {
    "provenance": lock,
    "principal_table": principal_table(
      physical, action, drift, adaptation_scores, continuation
    ),
    "frozen_baseline": {k: v for k, v in cohort.items() if k != "recordings"},
    "layer_and_action": read(oracle / "layer_and_action_summary.json"),
    "feedback": drift,
    "boundary_natural_training": natural_train,
    "boundary_natural_validation": natural_val,
    "boundary_takeover_summary": recover["paired"],
    "train_loss_and_exposure": read(root / "training/loss_audit_full_lineage.json"),
    "training_lineage": read(root / "training/lineage_check.json"),
    "training_historical_gradient_clipping": read(
      root / "training/gradient_clipping_by_state.json"
    ),
    "training_severe_exposure": read(root / "training/severe_training_exposure.json"),
    "training_severe_action_fit": read(root / "training/severe_action_fit.json"),
    "training_continuation": continuation,
    "training_confirmation_seed": confirm_seed,
    "training_confirmation": confirmation,
    "training_confirmation_primary_table": (
      principal_table(
        confirmed_physical, action, drift, adaptation_scores, confirmation
      )
      if confirmed_physical
      else None
    ),
    "linear_control_probe": read(root / "linear_control_probe.json"),
    "control_adaptation": {
      "training": read(root / "control_adaptation/training.json"),
      "same_state": adaptation_scores,
    },
  }
  evaluation = {
    "provenance": lock,
    "paired_fixed_8_physical": physical,
    "paired_confirmation_physical": confirmed_physical,
    "paired_supplemental_native_physical": read(
      root / "native_supplemental_compare.json"
    ),
    "frozen_validation_recordings": cohort["recordings"],
    "oracle_run_provenance": read(oracle / "experiment.json"),
    "oracle_coverage": {
      group: read(oracle / f"coverage_{group}.json")
      for group in ("Teacher", "B0", "B1", "B2", "B3", "BV")
    },
    "oracle_layers_by_recording": {
      role: value["recordings"] for role, value in layer.items()
    },
    "oracle_actions_by_recording": {
      role: value["recordings"] for role, value in action.items()
    },
    "native_reference_positive_control": read(root / "native_reference_parity.json"),
    "boundary_interventions": recover,
    "boundary_validation_replay_parity": read(root / "boundary/validation_parity.json"),
  }
  store(report_dir / "stage2_root_cause_metrics.json", metrics)
  store(report_dir / "stage2_root_cause_evaluation.json", evaluation)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--root", type=Path, default=STAGE / "root_cause")
  parser.add_argument("--reports", type=Path, default=REPORTS)
  parser.add_argument("--seed", type=int, default=26040801)
  parser.add_argument("--confirm-seed", type=int)
  parser.add_argument("--confirm-groups", nargs="+", choices=TRAINED)
  args = parser.parse_args()
  if bool(args.confirm_seed) != bool(args.confirm_groups):
    parser.error("Supply both the confirmation seed and the tested groups")
  package(args.root, args.reports, args.seed, args.confirm_seed, args.confirm_groups)


if __name__ == "__main__":
  main()
