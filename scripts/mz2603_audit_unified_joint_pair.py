"""Verify the executed protective Joint pair from its optimization records."""

import argparse
import hashlib
import json
from collections import Counter
from math import isclose, isfinite
from pathlib import Path

import numpy as np
import torch
from mz2603_collect import digest
from mz2603_compare_unified_eval import require

ARMS = {
  "j1": ("control",),
  "j2": ("reference",),
  "j3": ("kinematic", "reference"),
  "j4": ("kinematic", "reference", "control"),
}
MODULES = ARMS["j4"]
SOURCE_KEYS = ("source_sha256", "pack_sha256", "decisions")


def read(path):
  return json.loads(path.read_bytes())


def audit_updates(directory, config, sources, windows, exposure):
  """Match actual log rows and count optimized decisions without double-counting."""
  active = set(config["train_modules"])
  frozen = set(MODULES) - active
  selected = {row["source_sha256"] for row in config["optimizer_train_sources"]}
  seen = Counter()
  last = {}
  counts = Counter()
  clip_count = 0
  peak_gradients = Counter()
  peak_updates = Counter()
  objective_peaks = {}
  gradient_steps = []
  period = config["gradient_audit_period_updates"]
  log = directory / "training_metrics.jsonl"
  with log.open() as stream:
    for step, (line, chunk) in enumerate(zip(stream, windows, strict=True), 1):
      row = json.loads(line)
      require(
        row["step"] == step and row["epoch"] == 1 and row["source_windows"] == chunk,
        f"{directory.name}: update {step} differs from its original sampling record",
      )
      context = 0
      for index, start, stop in chunk:
        require(
          0 <= index < len(sources), f"{directory.name}: unknown source index {index}"
        )
        source = sources[index]
        key = source["source_sha256"]
        require(
          key in selected
          and 0 <= start < stop <= source["decisions"]
          and start % config["bptt"] == 0
          and stop == min(start + config["bptt"], source["decisions"])
          and start >= last.get(key, 0),
          f"{directory.name}: invalid or repeated causal window {key}:{start}:{stop}",
        )
        seen[key] += stop - start
        last[key] = stop
        context += stop - start
      supervised = row["supervised"]
      require(
        context
        == supervised["decisions"]
        == supervised["directly_supervised_decisions"]
        + supervised["history_context_decisions"]
        and supervised["directly_supervised_decisions"] > 0,
        f"{directory.name}: invalid optimizer context at update {step}",
      )
      counts.update(supervised)
      gradients = row["gradient_norm_by_module"]
      updates = row["parameter_step_norm_by_module"]
      require(
        set(gradients) == set(updates) == set(MODULES)
        and all(
          isfinite(v) and v >= 0 for v in (*gradients.values(), *updates.values())
        )
        and all(gradients[name] == updates[name] == 0 for name in frozen)
        and row["learning_rate_by_module"] == config["learning_rate_by_module"]
        and isfinite(row["gradient_norm"])
        and isfinite(row["parameter_step_norm"]),
        f"{directory.name}: invalid module update or frozen gradient at step {step}",
      )
      clip_count += row["gradient_norm"] > config["training"]["gradient_clip"]
      for name in MODULES:
        peak_gradients[name] = max(peak_gradients[name], gradients[name])
        peak_updates[name] = max(peak_updates[name], updates[name])
      objectives = row.get("gradient_norm_by_objective_and_module")
      require(
        (objectives is not None) == bool(period and (step - 1) % period == 0),
        f"{directory.name}: missing objective gradient record at scheduled update {step}",
      )
      if objectives is not None:
        gradient_steps.append(step)
        for term, values in objectives.items():
          require(
            term in row["losses"]
            and set(values) == set(MODULES)
            and all(isfinite(v) and v >= 0 for v in values.values())
            and all(values[name] == 0 for name in frozen),
            f"{directory.name}: invalid gradient for {term} at update {step}",
          )
          peaks = objective_peaks.setdefault(term, dict.fromkeys(MODULES, 0.0))
          for name in MODULES:
            peaks[name] = max(peaks[name], values[name])
  require(
    dict(counts) == exposure["total"] and set(seen) == selected,
    f"{directory.name}: incomplete optimizer coverage or incorrect exposure totals",
  )
  require(
    exposure["sources"]
    == [
      {
        "source_sha256": source["source_sha256"],
        "unique_optimizer_context_decisions": seen[source["source_sha256"]],
        "total_optimizer_context_decisions": seen[source["source_sha256"]],
      }
      for source in sources
    ],
    f"{directory.name}: optimizer exposure differs from the source windows",
  )
  return {
    "log_sha256": digest(log),
    "scored_updates": len(windows),
    "gradient_clip_updates": clip_count,
    "peak_preclip_gradient_norm_by_module": dict(peak_gradients),
    "peak_parameter_step_norm_by_module": dict(peak_updates),
    "objective_gradient_audit_steps": gradient_steps,
    "peak_gradient_norm_by_objective_and_module": objective_peaks,
    "supervised_elements": dict(counts),
  }


def audit_response(path, exposure, config, step_count, sources):
  """Independently reconstruct the sampled and held-out derivative records."""
  with np.load(path, allow_pickle=False) as sample:
    picks = sample["response_rows"]
    offsets = sample["response_batch_offsets"]
    held = sample["response_held_rows"]
    episode_rows = sample["response_episode_rows"]
    (held_episode,) = [
      i
      for i, row in enumerate(sources)
      if row["source_sha256"] == config["held_source_sha256"]
    ]
    require(
      np.issubdtype(held.dtype, np.integer)
      and held.size > 0
      and np.array_equal(held, np.flatnonzero(episode_rows == held_episode))
      and len(offsets) == step_count + 1
      and offsets[0] == 0
      and offsets[-1] == len(picks)
      and np.all(np.diff(offsets) == config["batch_size_requested"])
      and picks.size > 0
      and picks.min() >= 0
      and picks.max() < len(episode_rows)
      and not np.any(episode_rows[picks] == held_episode),
      f"{path.parent.name}: mismatched or held-out Response draws",
    )
    visits = np.bincount(picks, minlength=len(episode_rows))
    require(
      np.array_equal(sample["response_scored_visits"], visits)
      and not np.any(sample["response_optimized_visits"])
      and not config["response_fitting_enabled"],
      f"{path.parent.name}: Response scoring does not match the protected Joint recipe",
    )
    schedule = hashlib.sha256(config["cache_manifest_sha256"].encode())
    for array in (
      offsets,
      sample["response_episode_rows"][picks],
      sample["response_cache_rows"][picks],
      sample["response_decision_ns"][picks],
    ):
      schedule.update(np.asarray(array, dtype="<i8").tobytes())
  checksum = schedule.hexdigest()
  require(
    checksum == exposure["paired_schedule"]["response_sampled_decisions_sha256"],
    f"{path.parent.name}: changed derivative draw order",
  )
  return {
    "scored_draws": int(visits.sum()),
    "unique_scored_labels": int(np.count_nonzero(visits)),
    "optimization_draws": 0,
    "held_draws": 0,
    "ordered_draws_sha256": checksum,
    "indices_file_sha256": digest(path),
  }


def audit_arm(directory, label, initial, initial_sha, fit, fit_sha):
  validation = read(directory / "validation_e1.json")
  require(len(validation) == 1, f"{label}: expected one completed screening epoch")
  report = validation[-1]
  name = report["checkpoint"]
  require(Path(name).name == name, f"{label}: invalid checkpoint name")
  checkpoint = directory / name
  require(
    digest(checkpoint) == report["checkpoint_sha256"], f"{label}: checkpoint changed"
  )
  state = torch.load(checkpoint, map_location="cpu", weights_only=True)
  config = state["expanded_config"]
  sources = config["train_sources"]
  require(
    state["stage"] == "joint_bc"
    and config["epochs"] == report["epoch"] == 1
    and state["step"] == report["step"]
    and config["bptt"] == 64
    and config["kinematic_bptt"] == 4
    and config["training"]["gradient_clip"] == 1.0
    and config["gradient_audit_period_updates"] > 0
    and config["initial_checkpoint_sha256"] == initial_sha
    and config["fit_plan_sha256"] == fit_sha
    and tuple(config["train_modules"]) == ARMS[label]
    and fit["full_train"] == [{key: row[key] for key in SOURCE_KEYS} for row in sources]
    and [row["source_sha256"] for row in config["optimizer_train_sources"]]
    == [
      row["source_sha256"]
      for row in sources
      if row["source_sha256"] in fit["optimizer_source_sha256"]
    ],
    f"{label}: protected budget, parent or source configuration differs",
  )
  weights = state["policy_state_dict"]
  frozen = [
    key
    for key in initial
    if not any(key.startswith(f"{module}.") for module in ARMS[label])
  ]
  require(
    weights.keys() == initial.keys()
    and all(torch.equal(weights[key], initial[key]) for key in frozen),
    f"{label}: changed frozen network tensor or normalization",
  )
  optimizer = state["optimizer_state_dict"]
  require(
    len(optimizer["param_groups"]) == len(ARMS[label])
    and all(
      isclose(group["lr"], config["learning_rate_by_module"][module])
      for module, group in zip(ARMS[label], optimizer["param_groups"], strict=True)
    )
    and bool(optimizer["state"]),
    f"{label}: actual AdamW groups differ from the frozen configuration",
  )
  exposure = read(directory / "training_exposure.json")
  indices = directory / "training_indices.json"
  windows = read(indices)
  indices_sha = digest(indices)
  source_window_sha = hashlib.sha256(
    json.dumps(
      [[item["pack_sha256"] for item in sources], windows], separators=(",", ":")
    ).encode()
  ).hexdigest()
  require(
    exposure == state["training_exposure"]
    and len(windows) == state["step"]
    and indices_sha == exposure["paired_schedule"]["primary_indices_file_sha256"]
    and source_window_sha
    == exposure["paired_schedule"]["primary_source_windows_sha256"],
    f"{label}: raw window file and checkpoint exposure disagree",
  )
  parameter_changes = {}
  for module in MODULES:
    keys = [key for key in initial if key.startswith(f"{module}.")]
    start = torch.stack([initial[key].norm() for key in keys]).norm().item()
    change = (
      torch.stack([(weights[key] - initial[key]).norm() for key in keys]).norm().item()
    )
    measured = exposure["parameters"][module]
    require(
      isclose(start, measured["initial_norm"], rel_tol=2e-5, abs_tol=1e-9)
      and isclose(change, measured["change_norm"], rel_tol=2e-5, abs_tol=1e-9),
      f"{label}: {module} parameter norm differs from the original checkpoint",
    )
    parameter_changes[module] = {
      "initial_norm": start,
      "change_norm": change,
      "relative_change": change / start,
    }
  log = audit_updates(directory, config, sources, windows, exposure)
  response = audit_response(
    directory / "response_training_indices.npz",
    exposure,
    config["control_response"],
    len(windows),
    sources,
  )
  return config, {
    "checkpoint": name,
    "checkpoint_sha256": report["checkpoint_sha256"],
    "train_modules": list(ARMS[label]),
    "primary_indices_sha256": indices_sha,
    "mask_exposure": exposure["total"],
    "parameter_changes": parameter_changes,
    "learning_rate_by_module": config["learning_rate_by_module"],
    "actual_optimizer_log": log,
    "response_scoring": response,
    "validation_e1": report,
  }


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--phase3", type=Path, required=True)
  parser.add_argument("--baseline", type=Path, required=True)
  parser.add_argument("--selection", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args()

  fit_path = args.phase3 / "fit-plan.json"
  fit = read(fit_path)
  fit_sha = digest(fit_path)
  initial_sha = digest(args.baseline)
  selection = read(args.selection)
  chosen = selection["selected"]
  sources = {row["source_sha256"]: row["decisions"] for row in fit["full_train"]}
  selected = set(fit["optimizer_source_sha256"])
  require(
    selection["scope"] == "independent frozen Validation E3"
    and chosen["completed"]
    == chosen["teacher_completed"]
    == len(chosen["e3"]["waveforms"])
    == 31
    and chosen["checkpoint"]["sha256"] == initial_sha
    and len(sources) == len(fit["full_train"]) == 975
    and len(selected) == len(fit["optimizer_source_sha256"])
    and set(sources) >= selected,
    "Expected the frozen modular E3 baseline and full-corpus protective fit plan",
  )
  total = sum(sources.values())
  selected_decisions = sum(sources[source] for source in selected)
  fraction = selected_decisions / total
  require(
    selected_decisions == fit["selected_ticks"]
    and isclose(fraction, fit["train_scope_fraction"])
    and 0.1 <= fraction <= 0.25,
    "The whole-recording Joint budget does not match its allowed scope",
  )
  initial = torch.load(args.baseline, map_location="cpu", weights_only=True)[
    "policy_state_dict"
  ]
  configs, scores = {}, {}
  for arm in ARMS:
    configs[arm], scores[arm] = audit_arm(
      args.phase3 / arm, arm, initial, initial_sha, fit, fit_sha
    )
  differences = {"train_modules", "learning_rate_by_module"}
  common = [
    {k: v for k, v in config.items() if k not in differences}
    for config in configs.values()
  ]
  require(
    all(config == common[0] for config in common), "Inherited Joint recipes differ"
  )
  require(
    len({score["primary_indices_sha256"] for score in scores.values()}) == 1
    and len(
      {score["response_scoring"]["ordered_draws_sha256"] for score in scores.values()}
    )
    == 1,
    "Actual primary or derivative sampling schedules differ",
  )
  require(
    all(
      score["mask_exposure"] == scores["j1"]["mask_exposure"]
      for score in scores.values()
    ),
    "Matched Joint arms consumed different supervised context",
  )
  result = {
    "modular_e3_checkpoint_sha256": initial_sha,
    "fit_plan_sha256": fit_sha,
    "train_scope_fraction": fraction,
    "selected_full_recording_decisions": selected_decisions,
    "paired_optimizer_context_decisions": scores["j1"]["mask_exposure"]["decisions"],
    "action_gradient_peaks_with_control_frozen": {
      arm: scores[arm]["actual_optimizer_log"][
        "peak_gradient_norm_by_objective_and_module"
      ].get("action")
      for arm in ("j2", "j3")
    },
    "runs": scores,
  }
  with args.out.open("x") as stream:
    json.dump(result, stream, indent=2, allow_nan=False)
    stream.write("\n")


if __name__ == "__main__":
  main()
