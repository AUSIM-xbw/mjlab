"""Verify the completed D6 updater log, realized sample rows, and weight lineage."""

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import yaml
from mz2603_audit_joint_dagger_runs import check, finite, read, stats
from mz2603_collect import digest
from mz2603_prepare_corpus import write_json
from mz2603_prepare_corrected_d6 import check_file
from mz2603_train_corrected_d6 import GROUP, weight_fingerprint

from mjlab.tasks.mz2603_distillation.unified.export import CONTRACT, load_policy
from mjlab.tasks.mz2603_distillation.unified.model import PARAMETER_COUNT
from mjlab.tasks.mz2603_distillation.unified.observation import JOINT_NAMES

STEPS = (64, 128, 192, 256)
MODULES = ("kinematic", "reference", "control")
INDEX_FIELDS = (
  "bc_index",
  "dagger_rows",
  "dagger_recording_id",
  "dagger_tick",
  "dagger_offsets",
)
LABEL_FIELDS = {
  "action": "action_mask",
  "ik": "ik_mask",
  "elbow": "elbow_mask",
  "ref_q": "reference_valid",
  "ref_v": "reference_valid",
  "validity": "validity_mask",
}


def verify_samples(prepared, run, recipe, exposure, log):
  sample = check_file(prepared / "sample-plan.npz", recipe["sample_plan_sha256"])
  actual = check_file(
    run / "actual_sampling_indexes.npz", exposure["actual_sampling_sha256"]
  )
  with np.load(sample, allow_pickle=False) as planned:
    draw = dict(planned)
  if len(log) < len(draw["bc_windows"]):
    stop = draw["dagger_offsets"][len(log)]
    for name in ("dagger_rows", "dagger_recording_id", "dagger_tick"):
      draw[name] = draw[name][:stop]
    draw["dagger_offsets"] = draw["dagger_offsets"][: len(log) + 1]
    draw["bc_index"] = draw["bc_index"][draw["bc_index"][:, 0] <= len(log)]
  with np.load(actual, allow_pickle=False) as observed:
    check(set(observed.files) == set(INDEX_FIELDS), "Unexpected realized index fields")
    for name in INDEX_FIELDS:
      np.testing.assert_array_equal(observed[name], draw[name], err_msg=name)
  base = prepared / "fixed-observation"

  def array(name):
    path = check_file(base / f"{name}.npy", recipe["dagger_files"][name])
    return np.load(path, allow_pickle=False, mmap_mode="r")

  masks = {name: array(name) for name in set(LABEL_FIELDS.values())}
  dagger = draw["dagger_rows"]
  check(
    len(np.unique(dagger)) == len(dagger) and bool(array("eligible")[dagger].all()),
    "Repeated or ineligible DAgger rows",
  )
  check(bool(array("student_owned")[dagger].all()), "Teacher-owned training row")
  capture = read(check_file(Path(recipe["capture"]), recipe["capture_sha256"]))
  entries = [row for row in capture["recordings"] if row["train_retained"]]
  offsets = array("episode_offsets")
  member = np.searchsorted(offsets, dagger, side="right") - 1
  ids = np.array([row["source"]["id"] for row in entries])
  np.testing.assert_array_equal(
    np.diff(offsets), [row["executed_ticks"] for row in entries]
  )
  np.testing.assert_array_equal(draw["dagger_recording_id"], ids[member])
  np.testing.assert_array_equal(draw["dagger_tick"], dagger - offsets[member])
  bc = read(check_file(Path(recipe["bc_manifest"]), recipe["bc_manifest_sha256"]))
  split = read(check_file(Path(bc["frozen"]), bc["frozen_sha256"]))
  train_hashes = {
    row["source_sha256"] for row in split["episodes"] if row["split"] == "train"
  }
  bc_indexes, seen = [], Counter()
  for i, row in enumerate(log):
    window, mask = draw["bc_windows"][i], draw["bc_mask"][i]
    start, end = draw["dagger_offsets"][i : i + 2]
    sampled, losses = row["sampled"], row["losses"]
    check(
      sampled["bc_windows"] == window.tolist()
      and sampled["bc_mask_packbits_hex"] == np.packbits(mask, axis=-1).tobytes().hex()
      and sampled["dagger_recording_tick"]
      == np.column_stack(
        (ids[member[start:end]], draw["dagger_tick"][start:end])
      ).tolist(),
      f"Realized row differs from the frozen draw on update {i + 1}",
    )
    lane, tick = np.where(mask)
    record, origin, length = window[lane].T
    for source in np.unique(record):
      item = bc["episodes"][source]
      check(
        item["kind"] == "bc" and item["source_sha256"] in train_hashes,
        f"BC source {source} is outside the Train split",
      )
    check(bool((tick < length).all()), f"BC mask extends outside window on {i + 1}")
    bc_indexes.append(
      np.column_stack((np.full(len(lane), i + 1), record, origin + tick))
    )
    check(
      losses["bc_samples"] == len(lane) and losses["dagger_samples"] == end - start,
      f"Effective samples differ on update {i + 1}",
    )
    for loss, name in LABEL_FIELDS.items():
      count = int(masks[name][dagger[start:end]].sum())
      check(
        losses["dagger_valid"][loss] == count,
        f"DAgger {loss} mask counts differ on update {i + 1}",
      )
      seen[loss] += count
  bc_index = np.concatenate(bc_indexes)
  np.testing.assert_array_equal(bc_index, draw["bc_index"])
  check(
    len(bc_index) == exposure["bc_samples"]
    and len(dagger) == exposure["dagger_samples"]
    and len(np.unique(bc_index[:, 1:], axis=0))
    == exposure["planned_bc_unique_recording_ticks"]
    and len(dagger) == exposure["planned_dagger_unique_recording_ticks"]
    and all(seen[name] == 0 for name in ("ref_q", "ref_v", "validity")),
    "Training exposure or disabled masks differ",
  )
  return {
    "actual_sampling_sha256": digest(actual),
    "sample_plan_sha256": digest(sample),
    "verified_update_rows": len(log),
    "bc_presentations": len(bc_index),
    "dagger_presentations": len(dagger),
    "dagger_fraction": len(dagger) / (len(dagger) + len(bc_index)),
    "bc_sources": len(np.unique(bc_index[:, 1])),
    "dagger_sources": len(np.unique(ids[member])),
    "dagger_supervised_axes_or_nodes": seen,
  }


def norm(values):
  return math.sqrt(sum(value * value for value in values))


def verify_gradients(rows, settings):
  clipped = 0
  for row in rows:
    update, values = row["update"], row["gradient"]
    pre, post = (
      row[f"global_gradient_norm_{suffix}_clip"] for suffix in ("before", "after")
    )
    clip = settings["gradient_clip"]
    check(
      row["learning_rates"] == settings["learning_rates"]
      and set(values) == set(MODULES)
      and math.isclose(
        pre,
        norm(x["combined_before_global_clip"] for x in values.values()),
        abs_tol=2e-6,
      )
      and math.isclose(
        post, norm(x["after_global_clip"] for x in values.values()), abs_tol=2e-6
      )
      and post <= clip + 2e-6,
      f"Unexpected global clipping or learning rate on update {update}",
    )
    clipped += pre > clip
    scale = min(1.0, clip / (pre + 1e-6))
    for module, item in values.items():
      bc = item["bc_norm"]
      d = item["weighted_dagger_before_cap_norm"]
      bound = (
        settings["dagger_module_gradient_cap"] * bc
        if bc > settings["bc_gradient_zero_floor"]
        else 0.0
      )
      wanted = min(1.0, bound / d) if d else 0.0
      check(
        math.isclose(item["dagger_max_allowed_norm"], bound, abs_tol=1e-9)
        and math.isclose(item["dagger_scale"], wanted, abs_tol=1e-8)
        and math.isclose(
          item["weighted_dagger_after_cap_norm"], d * wanted, abs_tol=2e-7
        )
        and math.isclose(
          item["after_global_clip"],
          item["combined_before_global_clip"] * scale,
          abs_tol=2e-6,
        )
        and math.isclose(
          item["ik_limit_weighted_norm"],
          item["ik_limit_raw_norm"] * settings["ik_limit_weight"],
          abs_tol=1e-8,
        )
        and item["actual_parameter_update_norm"] > 0,
        f"Invalid source protection for {module} on update {update}",
      )
  result = {}
  for module in MODULES:
    group = [row["gradient"][module] for row in rows]
    ratios = [
      x["weighted_dagger_after_cap_norm"] / x["bc_norm"]
      for x in group
      if x["bc_norm"] > settings["bc_gradient_zero_floor"]
    ]
    result[module] = {
      "dagger_to_bc_norm_ratio_after_cap": stats(ratios),
      "dagger_cap_activated_updates": sum(
        x["dagger_scale"] < 1 and x["weighted_dagger_before_cap_norm"] > 0
        for x in group
      ),
      "ik_limit_weighted_norm": stats([x["ik_limit_weighted_norm"] for x in group]),
      "actual_parameter_update_norm": stats(
        [x["actual_parameter_update_norm"] for x in group]
      ),
      "negative_bc_dagger_cosines": sum(
        x["bc_dagger_cosine"] is not None and x["bc_dagger_cosine"] < 0 for x in group
      ),
    }
  return result | {"globally_clipped_updates": clipped}


def verify_weights(run, recipe, result, log, payload, *, preflight=None):
  settings = recipe["settings"]
  group_name = settings["group"]
  milestones = list(
    range(settings["checkpoint_period"], len(log) + 1, settings["checkpoint_period"])
  )
  check(
    [item["step"] for item in result["checkpoints"]] == milestones
    and read(run / "latest.json") == result["checkpoints"][-1],
    "Checkpoint milestones or final pointer differ",
  )
  start = recipe["checkpoint"]
  approved = load_policy(
    check_file(Path(start["path"]), start["sha256"]), test_only=False
  )
  check(
    weight_fingerprint(approved)
    == read(
      check_file(
        preflight
        or Path(recipe["parent_selection"]).parent / "prepared/GRADIENT_PREFLIGHT.json",
        recipe["gradient_preflight_sha256"],
      )
    )["parent_parameter_fingerprint_before_and_after"],
    "Parent tensors do not match the pre-training audit",
  )
  param = dict(approved.named_parameters())
  check(
    sum(p.numel() for p in param.values()) == PARAMETER_COUNT, "Architecture changed"
  )
  parent = approved.state_dict()
  previous = parent
  previous_step = 0
  evidence = {}
  lengths = np.cumsum([len(line) for line in payload.splitlines(keepends=True)])
  for item in result["checkpoints"]:
    path = check_file(run / item["path"], item["sha256"])
    step = item["step"]
    checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    state = checkpoint["policy_state_dict"]
    length = int(lengths[step - 1])
    check(
      checkpoint["step"] == step
      and checkpoint["group"] == group_name
      and checkpoint["policy_contract"] == CONTRACT
      and tuple(checkpoint["joint_names"]) == JOINT_NAMES
      and checkpoint["test_only"] is False
      and checkpoint["recipe_sha256"] == result["recipe_sha256"]
      and checkpoint["expanded_config"] == recipe
      and checkpoint["published_checkpoints"]
      == result["checkpoints"][: milestones.index(step)]
      and checkpoint["log_length"] == length
      and checkpoint["log_sha256"] == hashlib.sha256(payload[:length]).hexdigest()
      and checkpoint["training_exposure"]
      == {
        name: sum(row["losses"][name] for row in log[:step])
        for name in ("bc_samples", "dagger_samples")
      }
      and state.keys() == parent.keys(),
      f"Provenance, log prefix, or exposures differ at {step}",
    )
    for name, initial in parent.items():
      actual = state[name]
      check(
        actual.shape == initial.shape
        and actual.dtype == initial.dtype
        and bool(torch.isfinite(actual).all())
        and (name in param or torch.equal(actual, initial)),
        f"Unexpected tensor or changed frozen buffer {name} at {step}",
      )
    optimizer = checkpoint["optimizer_state_dict"]
    adam_groups = {row["name"]: row for row in optimizer["param_groups"]}
    check(set(adam_groups) == set(MODULES), f"AdamW groups differ at {step}")
    opt_ids = []
    shifts = {}
    for name, group in adam_groups.items():
      names = [key for key in param if key.startswith(name + ".")]
      check(
        group["lr"] == recipe["settings"]["learning_rates"][name]
        and group["weight_decay"] == recipe["settings"]["weight_decay"],
        f"Unexpected AdamW settings for {name} at {step}",
      )
      for key, index in zip(names, group["params"], strict=True):
        opt_ids.append(index)
        slot = optimizer["state"][index]
        check(
          int(slot["step"].item()) == step
          and all(
            slot[term].shape == state[key].shape
            and bool(torch.isfinite(slot[term]).all())
            for term in ("exp_avg", "exp_avg_sq")
          )
          and bool((slot["exp_avg_sq"] >= 0).all()),
          f"Invalid AdamW tensor for {key} at {step}",
        )
      shift, increment = [
        math.sqrt(
          sum(float((state[key].double() - base[key]).square().sum()) for key in names)
        )
        for base in (parent, previous)
      ]
      budget = sum(
        row["gradient"][name]["actual_parameter_update_norm"]
        for row in log[previous_step:step]
      )
      check(
        0 < increment <= budget + 1e-6, f"Weight motion disagrees with log at {step}"
      )
      shifts[name] = {"l2_from_parent": shift, "l2_from_previous": increment}
    check(
      len(opt_ids) == len(set(opt_ids)) == len(param)
      and set(opt_ids) == optimizer["state"].keys(),
      f"Missing or repeated optimizer state at {step}",
    )
    history = checkpoint["causal_history"]
    check(
      history["last_source_ns"].shape == history["last_arrival_ns"].shape
      and all(bool(torch.isfinite(value).all()) for value in history["state"].values()),
      f"Invalid saved causal history at {step}",
    )
    name = "D6" if group_name == GROUP else group_name
    evidence[f"{name}-{step:06d}"] = item | {
      "path": str(path.resolve()),
      "bytes": path.stat().st_size,
      "frozen_buffers_verified": sorted(set(parent) - set(param)),
      "adamw_parameter_tensors": len(opt_ids),
      "parameter_changes": shifts,
    }
    previous, previous_step = state, step
  return evidence


def audit(prepared, run):
  recipe_path = prepared / "recipe.json"
  recipe = read(recipe_path)
  result = read(run / "result.json")
  settings = recipe["settings"]
  exposure = read(run / "training_exposure.json")
  plan = read(prepared / "PLANNED_EXPOSURE.json")
  payload = (run / "training_metrics.jsonl").read_bytes()
  log = [json.loads(row) for row in payload.splitlines()]
  objectives = yaml.safe_load((run / "objectives.yaml").read_bytes())
  check(
    result["group"] == settings["group"] == GROUP
    and result["status"] == "complete"
    and result["updates"] == settings["updates"] == STEPS[-1]
    and [row["update"] for row in log] == list(range(1, STEPS[-1] + 1))
    and finite(log)
    and result["training_metrics_sha256"] == hashlib.sha256(payload).hexdigest()
    and result["initial_checkpoint_sha256"] == recipe["checkpoint"]["sha256"]
    and result["recipe_sha256"] == digest(recipe_path) == digest(run / "recipe.json")
    and yaml.safe_load((run / "config.yaml").read_bytes()) == settings
    and objectives
    == {
      "bc_and_dagger_base_weights": settings["base_weights"],
      "ik_limit_weight": settings["ik_limit_weight"],
      "ik_limit_scale_rad": settings["ik_limit_scale_rad"],
      "dagger_reference_and_validity_masks": "disabled",
    }
    and all(exposure[key] == value for key, value in plan.items())
    and read(run / "mixture.json")
    == plan
    | {
      "recipe_sha256": result["recipe_sha256"],
      "dagger_module_gradient_cap": settings["dagger_module_gradient_cap"],
    },
    "Incomplete/nonfinite log, altered lineage, or different effective configuration",
  )
  return {
    "group": GROUP,
    "verified_updates": len(log),
    "parent_sha256": result["initial_checkpoint_sha256"],
    "recipe_sha256": result["recipe_sha256"],
    "training_metrics_sha256": result["training_metrics_sha256"],
    "sampling": verify_samples(prepared, run, recipe, exposure, log),
    "gradient": verify_gradients(log, settings),
    "checkpoints": verify_weights(run, recipe, result, log, payload),
  }


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  for flag in ("prepared", "run", "out"):
    parser.add_argument(f"--{flag}", type=Path, required=True)
  args = parser.parse_args()
  result = audit(args.prepared, args.run)
  write_json(args.out, result)
  print(
    f"Verified {result['verified_updates']} updates and {len(result['checkpoints'])} checkpoints."
  )


if __name__ == "__main__":
  main()
