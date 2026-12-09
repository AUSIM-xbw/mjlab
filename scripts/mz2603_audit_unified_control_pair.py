"""Verify the real optimizer inputs of a matched Unified Control comparison."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from mz2603_collect import digest
from mz2603_compare_unified_eval import require

ACTION_FIELDS = ("rows", "batch_offsets", "episode_offsets", "visits")
RESPONSE_FIELDS = (
  "response_episode_rows",
  "response_cache_rows",
  "response_data_rows",
  "response_held_rows",
)


def load_completed_arm(directory):
  result = json.loads((directory / "result.json").read_text())
  history = json.loads((directory / "validation.json").read_text())
  validated = history[-1]
  name = validated["checkpoint"]
  require(
    result["stage"] == "control"
    and Path(name).name == name
    and result["selected_pretraining_checkpoint"]
    in {row.get("checkpoint") for row in history},
    f"Expected a completed Control run at {directory}",
  )
  checkpoint = directory / name
  checksum = digest(checkpoint)
  state = torch.load(checkpoint, map_location="cpu", weights_only=True)
  require(
    state["step"] == validated["step"] == result["updates"]
    and validated["checkpoint"] == name
    and validated["checkpoint_sha256"] == checksum
    and state["stage"] == "control"
    and bool(state["optimizer_state_dict"]["state"]),
    f"The audit weight must be the scored final update at {directory}",
  )
  exposure = json.loads((directory / "training_exposure.json").read_text())
  require(exposure == state["training_exposure"], "Checkpoint exposure differs")
  logs = directory / "training_metrics.jsonl"
  with logs.open() as stream:
    require(
      sum(1 for _ in stream) == state["step"],
      f"Incomplete update log at {directory}",
    )
  return state, {
    "checkpoint": name,
    "checkpoint_sha256": checksum,
    "updates": state["step"],
    "training_metrics_sha256": digest(logs),
    "training_exposure_sha256": digest(directory / "training_exposure.json"),
    "training_indices_sha256": digest(directory / "training_indices.npz"),
    "response_indices_sha256": digest(directory / "response_training_indices.npz"),
    "validation_sha256": digest(directory / "validation.json"),
    "held_response": validated["held_response"],
  }


def compare_pair(action, response, initial):
  action_state, action_proof = load_completed_arm(action)
  response_state, response_proof = load_completed_arm(response)
  left = action_state["expanded_config"]
  right = response_state["expanded_config"]
  left_response = left["control_response"]
  right_response = right["control_response"]
  require(
    {
      key: value
      for key, value in left.items()
      if key != "control_response" and key != "effective_loss_weights"
    }
    == {
      key: value
      for key, value in right.items()
      if key != "control_response" and key != "effective_loss_weights"
    }
    and {
      key: value
      for key, value in left["effective_loss_weights"].items()
      if key not in ("response_q", "response_v")
    }
    == {
      key: value
      for key, value in right["effective_loss_weights"].items()
      if key not in ("response_q", "response_v")
    },
    "Paired budgets, sources or base losses differ",
  )
  held = left_response["held_source_sha256"]
  cache_sha = left_response["cache_manifest_sha256"]
  initial_sha = digest(initial)
  require(
    not left_response["response_fitting_enabled"]
    and right_response["response_fitting_enabled"]
    and left_response["batch_size_requested"] == right_response["batch_size_requested"]
    and left_response["held_source_scope"] == right_response["held_source_scope"]
    and held == right_response["held_source_sha256"]
    and cache_sha == right_response["cache_manifest_sha256"]
    and left_response["cache_files"] == right_response["cache_files"]
    and digest(Path(left_response["cache_manifest"])) == cache_sha
    and left["initial_checkpoint_sha256"] == initial_sha
    and action_state["split"] == response_state["split"]
    and action_state["source_hashes"] == response_state["source_hashes"]
    and action_state["step"] == response_state["step"],
    "Control lineage, held source or verified Response evidence differs",
  )
  (held_index,) = [
    i
    for i, row in enumerate(action_state["split"]["train"])
    if row["source_sha256"] == held
  ]
  parent = torch.load(initial, map_location="cpu", weights_only=True)[
    "policy_state_dict"
  ]
  for state in (action_state, response_state):
    weights = state["policy_state_dict"]
    require(
      weights.keys() == parent.keys()
      and all(
        torch.equal(weights[name], value)
        for name, value in parent.items()
        if not name.startswith("control.")
      )
      and any(
        not torch.equal(weights[name], value)
        for name, value in parent.items()
        if name.startswith("control.")
      ),
      "An arm modified frozen upstream state or failed to update Control",
    )

  with (
    np.load(action / "training_indices.npz", allow_pickle=False) as a_idx,
    np.load(response / "training_indices.npz", allow_pickle=False) as r_idx,
    np.load(action / "response_training_indices.npz", allow_pickle=False) as a_probe,
    np.load(response / "response_training_indices.npz", allow_pickle=False) as r_probe,
  ):
    for field in ACTION_FIELDS:
      require(np.array_equal(a_idx[field], r_idx[field]), f"Action {field} differ")
    for field in RESPONSE_FIELDS:
      require(
        np.array_equal(a_probe[field], r_probe[field]), f"Response {field} differ"
      )
    rows, visits = a_idx["rows"], a_idx["visits"]
    offsets = a_idx["batch_offsets"]
    low, high = a_idx["episode_offsets"][held_index : held_index + 2]
    held_action_visits = int(visits[low:high].sum())
    keep_held = (
      left_response["held_source_scope"]
      == "excluded_from_response_optimizer_samples_only"
    )
    require(
      len(offsets) == action_state["step"] + 1
      and offsets[-1] == len(rows)
      and np.array_equal(np.bincount(rows, minlength=len(visits)), visits)
      and (held_action_visits > 0 if keep_held else held_action_visits == 0),
      "Action exposure disagrees with update rows or the configured holdout scope",
    )
    probe_rows = r_probe["response_rows"]
    probe_visits = r_probe["response_visits"]
    require(
      not a_probe["response_rows"].size
      and not a_probe["response_visits"].any()
      and probe_rows.size > 0
      and np.array_equal(
        np.bincount(probe_rows, minlength=len(probe_visits)), probe_visits
      )
      and np.all(probe_visits[r_probe["response_held_rows"]] == 0),
      "Response exposure disagrees with update rows or includes the held source",
    )
    for state in (action_state, response_state):
      require(
        state["training_exposure"]["total_optimized_decisions"] == len(rows)
        and state["training_exposure"]["unique_optimized_decisions"]
        == np.count_nonzero(visits),
        "Recorded action exposure differs from the optimizer indices",
      )
    return {
      "parent_sha256": initial_sha,
      "response_cache_manifest_sha256": cache_sha,
      "held_source_sha256": held,
      "held_source_action_visits": held_action_visits,
      "identical_action_index_fields": ACTION_FIELDS,
      "unique_action_rows_per_arm": int(np.count_nonzero(visits)),
      "total_action_rows_per_arm": len(rows),
      "response_label_visits": int(probe_rows.size),
      "unique_response_labels": int(np.count_nonzero(probe_visits)),
      "held_optimizer_visits": 0,
      "non_control_tensors_unchanged": True,
      "action_only": action_proof,
      "response": response_proof,
    }


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--action-only", required=True, type=Path)
  parser.add_argument("--response", required=True, type=Path)
  parser.add_argument("--initial-checkpoint", required=True, type=Path)
  parser.add_argument("--out", required=True, type=Path)
  args = parser.parse_args()
  proof = compare_pair(args.action_only, args.response, args.initial_checkpoint)
  with args.out.open("x") as stream:
    json.dump(proof, stream, indent=2, allow_nan=False)
    stream.write("\n")


if __name__ == "__main__":
  main()
