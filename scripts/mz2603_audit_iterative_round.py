"""Verify the exact optimizer, causal sample and weight prefix at an E3 gate."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import yaml
from mz2603_audit_corrected_d6_run import (
  verify_gradients,
  verify_samples,
  verify_weights,
)
from mz2603_audit_joint_dagger_runs import finite
from mz2603_collect import digest
from mz2603_corrected_e3 import read
from mz2603_prepare_corpus import write_json
from mz2603_prepare_corrected_d6 import check_file


def realized_prefix(log, draw):
  bc, labels = [], []
  for row in log:
    index = row["update"] - 1
    recorded = row["sampled"]
    windows = np.asarray(recorded["bc_windows"])
    mask = np.unpackbits(
      np.frombuffer(bytes.fromhex(recorded["bc_mask_packbits_hex"]), dtype=np.uint8)
    ).reshape(draw["bc_mask"][index].shape)
    lane, tick = np.where(mask)
    bc.append(
      np.column_stack(
        (np.full(len(lane), row["update"]), windows[lane, 0], windows[lane, 1] + tick)
      )
    )
    labels.extend(recorded["dagger_recording_tick"])
  dagger = np.asarray(labels, dtype=np.int64)
  stop = draw["dagger_offsets"][len(log)]
  np.testing.assert_array_equal(
    dagger,
    np.column_stack((draw["dagger_recording_id"][:stop], draw["dagger_tick"][:stop])),
  )
  return {
    "bc_index": np.concatenate(bc).astype(np.int32),
    "dagger_rows": draw["dagger_rows"][:stop],
    "dagger_recording_id": dagger[:, 0],
    "dagger_tick": dagger[:, 1],
    "dagger_offsets": draw["dagger_offsets"][: len(log) + 1],
  }


def audit_stage(prepared, run, out, updates):
  recipe_path = prepared / "recipe.json"
  recipe = read(recipe_path)
  settings = recipe["settings"]
  recipe_sha = digest(recipe_path)
  actual_cfg = yaml.safe_load((run / "config.yaml").read_bytes())
  actual_objectives = yaml.safe_load((run / "objectives.yaml").read_bytes())
  payload = (run / "training_metrics.jsonl").read_bytes()
  log = [json.loads(line) for line in payload.splitlines()]
  if (
    [row["update"] for row in log] != list(range(1, updates + 1))
    or not finite(log)
    or digest(run / "recipe.json") != recipe_sha
    or settings != actual_cfg
    or actual_objectives
    != {
      "bc_and_dagger_base_weights": settings["base_weights"],
      "ik_limit_weight": settings["ik_limit_weight"],
      "ik_limit_scale_rad": settings["ik_limit_scale_rad"],
      "dagger_reference_and_validity_masks": "disabled",
    }
  ):
    raise ValueError(
      "Optimizer prefix, effective settings or objective provenance differs"
    )
  pointer = read(run / "latest.json")
  if pointer["step"] != updates or updates % settings["checkpoint_period"]:
    raise ValueError("Run is not parked on the requested checkpoint milestone")
  checkpoint = torch.load(
    check_file(run / pointer["path"], pointer["sha256"]),
    map_location="cpu",
    weights_only=True,
    mmap=True,
  )
  final = {
    "group": settings["group"],
    "updates": updates,
    "recipe_sha256": recipe_sha,
    "checkpoints": checkpoint["published_checkpoints"] + [pointer],
    "training_metrics_sha256": hashlib.sha256(payload).hexdigest(),
    "initial_checkpoint_sha256": recipe["checkpoint"]["sha256"],
    "status": "complete",
  }
  if updates == settings["updates"] and read(run / "result.json") != final:
    raise ValueError("Final optimizer result differs from the audited prefix")
  with np.load(
    check_file(prepared / "sample-plan.npz", recipe["sample_plan_sha256"]),
    allow_pickle=False,
  ) as file:
    draw = dict(file)
  index = realized_prefix(log, draw)
  if updates == settings["updates"]:
    with np.load(run / "actual_sampling_indexes.npz", allow_pickle=False) as recorded:
      for key, values in index.items():
        np.testing.assert_array_equal(values, recorded[key])
  gradients = verify_gradients(log, settings)
  cuda_timing = {}
  for field in ("cuda_training_stream_ms", "cuda_adamw_stream_ms"):
    recorded = [row[field] for row in log if field in row]
    if recorded and (len(recorded) != updates or min(recorded) < 0):
      raise ValueError(f"Invalid CUDA timing coverage for {field}")
    cuda_timing[field] = sum(recorded) if recorded else None
  checkpoints = verify_weights(
    run, recipe, final, log, payload, preflight=prepared / "GRADIENT_PREFLIGHT.json"
  )
  out.mkdir(parents=True, exist_ok=False)
  samples = out / "actual_sampling_indexes.npz"
  np.savez_compressed(samples, **index)
  manifest = read(check_file(Path(recipe["capture"]), recipe["capture_sha256"]))
  offsets = np.load(
    prepared / "fixed-observation/episode_offsets.npy", allow_pickle=False
  )
  members = np.searchsorted(offsets, index["dagger_rows"], side="right") - 1
  actual_bc = index["bc_index"]
  actual_dagger = index["dagger_rows"]
  bc_unique = len(np.unique(actual_bc[:, 1:], axis=0))
  visits = Counter(map(int, members))
  source_counts = Counter()
  for i, draws in visits.items():
    pop = manifest["recordings"][i]
    source_counts[pop["capture_index"]] += draws
  bc_index = read(check_file(Path(recipe["bc_manifest"]), recipe["bc_manifest_sha256"]))
  frozen_sources = read(check_file(Path(bc_index["frozen"]), bc_index["frozen_sha256"]))
  train = {
    entry["source_sha256"]: entry
    for entry in frozen_sources["episodes"]
    if entry["split"] == "train"
  }
  bc_recordings = []
  for i, count in sorted(Counter(map(int, actual_bc[:, 1])).items()):
    replay = bc_index["episodes"][i]
    source = train[replay["source_sha256"]]
    unique = len(np.unique(actual_bc[actual_bc[:, 1] == i, 2]))
    bc_recordings.append(
      {
        "array_index": i,
        "id": source["id"],
        "source": source["source"],
        "source_sha256": replay["source_sha256"],
        "pack_sha256": replay["pack_sha256"],
        "samples": count,
        "unique_ticks": unique,
        "repeats": count - unique,
      }
    )
  mask_counts = {}
  for field in ("ik_mask", "action_mask"):
    mask_path = check_file(
      prepared / "fixed-observation" / f"{field}.npy", recipe["dagger_files"][field]
    )
    mask = np.load(mask_path, mmap_mode="r", allow_pickle=False)
    mask_counts[field] = mask[actual_dagger].sum(axis=0).tolist()
  exposure = {
    "bc_samples": len(actual_bc),
    "dagger_samples": len(actual_dagger),
    "planned_bc_unique_recording_ticks": bc_unique,
    "planned_dagger_unique_recording_ticks": len(np.unique(actual_dagger)),
    "bc_repeats": len(actual_bc) - bc_unique,
    "dagger_repeats": len(actual_dagger) - len(np.unique(actual_dagger)),
    "actual_sampling_sha256": digest(samples),
    "dagger_presentations_by_capture": dict(source_counts),
    "dagger_recordings": [
      {
        "id": manifest["recordings"][i]["source"]["id"],
        "source_sha256": manifest["recordings"][i]["source"]["source_sha256"],
        "collector_sha256": manifest["recordings"][i]["collection_policy"]["sha256"],
        "samples": visits[i],
      }
      for i in sorted(visits)
    ],
    "bc_array_indexes": sorted(set(map(int, actual_bc[:, 1]))),
    "bc_recordings": bc_recordings,
    "dagger_valid_labels_by_joint": mask_counts,
  }
  coverage = verify_samples(prepared, out, recipe, exposure, log)
  write_json(out / "training_exposure.json", exposure | coverage)
  result = {
    **final,
    "planned_updates": settings["updates"],
    "checkpoints": checkpoints,
    "sampling": exposure | coverage,
    "gradient": gradients,
    "optimization_wall_seconds": sum(row["wall_s"] for row in log),
    "cuda_timing": cuda_timing,
  }
  write_json(out / "TRAINING_AUDIT.json", result)
  print(f"Verified {updates} updates for {settings['group']}", flush=True)
  return result


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  for name in ("prepared", "run", "out"):
    parser.add_argument(f"--{name}", type=Path, required=True)
  parser.add_argument("--updates", type=int, required=True)
  args = parser.parse_args()
  audit_stage(args.prepared, args.run, args.out, args.updates)


if __name__ == "__main__":
  main()
