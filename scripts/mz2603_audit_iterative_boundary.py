"""Measure compatible training supervision near the learned IK position bounds."""

import argparse
from pathlib import Path

import numpy as np
from mz2603_collect import digest
from mz2603_corrected_e3 import read
from mz2603_prepare_corpus import write_json
from mz2603_prepare_corrected_d6 import check_file

from mjlab.tasks.mz2603_distillation.detachment import DetachmentRule
from mjlab.tasks.mz2603_distillation.unified.observation import JOINT_NAMES, SLICES, N

MARGIN_RAD = 0.030
COVERAGE_FIELDS = (
  "observations",
  "valid_ik_labels",
  "valid_action_labels",
  "valid_ik_targets_near_bound",
  "valid_ik_state_and_target_near_same_bound",
)


def summarize(q, action, ik, ik_target, bounds):
  near = np.abs(q[:, :, None] - bounds[None, :, :]) <= MARGIN_RAD
  target_near = (np.abs(ik_target[:, :, None] - bounds[None, :, :]) <= MARGIN_RAD) & ik[
    :, :, None
  ]
  return np.stack(
    [
      near.sum(axis=0),
      (near & ik[:, :, None]).sum(axis=0),
      (near & action[:, :, None]).sum(axis=0),
      target_near.sum(axis=0),
      (near & target_near).sum(axis=0),
    ]
  )


def name_axes(totals):
  return {
    joint: {
      kind: dict(zip(("lower", "upper"), totals[j, i].tolist(), strict=True))
      for j, kind in enumerate(COVERAGE_FIELDS)
    }
    for i, joint in enumerate(JOINT_NAMES)
  }


def audit(prepared, evidence, path):
  recipe = read(prepared / "recipe.json")
  manifest = read(check_file(Path(recipe["capture"]), recipe["capture_sha256"]))
  normal = read(
    check_file(Path(recipe["normalization"]), recipe["normalization_sha256"])
  )
  physical = DetachmentRule.from_config()
  bounds = np.column_stack(
    (
      np.maximum(normal["q_min"], physical.lower),
      np.minimum(normal["q_max"], physical.upper),
    )
  )
  sampling = read(evidence / "TRAINING_AUDIT.json")["sampling"]
  index = check_file(
    evidence / "actual_sampling_indexes.npz", sampling["actual_sampling_sha256"]
  )
  with np.load(index, allow_pickle=False) as visits:
    actual_dagger = visits["dagger_rows"]
    actual_bc = visits["bc_index"][:, 1:]

  def replay(key):
    source = check_file(
      prepared / "fixed-observation" / f"{key}.npy", recipe["dagger_files"][key]
    )
    return np.load(source, mmap_mode="r", allow_pickle=False)

  q = replay("observation")[:, SLICES["state_q"]][:, -N:]
  action, ik, ik_target = replay("action_mask"), replay("ik_mask"), replay("ik_q")
  offsets, valid = replay("episode_offsets"), replay("eligible")
  groups = np.array([row["capture_index"] for row in manifest["recordings"]])
  provenance = groups[np.searchsorted(offsets, np.arange(len(q)), side="right") - 1]
  dagger = {}
  for i, origin in enumerate(manifest["captures"]):
    available = np.flatnonzero((provenance == i) & valid)
    sampled = actual_dagger[provenance[actual_dagger] == i]
    dagger[str(i)] = {
      "collection_policy_sha256": origin["parent"]["sha256"],
      "available_ticks": len(available),
      "sampled_ticks": len(sampled),
      "available": name_axes(
        summarize(
          q[available], action[available], ik[available], ik_target[available], bounds
        )
      ),
      "sampled": name_axes(
        summarize(q[sampled], action[sampled], ik[sampled], ik_target[sampled], bounds)
      ),
    }
  bc_doc = read(check_file(Path(recipe["bc_manifest"]), recipe["bc_manifest_sha256"]))
  bc = np.zeros((len(COVERAGE_FIELDS), N, 2), dtype=np.int64)
  for i in set(actual_bc[:, 0]):
    root = Path(bc_doc["episodes"][i]["arrays"])
    ticks = actual_bc[actual_bc[:, 0] == i, 1]
    hashes = read(
      check_file(root / "index.json", bc_doc["episodes"][i]["array_index_sha256"])
    )["arrays"]
    values = [
      np.load(
        check_file(root / f"{key}.npy", hashes[key]), mmap_mode="r", allow_pickle=False
      )[ticks]
      for key in ("state_q", "action_mask", "ik_mask", "ik_q")
    ]
    bc += summarize(*values, bounds)
  write_json(
    path,
    {
      "scope": "Measured q and compatible IK target q in frozen Train visits",
      "margin_rad": MARGIN_RAD,
      "effective_ik_bounds_rad": dict(zip(JOINT_NAMES, bounds.tolist(), strict=True)),
      "actual_sampling_sha256": digest(index),
      "bc_sampled": name_axes(bc),
      "dagger_by_collection": dagger,
    },
  )


def main():
  cli = argparse.ArgumentParser(description=__doc__)
  for flag in ("prepared", "evidence", "out"):
    cli.add_argument(f"--{flag}", required=True, type=Path)
  args = cli.parse_args()
  audit(args.prepared, args.evidence, args.out)


if __name__ == "__main__":
  main()
