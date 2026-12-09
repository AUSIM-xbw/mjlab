"""Audit executed Teacher labels at the planned Joint rollout chunk starts."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import yaml

from mjlab.tasks.mz2603_distillation.unified.observation import TICKS_NS
from mjlab.tasks.mz2603_distillation.unified.rollout_objectives import (
  COMMAND_DELAY_NS,
  ROLLOUT_HORIZONS,
  TeacherRolloutLabels,
  sha256,
)
from mjlab.tasks.mz2603_distillation.unified.storage import load_mapped_episode


def episode_coverage(episode, labels, width):
  arrays = episode.arrays
  # The training batch shifts each relative decision by its recording origin.
  now = arrays["decision_ns"] + int(arrays["target_origin_ns"].item())
  starts = np.arange(0, len(episode), width)
  action = arrays["action_mask"]
  clean = labels["genuinely_executed_teacher"] & action.all(-1)
  links = labels["teacher_receipt_link"]
  counts = {}
  for horizon in ROLLOUT_HORIZONS:
    whole = starts[starts + horizon <= len(episode)]
    window = whole[:, None] + np.arange(horizon)
    counts[f"rollout_windows_{horizon}"] = int(
      np.count_nonzero(clean[window].all(1) & links[window[:, 1:]].all(1))
    )
  delay_clock = labels["delay_target_source_ns"] == now + TICKS_NS - COMMAND_DELAY_NS
  delay = labels["delay_target_valid"] & (clean & delay_clock)[:, None]
  counts.update(
    command_fk_receipts=int(clean.sum()), delay_aware_hands=int(delay.sum())
  )
  direct = (
    action.any(-1)
    | arrays["ik_mask"].any(-1)
    | arrays["elbow_mask"].any(-1)
    | arrays["reference_supervise"]
  )
  return counts, np.logical_or.reduceat(direct, starts)


def audit(config_path, sealed_path, storage, output):
  config = yaml.safe_load(config_path.read_text())
  manifest = json.loads(sealed_path.read_text())
  teacher = TeacherRolloutLabels(sealed_path)
  accepted = [row for row in manifest["episodes"] if row["status"] == "accepted"]
  sources = config["train_sources"]
  held = config["control_response"]["held_source_sha256"]
  selected = [
    index for index, row in enumerate(sources) if row["source_sha256"] != held
  ]
  if (
    manifest.get("finalized") is not True
    or manifest.get("frozen_split") != "train"
    or config["epochs"] != 1
    or config["bptt"] < max(ROLLOUT_HORIZONS)
    or len(selected) != len(accepted) - 1
    or [sources[index] for index in selected] != config["optimizer_train_sources"]
  ):
    raise ValueError("Expected one full epoch with its frozen Train response holdout")
  totals = Counter()
  optimizer_ticks = 0
  active_chunks = []
  per_episode = []
  for row, source in zip(accepted, sources, strict=True):
    path = (sealed_path.parent / row["path"]).resolve()
    if (
      row["split"] != "train"
      or source["source_sha256"] != row["source_sha256"]
      or source["pack_sha256"] != row["sha256"]
      or Path(source["pack"]).resolve() != path
    ):
      raise ValueError(f"Train source order or membership differs at {path}")
    episode = load_mapped_episode(path, storage, expected_sha256=row["sha256"])
    if (
      episode.source_sha256 != row["source_sha256"]
      or episode.split != "train"
      or len(episode) != source["decisions"]
    ):
      raise ValueError(f"Unexpected verified Train pack contents at {path}")
    counts, direct = episode_coverage(
      episode, teacher.for_episode(episode), config["bptt"]
    )
    reserved = episode.source_sha256 == held
    if not reserved:
      totals.update(counts)
      optimizer_ticks += len(episode)
    per_episode.append(
      {
        "id": row["id"],
        "source_sha256": episode.source_sha256,
        "pack_sha256": episode.pack_sha256,
        "prepared_input_sha256": row["input_sha256"],
        "teacher_decisions": len(episode),
        "response_holdout": reserved,
        "eligible_teacher_labels": counts,
      }
    )
    active_chunks.append(direct)

  order = np.random.default_rng(config["training"]["seed"]).permutation(selected)
  width = config["episode_batch"]
  steps = 0
  for start in range(0, len(order), width):
    masks = [active_chunks[index] for index in order[start : start + width]]
    union = np.zeros(max(map(len, masks)), dtype=bool)
    for mask in masks:
      union[: len(mask)] |= mask
    steps += int(union.sum())
  proof = {
    "scope": "Expected coverage from executed Teacher labels for a full rollout epoch. Actual optimizer visits come from the training log.",
    "sealed_train_manifest_sha256": teacher.manifest_sha256,
    "joint_recipe_sha256": sha256(config_path),
    "bptt_ticks": config["bptt"],
    "episode_batch": width,
    "optimizer_source_count": len(selected),
    "expected_optimizer_steps": steps,
    "optimizer_source_teacher_decisions": optimizer_ticks,
    "eligible_teacher_labels_excluding_holdout": dict(totals),
    "per_episode": per_episode,
  }
  with output.open("x") as stream:
    json.dump(proof, stream, indent=2, allow_nan=False)
    stream.write("\n")


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--joint-config", type=Path, required=True)
  parser.add_argument("--sealed-train", type=Path, required=True)
  parser.add_argument("--storage-root", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args()
  audit(args.joint_config, args.sealed_train, args.storage_root, args.out)


if __name__ == "__main__":
  main()
