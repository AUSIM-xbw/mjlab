"""Replay frozen upstream modules to prepare same-state C2 references."""

import argparse
import json
from pathlib import Path

import torch
from mz2603_stream_unified_history import streamed_history
from mz2603_teacher_acceptance import CONFIG
from mz2603_train_unified_policy import load_split, sha256, write_json

from mjlab.tasks.mz2603_distillation.unified.arm_angle import MeasuredArmAngles
from mjlab.tasks.mz2603_distillation.unified.export import load_policy


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--train", type=Path, nargs="+", required=True)
  parser.add_argument("--validation", type=Path, nargs="+", required=True)
  parser.add_argument("--checkpoint", type=Path, required=True)
  parser.add_argument("--arm-angle-library", type=Path, required=True)
  parser.add_argument("--storage-root", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--episode-batch", default=192, type=int)
  parser.add_argument("--block-ticks", default=256, type=int)
  args = parser.parse_args()

  torch.set_float32_matmul_precision("highest")
  checkpoint_sha = sha256(args.checkpoint)
  saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
  if saved["stage"] != "control":
    raise ValueError("C2 requires the selected isolated C1 checkpoint")
  policy = load_policy(args.checkpoint, args.device)
  args.out.mkdir(parents=True, exist_ok=False)
  splits = {}
  seen = set()
  with MeasuredArmAngles(
    args.arm_angle_library, CONFIG / "analytic_ik_service_node.yaml"
  ) as angles:
    for split in ("train", "validation"):
      episodes, hashes = load_split(getattr(args, split), split, args.storage_root)
      expected = {
        (row["source_sha256"], row["pack_sha256"]) for row in saved["split"][split]
      }
      sources = [
        {
          "source_sha256": ep.source_sha256,
          "pack_sha256": sha256(ep.path),
          "decisions": len(ep),
        }
        for ep in episodes
      ]
      if set((row["source_sha256"], row["pack_sha256"]) for row in sources) != expected:
        raise ValueError(f"C2 {split} pack membership does not match C1")
      if hashes & seen:
        raise ValueError("C2 prepared train and validation overlap")
      seen.update(hashes)
      _, replay = streamed_history(
        policy,
        episodes,
        angles,
        args.device,
        args.episode_batch,
        args.out / split,
        block_ticks=args.block_ticks,
        predicted_reference=True,
      )
      splits[split] = {"sources": sources, "replay": replay}
      print(json.dumps({"split": split, **replay}), flush=True)
  if sha256(args.checkpoint) != checkpoint_sha:
    raise ValueError("C1 checkpoint changed while forming C2 inputs")
  write_json(
    args.out / "manifest.json",
    {
      "control_reference_contract": "unified_student_reference_v1",
      "initial_checkpoint_sha256": checkpoint_sha,
      "arm_angle_library_sha256": sha256(args.arm_angle_library),
      "splits": splits,
    },
  )


if __name__ == "__main__":
  main()
