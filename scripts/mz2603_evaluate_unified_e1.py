"""Score frozen checkpoints with the recorded-feedback Joint E1 validation."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
import yaml
from mz2603_retrain_unified_kinematic import source_records
from mz2603_teacher_acceptance import CONFIG
from mz2603_train_unified_joint import validate
from mz2603_train_unified_policy import load_split, sha256
from mz2603_unified_acceptance import record

from mjlab.tasks.mz2603_distillation.unified.arm_angle import MeasuredArmAngles
from mjlab.tasks.mz2603_distillation.unified.export import load_policy


def checkpoint_arg(value):
  name, separator, path = value.partition("=")
  if not separator or not name or not path:
    raise argparse.ArgumentTypeError("Use NAME=PATH for each checkpoint")
  return name, Path(path)


def validate_manifest(path, sources, arm_hash, ik_hash):
  content = path.read_bytes()
  manifest = json.loads(content)
  records = manifest["episodes"]
  provenance = manifest["provenance"]
  if (
    any(row["split"] != "validation" or row["status"] != "accepted" for row in records)
    or [
      (str((path.parent / row["path"]).resolve()), row["source_sha256"], row["sha256"])
      for row in records
    ]
    != [(row["pack"], row["source_sha256"], row["pack_sha256"]) for row in sources]
    or provenance["measured_arm_angles_sha256"] != arm_hash
    or provenance["sha256"]["analytic_ik_service_node.yaml"] != ik_hash
  ):
    raise ValueError("Joint E1 inputs differ from the supplied Validation manifest")
  return {"path": str(path.resolve()), "sha256": hashlib.sha256(content).hexdigest()}


def main():
  cli = argparse.ArgumentParser(description=__doc__)
  cli.add_argument("--joint-config", required=True, type=Path)
  cli.add_argument("--validation-manifest", type=Path)
  cli.add_argument("--checkpoint", action="append", required=True, type=checkpoint_arg)
  cli.add_argument("--storage-root", type=Path)
  cli.add_argument("--device", help="Override the device recorded by Joint training")
  cli.add_argument("--out", required=True, type=Path)
  args = cli.parse_args()
  if len(dict(args.checkpoint)) != len(args.checkpoint):
    cli.error("Use a distinct name for each checkpoint")
  if args.out.exists():
    cli.error("Use a new output path")

  content = args.joint_config.read_bytes()
  config = yaml.safe_load(content)
  sources = config["validation_sources"]
  if not sources:
    raise ValueError("Joint E1 requires recorded Validation sources")
  geometry = Path(config["arm_angle_library"])
  ik_config = CONFIG / "analytic_ik_service_node.yaml"
  arm_hash, ik_hash = sha256(geometry), sha256(ik_config)
  if arm_hash != config["arm_angle_library_sha256"]:
    raise ValueError("Measured-arm-angle library differs from the Joint configuration")
  manifest = None
  if args.validation_manifest is not None:
    manifest = validate_manifest(args.validation_manifest, sources, arm_hash, ik_hash)
  episodes, _ = load_split(
    [Path(row["pack"]) for row in sources], "validation", args.storage_root
  )
  if source_records(episodes) != sources:
    raise ValueError("Validation pack fingerprints differ from the Joint configuration")

  settings = argparse.Namespace(
    episode_batch=config["episode_batch"],
    bptt=config["bptt"],
    device=args.device or config["device"],
  )
  precision = config["float32_matmul_precision"]
  torch.set_float32_matmul_precision(precision)
  runs = {}
  with MeasuredArmAngles(geometry, ik_config) as angle:
    for name, path in args.checkpoint:
      digest = sha256(path)
      policy = load_policy(path, settings.device, test_only=False)
      scores = validate(policy, episodes, settings, angle)
      if sha256(path) != digest:
        raise ValueError(f"Checkpoint changed during E1 scoring: {path}")
      runs[name] = scores | {
        "checkpoint": str(path.resolve()),
        "checkpoint_sha256": digest,
      }
  record(
    args.out,
    {
      "evaluation": "E1",
      "joint_config": str(args.joint_config.resolve()),
      "joint_config_sha256": hashlib.sha256(content).hexdigest(),
      "validation_manifest": manifest,
      "validation_sources": sources,
      "arm_angle_library_sha256": arm_hash,
      "ik_config_sha256": ik_hash,
      "scoring": vars(settings) | {"float32_matmul_precision": precision},
      "optimizer_updates": 0,
      "runs": runs,
    },
    exclusive=True,
  )


if __name__ == "__main__":
  main()
