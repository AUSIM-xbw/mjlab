"""Evaluate recorded-feedback E1 and held Control response across all paired arms."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from mz2603_audit_unified_previous_action import scores
from mz2603_collect import digest
from mz2603_evaluate_unified_e1 import validate_manifest
from mz2603_prepare_corpus import write_json
from mz2603_retrain_unified_kinematic import source_records
from mz2603_teacher_acceptance import CONFIG
from mz2603_train_joint_dagger import ResponseBank
from mz2603_train_unified_joint import validate
from mz2603_train_unified_policy import load_split

from mjlab.tasks.mz2603_distillation.unified.arm_angle import MeasuredArmAngles
from mjlab.tasks.mz2603_distillation.unified.export import load_policy
from mjlab.tasks.mz2603_distillation.unified.observation import N
from mjlab.tasks.mz2603_distillation.unified.response import response_objectives


def read(path):
  return json.loads(path.read_bytes())


def checkpoints(audit):
  return {"D0": audit["j0"]} | {
    group: row["final"] for group, row in audit["groups"].items()
  }


def checked_policy(record, device):
  path = Path(record["path"])
  if digest(path) != record["sha256"]:
    raise ValueError(f"Checkpoint fingerprint differs for {path}")
  return load_policy(path, device, test_only=False)


def evaluate_e1(args, recipe, models):
  manifest = read(args.validation)
  expected = {row["source_sha256"]: row["sha256"] for row in recipe["fixed_validation"]}
  actual = {row["source_sha256"]: row["input_sha256"] for row in manifest["episodes"]}
  if expected != actual or len(actual) != len(manifest["episodes"]):
    raise ValueError("E1 labels are outside the exact fixed E3 stimulus cohort")
  paths = [args.validation.parent / row["path"] for row in manifest["episodes"]]
  episodes, _ = load_split(paths, "validation")
  sources = source_records(episodes)
  arm = Path(recipe["arm_angles"])
  ik = CONFIG / "analytic_ik_service_node.yaml"
  if digest(arm) != recipe["arm_angles_sha256"]:
    raise ValueError("Frozen arm geometry hash changed")
  binding = validate_manifest(args.validation, sources, digest(arm), digest(ik))
  settings = argparse.Namespace(
    device=args.device, episode_batch=len(episodes), bptt=64
  )
  result = {
    "evaluation": "E1",
    "optimizer_updates": 0,
    "inputs": binding,
    "checkpoint_scope": "final paired arms and frozen J0",
    "runs": {},
  }
  with MeasuredArmAngles(arm, ik) as angle:
    for group, record in models.items():
      policy = checked_policy(record, args.device)
      result["runs"][group] = validate(policy, episodes, settings, angle) | {
        "checkpoint": record
      }
      print(f"E1 {group} finished", flush=True)
  write_json(args.out / "metrics.json", result)


@torch.inference_mode()
def evaluate_response(args, recipe, models):
  plan = read(Path(recipe["plan"]))
  response = Path(recipe["response"])
  if digest(response) != recipe["response_sha256"]:
    raise ValueError("Frozen response bank changed")
  bank = ResponseBank(response, plan["bc_sha256"], "cpu")
  rows = np.flatnonzero(bank.index["held"])
  if not len(rows):
    raise ValueError("No held derivative vectors")
  batch = bank.batch(rows)
  column = batch["column"].numpy()
  native, valid = batch["derivative"].numpy(), batch["train_mask"].numpy()
  diagonal = np.arange(N)[None, :] == (column % N)[:, None]
  q = column[:, None] < N
  masks = {
    "q_all": valid & q,
    "q_same_axis": valid & q & diagonal,
    "q_cross_axis": valid & q & ~diagonal,
    "v_all": valid & ~q,
    "v_same_axis": valid & ~q & diagonal,
    "v_cross_axis": valid & ~q & ~diagonal,
  }
  raw = {
    "bank_rows": rows,
    "native_derivative": native,
    "valid": valid,
    "column": column,
    "tick_index": bank.index["tick_index"][rows],
    "source_index": bank.index["source_index"][rows],
  }
  result = {
    "scope": "Frozen Train held out of derivative fitting, identical Teacher Reference and MPC receipt",
    "bank_sha256": digest(response),
    "held_source_sha256": read(response)["held_source_sha256"],
    "vectors": len(rows),
    "runs": {},
  }
  for group, record in models.items():
    policy = checked_policy(record, "cpu")
    _, prediction = response_objectives(policy, batch)
    raw[f"{group}_prediction"] = prediction.numpy()
    result["runs"][group] = {
      "checkpoint": record,
      **scores(prediction.numpy(), native, masks),
    }
  data = args.out / "held-qv-response.npz"
  np.savez_compressed(data, **raw)
  result["raw_sha256"] = digest(data)
  write_json(args.out / "metrics.json", result)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("evaluation", choices=("e1", "response"))
  for name in ("recipe", "audit", "out"):
    parser.add_argument(f"--{name}", required=True, type=Path)
  parser.add_argument("--validation", type=Path)
  parser.add_argument("--device", default="cuda:0")
  args = parser.parse_args()
  recipe, audit = read(args.recipe), read(args.audit)
  if digest(args.recipe) != audit["recipe_sha256"]:
    raise ValueError("Training audit belongs to a different recipe")
  args.out.mkdir(parents=True, exist_ok=False)
  if args.evaluation == "e1":
    if args.validation is None:
      parser.error("E1 needs the fixed Validation pack manifest")
    evaluate_e1(args, recipe, checkpoints(audit))
  else:
    evaluate_response(args, recipe, checkpoints(audit))


if __name__ == "__main__":
  main()
