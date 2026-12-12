"""Independent physical E3 for predeclared corrected execution mechanisms."""

import argparse
from collections import Counter
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from mz2603_collect import ASSET_URDF, REPO, SCENE, digest
from mz2603_dagger_diagnosis_sweep import (
  CASES,
  PRIOR,
  CheckpointBatch,
  model_records,
  read,
  summarize_sweep,
  verify_assets,
)
from mz2603_evaluate_unified import find_baselines, simulate, summarize
from mz2603_prepare_corpus import write_json
from mz2603_teacher_acceptance import CONFIG

from mjlab.tasks.mz2603_distillation.detachment import DetachmentRule
from mjlab.tasks.mz2603_distillation.differentiable_executor import (
  DifferentiableExecutor,
)
from mjlab.tasks.mz2603_distillation.unified.arm_angle import MeasuredArmAngles
from mjlab.tasks.mz2603_distillation.unified.export import load_policy
from mjlab.tasks.mz2603_distillation.unified.ik_constraints import (
  ExecutionMechanism,
  IKDecision,
)

PROFILES = REPO / "configs/mz2603_unified_constraints.yaml"
SCREEN_IDS = (*CASES, 726)


def previous(prior):
  recipe = read(prior / "recipe.json")
  audit = read(PRIOR / "TRAINING_AUDIT.json")
  if digest(prior / "recipe.json") != audit["recipe_sha256"]:
    raise ValueError("Original training recipe differs from the frozen audit")
  plan_path = prior / "post-training/e3-fixed/plan.json"
  plan = read(plan_path)
  metrics = read(plan_path.parent / "D0/metrics.json")
  native = next(
    Path(key).parent
    for key in metrics["asset_sha256"]
    if Path(key).name == "libmz2603_acceleration_executor.so"
  )
  executor = verify_assets(recipe, audit, plan, native)
  return recipe, model_records(audit), plan, metrics, executor


def correction_stats(root):
  counts = Counter()
  largest = 0.0
  for path in sorted(root.glob("*/waveform.npz")):
    with np.load(path, allow_pickle=False) as wave:
      if "nominal_constraint_flags" in wave:
        flags = wave["nominal_constraint_flags"]
        counts["nominal_limited_ticks"] += int((flags == 1).any(1).sum())
        counts["nominal_recovery_ticks"] += int((flags == 2).any(1).sum())
      if "projection_decision" not in wave:
        continue
      decisions = wave["projection_decision"]
      counts.update(IKDecision(value).name for value in decisions)
      picked = decisions == IKDecision.PROJECTED
      if picked.any():
        np.testing.assert_array_equal(
          wave["used_ik"][picked], wave["projected_ik"][picked]
        )
        largest = max(
          largest,
          float(np.max(np.abs(wave["predicted_ik"][picked] - wave["used_ik"][picked]))),
        )
  return {"counts": dict(counts), "max_accepted_shift_rad": largest}


def evaluate(args):
  mechanism = ExecutionMechanism.load(args.profiles, args.mechanism)
  recipe, records, plan, metrics, old_executor = previous(args.prior)
  if args.additional_weights:
    additions = read(args.additional_weights)
    if records.keys() & additions.keys():
      raise ValueError("Cannot replace a frozen checkpoint record")
    records.update(additions)
  source = (
    recipe["fixed_validation"] if args.cohort != "new" else recipe["new_validation"]
  )
  if args.cohort in ("diagnostic", "screen"):
    lookup = {row["id"]: row for row in source}
    source = [
      lookup[i] for i in (tuple(CASES) if args.cohort == "diagnostic" else SCREEN_IDS)
    ]
  size = {"diagnostic": 8, "screen": 9, "fixed": 31, "new": 29}[args.cohort]
  if len(source) != size:
    raise ValueError("Unexpected locked Validation membership")
  if args.episode_ids:
    if args.cohort != "fixed":
      raise ValueError("Explicit diagnostic IDs come from the fixed Validation")
    if len(args.episode_ids) != len(set(args.episode_ids)):
      raise ValueError("Use each diagnostic recording once")
    lookup = {row["id"]: row for row in source}
    source = [lookup[ident] for ident in args.episode_ids]
  teacher = args.teacher_run or Path(plan["teacher_run"])
  if args.cohort == "new" and args.teacher_run is None:
    raise ValueError("New Validation requires a matched separate Teacher recording")
  if (
    args.cohort != "new"
    and digest(teacher / "metrics.json") != plan["teacher_metrics_sha256"]
  ):
    raise ValueError("Teacher recordings differ from the frozen matched baseline")
  teacher_index = find_baselines([teacher], old_executor)
  paths = [Path(row["input"]) for row in source]
  for path, row in zip(paths, source, strict=True):
    reference = teacher_index[path.name][1]
    if (
      digest(path) != row["sha256"]
      or reference["input_sha256"] != row["sha256"]
      or reference["failure"]
      or reference["ticks"] != reference["expected_ticks"]
    ):
      raise ValueError(f"Frozen Validation evidence differs for {path}")
  selected = {name: records[name] for name in args.models}
  for name, row in selected.items():
    if digest(Path(row["path"])) != row["sha256"]:
      raise ValueError(f"Checkpoint fingerprint differs for {name}")
  executor = args.executor if mechanism.stopping_constraints else old_executor
  if executor is None:
    raise ValueError("R2 needs the rebuilt constrained executor")
  arm_angles = Path(recipe["arm_angles"])
  ik, ctrl = CONFIG / "analytic_ik_service_node.yaml", CONFIG / "controller.yaml"
  assets = {
    str(path): digest(path)
    for path in (ik, ctrl, ASSET_URDF, SCENE, executor, arm_angles)
  }
  physics_protocol = {
    "settings": asdict(mechanism),
    "profiles_sha256": digest(args.profiles),
    "inputs": source,
    "weights": selected,
    "assets": assets,
    "frozen_teacher_assets": plan["assets"],
    "teacher_metrics_sha256": digest(teacher / "metrics.json"),
    "teacher_reference_only": True,
    "optimizer_updates": 0,
    "test_episodes": 0,
    "device": args.device,
  }
  args.out.mkdir(parents=True, exist_ok=False)
  write_json(args.out / "protocol.json", physics_protocol)
  bounds = DetachmentRule.from_config()
  capabilities = DifferentiableExecutor(ctrl)
  batch = CheckpointBatch(
    [
      load_policy(Path(row["path"]), args.device, test_only=False)
      for row in selected.values()
    ]
  )
  batch.cohort_widths = [teacher_index[p.name][1]["expected_ticks"] for p in paths]
  print(
    f"{mechanism.name}: {len(paths)} Validation recordings x {len(selected)} weights",
    flush=True,
  )
  with ExitStack() as stack:
    angles = stack.enter_context(MeasuredArmAngles(arm_angles, ik))
    worlds = simulate(
      paths * len(selected),
      batch,
      executor,
      angles,
      args.device,
      stack,
      tick_limit=None,
      mechanism=mechanism,
    )
  results = {}
  for i, (name, row) in enumerate(selected.items()):
    out = args.out / name
    out.mkdir()
    picked = worlds[i * len(paths) : (i + 1) * len(paths)]
    result = {
      key: metrics[key]
      for key in (
        "evaluation",
        "policy_contract",
        "joint_names",
        "control_period_ns",
        "detachment_thresholds",
      )
    } | {
      "checkpoint": row["path"],
      "checkpoint_sha256": row["sha256"],
      "policy_backend": {
        "name": "pytorch",
        "policy_device": args.device,
        "runtime_version": str(torch.__version__),
        "matmul_precision": torch.get_float32_matmul_precision(),
      },
      "physics_device": args.device,
      "asset_sha256": assets,
      "execution_mechanism": mechanism.name,
      "episodes": [
        summarize(w, out, teacher_index, bounds, capabilities) for w in picked
      ],
    }
    write_json(out / "metrics.json", result)
    results[name] = summarize_sweep(
      out, [world.path.name for world in picked]
    ) | correction_stats(out)
    if mechanism.raw_history:
      # Historical validators name the insertion bit "ik_admitted". There is
      # no physical IK admission rate in R3. Shadow rates use separate evidence.
      health = results[name]["health"]
      health["history_insertions"] = health.pop("ik_admitted")
      for key in (
        "ik_admission_fraction",
        "longest_ik_rejection_s",
        "longest_ik_rejection_events",
      ):
        health.pop(key, None)
    result = results[name]["endpoint"]["bilateral_equal_hand"]["source_clock"][
      "position"
    ]
    print(
      f"{mechanism.name} {name}: {result:.3f} mm at the original timestamps", flush=True
    )
  write_json(args.out / "E3_SUMMARY.json", results)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--prior", required=True, type=Path)
  parser.add_argument("--out", required=True, type=Path)
  parser.add_argument("--models", required=True, nargs="+")
  parser.add_argument("--mechanism", required=True)
  parser.add_argument(
    "--cohort", default="screen", choices=("screen", "fixed", "diagnostic", "new")
  )
  parser.add_argument("--episode-ids", nargs="+", type=int)
  parser.add_argument("--executor", type=Path)
  parser.add_argument("--profiles", default=PROFILES, type=Path)
  parser.add_argument("--additional-weights", type=Path)
  parser.add_argument("--teacher-run", type=Path)
  parser.add_argument("--device", default="cuda:0")
  evaluate(parser.parse_args())


if __name__ == "__main__":
  main()
