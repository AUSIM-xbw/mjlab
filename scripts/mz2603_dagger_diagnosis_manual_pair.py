"""Optional user-started 256-update pair. Default operation only checks the plan."""

import argparse
import hashlib
import json
from pathlib import Path

import mz2603_train_joint_dagger as trainer
import torch
from mz2603_collect import digest
from mz2603_dagger_diagnosis_gradients import fixed_forward
from mz2603_dagger_diagnosis_sweep import PRIOR, read
from mz2603_teacher_acceptance import CONFIG

from mjlab.tasks.mz2603_distillation.unified.arm_angle import MeasuredArmAngles
from mjlab.tasks.mz2603_distillation.unified.joint import joint_chunk
from mjlab.tasks.mz2603_distillation.unified.joint_dagger_losses import (
  BASE_WEIGHTS,
  supervised_terms,
)
from mjlab.tasks.mz2603_distillation.unified.observation import SLICES as S
from mjlab.tasks.mz2603_distillation.unified.observation import N
from mjlab.tasks.mz2603_distillation.unified.runtime import candidate_admissible

BUDGET = 256


def recorded_terms(policy, fk, batch, history, group, calibration, bank, indices):
  if group != "D1" or bank is not None or indices is not None:
    raise ValueError("The manual diagnostic pair is pinned to baseline D1 objectives")
  with torch.no_grad():
    _, following, _, _, tracking, _ = joint_chunk(
      policy, batch, history, kinematic_bptt=trainer.KINEMATIC_BPTT
    )
  output = fixed_forward(policy, batch)
  flat = batch["observation"].flatten(0, 1)
  admitted = candidate_admissible(
    output.ik_position.reshape(-1, N),
    output.elbow.reshape(-1, 4),
    flat[:, S["ik_q"]][:, -N:],
    policy.q_min,
    policy.q_max,
    policy.v_max,
    flat[:, S["ik_dt"]][:, 0],
    initializing=flat[:, S["initializing"]].bool(),
  ).reshape(batch["active"].shape)
  admitted &= batch["active"] & batch["event_present"] & batch["feedback_fresh"]
  terms, by_source, counts = supervised_terms(
    policy, fk, output, batch, mixture=True, task_weighted=False, temporal=False
  )
  loss = sum(terms[key] * value for key, value in BASE_WEIGHTS.items())
  return loss, terms, by_source, counts, following, output, admitted, tracking


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--prior", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument("--history", choices=("causal", "recorded"), required=True)
  parser.add_argument("--start-training", action="store_true")
  args = parser.parse_args()
  args.out = args.out.resolve()
  prior = args.prior.resolve()
  if args.out.is_relative_to(prior):
    raise ValueError("Use a fresh output directory outside the original experiment")
  recipe_path = prior / "recipe.json"
  recipe_sha = digest(recipe_path)
  if recipe_sha != read(PRIOR / "TRAINING_AUDIT.json")["recipe_sha256"]:
    raise ValueError("Original frozen recipe changed")
  recipe = read(recipe_path)
  plan = trainer.StudyPlan(recipe["plan"])
  arm = Path(recipe["arm_angles"])
  if digest(arm) != recipe["arm_angles_sha256"]:
    raise ValueError("Arm angle asset changed")
  report = {
    "history": args.history,
    "optimizer_updates_requested": BUDGET,
    "j0_sha256": recipe["j0_sha256"],
    "actual_mixed_plan_sha256": digest(plan.path),
    "formal_recipe_sha256": recipe_sha,
    "output": str(args.out),
    "executing_training": args.start_training,
  }
  if not args.start_training:
    print(json.dumps(report, indent=2))
    return
  if args.out.exists():
    raise FileExistsError(args.out)
  new_recipe = recipe | {
    "manual_diagnostic_pair": report,
    "run_root": str(args.out.parent),
  }
  new_sha = hashlib.sha256(json.dumps(new_recipe, sort_keys=True).encode()).hexdigest()
  policy = trainer.verify_j0(Path(recipe["j0"]), Path(plan.bc["normalization"])).to(
    recipe["device"]
  )
  if args.history == "recorded":
    trainer.terms_and_state = recorded_terms
  with MeasuredArmAngles(arm, CONFIG / "analytic_ik_service_node.yaml") as geometry:
    result = trainer.run_group(
      new_recipe,
      new_sha,
      plan,
      "D1",
      policy,
      geometry,
      None,
      args.out,
      stop_after=BUDGET,
    )
  print(json.dumps(result, indent=2))


if __name__ == "__main__":
  main()
