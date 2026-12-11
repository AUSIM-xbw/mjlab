"""Freeze exact diagnostic gradient inputs and replay a case from Release assets."""

import argparse
from pathlib import Path

import numpy as np
import torch
from mz2603_collect import digest
from mz2603_dagger_diagnosis_gradients import (
  bootstrap_from_saved_obs,
  compatible_flags,
  sample_gradients,
)
from mz2603_dagger_diagnosis_parity import policy_and_stats
from mz2603_dagger_diagnosis_sweep import PRIOR, model_records, read
from mz2603_prepare_corpus import write_json
from mz2603_teacher_acceptance import CONFIG
from mz2603_train_joint_dagger import (
  KINEMATIC_BPTT,
  ResponseBank,
  StudyPlan,
  record_history,
  restore_history,
)

from mjlab.tasks.mz2603_distillation.stage3_losses import HandKinematics
from mjlab.tasks.mz2603_distillation.unified.arm_angle import MeasuredArmAngles
from mjlab.tasks.mz2603_distillation.unified.dagger_supervision import archive
from mjlab.tasks.mz2603_distillation.unified.joint import joint_chunk
from mjlab.tasks.mz2603_distillation.unified.joint_dagger_data import (
  SequenceStore,
  reset_new_lanes,
)
from mjlab.tasks.mz2603_distillation.unified.joint_dagger_losses import (
  component_weights,
)


def save_batch(path, batch, history, flags, extra):
  recorded = record_history(history)
  blocks = {
    "input": batch,
    "state": recorded["state"],
    "clock": {k: v for k, v in recorded.items() if k != "state"},
    "mask": flags,
  }
  if extra is not None:
    blocks["response"] = extra
  np.savez_compressed(
    path,
    **{
      f"{group}_{key}": v.cpu().numpy()
      for group, row in blocks.items()
      for key, v in row.items()
    },
  )


def read_batch(path, device):
  blocks = {}
  for key, value in archive(path).items():
    group, name = key.split("_", 1)
    blocks.setdefault(group, {})[name] = torch.from_numpy(value).to(device)
  history = restore_history({"state": blocks["state"], **blocks["clock"]}, device)
  return blocks["input"], history, blocks["mask"], blocks.get("response")


@torch.inference_mode()
def freeze(args):
  previous = read(PRIOR / "TRAINING_AUDIT.json")
  recipe = read(args.prior / "recipe.json")
  if digest(args.prior / "recipe.json") != previous["recipe_sha256"]:
    raise ValueError("Run recipe changed")
  plan = StudyPlan(recipe["plan"])
  observed = read(args.gradients / "SOURCE_GRADIENT_AUDIT.json")
  if observed["frozen_plan_sha256"] != digest(plan.path):
    raise ValueError("Observed gradient inputs use a different plan")
  arm = Path(recipe["arm_angles"])
  if digest(arm) != recipe["arm_angles_sha256"]:
    raise ValueError("Arm angle library changed")
  norm = Path(plan.bc["normalization"])
  if digest(norm) != recipe["normalization_sha256"]:
    raise ValueError("Normalization changed")
  args.out.mkdir(parents=True, exist_ok=False)
  (args.out / "normalization.json").write_bytes(norm.read_bytes())
  bank = ResponseBank(recipe["response"], plan.meta["bc_sha256"], "cpu")
  draws = {
    group: archive(args.prior / f"runs/{group}/optimization_index.npz")
    for group in ("B1", "D1", "D4")
  }
  models = model_records(previous)
  saved, artifacts = {}, {}
  with MeasuredArmAngles(arm, CONFIG / "analytic_ik_service_node.yaml") as geometry:
    store = SequenceStore(plan.records, geometry)
    for name, result in observed["runs"].items():
      model = result["checkpoint"]
      if model["sha256"] != models[name]["sha256"]:
        raise ValueError(f"Unexpected model fingerprint for {name}")
      for case, status in result["actual_batches"].items():
        group, identifier, kind = case.split("-")
        step = int(identifier) - 1
        identity = (name if kind == "restored" else "shared", case)
        if identity not in saved:
          draw = draws[group]
          cursor = int(draw["context_batch_index"][step])
          windows, mask = draw["windows"][step], draw["supervision_mask"][step]
          batch = store.window(windows, mask, "cpu", plan.meta["bptt_steps"])
          if kind == "restored" and model["step"] == 0:
            history = reset_new_lanes(None, batch, windows[:, 1] == 0)
          elif kind == "restored":
            if digest(Path(model["path"])) != model["sha256"]:
              raise ValueError("Historical checkpoint changed")
            engine = torch.load(model["path"], weights_only=True, map_location="cpu")
            history = restore_history(engine["causal_history"], args.device)
            if engine["cursor"] < cursor:
              policy = policy_and_stats(model, read(norm), args.device)
              for n in range(engine["cursor"], cursor):
                w, m = plan.selection(group, n)
                chunk = store.window(w, m, args.device, plan.meta["bptt_steps"])
                history = reset_new_lanes(history, chunk, w[:, 1] == 0)
                _, history, *_ = joint_chunk(
                  policy, chunk, history, kinematic_bptt=KINEMATIC_BPTT
                )
            history = restore_history(record_history(history), "cpu")
            history = reset_new_lanes(history, batch, windows[:, 1] == 0)
          else:
            history = reset_new_lanes(
              bootstrap_from_saved_obs(batch, store, windows, "cpu"),
              batch,
              windows[:, 1] == 0,
            )
          flags = compatible_flags(
            lambda ident: archive(args.data_audit / f"{ident}.npz"),
            plan,
            windows,
            "cpu",
            plan.meta["bptt_steps"],
          )
          extra = bank.batch(draw["response_rows"][step]) if group == "D4" else None
          path = args.out / f"{identity[0]}-{case}.npz"
          save_batch(path, batch, history, flags, extra)
          saved[identity] = {"file": path.name, "sha256": digest(path)}
        artifacts[f"{name}/{case}"] = saved[identity] | {
          "checkpoint": model["sha256"],
          "checkpoint_file": Path(model["path"]).name,
          "source_behavior": group,
          "raw_gradient_sha256": status["raw_sha256"],
          "reference_gradient_norm": status["gradient_before_clip"],
        }
    write_json(
      args.out / "BATCHES.json",
      {
        "cases": artifacts,
        "normalization_sha256": recipe["normalization_sha256"],
        "calibration": recipe["calibration"],
        "optimizer_updates": 0,
      },
    )


def replay(args):
  manifest = read(args.batches / "BATCHES.json")
  row = manifest["cases"][args.case]
  norm = args.batches / "normalization.json"
  pack = args.batches / row["file"]
  if digest(norm) != manifest["normalization_sha256"] or digest(pack) != row["sha256"]:
    raise ValueError("Archived diagnostic batch changed")
  policy = policy_and_stats(
    {"path": str(args.checkpoint), "sha256": row["checkpoint"]},
    read(norm),
    args.device,
  )
  batch, history, flags, extra = read_batch(pack, args.device)
  group = row["source_behavior"]
  if extra is not None:
    extra = extra, component_weights(group, manifest["calibration"])
  stats, gradients, _ = sample_gradients(
    policy,
    HandKinematics().to(args.device),
    batch,
    history,
    flags,
    group,
    response=extra,
  )
  args.out.mkdir(parents=True, exist_ok=False)
  np.savez_compressed(
    args.out / "gradient.npz", **{k: a.cpu().numpy() for k, a in gradients.items()}
  )
  write_json(
    args.out / "metrics.json",
    stats
    | {
      "case": args.case,
      "reference_gradient_norm": row["reference_gradient_norm"],
      "reference_raw_gradient_sha256": row["raw_gradient_sha256"],
      "optimizer_updates": 0,
    },
  )


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  ops = parser.add_subparsers(dest="mode", required=True)
  create = ops.add_parser("freeze")
  for name in ("prior", "gradients", "data-audit", "out"):
    create.add_argument(f"--{name}", type=Path, required=True)
  verify = ops.add_parser("replay")
  for name in ("batches", "checkpoint", "out"):
    verify.add_argument(f"--{name}", type=Path, required=True)
  verify.add_argument("--case", required=True)
  for mode in (create, verify):
    mode.add_argument("--device", default="cuda:0")
  args = parser.parse_args()
  if args.mode == "freeze":
    freeze(args)
  else:
    replay(args)


if __name__ == "__main__":
  main()
