"""Train joint supervised BC over complete, causally replayed recordings."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from mz2603_measure_unified_history import prepare
from mz2603_retrain_unified_kinematic import source_records
from mz2603_teacher_acceptance import CONFIG
from mz2603_train_unified_policy import load_split, save_checkpoint, sha256, weighted

from mjlab.tasks.mz2603_distillation.stage3_losses import HandKinematics
from mjlab.tasks.mz2603_distillation.unified.arm_angle import MeasuredArmAngles
from mjlab.tasks.mz2603_distillation.unified.export import load_policy
from mjlab.tasks.mz2603_distillation.unified.joint import joint_chunk, joint_objectives
from mjlab.tasks.mz2603_distillation.unified.observation import SLICES as S
from mjlab.tasks.mz2603_distillation.unified.observation import N
from mjlab.tasks.mz2603_distillation.unified.pretraining import Metrics
from mjlab.tasks.mz2603_distillation.unified.student_history import CausalHistory

LABELS = (
  "ik_elbow",
  "elbow_mask",
  "reference_q",
  "reference_v",
  "reference_valid",
  "reference_supervise",
  "action",
  "action_mask",
)
FORCED_HOLD = ("target_jump", "all_hands_missing", "malformed_target")


def prepare_group(episodes, arm_angle, device):
  batch = prepare(episodes, arm_angle, device)
  ticks = batch["active"].shape[1]
  for key in (*LABELS, "guard_reason"):
    rows = [
      ep.arrays[key][np.minimum(np.arange(ticks), len(ep) - 1)] for ep in episodes
    ]
    data = np.stack(rows)
    if key == "guard_reason":
      key, data = "forced_hold", np.isin(data, FORCED_HOLD)
    batch[key] = torch.from_numpy(data).to(device)
  batch["now_ns"] = batch.pop("decision_ns")
  # A training segment starts at the first measured tick of each recording.
  obs = batch["observation"][:, 0]
  state = CausalHistory.reset(
    obs[:, S["state_q"]].reshape(-1, 4, N)[:, -1], batch["measured_elbow"][:, 0]
  )
  return batch, state


def exposure(batch):
  active = batch["active"]
  ref = active & batch["reference_supervise"]
  supervised = active & (
    batch["action_mask"].any(-1)
    | batch["ik_mask"].any(-1)
    | batch["elbow_mask"].any(-1)
    | ref
  )
  return {
    "decisions": int(active.sum()),
    "directly_supervised_decisions": int(supervised.sum()),
    "history_context_decisions": int((active & ~supervised).sum()),
    "action_elements": int((batch["action_mask"] & active[..., None]).sum()),
    "kinematic_elements": int((batch["ik_mask"] & active[..., None]).sum()),
    "elbow_elements": int((batch["elbow_mask"] & active[..., None]).sum()),
    "valid_reference_elements": int(
      (batch["reference_valid"] & ref[..., None, None]).sum()
    ),
    "reference_validity_elements": int(ref.sum()) * 4 * N,
  }


def batches(episodes, indexes, args, arm_angle):
  for i in range(0, len(indexes), args.episode_batch):
    group = indexes[i : i + args.episode_batch]
    data, state = prepare_group([episodes[q] for q in group], arm_angle, args.device)
    yield group, data, state


def split_chunks(batch, window):
  for start in range(0, batch["active"].shape[1], window):
    yield start, {key: array[:, start : start + window] for key, array in batch.items()}


@torch.no_grad()
def validate(policy, episodes, args, arm_angle):
  metrics = Metrics()
  admitted = 0
  for _, group, state in batches(episodes, np.arange(len(episodes)), args, arm_angle):
    for _, chunk in split_chunks(group, args.bptt):
      out, state, _, accepts, _, _ = joint_chunk(policy, chunk, state)
      active = chunk["active"][..., None]
      metrics.add("ik_rad", out.ik_position - chunk["ik_q"], chunk["ik_mask"] & active)
      valid = (
        chunk["reference_valid"]
        & (active & chunk["reference_supervise"][..., None])[..., None]
      )
      metrics.add("ref_q_rad", out.reference_position - chunk["reference_q"], valid)
      metrics.add("ref_v_rad_s", out.reference_velocity - chunk["reference_v"], valid)
      metrics.add(
        "action_rad_s2",
        out.acceleration - chunk["action"],
        chunk["action_mask"] & active,
      )
      admitted += int(accepts.sum())
  return {
    "kind": "recorded_feedback_and_nominal_receipts_student_ik_e1",
    "student_admitted": admitted,
    "physical_units": metrics.summary(),
  }


def fit(args, train, validation, arm_angle):
  prior = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
  if {x["source_sha256"] for x in prior["split"]["train"]} != {
    ep.source_sha256 for ep in train
  }:
    raise ValueError(
      "Joint BC initialization and Train sources must share frozen normalization"
    )
  policy = load_policy(args.checkpoint, args.device)
  policy.requires_grad_(True)
  stage = argparse.Namespace(stage="joint_bc", policy=policy)
  fk = HandKinematics().to(args.device)
  cfg = yaml.safe_load(args.config.read_text())
  train_sources, validation_sources = source_records(train), source_records(validation)
  config = {
    **cfg,
    "train_sources": train_sources,
    "validation_sources": validation_sources,
    "bptt": args.bptt,
    "episode_batch": args.episode_batch,
    "nominal_context": "recorded_teacher_receipts_same_state_bc",
    "epochs": args.epochs,
    "device": args.device,
    "initial_checkpoint_sha256": sha256(args.checkpoint),
    "arm_angle_library_sha256": sha256(args.arm_angle_library),
  }
  fingerprints = {
    x["pack"]: x["pack_sha256"] for x in train_sources + validation_sources
  }
  training = cfg["training"]
  weights = cfg["loss"]["base"] | {"ref_consistency": cfg["loss"]["ref_consistency"]}
  parameters = list(policy.parameters())
  optimizer = torch.optim.AdamW(
    parameters, lr=training["learning_rate"], weight_decay=training["weight_decay"]
  )
  rng = np.random.default_rng(training["seed"])
  args.out.mkdir(parents=True, exist_ok=False)
  (args.out / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
  optimizer_chunks, epochs = [], []
  counts = {
    name: 0
    for name in (
      "decisions",
      "directly_supervised_decisions",
      "history_context_decisions",
      "action_elements",
      "kinematic_elements",
      "elbow_elements",
      "valid_reference_elements",
      "reference_validity_elements",
    )
  }
  visits = [np.zeros(len(episode), dtype=np.int32) for episode in train]
  with (args.out / "training_metrics.jsonl").open("x", buffering=1) as log:
    for epoch in range(1, args.epochs + 1):
      policy.train()
      for group, batch, state in batches(
        train, rng.permutation(len(train)), args, arm_angle
      ):
        for start, chunk in split_chunks(batch, args.bptt):
          optimizer.zero_grad(set_to_none=True)
          out, state, _, accepts, _, _ = joint_chunk(policy, chunk, state)
          masses = exposure(chunk)
          state = state.detach()
          if not masses["directly_supervised_decisions"]:
            continue
          terms = joint_objectives(policy, fk, out, chunk)
          objective = weighted(terms, weights)
          if not bool(torch.isfinite(objective)):
            raise RuntimeError("Nonfinite joint objective")
          objective.backward()
          grad = torch.nn.utils.clip_grad_norm_(
            parameters, training["gradient_clip"], error_if_nonfinite=True
          )
          with torch.no_grad():
            old_parameters = [p.detach().clone() for p in parameters]
            optimizer.step()
            update = (
              torch.stack(
                [
                  (p - old).square().sum()
                  for p, old in zip(parameters, old_parameters, strict=True)
                ]
              )
              .sum()
              .sqrt()
            )
          for key, value in masses.items():
            counts[key] += value
          windows = [
            [int(index), start, min(start + args.bptt, len(train[index]))]
            for index in group
            if start < len(train[index])
          ]
          for index, first, last in windows:
            visits[index][first:last] += 1
          optimizer_chunks.append(windows)
          log.write(
            json.dumps(
              {
                "epoch": epoch,
                "step": len(optimizer_chunks),
                "source_windows": windows,
                "supervised": masses,
                "student_admits": int(accepts.sum()),
                "gradient_norm": float(grad),
                "parameter_step_norm": float(update),
                "learning_rate": training["learning_rate"],
                "total": float(objective.detach()),
                "losses": {
                  name: float(value.detach()) for name, value in terms.items()
                },
              },
              allow_nan=False,
            )
            + "\n"
          )
      policy.eval()
      scores = validate(policy, validation, args, arm_angle)
      scores.update(step=len(optimizer_chunks), epoch=epoch)
      checkpoint = args.out / f"checkpoint_{len(optimizer_chunks):07d}.pt"
      actual_exposure = {
        "total": counts,
        "sources": [
          {
            "source_sha256": ep.source_sha256,
            "unique_optimizer_context_decisions": int(np.count_nonzero(seen)),
            "total_optimizer_context_decisions": int(seen.sum()),
          }
          for ep, seen in zip(train, visits, strict=True)
        ],
      }
      save_checkpoint(
        checkpoint,
        stage,
        optimizer,
        config,
        actual_exposure,
        scores,
        len(optimizer_chunks),
        fingerprints,
      )
      scores.update(checkpoint=checkpoint.name, checkpoint_sha256=sha256(checkpoint))
      epochs.append(scores)
      (args.out / "validation_e1.json").write_text(
        json.dumps(epochs, indent=2, allow_nan=False) + "\n"
      )
      print(json.dumps(scores, allow_nan=False), flush=True)
  (args.out / "training_indices.json").write_text(json.dumps(optimizer_chunks) + "\n")
  (args.out / "training_exposure.json").write_text(
    json.dumps(actual_exposure, indent=2) + "\n"
  )


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--train", nargs="+", type=Path, required=True)
  p.add_argument("--validation", nargs="+", type=Path, required=True)
  p.add_argument("--checkpoint", type=Path, required=True)
  p.add_argument("--arm-angle-library", type=Path, required=True)
  p.add_argument(
    "--config", type=Path, default=Path("configs/mz2603_unified_policy.yaml")
  )
  p.add_argument("--out", type=Path, required=True)
  p.add_argument("--epochs", type=int, required=True)
  p.add_argument("--bptt", type=int, default=64)
  p.add_argument("--episode-batch", type=int, default=8)
  p.add_argument("--device", default="cuda:0")
  args = p.parse_args()
  if min(args.epochs, args.bptt, args.episode_batch) < 1:
    p.error("Positive epoch, BPTT and batch sizes are required")
  train, train_hashes = load_split(args.train, "train")
  validation, val_hashes = load_split(args.validation, "validation")
  if train_hashes & val_hashes:
    raise ValueError("Train and Validation recordings overlap")
  torch.set_float32_matmul_precision("high")
  with MeasuredArmAngles(
    args.arm_angle_library, CONFIG / "analytic_ik_service_node.yaml"
  ) as angle:
    fit(args, train, validation, angle)


if __name__ == "__main__":
  main()
