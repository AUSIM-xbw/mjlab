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

from mjlab.tasks.mz2603_distillation.differentiable_executor import (
  DifferentiableExecutor,
)
from mjlab.tasks.mz2603_distillation.stage3_losses import HandKinematics
from mjlab.tasks.mz2603_distillation.unified.arm_angle import MeasuredArmAngles
from mjlab.tasks.mz2603_distillation.unified.export import STAT_KEYS, load_policy
from mjlab.tasks.mz2603_distillation.unified.joint import (
  NominalState,
  joint_chunk,
  joint_objectives,
)
from mjlab.tasks.mz2603_distillation.unified.observation import SLICES as S
from mjlab.tasks.mz2603_distillation.unified.observation import N
from mjlab.tasks.mz2603_distillation.unified.pretraining import Metrics
from mjlab.tasks.mz2603_distillation.unified.response import gradient_norm
from mjlab.tasks.mz2603_distillation.unified.rollout_objectives import (
  ROLLOUT_HORIZONS,
  TeacherRolloutLabels,
  rollout_objectives,
)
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


def prepare_group(episodes, arm_angle, device, rollout_labels=None):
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
  if rollout_labels is not None:
    labels = [rollout_labels.for_episode(ep) for ep in episodes]
    for key in labels[0]:
      rows = [
        data[key][np.minimum(np.arange(ticks), len(data[key]) - 1)] for data in labels
      ]
      batch[key] = torch.from_numpy(np.stack(rows)).to(device)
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


def batches(episodes, indexes, args, arm_angle, rollout_labels=None):
  for i in range(0, len(indexes), args.episode_batch):
    group = indexes[i : i + args.episode_batch]
    data, state = prepare_group(
      [episodes[q] for q in group], arm_angle, args.device, rollout_labels
    )
    yield group, data, state


def split_chunks(batch, window):
  for start in range(0, batch["active"].shape[1], window):
    yield start, {key: array[:, start : start + window] for key, array in batch.items()}


class RolloutWeights:
  """Set each active auxiliary family's weight using its first usable Train batch."""

  def __init__(self, ratios):
    self.ratios = ratios
    self.calibrated = {}

  def combine(self, base, terms, counts, parameters, step):
    groups = {
      "rollout": tuple(
        f"rollout_{axis}_{horizon}"
        for horizon in ROLLOUT_HORIZONS
        if counts[f"rollout_windows_{horizon}"]
        for axis in ("q", "v")
      ),
      "command_fk": ("command_fk_position", "command_fk_rotation")
      if counts["command_fk_receipts"]
      else (),
      "delay_aware": ("delay_aware_position", "delay_aware_rotation")
      if counts["delay_aware_hands"]
      else (),
    }
    combined = base
    for family, keys in groups.items():
      if not keys or not self.ratios[family]:
        continue
      objective = torch.stack([terms[key] for key in keys]).mean()
      if family not in self.calibrated:
        base_norm = gradient_norm(base, parameters)
        auxiliary_norm = gradient_norm(objective, parameters)
        if not np.isfinite([base_norm, auxiliary_norm]).all():
          raise RuntimeError("Nonfinite rollout calibration gradients")
        if min(base_norm, auxiliary_norm) <= 0:
          continue
        self.calibrated[family] = {
          "step": step,
          "base_norm": base_norm,
          "auxiliary_norm": auxiliary_norm,
          "weight": self.ratios[family] * base_norm / auxiliary_norm,
          "requested_gradient_ratio": self.ratios[family],
        }
      combined = combined + self.calibrated[family]["weight"] * objective
    return combined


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
  source_hashes = {ep.source_sha256 for ep in train}
  if {x["source_sha256"] for x in prior["split"]["train"]} != source_hashes:
    raise ValueError(
      "Joint BC initialization and Train sources must share frozen normalization"
    )
  policy = load_policy(args.checkpoint, args.device)
  reference_digest = None
  if args.reference_checkpoint:
    reference_prior = torch.load(
      args.reference_checkpoint, map_location="cpu", weights_only=True
    )
    reference = load_policy(args.reference_checkpoint, args.device)
    if (
      reference_prior["stage"] != "reference"
      or {x["source_sha256"] for x in reference_prior["split"]["train"]}
      != source_hashes
      or any(
        not torch.equal(getattr(policy, key), getattr(reference, key))
        for key in STAT_KEYS
      )
      or any(
        not torch.equal(weight, reference.kinematic.state_dict()[key])
        for key, weight in policy.kinematic.state_dict().items()
      )
    ):
      raise ValueError(
        "Reference override must share the frozen normalization, Train sources and Kinematic weights"
      )
    policy.reference.load_state_dict(reference.reference.state_dict())
    reference_digest = sha256(args.reference_checkpoint)
  policy.requires_grad_(True)
  labels = (
    TeacherRolloutLabels(args.rollout_pack_manifest)
    if args.rollout_pack_manifest
    else None
  )
  stage = argparse.Namespace(
    stage="joint_rollout" if labels else "joint_bc", policy=policy
  )
  executor = (
    DifferentiableExecutor(CONFIG / "controller.yaml").to(args.device)
    if labels
    else None
  )
  fk = HandKinematics().to(args.device)
  cfg = yaml.safe_load(args.config.read_text())
  train_sources, validation_sources = source_records(train), source_records(validation)
  config = {
    **cfg,
    "train_sources": train_sources,
    "validation_sources": validation_sources,
    "bptt": args.bptt,
    "kinematic_bptt": args.kinematic_bptt,
    "episode_batch": args.episode_batch,
    "nominal_context": "carried_student_receipts"
    if labels
    else "recorded_teacher_receipts_same_state_bc",
    "epochs": args.epochs,
    "device": args.device,
    "initial_checkpoint_sha256": sha256(args.checkpoint),
    "reference_override_sha256": reference_digest,
    "arm_angle_library_sha256": sha256(args.arm_angle_library),
  }
  fingerprints = {
    x["pack"]: x["pack_sha256"] for x in train_sources + validation_sources
  }
  training = cfg["training"]
  weights = cfg["loss"]["base"] | {"ref_consistency": cfg["loss"]["ref_consistency"]}
  modules = {
    name: list(getattr(policy, name).parameters())
    for name in ("kinematic", "reference", "control")
  }
  learning_rates = {
    name: training["learning_rate"]
    * (args.kinematic_lr_scale if name == "kinematic" else 1)
    for name in modules
  }
  config["learning_rate_by_module"] = learning_rates
  rollout_weights = RolloutWeights(
    {
      "rollout": cfg["loss"]["rollout_total"],
      "command_fk": args.command_fk_gradient_ratio,
      "delay_aware": args.delay_aware_gradient_ratio,
    }
  )
  if labels:
    config["rollout"] = {
      "manifest_sha256": labels.manifest_sha256,
      "horizons": ROLLOUT_HORIZONS,
      "objective_gradient_ratios": rollout_weights.ratios,
      "horizon_schedule": "first_tick_of_each_contiguous_bptt_chunk",
    }
  parameters = [parameter for group in modules.values() for parameter in group]
  optimizer = torch.optim.AdamW(
    [{"params": group, "lr": learning_rates[name]} for name, group in modules.items()],
    weight_decay=training["weight_decay"],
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
        train, rng.permutation(len(train)), args, arm_angle, labels
      ):
        nominal = None
        if executor is not None:
          q = state.state.q[:, -1]
          nominal = NominalState(q, torch.zeros_like(q), torch.zeros_like(q))
        for start, chunk in split_chunks(batch, args.bptt):
          optimizer.zero_grad(set_to_none=True)
          out, state, nominal, accepts, _, receipts = joint_chunk(
            policy,
            chunk,
            state,
            executor=executor,
            nominal=nominal,
            kinematic_bptt=args.kinematic_bptt,
          )
          masses = exposure(chunk)
          state = state.detach()
          if nominal is not None:
            nominal = nominal.detach()
          if not masses["directly_supervised_decisions"]:
            continue
          terms = joint_objectives(policy, fk, out, chunk)
          objective = weighted(terms, weights)
          rollout_counts = {}
          if receipts is not None:
            auxiliary, rollout_counts = rollout_objectives(policy, fk, receipts, chunk)
            objective = rollout_weights.combine(
              objective,
              auxiliary,
              rollout_counts,
              parameters,
              len(optimizer_chunks) + 1,
            )
            terms.update(auxiliary)
          if not bool(torch.isfinite(objective)):
            raise RuntimeError("Nonfinite joint objective")
          objective.backward()
          module_gradients = {
            name: torch.stack(
              [p.grad.norm() for p in group if p.grad is not None]
            ).norm()
            for name, group in modules.items()
          }
          grad = torch.nn.utils.clip_grad_norm_(
            parameters, training["gradient_clip"], error_if_nonfinite=True
          )
          with torch.no_grad():
            old_parameters = {
              name: [p.detach().clone() for p in group]
              for name, group in modules.items()
            }
            optimizer.step()
            module_updates = {
              name: torch.stack(
                [
                  (p - old).norm()
                  for p, old in zip(group, old_parameters[name], strict=True)
                ]
              ).norm()
              for name, group in modules.items()
            }
            update = torch.stack(list(module_updates.values())).norm()
          for key, value in masses.items():
            counts[key] += value
          for key, value in rollout_counts.items():
            counts[key] = counts.get(key, 0) + value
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
                "rollout_labels": rollout_counts,
                "student_admits": int(accepts.sum()),
                "gradient_norm": float(grad),
                "parameter_step_norm": float(update),
                "gradient_norm_by_module": {
                  name: float(value) for name, value in module_gradients.items()
                },
                "parameter_step_norm_by_module": {
                  name: float(value) for name, value in module_updates.items()
                },
                "learning_rate_by_module": learning_rates,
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
      if labels:
        config["rollout_calibration"] = rollout_weights.calibrated
        (args.out / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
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
  p.add_argument(
    "--reference-checkpoint",
    type=Path,
    help="Use a paired Reference-only checkpoint with the same Kinematic state.",
  )
  p.add_argument("--arm-angle-library", type=Path, required=True)
  p.add_argument(
    "--config", type=Path, default=Path("configs/mz2603_unified_policy.yaml")
  )
  p.add_argument("--out", type=Path, required=True)
  p.add_argument("--epochs", type=int, required=True)
  p.add_argument("--bptt", type=int, default=64)
  p.add_argument(
    "--kinematic-bptt",
    type=int,
    default=4,
    help="Truncate the IK-history gradient, carrying its values across boundaries.",
  )
  p.add_argument("--episode-batch", type=int, default=8)
  p.add_argument("--kinematic-lr-scale", type=float, default=1.0)
  p.add_argument("--device", default="cuda:0")
  p.add_argument("--rollout-pack-manifest", type=Path)
  p.add_argument("--command-fk-gradient-ratio", type=float, default=0.10)
  p.add_argument("--delay-aware-gradient-ratio", type=float, default=0.05)
  args = p.parse_args()
  if min(args.epochs, args.bptt, args.kinematic_bptt, args.episode_batch) < 1:
    p.error("Positive epoch, BPTT and batch sizes are required")
  if not np.isfinite(args.kinematic_lr_scale) or args.kinematic_lr_scale <= 0:
    p.error("Kinematic learning rate scale must be finite and positive")
  if args.rollout_pack_manifest and args.bptt < max(ROLLOUT_HORIZONS):
    p.error("Rollout chunks must support all four frozen horizons")
  ratios = (args.command_fk_gradient_ratio, args.delay_aware_gradient_ratio)
  if not np.isfinite(ratios).all() or min(ratios) < 0:
    p.error("Rollout gradient ratios must be finite and non-negative")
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
