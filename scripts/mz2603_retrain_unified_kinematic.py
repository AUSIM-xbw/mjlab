"""Compare equal-update Teacher-forced and Student-history IK pretraining."""

import argparse
import json
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import yaml
from mz2603_measure_unified_history import evaluate, prepare, replay
from mz2603_stream_unified_history import (
  apply_history,
  grouped_validation,
  streamed_history,
)
from mz2603_teacher_acceptance import CONFIG
from mz2603_train_unified_policy import (
  Rows,
  load_split,
  save_checkpoint,
  sha256,
  verified_normalization,
  weighted,
)

from mjlab.tasks.mz2603_distillation.unified.arm_angle import MeasuredArmAngles
from mjlab.tasks.mz2603_distillation.unified.export import STAT_KEYS, load_policy
from mjlab.tasks.mz2603_distillation.unified.pretraining import (
  Pretraining,
  kinematic_increment,
)
from mjlab.tasks.mz2603_distillation.unified.response import gradient_norm

VARIANTS = ("teacher_forced", "student_mix", "student_mix_temporal")


def source_records(episodes):
  return [
    {
      "pack": str(ep.path.resolve()),
      "source_sha256": ep.source_sha256,
      "pack_sha256": sha256(ep.path),
      "decisions": len(ep),
    }
    for ep in episodes
  ]


def temporal_loss(stage, data, batch, rows, student, history, device):
  """Compare actual successive IK increments with the same input history mode."""
  previous_rows, adjacent = data.preceding(rows)
  previous = data.batch(previous_rows, device)
  apply_history(previous["observation"], previous_rows[student], history, student)
  return kinematic_increment(
    stage.policy, batch, previous, torch.as_tensor(adjacent, device=device)
  )


def optimize(
  args, variant, data, episodes, validation, angle, seed_config, normalization
):
  device = args.device
  rng = np.random.default_rng(args.seed)
  pairing = np.random.default_rng(args.seed + 1)
  stage = Pretraining("kinematic", load_policy(args.checkpoint, device), device)
  training = seed_config.get("training", seed_config)
  weights = (
    seed_config["loss"]["base"]
    if "loss" in seed_config
    else seed_config["loss_weights"]
  )
  optimizer = torch.optim.AdamW(
    stage.parameters, lr=args.learning_rate, weight_decay=training["weight_decay"]
  )
  if args.resume_optimizer:
    optimizer.load_state_dict(
      torch.load(args.checkpoint, map_location=device, weights_only=True)[
        "optimizer_state_dict"
      ]
    )
    for group in optimizer.param_groups:
      group.update(lr=args.learning_rate, weight_decay=training["weight_decay"])
  train_eps, val_eps = episodes
  train_sources, val_sources = source_records(train_eps), source_records(val_eps)
  use_student = variant != "teacher_forced"
  fractions = (
    args.student_history_fractions or [0.5] * args.epochs
    if use_student
    else [0.0] * args.epochs
  )
  train_traces = (
    prepare(train_eps, angle, device)
    if use_student and args.storage_root is None
    else None
  )
  config = {
    **normalization,
    "variant": variant,
    "train_sources": train_sources,
    "validation_sources": val_sources,
    "initial_checkpoint_sha256": sha256(args.checkpoint),
    "arm_angle_library_sha256": sha256(args.arm_angle_library),
    "loss_weights": {
      key: weights[key]
      for key in ("ik", "elbow", "elbow_unit", "fk_position", "fk_rotation")
    },
    "learning_rate": args.learning_rate,
    "gradient_clip": training["gradient_clip"],
    "weight_decay": training["weight_decay"],
    "student_row_fraction": fractions[0] if len(set(fractions)) == 1 else None,
    "student_row_fraction_by_epoch": fractions,
    "optimizer_resumed": args.resume_optimizer,
    "seed": args.seed,
    "batch_size": args.batch_size,
    "epochs": args.epochs,
    "updates_per_epoch": args.updates_per_epoch,
    "device": device,
    "matmul_precision": torch.get_float32_matmul_precision(),
    "replay_episode_batch": (args.replay_episode_batch or len(train_eps))
    if args.storage_root
    else None,
    "replay_block_ticks": args.replay_block_ticks if args.storage_root else None,
  }
  source_hashes = {x["pack"]: x["pack_sha256"] for x in train_sources + val_sources}
  out = args.out / variant
  out.mkdir()
  (out / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
  exposures = np.zeros(int(data.offsets[-1]), dtype=np.int32)
  student_exposures = exposures.copy()
  batches, masks, summaries = [], [], []
  temporal_weight = None
  use_temporal = variant == "student_mix_temporal"
  total_temporal_elements = 0
  with (
    (out / "training_metrics.jsonl").open("x", buffering=1) as logs,
    ExitStack() as scratch,
  ):
    for epoch, fraction in enumerate(fractions, 1):
      history = None
      scratch.close()
      history_audit = None
      student_admits = None
      if fraction or use_temporal:
        stage.policy.eval()
        if args.storage_root is not None:
          directory = Path(
            scratch.enter_context(TemporaryDirectory(dir=args.storage_root))
          )
          context, history_audit = streamed_history(
            stage.policy,
            train_eps,
            angle,
            device,
            args.replay_episode_batch,
            directory / "rows",
            block_ticks=args.replay_block_ticks,
          )
          history = context["observation_suffix"]
          student_admits = history_audit["admitted"]
        else:
          _, _, admitted, observations = replay(
            stage.policy, train_traces, keep_observations=True
          )
          assert observations is not None
          history = torch.cat(
            [observations[lane, : len(ep)] for lane, ep in enumerate(train_eps)]
          )
          student_admits = int(admitted.sum())
      stage.policy.train()
      ordered = rng.permutation(data.eligible)
      if args.updates_per_epoch is not None:
        ordered = ordered[: args.updates_per_epoch * args.batch_size]
      for start in range(0, len(ordered), args.batch_size):
        rows = ordered[start : start + args.batch_size]
        batch = data.batch(rows, device)
        student = np.zeros(len(rows), dtype=bool)
        if history is not None:
          student[pairing.permutation(len(rows))[: int(len(rows) * fraction)]] = True
          apply_history(batch["observation"], rows[student], history, student)
        optimizer.zero_grad(set_to_none=True)
        terms = stage.losses(batch)
        total = weighted(terms, weights)
        temporal_elements = 0
        if use_temporal:
          assert history is not None
          derivative, temporal_elements = temporal_loss(
            stage, data, batch, rows, student, history, device
          )
          if temporal_elements:
            if temporal_weight is None:
              main_norm = gradient_norm(total, stage.parameters)
              derivative_norm = gradient_norm(derivative, stage.parameters)
              if (
                not np.isfinite([main_norm, derivative_norm]).all()
                or min(main_norm, derivative_norm) <= 0
              ):
                raise RuntimeError(
                  "Nonfinite or zero gradients during IK continuity calibration"
                )
              temporal_weight = (
                args.temporal_gradient_ratio * main_norm / derivative_norm
              )
              config["temporal"] = {
                "gradient_ratio": args.temporal_gradient_ratio,
                "weight": temporal_weight,
                "base_norm": main_norm,
                "temporal_norm": derivative_norm,
                "normalized_by": "v_max * 5 ms",
              }
              (out / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
            terms["temporal"] = derivative
            total = total + temporal_weight * derivative
            total_temporal_elements += temporal_elements
        if not bool(torch.isfinite(total)):
          raise RuntimeError("Kinematic continuation produced a nonfinite loss")
        total.backward()
        gradient = torch.nn.utils.clip_grad_norm_(
          stage.parameters, config["gradient_clip"], error_if_nonfinite=True
        )
        with torch.no_grad():
          before = [weight.detach().clone() for weight in stage.parameters]
          optimizer.step()
          delta = (
            torch.stack(
              [
                (weight - old).square().sum()
                for weight, old in zip(stage.parameters, before, strict=True)
              ]
            )
            .sum()
            .sqrt()
          )
        exposures[rows] += 1
        student_exposures[rows[student]] += 1
        batches.append(rows)
        masks.append(student)
        logs.write(
          json.dumps(
            {
              "step": len(batches),
              "epoch": epoch,
              "rows": len(rows),
              "student_history_rows": int(student.sum()),
              "temporal_pair_elements": temporal_elements,
              "supervised_elements": {
                key: int(mask[rows].sum()) for key, mask in data.row_masks.items()
              },
              "total": float(total.detach()),
              "losses": {k: float(v.detach()) for k, v in terms.items()},
              "learning_rate": args.learning_rate,
              "gradient_norm": float(gradient),
              "parameter_step_norm": float(delta),
            },
            allow_nan=False,
          )
          + "\n"
        )
      stage.policy.eval()
      if args.storage_root is not None:
        report = grouped_validation(
          stage.policy, val_eps, angle, device, args.replay_episode_batch
        )
      else:
        report, _ = evaluate(stage.policy, val_eps, angle, device, batch=validation)
      summary = {
        "epoch": epoch,
        "step": len(batches),
        "student_history_fraction": fraction,
        "history_checkpoint_sha256": (
          summaries[-1]["checkpoint_sha256"]
          if summaries
          else config["initial_checkpoint_sha256"]
        )
        if history is not None
        else None,
        "train_student_admitted": student_admits,
        "training_replay": history_audit,
        "validation": report,
      }
      exposure = {
        "all": data.exposure(exposures),
        "student_history": data.exposure(student_exposures),
        "total_temporal_pair_elements": total_temporal_elements,
      }
      checkpoint = out / f"checkpoint_{len(batches):07d}.pt"
      save_checkpoint(
        checkpoint,
        stage,
        optimizer,
        config,
        exposure,
        report,
        len(batches),
        source_hashes,
      )
      summary.update(checkpoint=checkpoint.name, checkpoint_sha256=sha256(checkpoint))
      summaries.append(summary)
      (out / "validation.json").write_text(
        json.dumps(summaries, indent=2, allow_nan=False) + "\n"
      )
      print(json.dumps({"variant": variant, **summary}, allow_nan=False), flush=True)
  np.savez_compressed(
    out / "training_indices.npz",
    rows=np.concatenate(batches),
    use_student_history=np.concatenate(masks),
    batch_offsets=np.cumsum([0, *(len(rows) for rows in batches)]),
    episode_offsets=data.offsets,
    visits=exposures,
    student_visits=student_exposures,
  )
  (out / "training_exposure.json").write_text(json.dumps(exposure, indent=2) + "\n")
  return summaries[-1]


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--train", nargs="+", type=Path, required=True)
  p.add_argument("--validation", nargs="+", type=Path, required=True)
  p.add_argument("--checkpoint", type=Path, required=True)
  p.add_argument("--arm-angle-library", type=Path, required=True)
  p.add_argument("--out", type=Path, required=True)
  p.add_argument(
    "--variant",
    action="append",
    choices=VARIANTS,
    help="Run one continuation or both with the same initialization and row order.",
  )
  p.add_argument("--epochs", type=int, default=3)
  p.add_argument("--student-history-fractions", type=float, nargs="+")
  p.add_argument("--resume-optimizer", action="store_true")
  p.add_argument("--batch-size", type=int, default=512)
  p.add_argument("--updates-per-epoch", type=int)
  p.add_argument("--learning-rate", type=float, default=0.00015)
  p.add_argument("--temporal-gradient-ratio", type=float, default=0.15)
  p.add_argument("--seed", type=int, default=26031208)
  p.add_argument("--device", default="cuda:0")
  p.add_argument(
    "--storage-root", type=Path, help="Disk-backed source and replay storage"
  )
  p.add_argument(
    "--replay-episode-batch",
    type=int,
    help="Optional lane count ablation; default keeps the original full batch width",
  )
  p.add_argument("--replay-block-ticks", type=int, default=256)
  p.add_argument("--normalization", type=Path)
  p.add_argument("--normalization-train", nargs="+", type=Path)
  args = p.parse_args()
  if args.epochs < 1 or args.batch_size < 2 or args.learning_rate <= 0:
    p.error("Need positive epochs and learning rate, with at least two rows per batch")
  if args.student_history_fractions is not None and (
    len(args.student_history_fractions) != args.epochs
    or not all(0 <= fraction <= 1 for fraction in args.student_history_fractions)
  ):
    p.error("Provide one Student-history fraction in [0, 1] per epoch")
  if args.replay_block_ticks < 1 or (
    args.replay_episode_batch is not None and args.replay_episode_batch < 1
  ):
    p.error("Replay block length and optional episode width must be positive")
  if not np.isfinite(args.temporal_gradient_ratio) or args.temporal_gradient_ratio <= 0:
    p.error("Expected a positive, finite temporal calibration ratio")
  if args.updates_per_epoch is not None and args.updates_per_epoch < 1:
    p.error("An explicit update budget must be positive")
  if (args.normalization is None) != (args.normalization_train is None):
    p.error(
      "Continuation with an explicit normalization anchor requires both arguments"
    )
  train, train_hashes = load_split(args.train, "train", storage_root=args.storage_root)
  validation, val_hashes = load_split(
    args.validation, "validation", storage_root=args.storage_root
  )
  if train_hashes & val_hashes:
    raise ValueError("Train and Validation sources overlap")
  checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
  if checkpoint["stage"] != "kinematic":
    raise ValueError("Initialize from isolated Kinematic weights")
  initialization_sources = {x["source_sha256"] for x in checkpoint["split"]["train"]}
  if train_hashes != initialization_sources and (
    not initialization_sources.issubset(train_hashes) or args.normalization is None
  ):
    raise ValueError(
      "Widening requires the original Train recordings and an explicit anchor"
    )
  normalization = {
    key: checkpoint["expanded_config"][key]
    for key in (
      "normalization_sha256",
      "normalization_fit_scope",
      "normalization_train_sources",
    )
    if key in checkpoint["expanded_config"]
  }
  if args.normalization is not None:
    normal, normalization = verified_normalization(
      args.normalization, train, source_records(train), args.normalization_train
    )
    prior = checkpoint["expanded_config"].get(
      "normalization_train_sources", checkpoint["split"]["train"]
    )
    if {x["source_sha256"] for x in prior} != {
      x["source_sha256"] for x in normalization["normalization_train_sources"]
    }:
      raise ValueError(
        "Normalization anchor must name the initialization's original fit sources"
      )
    for key in STAT_KEYS:
      np.testing.assert_array_equal(
        checkpoint["policy_state_dict"][key].cpu().numpy(),
        np.asarray(normal[key], np.float32),
      )
  torch.set_float32_matmul_precision("high")
  data = Rows(train, "kinematic", storage_root=args.storage_root)
  if (
    args.updates_per_epoch is not None
    and args.updates_per_epoch * args.batch_size > len(data.eligible)
  ):
    raise ValueError("Optimizer budget exceeds the available unique IK rows per epoch")
  args.out.mkdir(parents=True, exist_ok=False)
  with MeasuredArmAngles(
    args.arm_angle_library, CONFIG / "analytic_ik_service_node.yaml"
  ) as angle:
    val_trace = (
      prepare(validation, angle, args.device) if args.storage_root is None else None
    )
    results = {
      variant: optimize(
        args,
        variant,
        data,
        (train, validation),
        val_trace,
        angle,
        checkpoint["expanded_config"],
        normalization,
      )
      for variant in (args.variant or ("teacher_forced", "student_mix"))
    }
  (args.out / "result.json").write_text(
    json.dumps(results, indent=2, allow_nan=False) + "\n"
  )


if __name__ == "__main__":
  main()
