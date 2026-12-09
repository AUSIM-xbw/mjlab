"""Compare Reference-only training with Teacher and frozen Student IK inputs."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from mz2603_measure_unified_history import prepare, replay_reference_inputs
from mz2603_retrain_unified_kinematic import source_records
from mz2603_stream_unified_history import apply_history, context_rows, streamed_history
from mz2603_teacher_acceptance import ASSET_URDF, CONFIG, REPO
from mz2603_train_unified_policy import (
  Rows,
  load_split,
  save_checkpoint,
  sha256,
  verified_normalization,
  weighted,
  write_json,
)

from mjlab.tasks.mz2603_distillation.unified.arm_angle import MeasuredArmAngles
from mjlab.tasks.mz2603_distillation.unified.dataset import (
  STAT_KEYS,
  UnifiedEpisode,
  effective_bounds,
  fit_normalization,
)
from mjlab.tasks.mz2603_distillation.unified.export import load_policy
from mjlab.tasks.mz2603_distillation.unified.observation import SLICES
from mjlab.tasks.mz2603_distillation.unified.pretraining import Metrics, Pretraining

VARIANTS = ("teacher_history", "student_history")


def prefixes(episodes, ticks):
  return [
    UnifiedEpisode(
      path=ep.path,
      split=ep.split,
      source_sha256=ep.source_sha256,
      arrays={
        key: value[:ticks] if value.shape[:1] == (len(ep),) else value
        for key, value in ep.arrays.items()
      },
    )
    for ep in episodes
  ]


def student_inputs(
  policy,
  episodes,
  measured_elbow,
  device,
  folder,
  split,
  *,
  replay_episode_batch=None,
  replay_block_ticks=None,
):
  if replay_block_ticks is not None:
    history = folder / (split + "_student_reference_input")
    arrays, audit = streamed_history(
      policy,
      episodes,
      measured_elbow,
      device,
      replay_episode_batch,
      history,
      block_ticks=replay_block_ticks,
      reference=True,
    )
    return (
      arrays["observation_suffix"],
      arrays["student_ik_used"],
      arrays["student_elbow_used"],
      arrays["current_valid"],
    ), {"path": history.name, "sha256": sha256(history / "sha256.json"), **audit}
  batch = prepare(episodes, measured_elbow, device)
  obs, raw, admitted, (q, elbow, valid) = replay_reference_inputs(policy, batch)
  active = batch["active"]
  start = SLICES["ik_q"].start
  if not torch.equal(obs[..., :start], batch["observation"][..., :start]):
    raise RuntimeError(
      "Sequential IK replay unexpectedly changed physical or target input"
    )
  if not torch.equal(admitted[active], valid[active].flatten().bool()):
    raise RuntimeError(
      "Reference admission disagrees with the runtime current-node gate"
    )
  history = folder / (split + "_student_reference_input.npz")
  with history.open("xb") as store:
    np.savez_compressed(
      store,
      decision_ns=batch["decision_ns"][active].cpu().numpy(),
      source_ns=batch["source_ns"][active].cpu().numpy(),
      student_ik_candidate=raw[active].cpu().numpy(),
      student_ik_used=q[active].cpu().numpy(),
      student_elbow_used=elbow[active].cpu().numpy(),
      student_admitted=admitted[active].cpu().numpy(),
      observation=obs[active].cpu().numpy(),
      episode_offsets=np.cumsum([0, *(len(ep) for ep in episodes)]),
    )
  return (obs[active], q[active], elbow[active], valid[active]), {
    "path": history.name,
    "sha256": sha256(history),
    "decisions": int(active.sum()),
    "admitted": int(admitted[active].sum()),
    "held": int(active.sum()) - int(admitted[active].sum()),
    "per_recording": [int(n) for n in (admitted & active).sum(dim=1).cpu()],
  }


def losses(stage, data, rows, device, context, metrics=None):
  batch = data.batch(rows, device)
  if context is None:
    return stage.losses(batch, metrics)
  history, *kinematic = context
  apply_history(batch["observation"], rows, history)
  q, elbow, valid = (context_rows(value, rows, device) for value in kinematic)
  return stage.losses(batch, metrics, current_ik=(q, elbow, valid))


@torch.no_grad()
def evaluate(stage, data, batch_size, device, context, weights):
  score = Metrics()
  sums = dict.fromkeys(weights, 0.0)
  for start in range(0, len(data.eligible), batch_size):
    rows = data.eligible[start : start + batch_size]
    terms = losses(stage, data, rows, device, context, score)
    for key, value in terms.items():
      sums[key] += float(value) * len(rows)
  means = {key: v / len(data.eligible) for key, v in sums.items()}
  return {
    "objective": weighted(means, weights),
    "losses": means,
    "physical_units": score.summary(),
  }


def evaluate_histories(stage, data, batch_size, device, student_context, weights):
  return {
    name: evaluate(stage, data, batch_size, device, history, weights)
    for name, history in zip(VARIANTS, (None, student_context), strict=True)
  }


def fit(
  args, split_data, contexts, batches, epoch_ends, config, variant, initial_validation
):
  train, validation = split_data
  student_train, student_validation = contexts
  policy = load_policy(args.checkpoint, args.device)
  stage = Pretraining("reference", policy, args.device)
  train_context = student_train if variant == "student_history" else None
  weight = config["loss_weights"]
  optimizer = torch.optim.AdamW(
    stage.parameters, lr=config["learning_rate"], weight_decay=config["weight_decay"]
  )
  out = args.out / variant
  out.mkdir()
  expanded = config | {"variant": variant}
  (out / "config.yaml").write_text(yaml.safe_dump(expanded, sort_keys=False))

  visits = np.zeros(train.offsets[-1], dtype=np.int32)
  source_hashes = {
    source["pack"]: source["pack_sha256"]
    for split in ("train_sources", "validation_sources")
    for source in config[split]
  }
  history, epoch = [], 1
  with (out / "training_metrics.jsonl").open("x", buffering=1) as log:
    for step, rows in enumerate(batches, 1):
      optimizer.zero_grad(set_to_none=True)
      terms = losses(stage, train, rows, args.device, train_context)
      total = weighted(terms, weight)
      if not torch.isfinite(total):
        raise RuntimeError("Reference-only objective is nonfinite")
      total.backward()
      gradient = torch.nn.utils.clip_grad_norm_(
        stage.parameters, config["gradient_clip"], error_if_nonfinite=True
      )
      with torch.no_grad():
        prior_weights = [p.detach().clone() for p in stage.parameters]
        optimizer.step()
        delta = (
          torch.stack(
            [
              (p - old).square().sum()
              for p, old in zip(stage.parameters, prior_weights, strict=True)
            ]
          )
          .sum()
          .sqrt()
        )
      visits[rows] += 1
      log.write(
        json.dumps(
          {
            "step": step,
            "epoch": epoch,
            "learning_rate": config["learning_rate"],
            "decision_rows": len(rows),
            "gradient_norm": float(gradient),
            "parameter_step_norm": float(delta),
            "loss": float(total.detach()),
            "losses": {key: float(value.detach()) for key, value in terms.items()},
            "supervised_elements": {
              key: int(mask[rows].sum()) for key, mask in train.row_masks.items()
            },
          },
          allow_nan=False,
        )
        + "\n"
      )
      if step in epoch_ends:
        budget = train.exposure(visits)
        after = evaluate_histories(
          stage, validation, args.batch_size, args.device, student_validation, weight
        )
        name = (
          "checkpoint_final.pt" if step == len(batches) else f"checkpoint_{step:07d}.pt"
        )
        checkpoint = out / name
        save_checkpoint(
          checkpoint, stage, optimizer, expanded, budget, after, step, source_hashes
        )
        row = {
          "epoch": epoch,
          "step": step,
          "validation": after,
          "checkpoint": str(checkpoint.relative_to(args.out)),
          "checkpoint_sha256": sha256(checkpoint),
          "epoch_completed": step % config["updates_per_full_epoch"] == 0,
        }
        history.append(row)
        write_json(out / "validation.json", history)
        write_json(out / "training_exposure.json", budget)
        print(json.dumps({"variant": variant, **row}, allow_nan=False), flush=True)
        epoch += 1
  if any(
    p.grad is not None
    for module in (policy.kinematic, policy.control)
    for p in module.parameters()
  ):
    raise RuntimeError("Another policy module received Reference-only gradients")
  best = min(history, key=lambda row: row["validation"]["student_history"]["objective"])
  last = history[-1]
  return {
    "initial_validation": initial_validation,
    "final_validation": last["validation"],
    "final_checkpoint": last["checkpoint"],
    "final_checkpoint_sha256": last["checkpoint_sha256"],
    "best_student_history_epoch": best,
    "updates": len(batches),
  }


def main():
  cli = argparse.ArgumentParser(description=__doc__)
  cli.add_argument("--train", nargs="+", type=Path, required=True)
  cli.add_argument("--validation", nargs="+", type=Path, required=True)
  cli.add_argument("--checkpoint", type=Path, required=True)
  cli.add_argument("--arm-angle-library", type=Path, required=True)
  cli.add_argument("--out", type=Path, required=True)
  cli.add_argument(
    "--config", type=Path, default=REPO / "configs/mz2603_unified_policy.yaml"
  )
  cli.add_argument("--epochs", type=int, default=1)
  cli.add_argument("--variant", action="append", choices=VARIANTS)
  cli.add_argument("--consistency-weight", type=float)
  cli.add_argument("--batch-size", type=int, default=512)
  cli.add_argument("--max-updates", type=int)
  cli.add_argument("--normalization", type=Path)
  cli.add_argument("--normalization-train", nargs="+", type=Path)
  cli.add_argument("--seed", type=int)
  cli.add_argument("--device", default="cuda:0")
  cli.add_argument(
    "--storage-root", type=Path, help="Disk-backed source and replay storage"
  )
  cli.add_argument(
    "--replay-episode-batch",
    type=int,
    help="Optional lane count ablation; default keeps the original full batch width",
  )
  cli.add_argument("--replay-block-ticks", type=int, default=256)
  cli.add_argument(
    "--smoke-ticks", type=int, help="Use episode prefixes and one update per variant"
  )
  args = cli.parse_args()
  if (
    min(args.epochs, args.batch_size, args.smoke_ticks or 1) < 1
    or args.smoke_ticks == 0
    or args.max_updates is not None
    and args.max_updates < 1
  ):
    cli.error("Use positive epochs, batch size and smoke length")
  if args.consistency_weight is not None and not (
    np.isfinite(args.consistency_weight) and args.consistency_weight >= 0
  ):
    cli.error("Reference consistency weight must be finite and nonnegative")
  if (args.normalization is None) != (args.normalization_train is None):
    cli.error(
      "An explicit normalization anchor requires the stats and original Train packs"
    )
  if args.replay_block_ticks < 1 or (
    args.replay_episode_batch is not None and args.replay_episode_batch < 1
  ):
    cli.error("Replay block length and optional episode width must be positive")
  cfg = yaml.safe_load(args.config.read_text())
  options = cfg["training"]
  seed = args.seed if args.seed is not None else int(options["seed"])
  torch.manual_seed(seed)
  full_train, train_hashes = load_split(
    args.train, "train", storage_root=args.storage_root
  )
  full_val, val_hashes = load_split(
    args.validation, "validation", storage_root=args.storage_root
  )
  if train_hashes & val_hashes:
    raise ValueError("Train and Validation have overlapping recordings")
  frozen = load_policy(args.checkpoint, args.device)
  normalization = {
    "normalization_fit_scope": "all_train",
    "normalization_train_sources": source_records(full_train),
  }
  if args.normalization is not None:
    stats, normalization = verified_normalization(
      args.normalization,
      full_train,
      normalization["normalization_train_sources"],
      args.normalization_train,
    )
  else:
    bounds = effective_bounds(
      CONFIG / "controller.yaml", CONFIG / "analytic_ik_service_node.yaml", ASSET_URDF
    )
    stats = fit_normalization(full_train, bounds)
  for key in STAT_KEYS:
    np.testing.assert_allclose(
      getattr(frozen, key).cpu(), stats[key], rtol=1e-6, atol=1e-8
    )
  train_ep, val_ep = (
    (prefixes(full_train, args.smoke_ticks), prefixes(full_val, args.smoke_ticks))
    if args.smoke_ticks
    else (full_train, full_val)
  )
  row_storage = args.storage_root if args.smoke_ticks is None else None
  train, validation = (
    Rows(ep, "reference", storage_root=row_storage) for ep in (train_ep, val_ep)
  )
  replay_ticks = args.replay_block_ticks if args.storage_root is not None else None
  args.out.mkdir(parents=True, exist_ok=False)
  with MeasuredArmAngles(
    args.arm_angle_library, CONFIG / "analytic_ik_service_node.yaml"
  ) as angle:
    train_context, train_ik = student_inputs(
      frozen,
      train_ep,
      angle,
      args.device,
      args.out,
      "train",
      replay_episode_batch=args.replay_episode_batch,
      replay_block_ticks=replay_ticks,
    )
    val_context, validation_ik = student_inputs(
      frozen,
      val_ep,
      angle,
      args.device,
      args.out,
      "validation",
      replay_episode_batch=args.replay_episode_batch,
      replay_block_ticks=replay_ticks,
    )

  rng = np.random.default_rng(seed)
  orders = [
    rng.permutation(train.eligible)
    for _ in range(1 if args.smoke_ticks else args.epochs)
  ]
  batches = [
    order[start : start + args.batch_size]
    for order in orders
    for start in range(0, len(order), args.batch_size)
  ]
  if args.smoke_ticks:
    batches = batches[:1]
  elif args.max_updates is not None:
    batches = batches[: args.max_updates]
  per_epoch = (len(train.eligible) + args.batch_size - 1) // args.batch_size
  epoch_ends = set(range(per_epoch, len(batches), per_epoch)) | {len(batches)}
  index = args.out / "shared_training_indices.npz"
  np.savez_compressed(
    index,
    rows=np.concatenate(batches),
    batch_offsets=np.cumsum([0, *(len(x) for x in batches)]),
    episode_offsets=train.offsets,
    epoch_update_ends=np.asarray(sorted(epoch_ends)),
  )
  config = {
    key: options[key] for key in ("learning_rate", "weight_decay", "gradient_clip")
  } | {
    **normalization,
    "train_sources": source_records(train_ep),
    "validation_sources": source_records(val_ep),
    "initial_checkpoint_sha256": sha256(args.checkpoint),
    "arm_angle_library_sha256": sha256(args.arm_angle_library),
    "data_config_sha256": sha256(args.config),
    "loss_weights": {
      key: cfg["loss"]["base"][key] for key in ("ref_q", "ref_v", "validity")
    }
    | {
      "ref_consistency": cfg["loss"]["ref_consistency"]
      if args.consistency_weight is None
      else args.consistency_weight
    },
    "batch_size": args.batch_size,
    "updates_per_full_epoch": per_epoch,
    "optimizer_update_budget": len(batches),
    "device": args.device,
    "matmul_precision": torch.get_float32_matmul_precision(),
    "replay_episode_batch": args.replay_episode_batch,
    "replay_block_ticks": replay_ticks,
    "seed": seed,
    "smoke_ticks_per_recording": args.smoke_ticks,
    "shared_training_indices_sha256": sha256(index),
    "train_student_inputs": train_ik,
    "validation_student_inputs": validation_ik,
  }
  initial_validation = evaluate_histories(
    Pretraining("reference", frozen, args.device),
    validation,
    args.batch_size,
    args.device,
    val_context,
    config["loss_weights"],
  )
  result = {
    name: fit(
      args,
      (train, validation),
      (train_context, val_context),
      batches,
      epoch_ends,
      config,
      name,
      initial_validation,
    )
    for name in (args.variant or VARIANTS)
  }
  (args.out / "result.json").write_text(
    json.dumps(
      {
        "engineering_smoke_only": args.smoke_ticks is not None,
        "training_indices": index.name,
        "outcomes": result,
      },
      indent=2,
      allow_nan=False,
    )
    + "\n"
  )


if __name__ == "__main__":
  main()
