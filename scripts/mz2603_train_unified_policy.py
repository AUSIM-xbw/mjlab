"""Supervised module pretraining on audited 200 Hz Teacher data."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import yaml
from mz2603_collect import REPO
from mz2603_teacher_acceptance import ASSET_URDF, CONFIG

from mjlab.tasks.mz2603_distillation.unified.dataset import (
  effective_bounds,
  fit_normalization,
  load_episode,
)
from mjlab.tasks.mz2603_distillation.unified.export import CONTRACT, STAT_KEYS
from mjlab.tasks.mz2603_distillation.unified.model import PARAMETER_COUNT, UnifiedPolicy
from mjlab.tasks.mz2603_distillation.unified.observation import JOINT_NAMES
from mjlab.tasks.mz2603_distillation.unified.pretraining import Metrics, Pretraining
from mjlab.tasks.mz2603_distillation.unified.response import (
  CachedResponses,
  calibrate_response,
  evaluate_response,
  response_objectives,
)
from mjlab.tasks.mz2603_distillation.unified.storage import (
  MappedEpisode,
  load_mapped_episode,
  mapped_columns,
)


def sha256(path):
  with path.open("rb") as f:
    return hashlib.file_digest(f, "sha256").hexdigest()


def load_split(paths, split, storage_root=None):
  episodes = (
    [load_episode(path) for path in paths]
    if storage_root is None
    else [load_mapped_episode(path, storage_root) for path in paths]
  )
  hashes = {ep.source_sha256 for ep in episodes}
  if len(episodes) != len(hashes) or any(ep.split != split for ep in episodes):
    raise ValueError(f"Expected unique {split} source recordings")
  return episodes, hashes


def verified_normalization(
  path, train_eps, train_sources, normalization_train=None, *, excluded_source=None
):
  """Reproduce a supplied statistics file from exact, already loaded Train packs."""
  indexed = list(zip(train_eps, train_sources, strict=True))
  if any(
    ep.split != "train" or ep.source_sha256 != info["source_sha256"]
    for ep, info in indexed
  ):
    raise ValueError("Normalization must be bound to audited optimizer Train packs")
  selected = indexed
  if normalization_train is not None:
    available = {
      info["pack_sha256"]
      for _, info in indexed
      if info["source_sha256"] != excluded_source
    }
    seen = set()
    for candidate in normalization_train:
      checksum = sha256(candidate)
      if checksum not in available:
        raise ValueError(
          f"Normalization anchor is outside the optimizer Train pack hashes: {candidate}"
        )
      if checksum in seen:
        raise ValueError(f"Duplicate normalization anchor Train pack: {candidate}")
      seen.add(checksum)
    selected = [(ep, info) for ep, info in indexed if info["pack_sha256"] in seen]
    if not selected:
      raise ValueError(
        "Normalization anchor must contain at least one optimizer Train pack"
      )
  options = path.read_bytes()
  supplied = json.loads(options)
  bounds = effective_bounds(
    CONFIG / "controller.yaml", CONFIG / "analytic_ik_service_node.yaml", ASSET_URDF
  )
  recomputed = fit_normalization((episode for episode, _ in selected), bounds)
  for key in STAT_KEYS:
    np.testing.assert_allclose(
      supplied[key],
      recomputed[key],
      rtol=1e-6,
      atol=1e-8,
      err_msg=f"Normalization Train sources cannot reproduce {key}",
    )
  return supplied, {
    "normalization_sha256": hashlib.sha256(options).hexdigest(),
    "normalization_fit_scope": "all_train"
    if normalization_train is None
    else "optimizer_train_subset",
    "normalization_train_sources": [dict(info) for _, info in selected],
  }


class Rows:
  """Store complete recordings, track exposure by actual optimizer input."""

  def __init__(self, episodes, stage, storage_root=None):
    columns = ("observation", *Pretraining.INPUTS[stage])
    if storage_root is None:
      self.arrays = {
        k: np.concatenate([ep.arrays[k] for ep in episodes]) for k in columns
      }
    else:
      mapped = [ep for ep in episodes if isinstance(ep, MappedEpisode)]
      if len(mapped) != len(episodes):
        raise ValueError("Disk-backed row storage requires mapped source episodes")
      self.arrays = mapped_columns(mapped, columns, storage_root)
    self.offsets = np.cumsum([0, *(len(ep) for ep in episodes)])
    supervision = Pretraining.SUPERVISION[stage]
    self.row_masks = {}
    for key in supervision:
      mask = self.arrays[key].astype(bool)
      if key == "reference_valid":
        mask &= self.arrays["reference_supervise"][:, None, None]
      self.row_masks[key] = mask
    self.eligible = np.flatnonzero(
      np.stack(
        [mask.reshape(len(mask), -1).any(1) for mask in self.row_masks.values()]
      ).any(0)
    )
    if not len(self.eligible):
      raise ValueError(f"No usable {stage} labels in the split")

  def batch(self, rows, device):
    return {
      k: torch.from_numpy(value[rows]).to(device) for k, value in self.arrays.items()
    }

  def exposure(self, visits):
    return {
      "eligible_decisions": int(len(self.eligible)),
      "unique_optimized_decisions": int(np.count_nonzero(visits)),
      "total_optimized_decisions": int(visits.sum()),
      "by_episode": [
        {
          "eligible": int(np.sum((self.eligible >= begin) & (self.eligible < end))),
          "unique": int(np.count_nonzero(visits[begin:end])),
          "visits": int(visits[begin:end].sum()),
        }
        for begin, end in zip(self.offsets[:-1], self.offsets[1:], strict=True)
      ],
      "supervised_elements": {
        k: {
          "unique": int(mask[visits > 0].sum()),
          "visits": int((mask.reshape(len(mask), -1).sum(1) * visits).sum()),
        }
        for k, mask in self.row_masks.items()
      },
    }


def weighted(terms, weights):
  return sum(terms[k] * weights[k] for k in terms)


@torch.inference_mode()
def evaluate(stage, data, weights, batch_size, device):
  scores = Metrics()
  sums = {}
  for rows in np.array_split(
    data.eligible, (len(data.eligible) + batch_size - 1) // batch_size
  ):
    terms = stage.losses(data.batch(rows, device), scores)
    for k, v in terms.items():
      sums[k] = sums.get(k, 0.0) + float(v.cpu()) * len(rows)
  means = {k: v / len(data.eligible) for k, v in sums.items()}
  return {
    "teacher_forced_objective": sum(v * weights[k] for k, v in means.items()),
    "losses": means,
    "physical_units": scores.summary(),
  }


def save_checkpoint(
  path, stage, optimizer, config, exposure, validation, step, source_hashes
):
  torch.save(
    {
      "policy_contract": CONTRACT,
      "joint_names": JOINT_NAMES,
      "policy_state_dict": stage.policy.state_dict(),
      "optimizer_state_dict": optimizer.state_dict(),
      "stage": stage.stage,
      "step": step,
      "expanded_config": config,
      "source_hashes": source_hashes,
      "split": {
        "train": config["train_sources"],
        "validation": config["validation_sources"],
      },
      "training_exposure": exposure,
      "validation_e1": validation,
    },
    path,
  )


def train(args):
  cfg = yaml.safe_load(args.config.read_text())
  options = cfg["training"]
  seed = args.seed if args.seed is not None else int(options["seed"])
  torch.manual_seed(seed)
  precision = "highest" if args.response_cache else "high"
  torch.set_float32_matmul_precision(precision)
  rng = np.random.default_rng(seed)
  response_rng = np.random.default_rng(np.random.SeedSequence([seed, 1]))
  calibration_rng = np.random.default_rng(np.random.SeedSequence([seed, 2]))
  train_eps, train_hashes = load_split(args.train, "train", args.storage_root)
  val_eps, val_hashes = load_split(args.validation, "validation", args.storage_root)
  if train_hashes & val_hashes:
    raise ValueError("Train and Validation overlap by original recording SHA-256")
  sources = {
    f"{name}_sources": [
      {
        "pack": str(ep.path.resolve()),
        "source_sha256": ep.source_sha256,
        "pack_sha256": sha256(ep.path),
        "decisions": len(ep),
      }
      for ep in episodes
    ]
    for name, episodes in zip(
      ("train", "validation"), (train_eps, val_eps), strict=True
    )
  }
  train_rows = Rows(train_eps, args.stage, args.storage_root)
  validation = Rows(val_eps, args.stage, args.storage_root)
  response = None
  if args.response_cache:
    response = CachedResponses(
      args.response_cache,
      sources["train_sources"],
      train_eps,
      train_rows.offsets,
      args.response_held_source,
    )
    low, high = train_rows.offsets[response.held_episode : response.held_episode + 2]
    eligible = train_rows.eligible
    train_rows.eligible = eligible[(eligible < low) | (eligible >= high)]
    if not len(train_rows.eligible):
      raise ValueError(
        "No action labels remain after reserving a complete Train source"
      )
  normal, normalization_record = verified_normalization(
    args.normalization,
    train_eps,
    sources["train_sources"],
    args.normalization_train,
    excluded_source=response.reserved_source if response is not None else None,
  )
  policy = UnifiedPolicy(**{key: normal[key] for key in STAT_KEYS})
  if args.initial_checkpoint:
    saved = torch.load(args.initial_checkpoint, map_location="cpu", weights_only=True)
    if (
      saved["policy_contract"] != CONTRACT or tuple(saved["joint_names"]) != JOINT_NAMES
    ):
      raise ValueError(
        "Pretraining requires a checkpoint from the frozen Unified Policy"
      )
    state = saved["policy_state_dict"]
    if any(not torch.equal(getattr(policy, key), state[key]) for key in STAT_KEYS):
      raise ValueError(
        "The initialization checkpoint uses different normalization/bounds"
      )
    policy.load_state_dict(state)
  if sum(p.numel() for p in policy.parameters()) != PARAMETER_COUNT:
    raise RuntimeError("Frozen parameter count changed")
  stage = Pretraining(args.stage, policy.to(args.device), args.device)
  lr = (
    args.learning_rate
    if args.learning_rate is not None
    else float(options["learning_rate"])
  )
  clip = float(options["gradient_clip"])
  optimizer = torch.optim.AdamW(
    stage.parameters, lr=lr, weight_decay=options["weight_decay"]
  )
  weights = cfg["loss"]["base"] | {
    "ref_consistency": float(cfg["loss"]["ref_consistency"])
  }
  response_settings = None
  if response is not None:
    response_weights = dict.fromkeys(("response_q", "response_v"), 0.0)
    calibration = None
    if args.response_gradient_ratio:
      response_weights, calibration = calibrate_response(
        stage,
        train_rows,
        response,
        calibration_rng,
        args.device,
        args.response_gradient_ratio,
      )
    weights.update(response_weights)
    response_settings = {
      "cache_manifest": str(args.response_cache.resolve()),
      "cache_manifest_sha256": response.manifest_sha256,
      "cache_files": response.files,
      "response_fitting_enabled": bool(args.response_gradient_ratio),
      "batch_size_requested": args.response_batch_size,
      "response_gradient_ratio_per_mode": args.response_gradient_ratio,
      "weights": response_weights,
      "calibration": calibration,
      "held_source_sha256": response.reserved_source,
      "held_source_scope": "excluded_from_action_and_response_optimizer_samples",
      "normalization_scope": "frozen_all_train_including_held_source"
      if args.normalization_train is None
      else normalization_record["normalization_fit_scope"],
      "held_scoring_scope": "diagnostic_only_never_model_selection",
      "sample_indices_file": "response_training_indices.npz",
    }
  expanded = (
    cfg
    | sources
    | normalization_record
    | {
      "effective_stage": args.stage,
      "seed": seed,
      "batch_size": args.batch_size,
      "epochs": args.epochs,
      "max_updates": args.max_updates,
      "learning_rate": lr,
      "device": args.device,
      "storage_backend": "memory" if args.storage_root is None else "verified_mmap",
      "float32_matmul_precision": precision,
      "effective_loss_weights": weights,
      "control_response": response_settings,
      "fk_position_scale_m": 0.05,
      "fk_rotation_scale_rad": 0.25,
      "initial_checkpoint_sha256": sha256(args.initial_checkpoint)
      if args.initial_checkpoint
      else None,
    }
  )
  args.out.mkdir(parents=True, exist_ok=False)
  (args.out / "config.yaml").write_text(yaml.safe_dump(expanded, sort_keys=False))
  history = [
    {"step": 0, **evaluate(stage, validation, weights, args.batch_size, args.device)}
  ]
  if response is not None:
    history[0]["held_response"] = evaluate_response(
      stage, train_rows, response, args.batch_size, args.device
    )
  exposure = np.zeros(int(train_rows.offsets[-1]), dtype=np.int32)
  selections, step, best = [], 0, float("inf")
  response_selections = []
  response_exposure = np.zeros(
    len(response.data_rows) if response is not None else 0, dtype=np.int32
  )
  source_hashes = {
    x["pack"]: x["pack_sha256"]
    for x in sources["train_sources"] + sources["validation_sources"]
  }
  if response is not None:
    source_hashes[str(args.response_cache.resolve())] = response.manifest_sha256
    source_hashes.update({item["path"]: item["sha256"] for item in response.files})
  started = perf_counter()
  with (args.out / "training_metrics.jsonl").open("x", buffering=1) as log:
    for epoch in range(1, args.epochs + 1):
      order = rng.permutation(train_rows.eligible)
      for begin in range(0, len(order), args.batch_size):
        rows = order[begin : begin + args.batch_size]
        batch = train_rows.batch(rows, args.device)
        optimizer.zero_grad(set_to_none=True)
        terms = stage.losses(batch)
        response_indices = np.empty(0, dtype=np.int64)
        if response is not None and args.response_gradient_ratio:
          response_indices = response.sample(args.response_batch_size, response_rng)
          response_batch = response.batch(train_rows, response_indices, args.device)
          derivative_terms, _ = response_objectives(stage.policy, response_batch)
          terms.update(derivative_terms)
        total = weighted(terms, weights)
        if not bool(torch.isfinite(total)):
          raise RuntimeError(f"Nonfinite loss before optimizer step {step + 1}")
        total.backward()
        gradient = torch.nn.utils.clip_grad_norm_(
          stage.parameters, clip, error_if_nonfinite=True
        )
        with torch.no_grad():
          before = [p.detach().clone() for p in stage.parameters]
          optimizer.step()
          update = sum(
            (p - old).square().sum()
            for p, old in zip(stage.parameters, before, strict=True)
          ).sqrt()
        step += 1
        exposure[rows] += 1
        selections.append(rows.copy())
        response_record = None
        if response is not None:
          response_selections.append(response_indices)
          response_exposure[response_indices] += 1
          response_record = response.coverage(response_indices)
        log.write(
          json.dumps(
            {
              "step": step,
              "epoch": epoch,
              "rows": len(rows),
              "lr": lr,
              "gradient_norm": float(gradient),
              "parameter_step_norm": float(update),
              "total": float(total.detach()),
              "losses": {k: float(v.detach()) for k, v in terms.items()},
              "supervised_elements": {
                k: int(m[rows].sum()) for k, m in train_rows.row_masks.items()
              },
              "response_samples": response_record,
            },
            allow_nan=False,
          )
          + "\n"
        )
        if args.max_updates is not None and step >= args.max_updates:
          break
      report = {
        "step": step,
        "epoch": epoch,
        **evaluate(stage, validation, weights, args.batch_size, args.device),
      }
      if response is not None:
        report["held_response"] = evaluate_response(
          stage, train_rows, response, args.batch_size, args.device
        )
      history.append(report)
      budget = train_rows.exposure(exposure)
      if response is not None:
        budget["control_response"] = response.exposure(response_exposure)
      path = args.out / f"checkpoint_{step:07d}.pt"
      save_checkpoint(
        path, stage, optimizer, expanded, budget, report, step, source_hashes
      )
      report["checkpoint"] = path.name
      report["checkpoint_sha256"] = sha256(path)
      if report["teacher_forced_objective"] < best:
        best = report["teacher_forced_objective"]
        selected = path.name
      (args.out / "validation.json").write_text(
        json.dumps(history, indent=2, allow_nan=False) + "\n"
      )
      print(json.dumps({"stage": args.stage, **report}, allow_nan=False), flush=True)
      if args.max_updates is not None and step >= args.max_updates:
        break
  if response is not None:
    np.savez_compressed(
      args.out / "response_training_indices.npz",
      response_rows=np.concatenate(response_selections),
      response_batch_offsets=np.cumsum([0, *(len(x) for x in response_selections)]),
      response_visits=response_exposure,
      response_episode_rows=response.episode_rows,
      response_cache_rows=response.cache_rows,
      response_data_rows=response.data_rows,
      response_held_rows=response.held,
    )
  np.savez_compressed(
    args.out / "training_indices.npz",
    rows=np.concatenate(selections),
    batch_offsets=np.cumsum([0, *(len(x) for x in selections)]),
    episode_offsets=train_rows.offsets,
    visits=exposure,
  )
  (args.out / "training_exposure.json").write_text(json.dumps(budget, indent=2) + "\n")
  (args.out / "result.json").write_text(
    json.dumps(
      {
        "stage": args.stage,
        "updates": step,
        "selected_pretraining_checkpoint": selected,
        "selection_scope": "teacher_forced_validation_e1",
        "elapsed_s": perf_counter() - started,
      },
      indent=2,
    )
    + "\n"
  )


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--stage", choices=tuple(Pretraining.INPUTS), required=True)
  parser.add_argument(
    "--storage-root", type=Path, help="Verified disk-backed array cache"
  )
  parser.add_argument("--train", type=Path, nargs="+", required=True)
  parser.add_argument("--validation", type=Path, nargs="+", required=True)
  parser.add_argument("--normalization", type=Path, required=True)
  parser.add_argument(
    "--normalization-train",
    type=Path,
    nargs="+",
    help="Exact optimizer Train packs used for normalization; defaults to all --train packs",
  )
  parser.add_argument("--initial-checkpoint", type=Path)
  parser.add_argument(
    "--config", type=Path, default=REPO / "configs/mz2603_unified_policy.yaml"
  )
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument("--batch-size", type=int, default=1024)
  parser.add_argument("--epochs", type=int, required=True)
  parser.add_argument(
    "--max-updates", type=int, help="Limit the nominal optimizer update budget"
  )
  parser.add_argument("--learning-rate", type=float)
  parser.add_argument("--seed", type=int)
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument(
    "--response-cache", type=Path, help="Train-only response cache manifest"
  )
  parser.add_argument(
    "--response-gradient-ratio",
    type=float,
    default=0.0,
    help="Positive value enables calibrated q/v response fitting; zero scores only",
  )
  parser.add_argument("--response-batch-size", type=int, default=128)
  parser.add_argument(
    "--response-held-source",
    help="SHA-256 of the Train source reserved for held scoring",
  )
  args = parser.parse_args()
  if args.epochs < 1 or args.batch_size < 1:
    parser.error("Positive epoch and batch counts are required")
  if args.max_updates is not None and args.max_updates < 1:
    parser.error("Require a positive update budget")
  if not np.isfinite(args.response_gradient_ratio) or args.response_gradient_ratio < 0:
    parser.error("Response gradient ratio must be finite and nonnegative")
  if args.response_batch_size < 2:
    parser.error("Response batch size must cover both q and v")
  if args.response_cache and args.stage != "control":
    parser.error("Response cache is only supported in Control pretraining")
  if not args.response_cache and (
    args.response_gradient_ratio or args.response_held_source
  ):
    parser.error("Response gradient ratio and held source require --response-cache")
  train(args)


if __name__ == "__main__":
  main()
