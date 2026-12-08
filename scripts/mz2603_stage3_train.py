"""Continue frozen R8 with paired MZ2603 Stage 3 objectives."""

import argparse
import hashlib
import json
from functools import partial
from pathlib import Path

import numpy as np
import torch
import yaml
from mz2603_root_cause_training import (
  CONTROLLER,
  R8_SHA256,
  ROOT,
  STAGE,
  digest,
  read,
  write,
)
from mz2603_stage3_probes import make_auxiliary

from mjlab.tasks.mz2603_distillation.dagger import mixed_batches, training_episodes
from mjlab.tasks.mz2603_distillation.sequence_dataset import (
  TraceEpisode,
  episode_groups,
  group_chunks,
)
from mjlab.tasks.mz2603_distillation.training import fit

STUDY = STAGE.parent / "stage3"
CONFIG = ROOT / "configs/mz2603_stage3.yaml"
R8 = STAGE / "training/round8/latest.pt"
CONTROL = ("control_q", "control_v")
FK = ("fk_position", "fk_rotation")
CONSISTENCY = ("ref_consistency",)
GROUPS = {
  "calibration": CONTROL + FK + CONSISTENCY,
  "S1": (),
  "S2": CONTROL,
  "S3": FK + CONSISTENCY,
  "S4": CONTROL + FK + CONSISTENCY,
  "S5": (),
  "FK": FK,
  "consistency": CONSISTENCY,
}


def base_inputs():
  if digest(R8) != R8_SHA256:
    raise ValueError("R8 checkpoint has changed")
  baseline = R8.parent
  mixture = read(baseline / "mixture.json")
  manifest = Path(mixture["train_manifest"])
  quality = mixture["quality_manifests"]
  latest = mixture["latest_quality_manifests"]
  frozen = quality | latest | {str(manifest): mixture["train_manifest_sha256"]}
  if any(digest(Path(path)) != sha for path, sha in frozen.items()):
    raise ValueError("A frozen R8 data manifest has changed")
  cfg = yaml.safe_load((baseline / "config.yaml").read_text())
  episodes = training_episodes(
    manifest, list(map(Path, quality)), list(map(Path, latest))
  )
  return cfg, mixture, episodes


def calibrated_weights(config, rows):
  records = [row["unweighted_loss_gradient_l2"] for row in rows]
  baseline = float(np.median([record["baseline"] for record in records]))
  weights = {}
  for name, setting in config["gradient_budget"].items():
    values = [record[name] for record in records if record.get(name, 0) > 0]
    if not values:
      raise RuntimeError(f"Train calibration did not exercise {name}")
    gradient = float(np.median(values))
    weights[name] = {
      "weight": min(setting["max_weight"], setting["fraction"] * baseline / gradient),
      "unweighted_gradient_median_l2": gradient,
      "calibration_batches": len(values),
    }
  return {"baseline_gradient_median_l2": baseline, "objectives": weights}


def sample_digest(rows):
  ids = (
    "source",
    "group_sha256",
    "tick_offset",
    "batch_ticks",
    "valid_action_axis_labels",
  )
  hashes = hashlib.sha256()
  for row in rows:
    hashes.update((json.dumps([row[k] for k in ids]) + "\n").encode())
  return hashes.hexdigest()


def recovery_inputs(quality, base, mixture):
  report = read(quality)
  if report["train_manifest_sha256"] != mixture["train_manifest_sha256"]:
    raise ValueError("Recovery episodes must use the same frozen Train recording split")
  parents = {
    str(episode.directory.resolve())
    for episode in base
    if episode.meta.get("data_source", "bc") == "bc"
  }
  compatible = base[0].meta["provenance"]["ik_config"]
  episodes = [
    TraceEpisode(Path(report["input"]) / name) for name in report["usable_episodes"]
  ]
  if not episodes or any(
    e.meta["data_source"] != "dagger"
    or str(Path(e.meta["bc_parent"]).resolve()) not in parents
    or e.meta["provenance"]["ik_config"] != compatible
    or "teacher_recovery_ticks" not in e.meta
    for e in episodes
  ):
    raise ValueError("Recovery input lacks checked intervention histories")
  if len({e.meta["bc_parent"] for e in episodes}) != len(episodes):
    raise ValueError("Recovery inputs repeat a Train recording")
  return episodes


def recovery_batches(
  episodes, batch_size, steps, device, rng, *, recovery, recovery_settings, mixed
):
  """Replace a fixed share of DAgger updates; preserve all causal stream histories."""
  paths = {episode.directory for episode in recovery}
  base = [episode for episode in episodes if episode.directory not in paths]
  recovery_rng = np.random.default_rng(recovery_settings["sampler_seed"])

  def stream():
    while True:
      for group in episode_groups(
        recovery,
        recovery_settings["training_batch_size"],
        recovery_rng,
        align_takeovers=True,
      ):
        for offset, batch in enumerate(
          group_chunks(group, steps, device, align_takeovers=True)
        ):
          yield "dagger_recovery", offset == 0, batch

  intervention = stream()
  n_dagger = n_recovery = 0
  for source, first, batch in mixed(base, batch_size, steps, device, rng):
    if source != "bc" and batch["learning"].any():
      n_dagger += 1
      if n_recovery < round(n_dagger * recovery_settings["dagger_update_fraction"]):
        # Keep the abandoned window's recurrent state advancing in its lane.
        # Preserve the original mask for the mixed stream's budget accounting.
        yield source, first, batch | {"learning": np.zeros_like(batch["learning"])}
        for item in intervention:
          yield item
          if item[2]["learning"].any():
            break
        n_recovery += 1
        continue
    yield source, first, batch


def verify_recovery_pair(rows, reference, fraction):
  keys = (
    "source",
    "group_sha256",
    "tick_offset",
    "batch_ticks",
    "valid_action_axis_labels",
    "lr_used",
  )
  expected = [
    json.loads(line)
    for line in (reference / "training_metrics.jsonl").read_text().splitlines()
  ]
  replaced = 0
  for actual, base in zip(rows, expected, strict=True):
    if actual["source"] == "dagger_recovery":
      if (
        not base["source"].startswith("dagger") or actual["lr_used"] != base["lr_used"]
      ):
        raise ValueError("A recovery update changed the BC sequence or learning rate")
      replaced += 1
    elif any(actual[k] != base[k] for k in keys):
      raise ValueError(
        "Recovery and its control differ outside the replaced DAgger updates"
      )
  requested = round(
    sum(row["source"].startswith("dagger") for row in expected) * fraction
  )
  if replaced != requested:
    raise ValueError("The actual recovery share differs from the paired budget")
  return replaced


def train(args):
  config = yaml.safe_load(args.config.read_text())
  run_name = args.run_name or args.group
  if Path(run_name).name != run_name or run_name in (".", ".."):
    raise ValueError("Run name must be one directory name")
  if args.response_cross_weight is not None:
    if not np.isfinite(args.response_cross_weight) or args.response_cross_weight < 0:
      raise ValueError("Cross-joint loss weight must be finite and nonnegative")
    config["response_cross_weight_override"] = args.response_cross_weight
  cfg, mixture, episodes = base_inputs()
  calibration = args.group == "calibration"
  run_settings = config["training"].copy()
  mixture["stage3_dagger_batch_size"] = run_settings.pop("dagger_batch_size")
  seed = run_settings["seed"] if args.seed is None else args.seed
  budget = args.updates or config["calibration_updates" if calibration else "updates"]
  if budget <= 0:
    raise ValueError("The optimizer budget must be positive")
  out = args.study / f"seed_{seed}" / run_name
  out.mkdir(parents=True, exist_ok=False)
  cfg["training"].update(
    run_settings,
    seed=seed,
    schedule_updates=budget,
    restart_schedule=True,
    restart_optimizer=False,
    gradient_probes=budget if calibration else 0,
    measure_parameter_step=True,
  )
  additions = GROUPS[args.group]
  batches = partial(
    mixed_batches,
    dagger_fraction=mixture["dagger_update_fraction"],
    latest_fraction=mixture["latest_dagger_update_fraction"],
    dagger_batch_size=mixture["stage3_dagger_batch_size"],
  )
  reference = None
  if args.group == "S5":
    if args.recovery_quality is None or args.recovery_objectives is None:
      raise ValueError(
        "S5 requires a checked Train recovery set and a chosen loss group"
      )
    additions = GROUPS[args.recovery_objectives]
    recovery = recovery_inputs(args.recovery_quality, episodes, mixture)
    reference = args.recovery_reference or out.parent / args.recovery_objectives
    baseline = read(reference / "result.json")
    if (baseline["optimizer_updates"], baseline["seed"]) != (budget, seed):
      raise ValueError(
        "Recovery requires a finished control group with matching seed and budget"
      )
    settings = config["recovery"] | {"sampler_seed": seed ^ 0x376A}
    mixture["stage3_recovery"] = {
      "quality": str(args.recovery_quality.resolve()),
      "quality_sha256": digest(args.recovery_quality),
      "objectives_like": args.recovery_objectives,
      "control_checkpoint_sha256": baseline["checkpoint_sha256"],
      "settings": settings,
    }
    batches = partial(
      recovery_batches, recovery=recovery, recovery_settings=settings, mixed=batches
    )
    episodes += recovery
  aux = None
  if additions:
    if calibration:
      weights = dict.fromkeys(additions, 0.0)
      cfg["training"].update(learning_rate=0.0, save_every_updates=0)
    else:
      chosen = read(args.weights or args.study / "calibrated_weights.json")[
        "objectives"
      ]
      weights = {name: chosen[name]["weight"] for name in additions}
    cfg["loss"]["integration"].update(weights)
    aux = make_auxiliary(config, additions, episodes, args.study, seed, args.device)
  if reference is not None and cfg["loss"]["integration"] != baseline["weights"]:
    raise ValueError("Recovery and its paired control use different loss weights")
  (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
  (out / "objectives.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
  write(out / "mixture.json", mixture)
  original = torch.load(R8, map_location="cpu", weights_only=True)
  recipe = {
    "group": args.group,
    "run_name": run_name,
    "seed": seed,
    "optimizer_updates": budget,
    "initial_checkpoint_sha256": R8_SHA256,
    "initial_optimizer_step": original["updates"],
    "configuration_sha256": digest(out / "config.yaml"),
    "objective_configuration_sha256": digest(out / "objectives.yaml"),
    "data_index_sha256": digest(out / "mixture.json"),
  }
  write(out / "recipe.json", recipe)
  try:
    fit(
      cfg,
      episodes,
      out / "mixture.json",
      out,
      args.device,
      CONTROLLER,
      resume=R8,
      stage="integration",
      max_updates=original["updates"] + budget,
      start_new_epoch=True,
      batches_fn=batches,
      auxiliary=aux,
    )
  finally:
    if aux is not None:
      aux.close()
  child = torch.load(out / "latest.pt", map_location="cpu", weights_only=True)
  rows = [
    json.loads(line)
    for line in (out / "training_metrics.jsonl").read_text().splitlines()
  ]
  if child["updates"] != original["updates"] + budget or len(rows) != budget:
    raise RuntimeError("The actual optimization budget differs from the recipe")
  if digest(R8) != R8_SHA256 or any(
    not torch.equal(v, child["model"][n])
    for n, v in original["model"].items()
    if n.startswith("normalizer.")
  ):
    raise RuntimeError("Frozen R8 checkpoint or normalization has changed")
  if reference is not None:
    recipe["paired_recovery_updates"] = verify_recovery_pair(
      rows, reference, settings["dagger_update_fraction"]
    )
  write(
    out / "result.json",
    recipe
    | {
      "checkpoint_sha256": digest(out / "latest.pt"),
      "actual_sample_order_sha256": sample_digest(rows),
      "weights": cfg["loss"]["integration"],
      "exposure": read(out / "training_exposure.json"),
      "mean_gradient_l2": float(np.mean([row["grad_norm"] for row in rows])),
      "clip_fraction": float(
        np.mean([row["grad_norm"] > cfg["training"]["gradient_clip"] for row in rows])
      ),
      "auxiliary_counts": {
        key: sum(row.get(key, 0) for row in rows)
        for key in rows[0]
        if key.startswith("stage3_")
      },
    },
  )
  if calibration:
    args.study.mkdir(parents=True, exist_ok=True)
    write(
      args.study / "calibrated_weights.json",
      calibrated_weights(config, rows)
      | {
        "configuration_sha256": digest(out / "objectives.yaml"),
        "calibration_training_log_sha256": digest(out / "training_metrics.jsonl"),
      },
    )


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("group", choices=GROUPS)
  parser.add_argument("--config", type=Path, default=CONFIG)
  parser.add_argument("--study", type=Path, default=STUDY)
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--seed", type=int)
  parser.add_argument("--updates", type=int)
  parser.add_argument("--weights", type=Path)
  parser.add_argument("--run-name")
  parser.add_argument("--response-cross-weight", type=float)
  parser.add_argument("--recovery-quality", type=Path)
  parser.add_argument("--recovery-reference", type=Path)
  parser.add_argument(
    "--recovery-objectives", choices=("S1", "S2", "S3", "S4", "FK", "consistency")
  )
  train(parser.parse_args())


if __name__ == "__main__":
  main()
