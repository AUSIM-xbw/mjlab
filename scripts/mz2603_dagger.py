"""Collect pure-Student physics rollouts with a sidecar Teacher or train on the mix."""

import argparse
import json
import subprocess
from contextlib import ExitStack
from functools import partial
from pathlib import Path

import numpy as np
import torch
import yaml
from mz2603_collect import (
  ASSET_URDF,
  COLLECTION_ERRORS,
  CONTROLLER_CONFIG,
  EXECUTOR_LIBRARY,
  IK_CONFIG,
  REPO,
  SCENE,
  TEACHER_LIBRARY,
  digest,
  finish_episode,
  run_batch,
  start_episode,
)

from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.mz2603_distillation import make_mz2603_distillation_env_cfg
from mjlab.tasks.mz2603_distillation.dagger import mixed_batches, training_episodes
from mjlab.tasks.mz2603_distillation.dataset import Episode
from mjlab.tasks.mz2603_distillation.training import fit, load_policy


def from_trace(path, prefix_seconds):
  meta = json.loads((path / "meta.json").read_text())
  with np.load(path / "targets.npz", allow_pickle=False) as raw:
    times = raw["available_ns"]
    stop = (
      len(times)
      if prefix_seconds is None
      else np.searchsorted(times, round(prefix_seconds * 1e9), side="right")
    )
    return Episode(
      meta["source"],
      meta["origin_ns"],
      meta["initial_stamp_ns"],
      meta["availability_source"],
      raw["stamp_ns"][:stop],
      times[:stop],
      raw["poses"][:stop],
      raw["q0"],
      raw["v0"],
      meta["measured_initial_roll"],
      meta.get("skipped_initial_targets", 0),
    )


@torch.inference_mode()
def collect(args):
  policy, checkpoint = load_policy(args.checkpoint, args.device)
  policy.eval()
  manifest = json.loads(args.manifest.read_text())
  paths = [(args.manifest.parent / path).resolve() for path in manifest["train"]]
  if args.episode:
    names = set(args.episode)
    paths = [path for path in paths if path.name in names]
    if {p.name for p in paths} != names:
      raise ValueError("Only the training split can supply DAgger targets")
  paths = paths[: args.max_episodes]
  if not paths:
    raise ValueError("No training trajectories selected")
  provenance = {
    key: digest(getattr(args, key))
    for key in (
      "teacher_library",
      "executor_library",
      "controller_config",
      "ik_config",
      "urdf",
    )
  }
  provenance.update(
    git_commit=subprocess.check_output(
      ["git", "rev-parse", "HEAD"], cwd=REPO, text=True
    ).strip(),
    scene=digest(SCENE),
    checkpoint_sha256=digest(args.checkpoint),
    checkpoint_updates=int(checkpoint["updates"]),
  )
  args.out.mkdir(parents=True)
  completed = 0
  for path in paths:
    with ExitStack() as stack:
      episode = from_trace(path, args.prefix_seconds)
      rollout = start_episode(
        stack, args, Path(episode.source), args.out / path.name, provenance, episode
      )
      if rollout is None:
        continue
      rollout.meta.update(
        data_source="dagger",
        bc_parent=str(path),
        collection_actor="student",
        target_prefix_seconds=args.prefix_seconds,
      )
      try:
        env = ManagerBasedRlEnv(
          make_mz2603_distillation_env_cfg(episode.q0[None], episode.v0[None]),
          device=args.device,
        )
        stack.callback(env.close)
        run_batch(env, [rollout], student_policy=policy)
      except COLLECTION_ERRORS as error:
        rollout.meta["error"] = str(error)
      completed += finish_episode(rollout.recorder, rollout.meta, rollout.ik_rows)
  if completed != len(paths):
    raise SystemExit(f"Completed {completed} of {len(paths)} DAgger episodes")


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  modes = parser.add_subparsers(dest="mode", required=True)
  collect_cmd = modes.add_parser("collect")
  collect_cmd.add_argument("--checkpoint", type=Path, required=True)
  collect_cmd.add_argument(
    "--episode", action="append", help="Name of a train trace directory"
  )
  collect_cmd.add_argument("--max-episodes", type=int)
  collect_cmd.add_argument(
    "--prefix-seconds",
    type=float,
    help="Smoke only: retain this real input prefix and normal playback tail",
  )
  collect_cmd.add_argument("--shard-ticks", type=int, default=4096)
  collect_cmd.add_argument("--ik-config", type=Path, default=IK_CONFIG)
  collect_cmd.add_argument("--urdf", type=Path, default=ASSET_URDF)
  collect_cmd.add_argument("--teacher-library", type=Path, default=TEACHER_LIBRARY)
  collect_cmd.add_argument("--executor-library", type=Path, default=EXECUTOR_LIBRARY)
  train = modes.add_parser("fit")
  train.add_argument(
    "--quality",
    type=Path,
    nargs="+",
    required=True,
    help="Accepted DAgger manifests from this and previous rounds",
  )
  train.add_argument("--resume", type=Path, required=True)
  train.add_argument("--dagger-fraction", type=float, default=0.5)
  train.add_argument(
    "--config", type=Path, default=REPO / "configs/mz2603_distillation.yaml"
  )
  train.add_argument("--stage", choices=("bc", "integration"), default="bc")
  train.add_argument("--epochs", type=int)
  train.add_argument("--max-updates", type=int)
  for cmd in (train, collect_cmd):
    cmd.add_argument("--manifest", type=Path, required=True)
    cmd.add_argument("--out", type=Path, required=True)
    cmd.add_argument("--device", default="cuda:0")
    cmd.add_argument("--controller-config", type=Path, default=CONTROLLER_CONFIG)
  args = parser.parse_args()
  if args.mode == "collect":
    if (
      args.shard_ticks < 1
      or (args.max_episodes is not None and args.max_episodes < 1)
      or (args.prefix_seconds is not None and args.prefix_seconds <= 0)
    ):
      parser.error("shard-ticks, max-episodes and prefix-seconds must be positive")
    collect(args)
  else:
    config = yaml.safe_load(args.config.read_text())
    episodes = training_episodes(args.manifest, args.quality)
    args.out.mkdir(parents=True, exist_ok=True)
    mixture_path = args.out / "mixture.json"
    mixture = {
      "quality_manifests": {str(p.resolve()): digest(p) for p in args.quality},
      "train_manifest": str(args.manifest.resolve()),
      "train_manifest_sha256": digest(args.manifest),
      "dagger_update_fraction": args.dagger_fraction,
      "stage": args.stage,
    }
    continuing = args.resume.resolve().parent == args.out.resolve()
    if continuing:
      if json.loads(mixture_path.read_text()) != mixture:
        raise ValueError("Start a new run directory for a changed DAgger mixture")
    else:
      if mixture_path.exists():
        raise ValueError("Start a new round in a fresh output directory")
      mixture_path.write_text(json.dumps(mixture, indent=2) + "\n")
      (args.out / "initial_checkpoint.json").write_text(
        json.dumps(
          {"resume": str(args.resume.resolve()), "sha256": digest(args.resume)},
          indent=2,
        )
        + "\n"
      )
    fit(
      config,
      episodes,
      mixture_path,
      args.out,
      args.device,
      args.controller_config,
      resume=args.resume,
      stage=args.stage,
      epochs=args.epochs,
      max_updates=args.max_updates,
      start_new_epoch=not continuing,
      batches_fn=partial(mixed_batches, dagger_fraction=args.dagger_fraction),
    )


if __name__ == "__main__":
  main()
