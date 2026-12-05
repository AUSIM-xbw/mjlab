"""Collect pure-Student physics rollouts with a sidecar Teacher or train on the mix."""

import argparse
import json
import subprocess
from collections import Counter
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from time import perf_counter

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
from mjlab.tasks.mz2603_distillation.commands import AXES, CONTROL_NS
from mjlab.tasks.mz2603_distillation.dagger import mixed_batches, training_episodes
from mjlab.tasks.mz2603_distillation.dataset import Episode
from mjlab.tasks.mz2603_distillation.differentiable_executor import (
  DifferentiableExecutor,
)
from mjlab.tasks.mz2603_distillation.sequence_dataset import TraceEpisode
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
      meta.get("initial_state_source", "measured"),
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
  rng = np.random.default_rng(args.seed)
  budget = (
    round(args.student_seconds * 1e9 / CONTROL_NS) if args.student_seconds else None
  )
  order = (
    list(rng.permutation(len(paths)))
    if args.curriculum != "full"
    else list(range(len(paths)))
  )
  total_student = total_warmup = attempted = planned = 0
  windows = {"D1": (100, 401), "D2": (400, 1001), "D3": (1000, 4001)}
  failures = []
  queue = []
  began = perf_counter()
  while (
    queue
    or (budget is None and planned < len(paths))
    or (budget is not None and total_student < budget)
  ):
    if not queue:
      remaining = None if budget is None else budget - total_student
      for _ in range(args.num_envs * 4):
        if (remaining is not None and remaining <= 0) or (
          budget is None and planned >= len(paths)
        ):
          break
        if planned and planned % len(paths) == 0:
          rng.shuffle(order)
        path = paths[order[planned % len(paths)]]
        episode = from_trace(path, args.prefix_seconds)
        if args.curriculum == "full":
          length, start = episode.steps, 0
        else:
          lo, hi = windows[args.curriculum]
          if args.window_max_seconds is not None:
            hi = min(hi, round(args.window_max_seconds * 1e9 / CONTROL_NS) + 1)
            if hi <= lo:
              raise ValueError("Window cap must permit the curriculum minimum")
          length = min(episode.steps, int(rng.integers(lo, hi)))
          latest = episode.steps - length
          # Start at reset, in early motion, or anywhere later in the source.
          # Every lane executes the full teacher history preceding takeover.
          stratum = planned % 3
          horizon = 0 if stratum == 0 else min(latest, 800) if stratum == 1 else latest
          start = int(rng.integers(horizon + 1))
        if args.takeover_seconds is not None:
          start = min(
            episode.steps - 1, round(args.takeover_seconds * 1e9 / CONTROL_NS)
          )
          length = min(length, episode.steps - start)
        if remaining is not None:
          length = min(remaining, length)
          remaining -= length
        queue.append((start + length, planned, start, path, episode))
        planned += 1
      # Only reorder independent, already sampled windows. Similar warmup
      # lengths share a GPU launch instead of stepping mostly finished worlds.
      queue.sort(key=lambda item: (item[0], item[1]))
    batch, queue = queue[: args.num_envs], queue[args.num_envs :]
    with ExitStack() as stack:
      rollouts = []
      for stop, ordinal, start, path, episode in batch:
        length = stop - start
        out_name = (
          path.name
          if args.curriculum == "full"
          and budget is None
          and args.takeover_seconds is None
          else f"{ordinal:05d}_{path.name}"
        )
        attempted += 1
        rollout = start_episode(
          stack, args, Path(episode.source), args.out / out_name, provenance, episode
        )
        if rollout is None:
          failures.append(out_name)
          continue
        rollout.meta.update(
          data_source="dagger",
          bc_parent=str(path),
          collection_actor="student",
          target_prefix_seconds=args.prefix_seconds,
          curriculum=args.curriculum,
          student_start_tick=start,
          student_stop_tick=start + length,
          expected_ticks=start + length,
          full_source_ticks=episode.steps,
        )
        rollouts.append(rollout)
      if rollouts:
        try:
          env = ManagerBasedRlEnv(
            make_mz2603_distillation_env_cfg(
              np.stack([r.episode.q0 for r in rollouts]),
              np.stack([r.episode.v0 for r in rollouts]),
            ),
            device=args.device,
          )
          stack.callback(env.close)
          run_batch(env, rollouts, student_policy=policy)
        except COLLECTION_ERRORS as error:
          for rollout in rollouts:
            if rollout.active:
              rollout.meta["error"] = str(error)
        for rollout in rollouts:
          finish_episode(rollout.recorder, rollout.meta, rollout.ik_rows)
          meta = rollout.meta
          total_student += meta["student_executed_ticks"]
          total_warmup += meta["teacher_warmup_ticks"]
          if meta["result"] != "complete":
            failures.append(rollout.recorder.directory.name)
    summary = {
      "curriculum": args.curriculum,
      "wall_seconds": perf_counter() - began,
      "seed": args.seed,
      "attempted": attempted,
      "student_executed_ticks": total_student,
      "teacher_warmup_ticks": total_warmup,
      "student_seconds": total_student * CONTROL_NS / 1e9,
      "incomplete_episodes": failures,
      "requested_student_ticks": budget,
      "checkpoint_sha256": provenance["checkpoint_sha256"],
    }
    (args.out / "collection.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)
    if not total_student and attempted >= args.num_envs and not queue:
      raise RuntimeError(
        "All attempted windows failed. Inspect the retained prefixes before continuing."
      )
    if budget is not None and attempted > max(
      len(paths) * 4, budget // 25 + args.num_envs
    ):
      raise RuntimeError(
        "Repeated collection failures prevented reaching the Student budget"
      )


def distribution(quality_paths, controller_config):
  """Describe only actually executed and QC-accepted Student states."""
  vmax = DifferentiableExecutor(controller_config).v_max.numpy()
  stages, parents, seen = Counter(), set(), set()
  valid_labels = total = warm = saturated = contacts = partial = 0
  error_q, error_a, phase, lengths = [], [], [], []
  last_quarter_rows = severe_last_quarter = 0
  time_bins = np.array([0, 0.1, 0.25, 0.5, 1, 2, 5, 10, 20, np.inf])
  time_metrics = np.zeros((len(time_bins) - 1, 5), dtype=np.float64)
  for quality_path in quality_paths:
    qc = json.loads(quality_path.read_text())
    for name in qc["usable_episodes"]:
      d = (Path(qc["input"]) / name).resolve()
      if d in seen:
        continue
      meta = json.loads((d / "meta.json").read_text())
      if meta.get("data_source") != "dagger":
        raise ValueError("Expected QC-accepted DAgger data")
      seen.add(d)
      parent = TraceEpisode(meta["bc_parent"])
      takeover = meta.get("student_start_tick", 0)
      parents.add(parent.directory.resolve())
      warm += min(meta["ticks"], takeover)
      partial += int(meta["result"] == "partial")
      lengths.append(max(0, meta["ticks"] - takeover) * CONTROL_NS / 1e9)
      phase.append(takeover / max(1, parent.ticks - 1))
      for shard in sorted(d.glob("trace_*.npz")):
        with np.load(shard) as f:
          local = np.flatnonzero(f["execution_actor"] == "student")
          if not len(local):
            continue
          clock = f["decision_ns"][local]
          start = int(clock[0] // CONTROL_NS)
          stop = int(clock[-1] // CONTROL_NS) + 1
          ref = parent.read(start, stop)
          if len(local) != stop - start or not np.array_equal(
            ref["decision_ns"], clock
          ):
            raise ValueError("Student and its BC source have different control clocks")
          q = f["body_state_next"][local][:, AXES] - ref["body_state_next"][:, AXES]
          qnorm = np.sqrt(np.mean(np.square(q), axis=1))
          final_quarter = (clock // CONTROL_NS - takeover + 1) >= 0.75 * (
            meta["ticks"] - takeover
          )
          last_quarter_rows += int(final_quarter.sum())
          severe_last_quarter += int((final_quarter & (qnorm > 0.5)).sum())
          error_q.append(qnorm)
          elapsed = (clock // CONTROL_NS - takeover + 1) * CONTROL_NS / 1e9
          bins = np.searchsorted(time_bins[1:], elapsed, side="left")
          sat = (np.abs(f["body_cmd"][local, :, 1]) >= vmax - 1e-6).mean(axis=1)
          for col, weights in enumerate(
            (np.ones(len(q)), qnorm**2, qnorm > 0.1, qnorm > 0.5, sat)
          ):
            time_metrics[:, col] += np.bincount(
              bins, weights=weights, minlength=len(time_metrics)
            )
          mask = f["label_valid"][local]
          delta = (f["applied_acceleration"][local] - f["acceleration"][local])[mask]
          if len(delta):
            error_a.append(delta)
          total += len(local)
          valid_labels += int(mask.sum())
          saturated += int((np.abs(f["body_cmd"][local, :, 1]) >= vmax - 1e-6).sum())
          contacts += int((f["contact_penetration_mm"][local] > 0).sum())
          stages[meta.get("curriculum", "full")] += len(local)
      parent.release_cache()
  if not total or not valid_labels:
    raise ValueError("No checked Student supervision")
  q = np.concatenate(error_q)
  a = np.concatenate(error_a)
  return {
    "post_takeover_time_bins": [
      {
        "from_s": float(time_bins[i]),
        "through_s": float(time_bins[i + 1]) if np.isfinite(time_bins[i + 1]) else None,
        "ticks": int(n),
        "state_q_rmse_rad": float(np.sqrt(qs / n)),
        "fraction_state_q_rmse_over_0.1rad": f / n,
        "fraction_state_q_rmse_over_0.5rad": g / n,
        "velocity_saturation_axis_fraction": sat / n,
      }
      for i, (n, qs, f, g, sat) in enumerate(time_metrics)
      if n
    ],
    "last_quarter_fraction_state_q_rmse_over_0.5rad": severe_last_quarter
    / max(1, last_quarter_rows),
    "usable_rollouts": len(seen),
    "unique_source_sessions": len(parents),
    "retained_partial_rollouts": partial,
    "actual_student_ticks": total,
    "actual_student_seconds": total * CONTROL_NS / 1e9,
    "teacher_warmup_ticks": warm,
    "student_ticks_by_curriculum": dict(stages),
    "student_duration_s_p10_p50_p90": np.percentile(lengths, [10, 50, 90]).tolist(),
    "takeover_fraction_of_source_p10_p50_p90": np.percentile(
      phase, [10, 50, 90]
    ).tolist(),
    "valid_teacher_axis_labels": valid_labels,
    "valid_teacher_axis_fraction": valid_labels / (16 * total),
    "velocity_saturation_axis_fraction": saturated / (16 * total),
    "positive_contact_tick_fraction": contacts / total,
    "state_q_rmse_across_axes_rad_p50_p95": np.percentile(q, [50, 95]).tolist(),
    "fraction_state_q_rmse_over_0.1rad": float((q > 0.1).mean()),
    "fraction_state_q_rmse_over_0.5rad": float((q > 0.5).mean()),
    "valid_teacher_minus_executed_action_rmse_rad_s2": float(
      np.sqrt(np.mean(np.square(a)))
    ),
  }


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  modes = parser.add_subparsers(dest="mode", required=True)
  collect_cmd = modes.add_parser("collect")
  collect_cmd.add_argument("--checkpoint", type=Path, required=True)
  collect_cmd.add_argument(
    "--episode", action="append", help="Name of a train trace directory"
  )
  collect_cmd.add_argument("--max-episodes", type=int)
  collect_cmd.add_argument("--num-envs", type=int, default=1)
  collect_cmd.add_argument(
    "--curriculum", choices=("D1", "D2", "D3", "full"), default="full"
  )
  collect_cmd.add_argument(
    "--student-seconds",
    type=float,
    help="Budget only actual, accepted Student simulation ticks",
  )
  collect_cmd.add_argument("--seed", type=int, default=2603)
  collect_cmd.add_argument(
    "--window-max-seconds",
    type=float,
    help="Optional tighter upper duration within a curriculum stage",
  )
  collect_cmd.add_argument(
    "--takeover-seconds",
    type=float,
    help="Fixed takeover after continuous teacher warmup",
  )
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
  stats = modes.add_parser(
    "stats", help="Summarize QC-passed Student control samples against their BC source"
  )
  stats.add_argument("--quality", type=Path, nargs="+", required=True)
  stats.add_argument("--controller-config", type=Path, default=CONTROLLER_CONFIG)
  stats.add_argument("--out", type=Path, required=True)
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
  if args.mode == "stats":
    report = distribution(args.quality, args.controller_config)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report), flush=True)
  elif args.mode == "collect":
    if (
      args.shard_ticks < 1
      or args.num_envs < 1
      or (args.student_seconds is not None and args.student_seconds < CONTROL_NS / 1e9)
      or (args.takeover_seconds is not None and args.takeover_seconds < 0)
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
