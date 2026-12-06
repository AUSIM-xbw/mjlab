"""Collect Student takeovers with sidecar expert labels and train on the checked mix."""

import argparse
import json
import multiprocessing
import subprocess
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from functools import lru_cache, partial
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
from mjlab.tasks.mz2603_distillation.detachment import DEFAULT_CONFIG, DetachmentRule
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


@lru_cache(maxsize=1)
def worker_policy(checkpoint, device):
  policy, _ = load_policy(checkpoint, device)
  return policy.eval()


@torch.inference_mode()
def collect_windows(batch, *, args, provenance):
  """Each spawned process owns its model, native handles and GPU environments."""
  policy = worker_policy(args.checkpoint, args.device)
  rule = DetachmentRule.from_config(args.detachment_config)
  total_student = total_warmup = 0
  failures = []
  with ExitStack() as stack:
    rollouts = []
    for window in batch:
      path = Path(window["parent"])
      stop, ordinal, start = window["stop"], window["ordinal"], window["start"]
      episode = from_trace(path, args.prefix_seconds)
      length = stop - start
      out_name = (
        path.name
        if args.curriculum == "full"
        and not args.curriculum_mix
        and args.student_seconds is None
        and args.takeover_seconds is None
        else f"{ordinal:05d}_{path.name}"
      )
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
        curriculum=window["curriculum"],
        takeover_stratum=window["stratum"],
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
        run_batch(env, rollouts, student_policy=policy, detachment_rule=rule)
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
  return total_student, total_warmup, failures


def collect(args):
  checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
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
    train_manifest_sha256=digest(args.manifest),
    collector_source_sha256={
      name: digest(REPO / name)
      for name in (
        "scripts/mz2603_collect.py",
        "scripts/mz2603_dagger.py",
        "src/mjlab/tasks/mz2603_distillation/detachment.py",
        "src/mjlab/asset_zoo/robots/mz2603/kinematics.py",
        "src/mjlab/asset_zoo/robots/mz2603/xmls/geometry.json",
        "src/mjlab/tasks/mz2603_distillation/rollout.py",
        "src/mjlab/tasks/mz2603_distillation/target_completion.py",
        "src/mjlab/tasks/mz2603_distillation/pipeline.py",
        "src/mjlab/tasks/mz2603_distillation/policy.py",
      )
    },
    detachment_config_sha256=digest(args.detachment_config),
    checkpoint_updates=int(checkpoint["updates"]),
  )
  args.out.mkdir(parents=True)
  with ExitStack() as stack:
    worker = partial(collect_windows, args=args, provenance=provenance)
    if args.workers > 1:
      pool = stack.enter_context(
        ProcessPoolExecutor(
          max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")
        )
      )
      run = partial(pool.map, worker)
    else:
      run = partial(map, worker)
    plan_collection(args, paths, provenance, run)


def plan_collection(args, paths, provenance, run):
  rng = np.random.default_rng(args.seed)
  budget = (
    round(args.student_seconds * 1e9 / CONTROL_NS) if args.student_seconds else None
  )
  curricula = getattr(args, "curriculum_mix", None) or (args.curriculum,)
  all_full = all(stage in ("full", "D4") for stage in curricula)
  order = (
    list(rng.permutation(len(paths)))
    if budget is not None or not all_full
    else list(range(len(paths)))
  )
  total_student = total_warmup = attempted = planned = scheduled_ticks = 0
  windows = {"D1": (100, 401), "D2": (400, 1001), "D3": (1000, 4001)}
  failures = []
  queue = []
  used = {}
  for prior in args.exclude_windows:
    for line in prior.read_text().splitlines():
      w = json.loads(line)
      used.setdefault(Path(w["parent"]).resolve(), set()).add(w["start"])
  plan_file = args.out / "windows.jsonl"
  began = perf_counter()
  while (
    queue
    or (budget is None and planned < len(paths))
    or (budget is not None and total_student < budget)
  ):
    if not queue:
      remaining = None if budget is None else budget - total_student
      reserve_windows = 0
      if remaining is not None and total_student and len(curricula) > 1:
        # Keep one whole curriculum cycle in reserve: a few lost decisions
        # should not require another long Teacher preamble on their own.
        reserve_windows = len(curricula)
        # Physical prefixes are shorter than their plan after a detachment.
        # Size the next wave from the observed retention; keep any excess valid
        # decisions instead of doing a long new warmup for a few missing ticks.
        remaining = min(
          2 * remaining,
          (remaining * scheduled_ticks + total_student - 1) // total_student,
        )
      # Freeze the whole requested set before any physical execution. Keep
      # all independent batches available to workers while long preambles run.
      while (
        (remaining is None and planned < len(paths))
        or (remaining is not None and remaining > 0)
        or reserve_windows
      ):
        if planned and planned % len(paths) == 0:
          rng.shuffle(order)
        path = paths[order[planned % len(paths)]]
        stage = curricula[planned % len(curricula)]
        whole_episode = stage in ("full", "D4")
        if whole_episode and 0 in used.get(path, ()):
          remaining_parents = [p for p in paths if 0 not in used.get(p, ())]
          if not remaining_parents:
            raise ValueError("No unused full-episode Train takeover remains")
          path = remaining_parents[int(rng.integers(len(remaining_parents)))]
        steps = (
          json.loads((path / "meta.json").read_text())["ticks"]
          if args.prefix_seconds is None
          else from_trace(path, args.prefix_seconds).steps
        )
        if whole_episode:
          length, start = steps, 0
          stratum_name = "reset"
        else:
          lo, hi = windows[stage]
          if args.window_max_seconds is not None:
            hi = min(hi, round(args.window_max_seconds * 1e9 / CONTROL_NS) + 1)
            if hi <= lo:
              raise ValueError("Window cap must permit the curriculum minimum")
          length = min(steps, int(rng.integers(lo, hi)))
          if remaining is not None and 0 < remaining - length < lo:
            # Avoid a last window shorter than this curriculum's minimum
            # where the exact budget can instead fit one or two legal windows.
            if lo <= remaining <= min(hi - 1, steps):
              length = remaining
            elif lo <= remaining - lo <= min(hi - 1, steps):
              length = remaining - lo
          latest = steps - length
          # Stratify starts on the *source* clock; a long window that cannot
          # fit in the last quartile starts at its latest admissible tick.
          phase = (planned // len(curricula) + planned % len(curricula)) % 4
          phase_lo = min(latest, (phase * steps + 3) // 4)
          phase_hi = min(latest, ((phase + 1) * steps + 3) // 4 - 1)
          start = int(rng.integers(phase_lo, phase_hi + 1))
          stratum_name = f"source_q{phase + 1}"
        if args.takeover_seconds is not None:
          stratum_name = "fixed"
          start = min(steps - 1, round(args.takeover_seconds * 1e9 / CONTROL_NS))
          length = min(length, steps - start)
        if remaining is not None and remaining > 0:
          if stage != "D4":
            if len(curricula) > 1:
              # A mixed-stage top-up can exceed its budget slightly to honor
              # the selected stage's shortest window.
              length = min(max(remaining, min(steps, windows[stage][0])), length)
            else:
              length = min(remaining, length)
          remaining -= length
        elif reserve_windows:
          reserve_windows -= 1
        prior = used.setdefault(path, set())
        if start in prior and not whole_episode and args.takeover_seconds is None:
          # Different lengths from the same takeover repeat the same policy
          # trajectory prefix. Draw another causal starting state instead.
          latest = steps - length
          candidates = np.setdiff1d(
            np.arange(phase_lo, phase_hi + 1), np.fromiter(prior, dtype=int)
          )
          if not len(candidates):
            candidates = np.setdiff1d(
              np.arange(latest + 1), np.fromiter(prior, dtype=int)
            )
            stratum_name = "unused_session_phase"
          if not len(candidates):
            raise ValueError(
              f"No distinct takeover remains in {path}; select more train sessions"
            )
          start = int(rng.choice(candidates))
        elif start in prior:
          raise ValueError(
            f"Duplicate full/fixed takeover in {path}; select another train session"
          )
        prior.add(start)
        scheduled_ticks += length
        queue.append(
          {
            "ordinal": planned,
            "curriculum": stage,
            "parent": str(path),
            "start": start,
            "stop": start + length,
            "stratum": stratum_name,
          }
        )
        planned += 1
      # Only reorder independent, already sampled windows. Similar warmup
      # lengths share a GPU launch instead of stepping mostly finished worlds.
      with plan_file.open("a") as handle:
        for item in queue:
          handle.write(json.dumps(item) + "\n")
      queue.sort(key=lambda item: (item["stop"], item["ordinal"]))
    count = len(queue) if args.workers > 1 else min(len(queue), args.num_envs)
    # A short refill should use the available workers too. Larger waves keep
    # the usual worlds-per-worker GPU batching.
    group_size = min(args.num_envs, (count + args.workers - 1) // args.workers)
    groups = [
      queue[i : min(i + group_size, count)] for i in range(0, count, group_size)
    ]
    queue = queue[count:]
    if args.workers > 1:
      # Release long-warmup groups first so another worker can fill in the
      # short groups while the longest independent replay is still running.
      groups.reverse()
    for group, (n_student, n_warmup, failed) in zip(groups, run(groups), strict=True):
      attempted += len(group)
      total_student += n_student
      total_warmup += n_warmup
      failures.extend(failed)
      summary = {
        "curriculum": list(curricula) if len(curricula) > 1 else curricula[0],
        "wall_seconds": perf_counter() - began,
        "workers": args.workers,
        "worlds_per_worker": args.num_envs,
        "seed": args.seed,
        "attempted": attempted,
        "student_executed_ticks": total_student,
        "teacher_warmup_ticks": total_warmup,
        "teacher_warmup_seconds": total_warmup * CONTROL_NS / 1e9,
        "student_seconds": total_student * CONTROL_NS / 1e9,
        "incomplete_episodes": failures,
        "requested_student_ticks": budget,
        "scheduled_student_ticks": scheduled_ticks,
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
  attempts, truncated_joints, truncated_stages = set(), Counter(), Counter()
  truncation_seconds = []
  retained_truncated = 0
  takeover_strata = Counter()
  distinct_takeover_ticks = {}
  valid_labels = total = warm = saturated = contacts = partial = 0
  error_q, error_a, phase, lengths, takeover_error = [], [], [], [], []
  last_quarter_rows = severe_last_quarter = 0
  time_bins = np.array([0, 0.1, 0.25, 0.5, 1, 2, 5, 10, 20, np.inf])
  time_metrics = {
    name: np.zeros(len(time_bins) - 1)
    for name in (
      "ticks",
      "bc_state_squared",
      "above_01",
      "above_05",
      "velocity_saturation",
      "sidecar_q_squared",
      "sidecar_v_squared",
      "sidecar_a_squared",
      "valid_axis_labels",
    )
  }
  for quality_path in quality_paths:
    qc = json.loads(quality_path.read_text())
    for record in qc["episodes"]:
      directory = (Path(qc["input"]) / record["episode"]).resolve()
      if directory in attempts:
        continue
      attempts.add(directory)
      meta = json.loads((directory / "meta.json").read_text())
      if meta.get("error") == "severe_nominal_detachment":
        event = meta["detachment"]
        truncated_joints.update(event["joints"])
        truncated_stages[meta["curriculum"]] += 1
        truncation_seconds.append(event["student_executed_ticks"] * CONTROL_NS / 1e9)
        retained_truncated += int(record["result"] != "invalid")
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
      trajectory = (
        parent.directory.resolve(),
        takeover,
        meta["provenance"].get("checkpoint_sha256"),
      )
      distinct_takeover_ticks[trajectory] = max(
        distinct_takeover_ticks.get(trajectory, 0), meta["ticks"] - takeover
      )
      warm += min(meta["ticks"], takeover)
      partial += int(meta["result"] == "partial")
      lengths.append(max(0, meta["ticks"] - takeover) * CONTROL_NS / 1e9)
      phase.append(takeover / max(1, parent.ticks - 1))
      takeover_strata[meta.get("takeover_stratum", "unspecified")] += 1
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
          if start == takeover:
            initial = f["body_state"][local[0], AXES] - ref["body_state"][0, AXES]
            takeover_error.append(float(np.sqrt(np.mean(np.square(initial)))))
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
          command = f["body_cmd"][local]
          candidate_error = command - f["teacher_body_cmd"][local]
          sat = (np.abs(command[:, :, 1]) >= vmax - 1e-6).mean(axis=1)
          mask = f["label_valid"][local]
          action_error = f["applied_acceleration"][local] - f["acceleration"][local]
          weights = {
            "ticks": np.ones(len(q)),
            "bc_state_squared": qnorm**2,
            "above_01": qnorm > 0.1,
            "above_05": qnorm > 0.5,
            "velocity_saturation": sat,
            "sidecar_q_squared": np.square(candidate_error[..., 0]).mean(axis=1),
            "sidecar_v_squared": np.square(candidate_error[..., 1]).mean(axis=1),
            "sidecar_a_squared": np.where(mask, action_error**2, 0).sum(axis=1),
            "valid_axis_labels": mask.sum(axis=1),
          }
          for key, values in weights.items():
            time_metrics[key] += np.bincount(
              bins, weights=values, minlength=len(time_bins) - 1
            )
          delta = action_error[mask]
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
        "state_q_rmse_rad": float(np.sqrt(time_metrics["bc_state_squared"][i] / n)),
        "fraction_state_q_rmse_over_0.1rad": time_metrics["above_01"][i] / n,
        "fraction_state_q_rmse_over_0.5rad": time_metrics["above_05"][i] / n,
        "velocity_saturation_axis_fraction": time_metrics["velocity_saturation"][i] / n,
        "one_step_sidecar_cmd_q_rmse_rad": float(
          np.sqrt(time_metrics["sidecar_q_squared"][i] / n)
        ),
        "one_step_sidecar_cmd_v_rmse_rad_s": float(
          np.sqrt(time_metrics["sidecar_v_squared"][i] / n)
        ),
        "one_step_sidecar_action_rmse_rad_s2": float(
          np.sqrt(
            time_metrics["sidecar_a_squared"][i] / time_metrics["valid_axis_labels"][i]
          )
        )
        if time_metrics["valid_axis_labels"][i]
        else None,
      }
      for i, n in enumerate(time_metrics["ticks"])
      if n
    ],
    "last_quarter_fraction_state_q_rmse_over_0.5rad": severe_last_quarter
    / max(1, last_quarter_rows),
    "collection_truncation": {
      "attempted_windows": len(attempts),
      "severe_detachment_windows": len(truncation_seconds),
      "fraction_of_attempts": len(truncation_seconds) / len(attempts),
      "retained_causal_prefixes": retained_truncated,
      "trigger_joints": dict(truncated_joints),
      "by_curriculum": dict(truncated_stages),
      "student_seconds_to_truncation_p10_p50_p90": (
        np.percentile(truncation_seconds, [10, 50, 90]).tolist()
        if truncation_seconds
        else []
      ),
    },
    "usable_rollouts": len(seen),
    "unique_source_sessions": len(parents),
    "retained_partial_rollouts": partial,
    "unique_source_start_checkpoint_combinations": len(distinct_takeover_ticks),
    "repeated_source_start_checkpoints": len(seen) - len(distinct_takeover_ticks),
    "nonduplicated_student_prefix_ticks": sum(distinct_takeover_ticks.values()),
    "actual_student_ticks": total,
    "actual_student_seconds": total * CONTROL_NS / 1e9,
    "teacher_warmup_ticks": warm,
    "teacher_warmup_seconds": warm * CONTROL_NS / 1e9,
    "takeover_initial_q_rmse_rad_p50_p95_max": np.percentile(
      takeover_error, [50, 95, 100]
    ).tolist(),
    "student_ticks_by_curriculum": dict(stages),
    "student_duration_s_p10_p50_p90": np.percentile(lengths, [10, 50, 90]).tolist(),
    "takeover_strata": dict(takeover_strata),
    "actual_takeover_source_quartile_counts": np.histogram(
      phase, bins=[0, 0.25, 0.5, 0.75, 1.0]
    )[0].tolist(),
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
  collect_cmd.add_argument("--detachment-config", type=Path, default=DEFAULT_CONFIG)
  collect_cmd.add_argument(
    "--curriculum-mix",
    nargs="+",
    choices=("D1", "D2", "D3", "D4"),
    help="Cycle these window types, with repeated names weighting the number of takeovers",
  )
  collect_cmd.add_argument("--num-envs", type=int, default=1)
  collect_cmd.add_argument(
    "--workers",
    type=int,
    default=1,
    help="Independent processes consuming the same frozen window plan",
  )
  collect_cmd.add_argument(
    "--exclude-windows",
    type=Path,
    nargs="*",
    default=[],
    help="Earlier windows.jsonl lists whose source takeovers are already represented",
  )
  collect_cmd.add_argument(
    "--curriculum", choices=("D1", "D2", "D3", "D4", "full"), default="full"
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
  train.add_argument(
    "--latest-quality",
    type=Path,
    nargs="+",
    default=[],
    help="QC files from the new round, kept separate from historical --quality",
  )
  train.add_argument(
    "--latest-fraction",
    type=float,
    default=0.65,
    help="Fraction of DAgger updates given to --latest-quality",
  )
  train.add_argument(
    "--dagger-batch-size",
    type=int,
    help="Number of concurrent DAgger windows per batch",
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
    if "D4" in (args.curriculum_mix or [args.curriculum]) and (
      args.prefix_seconds is not None
      or args.takeover_seconds
      or args.window_max_seconds is not None
    ):
      parser.error("D4 runs a complete source episode from reset")
    if (
      args.shard_ticks < 1
      or args.num_envs < 1
      or args.workers < 1
      or (args.student_seconds is not None and args.student_seconds < CONTROL_NS / 1e9)
      or (args.takeover_seconds is not None and args.takeover_seconds < 0)
      or (args.max_episodes is not None and args.max_episodes < 1)
      or (args.prefix_seconds is not None and args.prefix_seconds <= 0)
    ):
      parser.error("shard-ticks, max-episodes and prefix-seconds must be positive")
    collect(args)
  else:
    config = yaml.safe_load(args.config.read_text())
    if args.dagger_batch_size is not None and args.dagger_batch_size < 1:
      parser.error("--dagger-batch-size must be positive")
    episodes = training_episodes(args.manifest, args.quality, args.latest_quality)
    args.out.mkdir(parents=True, exist_ok=True)
    mixture_path = args.out / "mixture.json"
    mixture = {
      "quality_manifests": {str(p.resolve()): digest(p) for p in args.quality},
      "train_manifest": str(args.manifest.resolve()),
      "train_manifest_sha256": digest(args.manifest),
      "dagger_update_fraction": args.dagger_fraction,
      "stage": args.stage,
    }
    if args.latest_quality:
      mixture["latest_quality_manifests"] = {
        str(p.resolve()): digest(p) for p in args.latest_quality
      }
      mixture["latest_dagger_update_fraction"] = args.latest_fraction
    if args.dagger_batch_size is not None:
      mixture["dagger_batch_size"] = args.dagger_batch_size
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
      batches_fn=partial(
        mixed_batches,
        dagger_fraction=args.dagger_fraction,
        latest_fraction=args.latest_fraction if args.latest_quality else None,
        dagger_batch_size=args.dagger_batch_size,
      ),
    )


if __name__ == "__main__":
  main()
