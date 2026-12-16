"""Time deterministic control and PPO rollout collection without an optimizer step."""

import argparse
import gc
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from mz2603_rl_phase0 import metadata, session
from rsl_rl.utils import check_nan

from mjlab.tasks.mz2603_distillation.unified.timed.corpus import dump


def summary(blocks, n):
  ms = np.concatenate([r["time_ms"] for r in blocks])
  elapsed = sum(r["seconds"] for r in blocks)
  return dict(
    samples=n * len(ms),
    elapsed_s=elapsed,
    transitions_s=n * len(ms) / elapsed,
    hz_per_env=len(ms) / elapsed,
    mean_step_ms=elapsed * 1000 / len(ms),
    p50_ms=float(np.median(ms)),
    p95_ms=float(np.percentile(ms, 95)),
    p99_ms=float(np.percentile(ms, 99)),
    resets=sum(len(r["completed"]) for r in blocks),
    failures=sum(r["failures"] for r in blocks),
    blocks=blocks,
  )


@torch.inference_mode()
def measure(env, runner, repeats, warmup):
  obs = env.get_observations()
  policy = runner.get_inference_policy()
  for _ in range(warmup):
    obs, _, _, _ = env.step(policy(obs))
  alg = runner.alg
  alg.critic(obs)
  n = env.num_envs
  results = {}
  for mode in ("deterministic", "ppo_rollout"):
    blocks = []
    collection = mode == "ppo_rollout"
    for _ in range(repeats):
      transitions = runner.cfg["num_steps_per_env"]
      done_events = []
      failures = 0
      torch.cuda.synchronize()
      start = last = perf_counter()
      intervals = []
      for tick in range(transitions):
        a = alg.act(obs) if collection else policy(obs)
        obs, rew, dones, extras = env.step(a)
        if collection:
          check_nan(obs, rew, dones)
          alg.process_env_step(obs, rew, dones, extras)
          runner.logger.process_env_step(rew, dones, extras, None)
        if "log" in extras:
          for j in np.flatnonzero(dones.cpu().numpy()):
            done_events.append([tick, int(j), env.sampler.active[j].row["id"]])
          failures += int(env.last.failed.sum())
        now = perf_counter()
        intervals.append(1000 * (now - last))
        last = now
      torch.cuda.synchronize()
      elapsed = perf_counter() - start
      gae = 0.0
      if collection:
        if alg.storage.step != transitions:
          raise RuntimeError("Incomplete PPO rollout")
        started = perf_counter()
        alg.compute_returns(obs)
        torch.cuda.synchronize()
        gae = perf_counter() - started
        for f in ("values", "returns", "advantages", "actions", "actions_log_prob"):
          if not torch.isfinite(getattr(alg.storage, f)).all():
            raise FloatingPointError(f"Non-finite {f}")
        alg.storage.clear()
      blocks.append(
        dict(
          seconds=elapsed,
          time_ms=intervals,
          completed=done_events,
          failures=failures,
          gae_s=gae,
        )
      )
      print(
        f"{mode} {n} envs, {n * transitions / elapsed:.1f} samples/s,"
        f" {elapsed * 1e3 / transitions:.2f} ms per vector step, {len(done_events)} resets"
      )
    results[mode] = summary(blocks, n)
  return results


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("dest", type=Path)
  parser.add_argument(
    "--sizes", nargs="+", type=int, default=[1, 8, 16, 32, 64, 128, 256, 512]
  )
  parser.add_argument("--repeats", type=int, default=3)
  parser.add_argument("--warmup", type=int, default=48)
  args = parser.parse_args()
  if min(*args.sizes, args.warmup, args.repeats) < 1:
    parser.error("Sizes, repeats and warmup must be positive")
  args.dest.mkdir(parents=True, exist_ok=True)
  for n in args.sizes:
    path = args.dest / f"{n}.json"
    if path.exists():
      raise FileExistsError(path)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    with session(n) as (env, runner, proof):
      init_s = perf_counter() - start
      initial = [r.row["id"] for r in env.sampler.active.values()]
      info = dict(
        metadata(),
        num_envs=n,
        init_s=init_s,
        warmup=args.warmup,
        repeats=args.repeats,
        initial_train_ids=initial,
        executor_threads=env.batch.threads,
      )
      data = measure(env, runner, args.repeats, args.warmup)
      info["peak_torch_mib"] = torch.cuda.max_memory_allocated() / 2**20
    dump(path, dict(info, frozen=proof, **data))
    print("DONE", n, *(round(v["transitions_s"], 1) for v in data.values()))
    del runner, env


if __name__ == "__main__":
  main()
