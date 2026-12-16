"""Run H50 through the registered RSL-RL task. Never learn or update weights."""

import argparse
import hashlib
from contextlib import contextmanager
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch
from mz2603_mlp_run import audit
from mz2603_mlp_score import evaluate
from mz2603_rl_validation_score import score_run

from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.mz2603_distillation.unified.pure_mlp.features import TICK
from mjlab.tasks.mz2603_distillation.unified.pure_mlp.observer_build import (
  BUFFER_VERSION,
  SOURCE,
  observer_dir,
)
from mjlab.tasks.mz2603_distillation.unified.timed.corpus import dump, sha
from mjlab.tasks.mz2603_distillation.unified.timed.integral import ConstrainedStep
from mjlab.tasks.mz2603_teleop import TASK, TeleopRunner, TeleopVecEnv
from mjlab.tasks.mz2603_teleop.commands import h50_root, validation_rows
from mjlab.tasks.mz2603_teleop.env_cfg import TeleopCfg
from mjlab.tasks.mz2603_teleop.native import assets, bridge_path
from mjlab.tasks.mz2603_teleop.rewards import (
  EXTRA_TERMS,
  PITCH_BAND_RAD,
  WAIST_CHANNELS,
  WAIST_EFFORT_SCALE_NM,
)
from mjlab.tasks.registry import (
  load_env_cfg,
  load_rl_cfg,
  load_runner_cls,
  load_vecenv_cls,
)


def fingerprints(runner):
  def digest(net):
    h = hashlib.sha256()
    for k, v in net.state_dict().items():
      h.update(k.encode())
      h.update(v.cpu().numpy().tobytes())
    return h.hexdigest()

  return dict(
    actor=digest(runner.alg.actor),
    critic=digest(runner.alg.critic),
    updates=len(runner.alg.optimizer.state),
    iteration=runner.current_learning_iteration,
  )


@contextmanager
def session(n, fixed=None):
  cfg = load_env_cfg(TASK)
  cfg.scene.num_envs = n
  agent = load_rl_cfg(TASK)
  cfg.seed = agent.seed
  base = ManagerBasedRlEnv(cfg, device="cuda:0")
  try:
    cls = load_vecenv_cls(TASK)
    if not issubclass(cls, TeleopVecEnv):
      raise TypeError("Unregistered teleop adapter")
    env = cls(base, fixed=fixed)
  except Exception:
    base.close()
    raise
  try:
    runner_cls = load_runner_cls(TASK)
    if runner_cls is not TeleopRunner:
      raise TypeError("Unregistered teleop runner")
    runner = runner_cls(env, asdict(agent), device="cuda:0")
    runner.alg.actor.requires_grad_(False)
    runner.alg.critic.requires_grad_(False)
    runner.alg.eval_mode()
    start = fingerprints(runner)
    proof = {"before": start}
    yield env, runner, proof
    proof["after"] = fingerprints(runner)
    if proof["after"] != start or start["updates"] or start["iteration"]:
      raise RuntimeError("Phase 0 changed parameters")
  finally:
    env.close()


def metadata():
  root = h50_root()
  cfg = load_env_cfg(TASK)
  if not isinstance(cfg, TeleopCfg):
    raise TypeError("Expected MZ2603 teleoperation reward weights")
  return dict(
    task=TASK,
    gpu=torch.cuda.get_device_name(),
    torch=torch.__version__,
    rsl_rl=version("rsl-rl-lib"),
    dt_ns=TICK,
    test_opened=False,
    teacher_calls=0,
    target_pose_buffer=BUFFER_VERSION,
    assets={
      p.name: sha(p)
      for p in (
        *assets(root),
        bridge_path(),
        observer_dir() / "observer.so",
        SOURCE,
        root / "release/selected.pt",
        root / "release/normalization.npz",
      )
    },
    ppo=asdict(load_rl_cfg(TASK)),
    rewards=asdict(cfg.weights),
    extra_reward_columns=EXTRA_TERMS,
    waist_effort_columns=WAIST_CHANNELS,
    waist_effort_scale_nm=WAIST_EFFORT_SCALE_NM,
    pitch_band_rad=PITCH_BAND_RAD,
  )


@torch.inference_mode()
def replay(env, policy, rows, dest, digest, *, identities=None):
  n, t = len(rows), max(r["ticks"] for r in rows)
  state = np.empty((t + 1, n, 59), np.float32)
  state[0] = env.state
  pre = np.empty((t, n, 48), np.float32)
  fields = {
    k: np.empty((t, n, *sh), dt)
    for k, sh, dt in [
      ("receipt", (4, 16), np.float64),
      ("host", (4,), np.int32),
      ("raw_acceleration", (16,), np.float32),
      ("selected_acceleration", (16,), np.float64),
      ("constraint_flags", (16,), np.int32),
      ("contact", (), np.float32),
      ("reward", (), np.float32),
      ("acceleration_mse", (), np.float64),
      ("reward_terms", (len(EXTRA_TERMS),), np.float32),
      ("waist_effort_nm", (len(WAIST_CHANNELS),), np.float32),
      ("reward_valid", (2,), bool),
      ("reward_position_m", (2,), np.float32),
      ("reward_rotation_rad", (2,), np.float32),
    ]
  }
  obs = env.get_observations()
  completed = set()
  started = perf_counter()
  for k in range(t):
    pre[k] = env.receipt[:, [0, 1, 3]].reshape(n, -1)
    a = policy(obs)
    obs, _, done, extras = env.step(a)
    x = env.last
    state[k + 1] = x.state
    for field, src in zip(
      fields.values(),
      (
        x.receipt,
        x.host,
        a.cpu().numpy(),
        x.request,
        x.flags,
        x.contact,
        x.reward,
        x.acceleration_mse,
        x.terms,
        x.waist_effort_nm,
        x.valid,
        x.position,
        x.rotation,
      ),
      strict=True,
    ):
      field[k] = src
    if x.failed.any():
      raise RuntimeError(f"Physical failure at tick {k}: {np.flatnonzero(x.failed)}")
    ids = np.flatnonzero(done.cpu().numpy())
    for j in ids:
      if int(j) in completed:
        continue
      row = rows[j]
      if row["ticks"] != k + 1 or not extras["time_outs"][j]:
        raise RuntimeError(f"Unexpected episode boundary in {row}")
      completed.add(int(j))
      count = k + 1
      evidence = audit(
        state[: count + 1, j], fields["receipt"][:count, j], pre[:count, j]
      )
      tag, model_digest = (
        identities[j] if identities is not None else ("RL_H50", digest)
      )
      key = dest / tag / str(row["id"])
      path = key.with_suffix(".npz")
      payload: dict[str, Any] = {name: buf[:count, j] for name, buf in fields.items()}
      np.savez(
        path,
        decision_ns=np.arange(count) * TICK,
        body_state_ns=np.arange(count + 1) * TICK,
        body_state=state[: count + 1, j],
        **payload,
      )
      dump(
        key.with_suffix(".json"),
        dict(
          row,
          model=tag,
          model_sha256=model_digest,
          dagger=False,
          complete=True,
          failure=None,
          integration=evidence,
          pack=str(path),
          sha256=sha(path),
        ),
      )
    if (k + 1) % 1000 == 0 or k + 1 == t:
      print(
        f"tick {k + 1}/{t} completed {len(completed)}/{n} elapsed {perf_counter() - started:.2f}s"
      )
  if len(completed) != n:
    raise RuntimeError("Missing episodes")


def validate(dest, *, legacy=False):
  root = h50_root()
  rows = validation_rows(root, legacy=legacy)
  model = root / "release/selected.pt"
  digest = sha(model)
  if legacy and (len(rows) != 60 or sum(x["ticks"] for x in rows) != 591458):
    raise ValueError("Expected the frozen H50 validation cohorts")
  (dest / "RL_H50").mkdir(parents=True, exist_ok=False)
  dump(
    dest / "recipe.json",
    dict(
      metadata(),
      rows=rows,
      models={"RL_H50": dict(path=str(model), sha256=digest)},
      limit=None,
      dagger=False,
      teacher_only=False,
      envs=len(rows),
    ),
  )
  with session(len(rows), rows) as (env, runner, proof):
    rule = env.batch.rule
    replay(env, runner.get_inference_policy(), rows, dest, digest)
    runner.save(str(dest / "initial_h50.pt"))
  dump(dest / "frozen.json", proof)
  if not legacy:
    score_run(dest, rows)
    return
  (dest / "scores").mkdir()
  for group in ("fixed", "new"):
    batch = [r for r in rows if r["cohort"] == group]
    metrics, records, _ = evaluate(
      root, dest, batch, ["Teacher", "RL_H50"], rule, ConstrainedStep()
    )
    dump(dest / "scores" / f"{group}.json", dict(metrics=metrics, records=records))


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("dest", type=Path)
  parser.add_argument(
    "--legacy-60", action="store_true", help="Reproduce the two former cohorts"
  )
  args = parser.parse_args()
  validate(args.dest.resolve(), legacy=args.legacy_60)


if __name__ == "__main__":
  main()
