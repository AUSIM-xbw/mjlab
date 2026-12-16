"""Smoke-test the verified ONNX host and strict RSL-RL actor-only reload."""

import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from mz2603_mlp_host_check import check
from tensordict import TensorDict

from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.mz2603_distillation.unified.timed.corpus import dump, read, sha
from mjlab.tasks.mz2603_teleop import TASK, TeleopRunner, TeleopVecEnv
from mjlab.tasks.mz2603_teleop.commands import h50_root, validation_rows
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg


def reload_actor(bundle, rows, dest, filename="selected.pt"):
  cfg = load_env_cfg(TASK)
  cfg.scene.num_envs = len(rows)
  cfg.seed = load_rl_cfg(TASK).seed
  env = TeleopVecEnv(ManagerBasedRlEnv(cfg, device="cuda:0"), fixed=rows)
  try:
    runner = TeleopRunner(env, asdict(load_rl_cfg(TASK)), device="cuda:0")
    model = bundle / filename
    state = torch.load(model, map_location="cpu", weights_only=True)
    if "infos" in state:
      loader = "runner.load"
      runner.load(
        str(model), load_cfg={"actor": True}, strict=True, map_location="cuda:0"
      )
    else:
      # Early folded checkpoints only contain the inference state. Preserve
      # the original file and check the exact same strict RSL-RL actor loader.
      loader = "algorithm.load"
      runner.alg.load(state, {"actor": True}, strict=True)
    policy = runner.get_inference_policy()
    with torch.inference_mode(), np.load(bundle / "parity.npz") as f:
      x = torch.as_tensor(f["x"], device="cuda:0")
      actions = policy(TensorDict({"actor": x}, batch_size=[len(x)])).cpu().numpy()
      error = np.abs(actions - f["physical"])
      if not float(error.max()) < 0.003:
        raise ValueError("Actor reload changed inference")
      obs = env.get_observations()
      for _ in range(64):
        obs, _, done, _ = env.step(policy(obs))
        if done.any():
          raise RuntimeError("Early episode boundary")
      dump(
        dest / "reload.json",
        dict(
          cases=len(x),
          max_abs=float(error.max()),
          steps=64,
          lanes=len(rows),
          sha256=sha(model),
          loader=loader,
        ),
      )
  finally:
    env.close()


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("root", type=Path)
  p.add_argument("--ticks", type=int, default=512)
  p.add_argument("--research", help="Check a separately exported research candidate")
  args = p.parse_args()
  bundle = args.root / "release"
  dest = args.root / "host_check"
  filename = "selected.pt"
  if args.research:
    if not args.research.isidentifier():
      raise ValueError(args.research)
    bundle = args.root / "research_only" / args.research
    dest = args.root / "research_checks" / args.research
    filename = "candidate.pt"
  rows = validation_rows(h50_root(), legacy=True)
  batch = [
    min((x for x in rows if x["cohort"] == g), key=lambda r: r["ticks"])
    for g in ("fixed", "new")
  ]
  contract = read(bundle / "contract.json")
  assert contract["research_only"] == bool(args.research)
  assert sha(bundle / filename) == contract["weights"]["sha256"]
  for name, digest in contract["files"].items():
    if sha(bundle / name) != digest:
      raise ValueError(f"Changed export file {name}")
  check(h50_root(), bundle, [r["id"] for r in batch], args.ticks, dest)
  reload_actor(bundle, batch, dest, filename)


if __name__ == "__main__":
  main()
