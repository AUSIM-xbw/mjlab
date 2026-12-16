"""Train-only recovery probe. A finite pulse replaces ONE command axis, then releases it."""

import argparse
from pathlib import Path

import numpy as np
import torch
from mz2603_rl_pairs import Group, actor_for
from mz2603_rl_phase0 import session

from mjlab.tasks.mz2603_distillation.unified.timed.corpus import dump, read, sha

START, HALF, AFTER = 200, 16, 600
RELEASE = START + 2 * HALF
CASES = [(-1, 0), (3, 1), (3, -1), (10, 1), (10, -1)]
AMP = 25.0


def summarize(dest, plan, errors, valid, guards):
  arms = np.array([0, 0, 0, 1, 1])
  result = {}
  k = RELEASE
  for j, name in enumerate(plan["models"]):
    err = errors[:, j]
    ok = valid[:, j]
    channels = np.arange(1, len(CASES))
    x = np.stack([err[k:, c, :, arms[c]] for c in channels], axis=1)
    mask = np.stack([ok[k:, c, :, arms[c]] for c in channels], axis=1)
    base = np.stack([err[k:, 0, :, arms[c]] for c in channels], axis=1)
    windows = np.lib.stride_tricks.sliding_window_view((x < 50) & mask, 20, axis=0).all(
      -1
    )
    complete = windows.any(0)
    first = np.where(complete, windows.argmax(0) * 5, AFTER * 5)
    result[name] = dict(
      trials=int(first.size),
      sustained=int(complete.sum()),
      initial_mm=float(x[:10][mask[:10]].mean()),
      mean_mm=float(x[mask].mean()),
      control_mm=float(base[mask].mean()),
      valid=int(mask.sum()),
      p95_mm=float(np.percentile(x[mask], 95)),
      peak_mm=float(x[mask].max()),
      gt150=int((mask & (x > 150)).sum()),
      lag_median_ms=float(np.median(first)),
      lag_p95_ms=float(np.percentile(first, 95)),
      mean_capped_ms=float(first.mean()),
      time_ms=first.tolist(),
      guard=int(guards[k:, j, 1:].sum()),
    )
    print(
      name,
      result[name]["mean_mm"],
      result[name]["sustained"],
      result[name]["mean_capped_ms"],
    )
  dump(dest / "metrics.json", result)


def run(root):
  panel = read(root / "train_long/recipe.json")["rows"]
  models = read(root / "finalists/freeze.json")["models"]
  paths = [Path(v["path"]) for v in models.values()]
  assert all(sha(v["path"]) == v["sha256"] for v in models.values())
  assert all(r["split"] == "train" and r["ticks"] > RELEASE + AFTER for r in panel)
  lanes = panel * len(CASES) * len(paths)
  dest = root / "pulse"
  dest.mkdir(exist_ok=False)
  plan = dict(
    models=models,
    recordings=[r["id"] for r in panel],
    cases=CASES,
    amplitude=AMP,
    first_tick=START,
    half_ticks=HALF,
    after=AFTER,
    dt_ms=5,
    split="train",
    success="perturbed hand <50 mm on 20 consecutive valid samples, 3000ms cap",
  )
  dump(dest / "design.json", plan)
  n = len(lanes)
  shape = (RELEASE + AFTER, len(models), len(CASES), len(panel))
  pos = np.empty((*shape, 2), np.float32)
  valid = np.empty(pos.shape, bool)
  guard = np.empty(shape, bool)
  command = np.empty((2 * HALF, n, 3, 16), np.float32)
  with session(n, lanes) as (env, runner, proof), torch.inference_mode():
    policy = Group(
      [actor_for(runner.get_inference_policy(), p) for p in paths],
      len(CASES) * len(panel),
    )
    obs = env.get_observations()
    for i in range(RELEASE + AFTER):
      raw = policy(obs)
      a = raw.clone()
      if START <= i < RELEASE:
        x = a.view(len(paths), len(CASES), len(panel), 16)
        for c, (axis, sign) in enumerate(CASES[1:], 1):
          x[:, c, :, axis] = sign * AMP * (1 if i < START + HALF else -1)
      obs, _, done, _ = env.step(a)
      tr = env.last
      if tr is None or tr.failed.any() or done.any():
        raise RuntimeError(f"Physical termination at {i}")
      pos[i] = tr.position.reshape(pos[i].shape) * 1000
      valid[i] = tr.valid.reshape(valid[i].shape)
      guard[i] = tr.host[:, 3].reshape(guard[i].shape)
      if START <= i < RELEASE:
        command[i - START] = np.stack(
          [raw.cpu().numpy(), tr.request, tr.receipt[:, 3]], axis=1
        )
  dump(dest / "frozen.json", proof)
  np.savez(dest / "probe.npz", position_mm=pos, valid=valid, guard=guard, pulse=command)
  summarize(dest, plan, pos, valid, guard)


if __name__ == "__main__":
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("root", type=Path)
  run(p.parse_args().root.resolve())
