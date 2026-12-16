"""Optional stop / resume augmentation for Train. All source events are kept."""

import numpy as np

from mjlab.tasks.mz2603_distillation.unified.pure_mlp.features import TICK

# Original packet index, added 5 ms packets, first decision seeing an added packet.
PausePlan = tuple[tuple[int, int, int], ...]


def pause_plan(row, stamp, arrival, poses, seed) -> PausePlan:
  if row["split"] != "train":
    raise ValueError("Synthetic pauses are restricted to Train")
  # Keep sampling, perturbation and exploration RNGs independent of this option.
  rng = np.random.default_rng([seed, row["id"], 0x50415553])
  if len(stamp) < 5 or np.any(np.diff(stamp) <= 0) or rng.random() >= 0.75:
    return ()
  hands = poses[:, :2]
  valid = np.isfinite(hands).all(axis=(1, 2))
  valid &= (np.linalg.norm(hands[:, :, 3:], axis=2) > 1e-8).all(axis=1)
  continuous = valid[1:] & valid[:-1] & (np.diff(stamp) == TICK)
  # Look back 20 ms. No future pose, speed or policy state selects a pause.
  moving = np.convolve(continuous, np.ones(4, dtype=int), "valid") == 4
  speed = np.linalg.norm(hands[4:, :, :3] - hands[:-4, :, :3], axis=2).max(axis=1)
  speed /= 4 * TICK * 1e-9
  moving &= (speed >= 0.15) & (speed <= 2.0) & (stamp[4:] >= 500_000_000)
  picked = np.flatnonzero(moving & (rng.random(len(moving)) < 0.001)) + 4
  result = []
  added = 0
  for i in picked:
    if result and stamp[i] - stamp[result[-1][0]] < 800_000_000:
      continue
    n = int(rng.integers(24, 81))
    start = int((arrival[i] + TICK - 1) // TICK) + added + 1
    result.append((int(i), n, start))
    added += n
  return tuple(result)


def insert_pauses(stamp, arrival, poses, plan: PausePlan):
  """Extend both clocks by equal amounts. Each copy keeps its packet latency."""
  if not plan:
    return stamp, arrival, poses
  repeats = np.ones(len(stamp), np.int64)
  for i, n, _ in plan:
    repeats[i] += n
  keys = np.repeat(np.arange(len(stamp)), repeats)
  shift = (np.arange(len(keys)) - keys) * TICK
  return stamp[keys] + shift, arrival[keys] + shift, poses[keys]
