"""Protected cross-entropy search in the original H50 actor's weight space."""

import argparse
from pathlib import Path

import numpy as np
from mz2603_rl_search import run

from mjlab.tasks.mz2603_distillation.unified.timed.corpus import dump

KEYS = ("gain", "rgain", "history", "velocity", "gap", "inertia", "damping")
INIT = np.array([1.59, 1.34, 0.80, 1.0, 1.0, 1.0, 1.0])
STD = np.array([0.19, 0.16, 0.055, 0.075, 0.09, 0.026, 0.045])
LOW = np.array([1.2, 1.06, 0.66, 0.77, 0.77, 0.94, 0.90])
HIGH = np.array([2.05, 1.8, 0.94, 1.21, 1.21, 1.05, 1.11])


def loss(s, b):
  # Equal recordings to compare every member of a generation. All terms are
  # from executed Train trajectories. Held-out E3 is never read here.
  def d(k):
    return s[k] / b[k] - 1

  return (
    d("position_mm")
    + 0.30 * d("angle_deg")
    + 0.18 * d("p95_position_mm")
    + 0.16 * d("p99_position_mm")
    + 0.63 * d("aligned_mm")
    + 0.25 * d("aligned_deg")
    - 0.38 * d("mean_reward")
    + 2.8 * max(0, d("aligned_mm") + 0.04)
    + 0.6 * max(0, d("aligned_deg") - 0.05)
    + 0.4 * max(0, d("da_rms"))
    + 0.05 * max(0, s["corrected"] / max(1, b["corrected"]) - 1)
    + 1000 * s["failures"]
  )


def optimize(root, name):
  rng = np.random.default_rng(73212)
  mu, sigma = INIT.copy(), STD.copy()
  top = []
  for g in range(3):
    pop = top + [mu]
    pop.extend(rng.normal(mu, sigma, (20 - len(pop), len(mu))).clip(LOW, HIGH))
    specs = {
      f"c{i:02}": dict(zip(KEYS, v.tolist(), strict=True)) for i, v in enumerate(pop)
    }
    folder = f"{name}/gen{g}"
    stats = run(
      root, folder, root / "P2/step-0032.pt", specs, seed=87206 + g, n=32, ticks=640
    )
    values = np.array([loss(stats[k], stats["H50"]) for k in specs])
    elite = np.argsort(values)[:5]
    if values[elite[-1]] > 100:
      raise RuntimeError("Too few stable candidates")
    top = [pop[i] for i in elite[:2]]
    leaders = np.array([pop[i] for i in elite])
    mu = 0.15 * mu + 0.85 * leaders.mean(0)
    sigma = np.maximum(0.21 * STD, 0.25 * sigma + 0.75 * leaders.std(0))
    dump(
      root / folder / "result.json",
      dict(
        elite=elite.tolist(),
        losses=values.tolist(),
        mean=mu.tolist(),
        std=sigma.tolist(),
        keys=KEYS,
      ),
    )
    print("generation", g, "elite", elite, "mean", mu, "std", sigma, flush=True)


if __name__ == "__main__":
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("root", type=Path)
  p.add_argument("name")
  args = p.parse_args()
  optimize(args.root.resolve(), args.name)
