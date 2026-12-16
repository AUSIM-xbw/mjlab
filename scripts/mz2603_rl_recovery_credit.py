"""Counterfactual reward credit on whole, paired Train rollouts with a frozen critic.

These are diagnostics on saved deterministic waves, not recorded PPO advantages.
The same critic and masks are used for every term. No optimizer is created.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from mjlab.tasks.mz2603_distillation.commands import AXES
from mjlab.tasks.mz2603_distillation.unified.pure_mlp.features import (
  measured,
  normalize,
  offline,
)
from mjlab.tasks.mz2603_distillation.unified.pure_mlp.observer_build import observer_dir
from mjlab.tasks.mz2603_distillation.unified.timed.corpus import dump, read, sha
from mjlab.tasks.mz2603_teleop.commands import checked, h50_root


def diagnostics(root):
  train = root / "combined"
  rows = [
    json.loads(line) for line in (train / "metrics.jsonl").read_text().splitlines()
  ]
  cfg = read(train / "config.json")
  g = cfg["ppo"]["algorithm"]
  w = cfg["rewards"]
  alpha = g["gamma"] * g["lam"]
  gradients = np.array([r["actor_grad"] for r in rows])
  columns = cfg["extra_reward_columns"]
  return dict(
    samples=sum(x["samples"] for x in rows),
    weighted_means={
      k: np.mean([x["reward_terms"][k] * w[k] for x in rows]) for k in columns
    },
    reward=np.mean([r["reward"] for r in rows]),
    mismatch_mean=-np.mean([x["acceleration_mismatch_penalty"] for x in rows]),
    policy_mismatch_mean=-np.average(
      [x["policy_acceleration_mse"] * w["acceleration_mismatch"] for x in rows],
      weights=[r["samples"] - r["guard"] for r in rows],
    ),
    guard_mismatch_mean=-np.average(
      [(x["guard_acceleration_mse"] or 0) * w["acceleration_mismatch"] for x in rows],
      weights=[r["guard"] for r in rows],
    ),
    grad_median=float(np.median(gradients)),
    clipped=int(np.sum(gradients > g["max_grad_norm"])),
    optimization_steps=gradients.size,
    mean_kl=float(np.mean([r["kl"] for r in rows])),
    mean_clipped_ratio=float(np.mean([r["clip"] for r in rows])),
    last_anchor_rms=rows[-1]["anchor_rms"],
    adv_decay={str(i * 5): alpha**i for i in [1, 10, 20, 40, 80, 127]},
    adv_half_ms=float(np.log(0.5) / np.log(alpha) * 5),
    value_loss=[rows[0]["value"], rows[-1]["value"]],
  )


def blocks(a, horizon, decay):
  n = len(a) // horizon
  r = a[: n * horizon].reshape(n, horizon, -1).copy()
  for k in range(horizon - 2, -1, -1):
    r[:, k] += decay * r[:, k + 1]
  return r.reshape(n * horizon, -1)


def evaluate_critic(state, features):
  x = torch.from_numpy(features[:, :384])
  for i in (0, 2, 4, 6):
    x = torch.nn.functional.linear(x, state[f"mlp.{i}.weight"], state[f"mlp.{i}.bias"])
    if i != 6:
      x = torch.nn.functional.elu(x)
  return x.squeeze(1).numpy().astype(float)


@torch.inference_mode()
def credit(root):
  panel = root / "train_long"
  recipe = read(panel / "recipe.json")
  cfg = read(root / "combined/config.json")
  weights = cfg["rewards"]
  gamma = cfg["ppo"]["algorithm"]["gamma"]
  alpha = gamma * cfg["ppo"]["algorithm"]["lam"]
  horizon = cfg["options"]["steps"]
  release = h50_root() / "release"
  observer = observer_dir()
  if recipe["assets"]["observer.so"] == sha(release / "observer.so"):
    observer = release  # Preserve historical audits using the original observer.
  checked(observer / "observer.so", recipe["assets"]["observer.so"])
  f = read(root / "finalists/freeze.json")["models"]["PPO"]
  critic = torch.load(
    checked(f["path"], f["sha256"]), map_location="cpu", weights_only=True
  )["critic_state_dict"]
  with np.load(
    checked(release / "normalization.npz", recipe["assets"]["normalization.npz"])
  ) as f:
    scale = dict(f)
  terms = recipe["extra_reward_columns"] + ["acceleration_mismatch"]
  assert all(weights[k] == recipe["rewards"][k] for k in terms)
  values = []
  raw = []
  masks = []
  for row in recipe["rows"]:
    rec = read(panel / "H50" / f"{row['id']}.json")
    assert row["split"] == "train" and row["ticks"] == rec["ticks"]
    with (
      np.load(checked(rec["pack"], rec["sha256"])) as wave,
      np.load(checked(row["input"], row["input_sha256"])) as data,
    ):
      state = wave["body_state"][:-1]
      cmd = wave["receipt"]
      prev = np.zeros_like(cmd)
      prev[0, 0] = state[0, AXES]
      prev[1:] = cmd[:-1]
      t0 = data["target_available_ns"][0]
      x, flags = offline(
        observer,
        measured(state, prev),
        data["target_stamp_ns"] - t0,
        data["target_available_ns"] - t0,
        data["poses"],
      )
      np.testing.assert_array_equal(flags, wave["host"])
      v = evaluate_critic(critic, normalize(x, scale))
      y = wave["reward"].astype(float)
      added = np.column_stack((wave["reward_terms"], -wave["acceleration_mse"])) * [
        weights[k] for k in terms
      ]
      # Drop any incomplete rollout block and the final sample that has no V(t+1).
      delta = y[:-1] + gamma * v[1:] - v[:-1]
      stream = np.column_stack((delta, added[:-1]))
      adv = blocks(stream, horizon, alpha)
      values.append(adv)
      raw.append(np.column_stack((y, added))[: len(adv)])
      masks.append(flags[: len(adv), 3] == 0)
  values = np.vstack(values)
  raw = np.vstack(raw)
  mask = np.concatenate(masks)
  labels = ["total", *terms, "joint_change"]

  def extend(x):
    return np.column_stack((x, x[:, 1:].sum(1)))

  def norm(x):
    return ((x - x.mean()) / x.std())[mask]

  a, b = extend(values), extend(raw)
  full = norm(a[:, 0])
  noadded = norm(a[:, 0] - a[:, -1])
  return dict(
    rollout="deterministic H50 with frozen final critic on Train, no exploration, no updates",
    samples=len(mask),
    nonguard=int(mask.sum()),
    normalized_corr=float(np.corrcoef(full, noadded)[0, 1]),
    normalized_rms_difference=float(np.sqrt(np.mean((full - noadded) ** 2))),
    sign_disagreement=float(np.mean(np.sign(full) != np.sign(noadded))),
    by_term={
      name: dict(
        active=float(np.mean(np.abs(b[mask, i]) > 1.0e-12)),
        abs_reward=float(np.mean(abs(b[mask, i]))),
        advantage_std=float(a[mask, i].std()),
        relative_adv_std=float(a[mask, i].std() / a[mask, 0].std()),
      )
      for i, name in enumerate(labels)
    },
  )


if __name__ == "__main__":
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("root", type=Path)
  root = p.parse_args().root.resolve()
  data = {"training": diagnostics(root), "fixed_counterfactual": credit(root)}
  dump(root / "credit.json", data)
  print(json.dumps(data, indent=2))
