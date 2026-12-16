"""Replay single-term PPO runs on whole Train recordings outside PPO exposure."""

import argparse
from pathlib import Path

import numpy as np
import torch
from mz2603_mlp_score import HANDS, NAMES, measure, physical, summarize
from mz2603_rl_audit import check_ppo
from mz2603_rl_pairs import Group, actor_for
from mz2603_rl_phase0 import metadata, replay, session

from mjlab.tasks.mz2603_distillation.unified.timed.corpus import dump, read, sha
from mjlab.tasks.mz2603_distillation.unified.timed.integral import ConstrainedStep
from mjlab.tasks.mz2603_teleop.commands import h50_root, train_rows


def panel(pool, seed=42):
  # Sampler consumes the opposite end of this permutation. Verify disjoint
  # exposure using the actual event logs, including subsequent episode resets.
  order = np.random.default_rng(seed).permutation(len(pool))
  rows = []
  for recent, lo, hi in [(False, 11500, 13000), (True, 5200, 7500)]:
    selected = 0
    for i in order:
      row = pool[i]
      if (row["id"] >= 100000) != recent or not lo <= row["ticks"] <= hi:
        continue
      with np.load(row["input"]) as data:
        p = data["original_poses"][:, :2]
        valid = np.isfinite(p).all(2) & (np.linalg.norm(p[:, :, 3:], axis=2) > 1.0e-8)
        if np.min(valid.sum(0)) < 200:
          continue
      rows.append(row)
      selected += 1
      if selected == 8:
        break
    if selected != 8:
      raise RuntimeError("Insufficient paired Train recordings")
  return rows


def score(dest, rows, models, rule):
  caps = ConstrainedStep()
  results = {}
  for tag in models:
    errors = {h: [] for h in HANDS}
    lags = []
    records: list[dict] = []
    for row in rows:
      rec = read(dest / tag / f"{row['id']}.json")
      assert rec["complete"] and rec["model_sha256"] == models[tag]["sha256"]
      assert rec["sha256"] == sha(rec["pack"])
      with np.load(row["input"]) as inp:
        t = inp["original_target_stamp_ns"] - inp["target_available_ns"][0]
        target = inp["original_poses"][:, :2]
      with np.load(rec["pack"]) as f:
        state, clock, health = physical(f, rule, caps)
        assert health["ticks"] == row["ticks"]
        guard = f["host"][:, 3].astype(bool)
        health["policy_mismatch"] = int(
          np.sum((f["acceleration_mse"] > 1e-16) & ~guard)
        )
      hands = {}
      for j, h in enumerate(HANDS):
        lag, _, err = measure(t, target[:, j], clock, state[:, 38 + 7 * j : 45 + 7 * j])
        hands[h] = dict(delay_ms=lag, **summarize(err))
        lags.append(lag)
        errors[h].append(err)
      records.append(dict(id=row["id"], hands=hands, health=health))
    pooled = [np.concatenate(errors[h]) for h in HANDS]
    both = summarize(np.concatenate(pooled))
    for j, key in enumerate(NAMES):
      both[key] = float(np.mean([x[:, j].mean() for x in pooled]))
    both["delay_ms"] = float(np.mean(lags))
    health = {k: sum(r["health"][k] for r in records) for k in records[0]["health"]}
    results[tag] = dict(both=both, health=health, records=records)
    print(tag, both["position_mm"], both["p99_position_mm"], health["policy_mismatch"])
  dump(dest / "summary.json", results)


def main(root, initial):
  train = train_rows(h50_root())
  pool = {r["id"]: r for r in train}
  rows = panel(train)
  held = {r["source_sha256"] for r in rows}
  paths = {"H50": initial}
  audits = {}
  for folder in sorted((root / "ablation").iterdir()):
    audit = check_ppo(folder, pool)
    assert not held & {pool[k]["source_sha256"] for k in audit["counts"]}
    assert audit["optimizer_steps"] == 64 and audit["samples"] == 262144
    audits[folder.name] = audit
    paths[folder.name] = folder / "step-0008.pt"
  assert len({tuple(a["counts"].items()) for a in audits.values()}) == 1
  dest = root / "train_long"
  dest.mkdir(exist_ok=False)
  dump(dest / "audit.json", audits)
  models = {k: dict(path=str(v), sha256=sha(v)) for k, v in paths.items()}
  for k in models:
    (dest / k).mkdir()
  identities = [(k, m["sha256"]) for k, m in models.items() for _ in rows]
  lanes = rows * len(models)
  dump(
    dest / "recipe.json", dict(metadata(), rows=rows, models=models, envs=len(lanes))
  )
  with session(len(lanes), lanes) as (env, runner, proof):
    rule = env.batch.rule
    with torch.inference_mode():
      policy = Group(
        [actor_for(runner.get_inference_policy(), p) for p in paths.values()], len(rows)
      )
      replay(env, policy, lanes, dest, None, identities=identities)
  dump(dest / "frozen.json", proof)
  score(dest, rows, models, rule)


if __name__ == "__main__":
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("root", type=Path)
  p.add_argument("initial", type=Path)
  args = p.parse_args()
  main(args.root.resolve(), args.initial.resolve())
