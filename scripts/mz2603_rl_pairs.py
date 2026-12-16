"""Paired, deterministic, train-only screen in independent mjlab environments."""

import argparse
import copy
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from mz2603_mlp_score import measure, summarize
from mz2603_rl_phase0 import session
from tensordict import TensorDict

from mjlab.tasks.mz2603_distillation.unified.pure_mlp.features import TICK
from mjlab.tasks.mz2603_distillation.unified.timed.corpus import dump, read, sha
from mjlab.tasks.mz2603_teleop.commands import h50_root, train_rows
from mjlab.tasks.mz2603_teleop.motion import MotionMLP


def panel(dest, n, ticks, seed, excluded):
  if dest.exists():
    plan = read(dest)
    if (plan["seed"], plan["ticks"], len(plan["rows"])) != (seed, ticks, n):
      raise ValueError("Different panel")
    return plan["rows"]
  # Reserve identical Train recordings for every policy in the batch. Avoid
  # those used by the first PPO runs. No held-out recordings or labels here.
  pool = train_rows(h50_root())
  rng = np.random.default_rng(seed)
  rows = []
  for recent, count in [(False, n // 2), (True, n - n // 2)]:
    candidates = [
      row
      for row in pool
      if (row["id"] >= 100000) == recent
      and row["id"] not in excluded
      and row["ticks"] > ticks + 80
    ]
    selected = 0
    for j in rng.permutation(len(candidates)):
      row = candidates[j]
      with np.load(row["input"]) as f:
        stamps = f["original_target_stamp_ns"] - f["target_available_ns"][0]
        poses = f["original_poses"][:, :2]
        use = (stamps >= 0) & (stamps <= (ticks - 32) * TICK)
        ok = np.isfinite(poses[use]).all(2) & (
          np.linalg.norm(poses[use, :, 3:], axis=-1) > 1e-8
        )
        if np.any(ok.sum(0) < 10):
          continue
      rows.append(row)
      selected += 1
      if selected == count:
        break
    if selected != count:
      raise ValueError("Insufficient matched recordings")
  dump(dest, dict(rows=rows, ticks=ticks, seed=seed))
  return rows


def actor_for(base, path):
  actor = copy.deepcopy(base)
  if path is not None:
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if ckpt.get("layout") == "motion":
      actor.mlp = MotionMLP(actor.mlp)
    actor.load_state_dict(ckpt["actor_state_dict"], strict=True)
  return actor.eval().requires_grad_(False)


class Group:
  """Batch all policies on disjoint physics lanes. Only the actor sees inputs."""

  def __init__(self, actors, lanes):
    self.actors = actors
    self.lanes = lanes
    self.x = torch.empty((lanes * len(actors), 384), device="cuda")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
      self.x.zero_()
      for _ in range(3):
        self.predict()
      self.graph = torch.cuda.CUDAGraph()
      with torch.cuda.graph(self.graph, stream=stream):
        self.y = self.predict()
    torch.cuda.current_stream().wait_stream(stream)

  def predict(self):
    return torch.cat(
      [
        net(TensorDict({"actor": x}, batch_size=[self.lanes]))
        for net, x in zip(self.actors, self.x.split(self.lanes), strict=True)
      ]
    )

  def __call__(self, obs):
    self.x.copy_(obs["actor"])
    self.graph.replay()
    return self.y


@torch.inference_mode()
def rollout(env, actors, rows, ticks):
  policy = Group(actors, len(rows))
  obs = env.get_observations()
  t0 = perf_counter()
  fk = np.empty((ticks + 1, env.num_envs, 14), np.float32)
  fk[0] = env.state[:, 38:52]
  measures = np.zeros((ticks, env.num_envs, 9), np.float32)
  for j in range(ticks):
    a = policy(obs)
    previous = env.receipt[:, 3]
    obs, _, _, _ = env.step(a)
    x = env.last
    fk[j + 1] = x.state[:, 38:52]
    accel = x.receipt[:, 3]
    measures[j] = np.column_stack(
      (
        x.reward,
        x.failed,
        x.host[:, 3],
        (x.flags != 0).any(1),
        np.square(accel).mean(1),
        np.square(accel - previous).mean(1),
        x.contact,
        (x.position * x.valid).sum(1),
        x.valid.sum(1),
      )
    )
  print("elapsed", round(perf_counter() - t0, 2))
  return fk, measures


def scores(rows, fk, measures):
  steps = len(measures)
  clock = np.arange(steps + 1) * TICK
  per = []
  grouped = [[], []]
  for j, row in enumerate(rows):
    with np.load(row["input"]) as f:
      t = f["original_target_stamp_ns"] - f["target_available_ns"][0]
      target = f["original_poses"][:, :2]
    item = []
    for h in range(2):
      lag, _, err = measure(
        t, target[:, h], clock, fk[:, j, 7 * h : 7 * (h + 1)].astype(float)
      )
      grouped[h].append(err)
      item.append(dict(delay_ms=lag, **summarize(err)))
    per.append(dict(id=row["id"], hands=item))
  aggregate = summarize(np.concatenate(grouped[0] + grouped[1]))
  hands = [summarize(np.concatenate(x)) for x in grouped]
  for key in ("position_mm", "aligned_mm", "angle_deg", "aligned_deg"):
    aggregate[key] = float(np.mean([h[key] for h in hands]))
  aggregate["delay_ms"] = float(
    np.mean([hand["delay_ms"] for z in per for hand in z["hands"]])
  )
  r, fail, guard, limited, a, da, contact, error, valid = measures.transpose(2, 0, 1)
  aggregate.update(
    mean_reward=float(r.mean()),
    failures=int(fail.sum()),
    guard=int(guard.sum()),
    corrected=int(limited.sum()),
    a_rms=float(a.mean() ** 0.5),
    da_rms=float(da.mean() ** 0.5),
    contact5=int((contact > 5).sum()),
    dense_mm=float(1000 * error.sum() / valid.sum()),
  )
  return dict(summary=aggregate, records=per)


def show(name, s):
  print(
    name,
    " ".join(
      f"{k}={s[k]:.5f}"
      for k in (
        "position_mm",
        "angle_deg",
        "delay_ms",
        "aligned_mm",
        "aligned_deg",
        "p95_position_mm",
        "mean_reward",
        "da_rms",
        "corrected",
        "failures",
      )
    ),
  )


def paired(dest, models, rows, ticks):
  if any(r["split"] != "train" or r["ticks"] <= ticks for r in rows):
    raise ValueError("Require continuous Train episodes")
  dest.mkdir(parents=True, exist_ok=False)
  n = len(rows)
  dump(
    dest / "recipe.json",
    dict(
      rows=rows,
      ticks=ticks,
      models={
        tag: dict(path=str(p), sha256=sha(p)) if p else "H50"
        for tag, p in models.items()
      },
    ),
  )
  with session(n * len(models), rows * len(models)) as (env, runner, _):
    actors = [actor_for(runner.get_inference_policy(), p) for p in models.values()]
    fk, values = rollout(env, actors, rows, ticks)
  results = {}
  for i, name in enumerate(models):
    sl = slice(i * n, (i + 1) * n)
    info = scores(rows, fk[:, sl], values[:, sl])
    results[name] = info
    show(name, info["summary"])
    np.savez(dest / (name + ".npz"), fk=fk[:, sl], signals=values[:, sl])
  dump(dest / "scores.json", results)


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("root", type=Path)
  p.add_argument("name")
  p.add_argument("models", nargs="+")
  p.add_argument("--seed", default=87204, type=int)
  p.add_argument("--ticks", default=800, type=int)
  p.add_argument("--n", default=48, type=int)
  args = p.parse_args()
  root = args.root.resolve()
  models = {"H50": None}
  for spec in args.models:
    name, rel = spec.split("=")
    models[name] = root / rel
  block = set(read(root / "P2/initial.json")["train_ids"])
  for line in (root / "P2/metrics.jsonl").read_text().splitlines():
    block.update(x[2] for x in json.loads(line)["resets"])
  rows = panel(root / f"panel-{args.seed}.json", args.n, args.ticks, args.seed, block)
  paired(root / args.name, models, rows, args.ticks)


if __name__ == "__main__":
  main()
