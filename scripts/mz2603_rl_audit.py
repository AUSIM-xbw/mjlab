"""Verify exposure, optimizer steps, parameter interventions and release evidence."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from mjlab.tasks.mz2603_distillation.dataset import read_npz
from mjlab.tasks.mz2603_distillation.unified.pure_mlp.model import MLP
from mjlab.tasks.mz2603_distillation.unified.timed.corpus import dump, read, sha
from mjlab.tasks.mz2603_teleop.commands import (
  checked,
  h50_root,
  train_rows,
  validation_rows,
)
from mjlab.tasks.mz2603_teleop.motion import perturb
from mjlab.tasks.mz2603_teleop.paired import (
  PostureActor,
  TargetHistoryActor,
  TemporalActor,
  WaistActor,
  tied_actor,
)
from mjlab.tasks.mz2603_teleop.pauses import pause_plan


def digest(state):
  h = hashlib.sha256()
  for k, v in state.items():
    h.update(k.encode())
    h.update(v.numpy().tobytes())
  return h.hexdigest()


def check_ppo(folder, train):
  cfg = read(folder / "config.json")
  init = read(folder / "initial.json")
  result = read(folder / "result.json")
  opts = cfg["options"]
  manifest = folder / "parameters.json"
  parameters = read(manifest) if manifest.exists() else None
  if opts.get("history_only"):
    assert parameters
    assert all(
      p["trainable"] == k.startswith("mlp.history.") for k, p in parameters.items()
    )
  logs = [json.loads(s) for s in (folder / "metrics.jsonl").read_text().splitlines()]
  updates = len(logs)
  assert updates == result["iterations"]
  minibatches = cfg["ppo"]["algorithm"]["num_mini_batches"] * opts["epochs"]
  ids = init["train_ids"].copy()
  paired = opts.get("paired") or opts.get("advantage", "gae").startswith("paired")
  copies = 2 if paired else 1
  assert len(ids) == opts["envs"] and len(set(ids)) * copies == len(ids)
  if paired:
    assert ids[::2] == ids[1::2]
    disturbed = init["perturbed_lanes"]
    assert [i + 1 for i in disturbed[::2]] == disturbed[1::2]
  counts = {k: 0 for k in ids}
  lengths = {k: row["ticks"] for k, row in train.items()}
  plans = {}
  if opts.get("train_pauses"):
    for key, events in read(folder / "pauses.json").items():
      k = int(key)
      row = train[k]
      ep = read_npz(checked(row["input"], row["input_sha256"]))
      plan = pause_plan(row, ep.stamp_ns, ep.available_ns, ep.poses, opts["seed"])
      assert events == [list(event) for event in plan]
      plans[k] = plan
      lengths[k] += sum(n for _, n, _ in plan)
  history = []
  for i, log in enumerate(logs, 1):
    assert log["step"] == i and not log["failed"]
    assert log["samples"] == len(ids) * opts["steps"]
    assert 0 < log["update_l2"] and log["lr"] == opts["lr"]
    for k in ("actor_grad", "critic_grad", "actor_clipped_grad", "critic_clipped_grad"):
      assert len(log[k]) == minibatches and np.isfinite(log[k]).all()
      if "clipped" in k:
        assert max(log[k]) <= cfg["ppo"]["algorithm"]["max_grad_norm"] + 1.0e-5
    if paired:
      for key in ("resets", "perturbed_resets"):
        assert [[t, i + 1, k] for t, i, k in log[key][::2]] == log[key][1::2]
      if opts["advantage"].startswith("paired"):
        assert abs(log["paired_noise_product"]) < 0.05
        assert log["paired_advantage_std"] > 0
    for k in ids[::copies]:
      counts[k] += opts["steps"] * copies
    for tick, lane, nxt in log["resets"][::copies]:
      remaining = opts["steps"] - tick - 1
      assert lane % copies == 0
      counts[ids[lane]] -= remaining * copies
      assert counts[ids[lane]] == lengths[ids[lane]] * copies
      ids[lane : lane + copies] = [nxt] * copies
      assert nxt not in counts
      counts[nxt] = remaining * copies
    history.append([i, len(counts), sum(counts.values())])
  assert result["samples"] == sum(counts.values())
  assert result["optimizer_steps"] == updates * minibatches
  assert all(0 <= n <= lengths[k] * copies for k, n in counts.items())
  if opts.get("train_pauses"):
    assert plans.keys() == counts.keys()
  added = sum(
    copies * min(n, max(0, counts[k] // copies - start))
    for k, plan in plans.items()
    for _, n, start in plan
  )
  checkpoints = []
  for p in sorted(folder.glob("step-*.pt")):
    saved = torch.load(p, map_location="cpu", weights_only=True)
    step = saved["iter"]
    assert step == int(p.stem.split("-")[1])
    opt = saved["optimizer_state_dict"]
    assert {int(v["step"]) for v in opt["state"].values()} == {step * minibatches}
    assert opt["param_groups"][0]["lr"] == opts["lr"]
    if opts.get("critic_lr"):
      assert opt["param_groups"][1]["lr"] == opts["critic_lr"]
    rec = dict(step=step, sha256=sha(p))
    if parameters:
      state = saved["actor_state_dict"]
      changed = []
      for key, param in parameters.items():
        now = state[key]
        assert list(now.shape) == param["shape"] and now.numel() == param["count"]
        if hashlib.sha256(now.numpy().tobytes()).hexdigest() != param["initial_sha256"]:
          assert param["trainable"], f"Frozen weight changed: {key}"
          changed.append(key)
      assert changed
      rec["changed"] = changed
    if opts.get("tied"):
      flat = folder / f"actor-{step:04}.pt"
      exported = torch.load(flat, map_location="cpu", weights_only=True)
      assert exported["iter"] == step and exported["source_sha256"] == rec["sha256"]
      state = saved["actor_state_dict"]
      tied = tied_actor(MLP(), opts.get("tied_profile", "baseline"))
      if isinstance(tied, WaistActor):
        assert parameters and parameters["mlp.waist_delta"]["trainable"]
        assert "mlp.waist_delta" in changed
        assert torch.all(state["mlp.waist_delta"].abs() <= tied.limit)
      if isinstance(tied, TargetHistoryActor):
        assert parameters and parameters["mlp.target_delta"]["trainable"]
        assert "mlp.target_delta" in changed
        assert torch.all(state["mlp.target_delta"].abs() <= tied.limit)
        assert logs[step - 1]["target_adaptation"]["scale"] == tied.scale
      if isinstance(tied, PostureActor):
        assert parameters and parameters["mlp.posture_delta"]["trainable"]
        assert "mlp.posture_delta" in changed
        assert torch.all(state["mlp.posture_delta"].abs() <= tied.limit)
        assert logs[step - 1]["posture_adaptation"]["scale"] == tied.posture_scale
      if isinstance(tied, TemporalActor):
        assert torch.equal(tied.radius, state["mlp.radius"])
        assert torch.equal(tied.directions, state["mlp.directions"])
        assert torch.all(state["mlp.delta"].abs() <= tied.radius)
      tied.load_state_dict({k[4:]: v for k, v in state.items() if k.startswith("mlp.")})
      target = {"mlp." + k: v for k, v in tied.fold().state_dict().items()}
      target.update({k: v for k, v in state.items() if not k.startswith("mlp.")})
      torch.testing.assert_close(target, exported["actor_state_dict"], atol=0, rtol=0)
      rec["folded_sha256"] = sha(flat)
    for k in ("actor", "critic"):
      state = saved[k + "_state_dict"]
      assert all(torch.isfinite(v).all() for v in state.values())
      rec[k] = digest(state)
      if step == updates:
        assert rec[k] == result[k] and rec[k] != init[k]
    checkpoints.append(rec)
  assert checkpoints[-1]["step"] == updates
  stats = {
    k: [min(row[k] for row in logs), max(row[k] for row in logs)]
    for k in ("kl", "clip", "anchor_rms", "update_l2", "std")
  }
  return dict(
    trainable_actor_parameters=sum(
      p["count"] for p in parameters.values() if p["trainable"]
    )
    if parameters
    else None,
    stats=stats,
    counts=counts,
    pause_events_planned=sum(map(len, plans.values())),
    added_packet_decisions=added,
    lanes_per_recording=copies,
    checkpoints=checkpoints,
    progress=history,
    guard=sum(r["guard"] for r in logs),
    limited=sum(r["limited"] for r in logs),
    elapsed=sum(r["elapsed"] for r in logs),
    samples=result["samples"],
    optimizer_steps=result["optimizer_steps"],
    stop=result["reason"],
  )


@torch.no_grad()
def verify(root):
  train = {r["id"]: r for r in train_rows(h50_root())}
  validation = {r["source_sha256"] for r in validation_rows(h50_root(), legacy=True)}
  runs = ["P1stable", "P2"]
  if (root / "P1").exists():
    runs.insert(0, "P1")
  ppo = {k: check_ppo(root / k, train) for k in runs}
  used = set().union(*(set(r["counts"]) for r in ppo.values()))
  sampled = set(used)
  panels = {}
  for seed in range(87204, 87210):
    rows = read(root / f"panel-{seed}.json")["rows"]
    ids = {r["id"] for r in rows}
    assert len(ids) == len(rows) and not ids.intersection(used)
    assert all(r == train[r["id"]] for r in rows)
    panels[seed] = dict(n=len(ids), overlap_with_prior=len(ids & sampled))
    if seed == 87209:
      assert not (ids & sampled)
    sampled.update(ids)
  assert not ({train[i]["source_sha256"] for i in sampled} & validation)
  frozen = read(root / "finalists/freeze.json")
  recipe = read(root / "runs/e3/recipe.json")
  assert recipe["models"] == frozen["models"]
  assert not (recipe["test_opened"] or recipe["teacher_calls"])
  assert sha(root / "plan.json") == frozen["plan_sha256"]
  weights = {}
  for name, model in frozen["models"].items():
    path = checked(model["path"], model["sha256"])
    state = torch.load(path, map_location="cpu", weights_only=True)["actor_state_dict"]
    net = MLP().eval()
    net.load_state_dict({k[4:]: v for k, v in state.items() if k.startswith("mlp.")})
    assert sum(p.numel() for p in net.parameters()) == net.layout.size
    weights[name] = net
  for name, params in frozen["finalists"].items():
    for prefix, parent in [("", "PPO"), ("noPPO_", "H50")]:
      expected = perturb(weights[parent], **params)
      torch.testing.assert_close(
        weights[prefix + name].state_dict(), expected.state_dict(), rtol=0, atol=0
      )
  result = dict(
    ppo=ppo,
    panels=panels,
    unique_ppo=len(used),
    unique_train=len(sampled),
    train_validation_source_overlap=0,
    paired_weights_exact=len(weights) - 2,
    evaluated_actors=len(weights),
    parameters=weights["H50"].layout.size,
  )
  dump(root / "audit.json", result)
  print("OK", len(used), len(sampled), len(weights))


if __name__ == "__main__":
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("root", type=Path)
  verify(p.parse_args().root.resolve())
