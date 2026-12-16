"""Independently audit the timed training ledger or rank full Validation pairs."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from mjlab.tasks.mz2603_distillation.unified.timed.corpus import dump, read, sha
from mjlab.tasks.mz2603_distillation.unified.timed.visits import labels


def finite(obj):
  if isinstance(obj, dict):
    return all(map(finite, obj.values()))
  if isinstance(obj, list):
    return all(map(finite, obj))
  return not isinstance(obj, float) or np.isfinite(obj)


def samples(root, config, inventory):
  name = root.name
  count, batch, window = config["updates"], config["batch"], config.get("window", 1)
  if name == "C32":
    path = root / "sample_id_tick.npy"
    actual = np.load(path)
    assert sha(path) == config["indices"] and actual.shape == (count, batch, 2)
    ids, starts = actual.reshape(-1, 2).T
    limits = {
      r["id"]: r["ticks"] for r in read(root.parents[1] / "stimuli/dagger.json")
    }
    assert np.all(starts >= 0) and all(
      (starts[ids == i] + window < limits[i]).all() for i in np.unique(ids)
    )
    distinct = int(len(np.unique(actual.reshape(-1, 2), axis=0)))
    assert distinct == config["distinct"]
    return dict(distinct=distinct, sources=int(len(np.unique(ids))), draws=len(ids))
  rows = config["sources"] if name == "shared" else config["samples"]
  assert [(r["id"], r["sha256"]) for r in rows] == [
    (r["id"], r["sha256"]) for r in inventory
  ]
  split = 144
  path = root / ("indices.npy" if name == "shared" else "sample_starts.npy")
  assert sha(path) == config.get("indices", config.get("indices_sha"))
  actual = np.load(path)
  assert actual.shape == (count, batch)
  sizes = np.array([r["ticks"] for r in rows])
  offsets = sizes.cumsum() - sizes
  rng = np.random.default_rng(config["seed"])
  coverage = np.zeros(len(rows), dtype=int)
  for chunk in actual:
    which = np.where(
      rng.random(batch) < 0.40,
      rng.integers(split, len(rows), batch),
      rng.integers(0, split, batch),
    )
    expected = offsets[which] + rng.integers(1, sizes[which] - window + 1)
    np.testing.assert_array_equal(chunk, expected)
    coverage += np.bincount(which, minlength=len(rows))
  if name != "shared":
    np.testing.assert_array_equal(coverage, [r["draws"] for r in rows])
  return dict(
    draws=actual.size,
    distinct=int(np.unique(actual).size),
    sources=int((coverage > 0).sum()),
    fixed_draws=int(coverage[:split].sum()),
    business_draws=int(coverage[split:].sum()),
  )


def visits(study):
  root = study / "training/V8"
  log = read(root / "visits.json")
  protocol = Path(log["protocol"])
  assert sha(protocol) == log["protocol_sha"]
  candidates = []
  for row in log["supervision"]:
    path = protocol.parent / str(row["id"]) / "waveform.npz"
    assert sha(path) == row["sha256"]
    with np.load(path) as f:
      _, ticks, audit = labels(dict(f))
    assert all(row[k] == v for k, v in audit.items())
    candidates.append(np.column_stack((np.full_like(ticks, row["id"]), ticks)))
  candidates = np.concatenate(candidates)
  ids = np.random.default_rng(log["seed"]).integers(
    0, len(candidates), (log["updates"], log["batch"])
  )
  path = root / "dagger_id_tick.npy"
  assert sha(path) == log["sha256"]
  np.testing.assert_array_equal(np.load(path), candidates[ids])
  return {
    k: sum(r[k] for r in log["supervision"])
    for k in (
      "total",
      "tracking",
      "compatible",
      "used_axes",
      "used_ticks",
      "hard_ticks",
    )
  } | dict(distinct_ticks=int(np.unique(ids).size), draws=int(ids.size))


def training(study):
  torch.set_num_threads(2)
  info = read(Path(read(study / "protocol.json")["phase0"]) / "inputs.json")
  inventory = [
    r
    for group in ("fixed", "new")
    for r in read(study / "cache" / group / "manifest.json")
  ]
  seen = {r["source_sha256"] for c in info["cohorts"].values() for r in c}
  assert len(seen) == 60
  for r in inventory:
    assert r["split"] == "train" and r["source_sha256"] not in seen
    seen.add(r["source_sha256"])
    for key, check in (
      ("file", "sha256"),
      ("pack", "pack_sha256"),
      ("input", "input_sha256"),
    ):
      if sha(r[key]) != r[check]:
        raise ValueError(r[key])
  stages: dict[str, dict] = {}
  for root in sorted((study / "training").iterdir()):
    name = root.name
    config = read(root / "config.json")
    result = read(root / "result.json")
    assert sha(config["parent"]) == config.get(
      "parent_sha", config.get("parent_sha256")
    )
    assert sha(result["checkpoint"]) == result["sha256"]
    with (root / "training_metrics.jsonl").open() as f:
      logs = list(map(json.loads, f))
    n = config["updates"]
    assert len(logs) == n and logs[-1] == result["last"]
    assert all(
      finite(r) and r["update"] == i + 1 and r["supervised"] > 0
      for i, r in enumerate(logs)
    )
    sampling = samples(root, config, inventory)
    last = torch.load(result["checkpoint"], map_location="cpu", weights_only=True)
    state = last["policy"]
    assert last["updates"] == n and all(torch.isfinite(v).all() for v in state.values())
    assert last["configuration"] == config.get("model", config.get("parameters"))
    milestones = {}
    for path in sorted(root.glob("step-*.pt")):
      ckpt = torch.load(path, map_location="cpu", weights_only=True)
      progress = ckpt["updates"]
      optim = ckpt["optim"]["state"]
      assert ckpt["schedule"]["last_epoch"] == progress
      assert optim and all(int(x["step"]) == progress for x in optim.values())
      if progress == n:
        assert all(torch.equal(v, ckpt["policy"][key]) for key, v in state.items())
      milestones[progress] = sha(path)
    assert n in milestones
    prior = torch.load(config["parent"], map_location="cpu", weights_only=True)
    old = prior.get(
      "policy", {f"base.{k}": v for k, v in prior.get("policy_state_dict", {}).items()}
    )
    changes = {}
    for k, v in state.items():
      if k in old and not torch.equal(v, old[k]):
        group = ".".join(k.split(".")[:2]) if k.startswith("base.") else k.split(".")[0]
        changes[group] = changes.get(group, 0.0) + float(
          (v.double() - old[k].double()).square().sum()
        )
    # For a fresh head the final linear layer was initialized to zero. Only
    # compare common tensors to the parent and check its new output separately.
    added_output = {
      "R1-time": "refinement.4.weight",
      "R3-hybrid": "refinement.4.weight",
      "C32": "motion.gain",
      "shared": "axis.net.4.weight",
    }.get(name)
    if added_output:
      assert added_output not in old and torch.count_nonzero(state[added_output])
      changes[added_output] = float(state[added_output].double().square().sum())
    if not changes:
      raise ValueError(f"No trained tensor changed in {name}")
    vals = np.array([r["loss"] for r in logs])
    rec = dict(
      updates=n,
      mean_first20=float(vals[:20].mean()),
      mean_last20=float(vals[-20:].mean()),
      updates_nonzero=sum(r["update_l2"] > 0 for r in logs),
      max_norm=max(r["norm"] for r in logs),
      clipped=sum(r["norm"] > 1 for r in logs),
      added_keys=sorted(set(state) - set(old)),
      change_l2={k: v**0.5 for k, v in changes.items()},
      milestones=milestones,
      samples=sampling,
      checkpoint=result["sha256"],
      log=sha(root / "training_metrics.jsonl"),
    )
    print(
      name, n, sampling["sources"], rec["updates_nonzero"], rec["change_l2"], flush=True
    )
    stages[name] = rec
  report = dict(
    train=len(inventory),
    ticks=sum(r["ticks"] for r in inventory),
    validation=60,
    test=0,
    total_updates=sum(r["updates"] for r in stages.values()),
    stages=stages,
    dagger=visits(study),
  )
  dump(study / "training_audit.json", report)


def select(study):
  protocol = read(study / "protocol.json")
  plan = read(study / "selection_rule.json")
  thresholds = protocol["targets"]
  participants: dict[str, dict] = {}
  for name, run in plan["candidates"].items():
    ckpt = sha(study / "models" / (name + ".pt"))
    pairs = {}
    for group in ("fixed", "new"):
      root = study / "scores" / run / group / name
      result = read(root / "report.json")
      logged = read(study / "rollouts" / run / group / name / "protocol.json")
      assert result["full_cohort"] and result["ids"] == protocol["eval_sets"][group]
      assert (
        ckpt == result["hash"] == logged["sha256"] and not logged["teacher_queries"]
      )
      counts = result["counts"]
      assert sum(r["ticks"] for r in logged["inputs"]) == counts["ticks"]
      primary = result["endpoint"]["source_clock"]
      pairs[group] = dict(
        position=primary["position_mm"],
        rotation=primary["orientation_deg"],
        health=result["passed_physical"],
        report=sha(root / "report.json"),
        contact=counts["self_contact_gt1mm_ticks"],
        ticks=counts["ticks"],
      )
    ratios = [
      pairs["fixed"]["position"] / thresholds["fixed_mm"],
      pairs["new"]["position"] / thresholds["new_mm"],
      pairs["new"]["rotation"] / thresholds["new_deg"],
    ]
    eligible = all(r["health"] for r in pairs.values()) and max(ratios) <= 1
    participants[name] = dict(
      **pairs,
      checkpoint=ckpt,
      run=run,
      eligible=eligible,
      rank=[max(ratios), sum(ratios) / 3, sum(r["contact"] for r in pairs.values())],
    )
  options = [k for k, v in participants.items() if v["eligible"]]
  best = min(options, key=lambda k: participants[k]["rank"]) if options else None
  dump(
    study / "selection.json",
    dict(
      rule=plan,
      targets=thresholds,
      candidates=participants,
      selected=best,
      test=0,
      training_audit=sha(study / "training_audit.json"),
    ),
  )
  print("Selected", best)


if __name__ == "__main__":
  parser = argparse.ArgumentParser()
  parser.add_argument("study", type=Path)
  parser.add_argument("stage", choices=("training", "selection"))
  args = parser.parse_args()
  if not __debug__:
    raise RuntimeError("Auditing requires Python assertions enabled")
  (training if args.stage == "training" else select)(args.study.resolve())
