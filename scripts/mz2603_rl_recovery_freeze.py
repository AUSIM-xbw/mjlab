"""Audit full-budget on-policy exposure and freeze the exact actors for E3."""

import argparse
import json
from pathlib import Path

import torch
from mz2603_rl_audit import check_ppo

from mjlab.tasks.mz2603_distillation.unified.pure_mlp.model import load
from mjlab.tasks.mz2603_distillation.unified.timed.corpus import dump, read, sha
from mjlab.tasks.mz2603_teleop.commands import h50_root, train_rows


def freeze(root: Path, initial: Path):
  train = {r["id"]: r for r in train_rows(h50_root())}
  plan = read(root / "plan.json")
  folder = root / "combined"
  cfg = read(folder / "config.json")
  audit = check_ppo(folder, train)
  init = read(folder / "initial.json")
  small = read(root / "train_long/audit.json")
  panel = read(root / "train_long/recipe.json")
  held = {r["source_sha256"] for r in panel["rows"]}
  assert len(held) == 16 and not held.intersection(
    train[k]["source_sha256"] for k in audit["counts"]
  )
  assert (
    plan["test"] == "sealed" and not cfg["test_opened"] and not cfg["teacher_calls"]
  )
  assert (
    cfg["options"]["train_reacquire"] and cfg["options"]["perturb_probability"] == 0.5
  )
  assert cfg["train_observer_sha256"] == sha(
    root / "native/train_reacquire/observer.so"
  )
  assert cfg["source"] == sha(root / "training_src/scripts/mz2603_rl_train.py")
  assert (
    audit["samples"] == 64 * 512 * 128
    and audit["optimizer_steps"] == 512
    and audit["stop"] == "budget"
  )
  assert len(small) == 10 and panel["models"]["H50"]["sha256"] == sha(initial)
  for tag in small:
    previous = read(root / "ablation" / tag / "initial.json")
    assert previous["actor"] == init["actor"] and previous["critic"] == init["critic"]
    assert previous["train_ids"] == init["train_ids"][:256]
  assert [c["step"] for c in audit["checkpoints"]] == [8, 16, 32, 48, 64]
  rows = [
    json.loads(line) for line in (folder / "metrics.jsonl").read_text().splitlines()
  ]
  audit.update(
    sampled_sources=len({train[i]["source_sha256"] for i in audit["counts"]}),
    sampled_recordings=len(audit["counts"]),
    finished_recordings=sum(n == train[i]["ticks"] for i, n in audit["counts"].items()),
    perturbed=len(init["perturbed_lanes"])
    + sum(len(r["perturbed_resets"]) for r in rows),
    reacquired=sum(r["reacquired"] for r in rows),
    policy_mismatch_ticks=sum(r["policy_mismatch_ticks"] for r in rows),
    excluded_train_sources=len(held),
  )
  files = {"H50": initial}
  for c in audit["checkpoints"]:
    step = c["step"]
    files["PPO" if step == 64 else f"PPO_{step:02}"] = folder / f"step-{step:04}.pt"
  models = {tag: dict(path=str(path), sha256=sha(path)) for tag, path in files.items()}
  # The H50 inference artifact has a different exploration log sigma. Verify
  # exact starting MLP by loading the logged source release in physical units.
  net, scale = load(h50_root() / "release/selected.pt")
  policy = net.policy.export_model(scale["a_scale"]).state_dict()
  ref = torch.load(initial, map_location="cpu", weights_only=True)["actor_state_dict"]
  assert all(torch.equal(ref["mlp." + k], v.cpu()) for k, v in policy.items())
  drift = {}
  for tag, path in files.items():
    cur = torch.load(path, map_location="cpu", weights_only=True)["actor_state_dict"]
    diff = {
      k: float((v.double() - cur["mlp." + k].double()).norm())
      for k, v in policy.items()
    }
    distance = sum(a * a for a in diff.values()) ** 0.5
    drift[tag] = dict(l2=distance, changes=diff)
    if tag != "H50":
      assert distance > 0
  audit["actor_change"] = drift
  out = root / "finalists"
  out.mkdir(exist_ok=False)
  dump(root / "ppo_audit.json", audit)
  dump(
    out / "freeze.json",
    dict(
      models=models,
      plan_sha256=sha(root / "plan.json"),
      finalists={},
      source="RSL-RL PPO only",
    ),
  )
  print(
    "frozen",
    list(models),
    {k: v for k, v in audit.items() if isinstance(v, (float, int, str))},
  )


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("root", type=Path)
  parser.add_argument("initial", type=Path)
  args = parser.parse_args()
  freeze(args.root.resolve(), args.initial.resolve())
