"""Search tied MLP weights by paired physical returns on Train recordings."""

import argparse
import json
from pathlib import Path

import torch
from mz2603_rl_pairs import paired, panel

from mjlab.tasks.mz2603_distillation.unified.pure_mlp.model import load
from mjlab.tasks.mz2603_distillation.unified.timed.corpus import dump, read, sha
from mjlab.tasks.mz2603_teleop.commands import h50_root
from mjlab.tasks.mz2603_teleop.motion import MotionMLP, perturb


def generate(dest, parent, specs):
  net, stats = load(h50_root() / "release/selected.pt")
  base = net.policy.export_model(stats["a_scale"])
  state = torch.load(parent, map_location="cpu", weights_only=True)["actor_state_dict"]
  base.load_state_dict({k[4:]: v for k, v in state.items() if k.startswith("mlp.")})
  dest.mkdir(parents=True, exist_ok=False)
  models = {}
  digest = sha(parent)
  dump(dest / "population.json", dict(parent=str(parent), sha256=digest, specs=specs))
  for tag, params in specs.items():
    model = perturb(base, **params)
    actor = {**state, **{"mlp." + k: v for k, v in model.state_dict().items()}}
    models[tag] = dest / (tag + ".pt")
    torch.save(
      dict(
        actor_state_dict=actor,
        infos={"parent": digest, "params": params},
        layout="motion" if isinstance(model, MotionMLP) else "h50",
        parent=digest,
        params=params,
      ),
      models[tag],
    )
  return models


def run(root, name, parent, specs, seed=87204, n=48, ticks=800):
  block = set(read(root / "P2/initial.json")["train_ids"])
  for line in (root / "P2/metrics.jsonl").read_text().splitlines():
    block.update(x[2] for x in json.loads(line)["resets"])
  dest = root / name
  rows = panel(root / f"panel-{seed}.json", n, ticks, seed, block)
  models = {"H50": None, "parent": parent}
  models.update(generate(dest / "weights", parent, specs))
  paired(dest / "screen", models, rows, ticks)
  return {k: v["summary"] for k, v in read(dest / "screen/scores.json").items()}


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("root", type=Path)
  p.add_argument("name")
  p.add_argument("--parent", default="P2/step-0032.pt")
  p.add_argument("--gain-study", action="store_true")
  args = p.parse_args()
  root = args.root.resolve()
  specs: dict[str, dict[str, float]]
  if args.gain_study:
    specs = {f"g{k}": dict(gain=k * 0.01, rgain=k * 0.01) for k in (125, 135, 150, 170)}
    for k in (135, 155, 180):
      for a in (0.86, 0.7, 0.54):
        specs[f"g{k}_h{round(a * 100)}"] = dict(
          gain=k * 0.01, rgain=k * 0.01, history=a
        )
    for k in (1.1, 1.25, 1.4):
      specs[f"v{round(k * 100)}"] = dict(gain=1.5, rgain=1.5, velocity=k)
    for k in (0.96, 0.90, 0.8):
      specs[f"o{round(k * 100)}"] = dict(gain=1.5, rgain=1.5, output=k)
    specs.update(
      h90=dict(history=0.9),
      h70=dict(history=0.7),
      neg=dict(near=-6, gain=1.55, rgain=1.55),
    )
    run(root, args.name, root / args.parent, specs, n=32, ticks=640, seed=87205)
    return
  specs = {f"mid{v}": dict(mid=v) for v in [4, 8, 12, 16, 22]}
  specs.update(
    near8=dict(near=8),
    far8=dict(far=8),
    anchor8=dict(anchor=8),
    mixed=dict(mid=18, far=-10),
    xyz=dict(mid=10, rot=0),
    gain=dict(gain=1.16, rgain=1.16),
    hist=dict(history=1.25),
    out=dict(output=1.08),
    gap=dict(gap=0.90),
    vel=dict(velocity=0.93),
  )
  run(root, args.name, root / args.parent, specs)


if __name__ == "__main__":
  main()
