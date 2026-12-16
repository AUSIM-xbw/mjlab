"""Run an explicit, sequential, bounded experiment. Never opens Test."""

import argparse
from pathlib import Path

import torch

from mjlab.tasks.mz2603_distillation.unified.timed.corpus import read
from mjlab.tasks.mz2603_distillation.unified.timed.model import Config, create, load
from mjlab.tasks.mz2603_distillation.unified.timed.training import Sources, fit


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("study", type=Path)
  parser.add_argument("recipe", type=Path)
  args = parser.parse_args()
  torch.set_num_threads(2)
  root = args.study.resolve()
  protocol = read(root / "protocol.json")
  recipe = read(args.recipe)
  data = Sources(root, fixed_count=recipe.get("fixed_count", 144))
  for step in recipe["stages"]:
    seed = step.get("seed", protocol["seed"])
    torch.manual_seed(seed)
    if step["parent"] == "D6":
      parent = Path(protocol["parent"]["path"])
      model = create(parent, Config(**step["config"]))
    else:
      parent = root / "models" / (step["parent"] + ".pt")
      model = load(parent)
      if "config" in step:
        model.config = Config(**(vars(model.config) | step["config"]))
    model.cuda()
    visitor = None
    if step["stage"] == "dagger":
      from mjlab.tasks.mz2603_distillation.unified.timed.visits import Visits

      visitor = Visits(
        root, step["visits"], step["updates"], step["dagger_batch"], seed, model
      )
    fit(
      model,
      data,
      step["stage"],
      step["name"],
      root,
      step["updates"],
      step["batch"],
      step["lr"],
      seed,
      parent,
      window=step.get("window", 1),
      visitor=visitor,
      weight=step.get("weight", 1.0),
    )
    del model


if __name__ == "__main__":
  main()
