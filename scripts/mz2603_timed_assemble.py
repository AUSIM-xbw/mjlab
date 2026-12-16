"""Combine trained components with an explicit residual budget for recurrent use."""

import argparse
from dataclasses import replace
from pathlib import Path

from mjlab.tasks.mz2603_distillation.unified.timed.corpus import sha
from mjlab.tasks.mz2603_distillation.unified.timed.model import load, save


def main():
  p = argparse.ArgumentParser()
  p.add_argument("study", type=Path)
  p.add_argument("name")
  p.add_argument("--prior", type=float, default=0.55)
  p.add_argument("--delta", type=float, default=0.08)
  p.add_argument("--reference", type=float, default=0.12)
  p.add_argument("--control", default="shared")
  p.add_argument("--corrections", default="H16")
  args = p.parse_args()
  models = args.study.resolve() / "models"
  output = models / (args.name + ".pt")
  if output.exists():
    raise FileExistsError(output)
  base = models / (args.control + ".pt")
  corrections = models / (args.corrections + ".pt")
  model = load(base)
  residual = load(corrections)
  model.delta.load_state_dict(residual.delta.state_dict())
  model.refinement.load_state_dict(residual.refinement.state_dict())
  model.config = replace(
    model.config,
    reference="hybrid",
    prior_weight=args.prior,
    delta_gain=args.delta,
    reference_gain=args.reference,
  )
  save(
    model,
    output,
    stage="assemble",
    parents={x.name: sha(x) for x in (base, corrections)},
  )


if __name__ == "__main__":
  main()
