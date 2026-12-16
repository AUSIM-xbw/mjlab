"""Paired physical validation of frozen RL actors. No Test or Teacher actions."""

import argparse
from pathlib import Path

import torch
from mz2603_mlp_score import evaluate
from mz2603_rl_pairs import Group, actor_for
from mz2603_rl_phase0 import metadata, replay, session
from mz2603_rl_validation_score import score_run

from mjlab.tasks.mz2603_distillation.unified.timed.corpus import dump, read, sha
from mjlab.tasks.mz2603_distillation.unified.timed.integral import ConstrainedStep
from mjlab.tasks.mz2603_teleop.commands import h50_root, validation_rows


def validate(dest, models, *, legacy=False):
  root = h50_root()
  rows = validation_rows(root, legacy=legacy)
  if legacy and (len(rows) != 60 or sum(r["ticks"] for r in rows) != 591458):
    raise ValueError("Expected both H50 Validation cohorts")
  dest.mkdir(parents=True, exist_ok=False)
  for key in models:
    (dest / key).mkdir()
  hashes = {tag: dict(path=str(p), sha256=sha(p)) for tag, p in models.items()}
  identities = [(tag, data["sha256"]) for tag, data in hashes.items() for _ in rows]
  lanes = rows * len(models)
  dump(
    dest / "recipe.json",
    dict(
      metadata(),
      rows=rows,
      models=hashes,
      limit=None,
      dagger=False,
      teacher_only=False,
      envs=len(lanes),
    ),
  )
  with session(len(lanes), lanes) as (env, runner, proof):
    rule = env.batch.rule
    with torch.inference_mode():
      if any(p.suffix == ".onnx" for p in models.values()):
        from mz2603_rl_onnx import ReplayGroup

        policy = ReplayGroup(runner.get_inference_policy(), models.values(), len(rows))
      else:
        actors = [actor_for(runner.get_inference_policy(), p) for p in models.values()]
        policy = Group(actors, len(rows))
      replay(env, policy, lanes, dest, None, identities=identities)
  if any(sha(p) != hashes[tag]["sha256"] for tag, p in models.items()):
    raise ValueError("Input weights changed during validation")
  dump(dest / "frozen.json", proof)
  if not legacy:
    score_run(dest, rows)
    return
  (dest / "scores").mkdir()
  for group in ("fixed", "new"):
    batch = [r for r in rows if r["cohort"] == group]
    metrics, records, _ = evaluate(
      root, dest, batch, ["Teacher", *models], rule, ConstrainedStep()
    )
    dump(dest / "scores" / f"{group}.json", dict(metrics=metrics, records=records))


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("dest", type=Path)
  p.add_argument("models", nargs="*")
  p.add_argument("--frozen", type=Path)
  p.add_argument(
    "--legacy-60", action="store_true", help="Reproduce the two former cohorts"
  )
  args = p.parse_args()
  models = {}
  if args.frozen:
    if args.models:
      raise ValueError("Cannot add models to a frozen set")
    frozen = read(args.frozen)
    if sha(args.frozen.parents[1] / "plan.json") != frozen["plan_sha256"]:
      raise ValueError("The validation plan changed after freezing")
    for name, rec in frozen["models"].items():
      if (
        not name.isidentifier()
        or name == "Teacher"
        or sha(rec["path"]) != rec["sha256"]
      ):
        raise ValueError(name)
      models[name] = Path(rec["path"])
  for x in args.models:
    name, path = x.split("=", 1)
    if not name.isidentifier() or name in models or name == "Teacher":
      raise ValueError(name)
    models[name] = Path(path).resolve()
  if not models:
    raise ValueError("No models supplied")
  validate(args.dest.resolve(), models, legacy=args.legacy_60)


if __name__ == "__main__":
  main()
