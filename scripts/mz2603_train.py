"""Split real episodes and train the unified policy (offline stages)."""

import argparse
import json
import subprocess
from pathlib import Path

import yaml

from mjlab.tasks.mz2603_distillation.sequence_dataset import build_split, load_split
from mjlab.tasks.mz2603_distillation.training import fit

REPO = Path(__file__).resolve().parents[1]
CONFIG = REPO / "configs/mz2603_distillation.yaml"
CONTROLLER = REPO / "controller-ik-source/controller/config/MZ2603_V1.1/controller.yaml"


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  sub = parser.add_subparsers(dest="command", required=True)
  split = sub.add_parser("split")
  split.add_argument("--collection", type=Path, required=True)
  split.add_argument("--quality", type=Path, required=True)
  split.add_argument(
    "--groups",
    type=Path,
    required=True,
    help="JSON mapping collected episode directory name to recording session",
  )
  split.add_argument("--out", type=Path, required=True)
  split.add_argument("--seed", type=int, default=2603)

  train = sub.add_parser("fit")
  train.add_argument("--manifest", type=Path, required=True)
  train.add_argument("--out", type=Path, required=True)
  train.add_argument("--config", type=Path, default=CONFIG)
  train.add_argument("--controller-config", type=Path, default=CONTROLLER)
  train.add_argument("--stage", choices=("bc", "integration"), default="bc")
  train.add_argument("--device", default="cuda:0")
  train.add_argument("--resume", type=Path)
  train.add_argument(
    "--start-new-epoch",
    action="store_true",
    help="Start a fresh sequence curriculum from a saved model and optimizer",
  )
  train.add_argument("--epochs", type=int)
  train.add_argument("--max-updates", type=int)
  args = parser.parse_args()
  if args.command == "split":
    build_split(args.collection, args.quality, args.out, args.groups, args.seed)
    return
  config = yaml.safe_load(args.config.read_text())
  episodes = load_split(args.manifest, "train")
  args.out.mkdir(parents=True, exist_ok=True)
  (args.out / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
  (args.out / "provenance.json").write_text(
    json.dumps(
      {
        "git_commit": subprocess.check_output(
          ["git", "rev-parse", "HEAD"], cwd=REPO, text=True
        ).strip(),
        "manifest": str(args.manifest.resolve()),
        "controller_config": str(args.controller_config.resolve()),
        "stage": args.stage,
      },
      indent=2,
    )
    + "\n"
  )
  fit(
    config,
    episodes,
    args.manifest,
    args.out,
    args.device,
    args.controller_config,
    resume=args.resume,
    stage=args.stage,
    epochs=args.epochs,
    max_updates=args.max_updates,
    start_new_epoch=args.start_new_epoch,
  )


if __name__ == "__main__":
  main()
