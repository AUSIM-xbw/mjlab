"""Generate, smoke, replay and rescore independent synthetic motions."""

import argparse
from pathlib import Path

from mz2603_standard_analysis import analyze
from mz2603_standard_replay import generate, replay


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument(
    "stage", choices=["generate", "smoke", "replay", "score", "report", "all"]
  )
  p.add_argument("root", type=Path)
  p.add_argument("--case")
  p.add_argument("--out", type=Path)
  args = p.parse_args()
  root = args.root.resolve()
  stage = args.stage
  if args.case and stage not in ("generate", "all"):
    p.error("--case selects a fresh input manifest in generate or all")
  if stage in ("generate", "all"):
    generate(root, args.case)
  if stage in ("smoke", "all"):
    replay(root, True)
  if stage in ("replay", "all"):
    replay(root)
  if stage in ("score", "report", "all"):
    analyze(root, args.out or root / "report", stage)


if __name__ == "__main__":
  main()
