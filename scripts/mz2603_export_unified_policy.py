"""Export an explicitly identified new-policy checkpoint; no legacy fallback."""

import argparse
from pathlib import Path

from mjlab.tasks.mz2603_distillation.unified.export import export_onnx, load_policy


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("checkpoint", type=Path)
  parser.add_argument("--out", required=True, type=Path)
  args = parser.parse_args()
  export_onnx(load_policy(args.checkpoint), args.out)
  print(f"Wrote static Unified Policy graph: {args.out}")


if __name__ == "__main__":
  main()
