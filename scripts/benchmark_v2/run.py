"""Entry point for the fixed reset workspace. No historical case loader."""

import argparse
import os
from collections import Counter
from pathlib import Path

from benchmark_v1.common import checked, read

HERE = Path(__file__).parent


def manifest(folder):
  f = read(folder / "freeze.json")
  m = read(checked(folder / "manifest.json", f["sha256"]))
  proto = read(HERE / "protocol.json")
  if (
    m["protocol"] != proto
    or m["isolation"]["Test_opened"]
    or m["isolation"]["training"]
  ):
    raise ValueError("Wrong evaluation contract")
  cases = m["cases"]
  counts = Counter(c["suite"] for c in cases)
  if (
    counts != m["L2"]
    or set(counts) != set(proto["suites"])
    or len(cases) != f["inputs"]
  ):
    raise ValueError("Suite mismatch")
  return m


def main():
  arg = argparse.ArgumentParser(description=__doc__)
  arg.add_argument("stage", choices=["generate", "verify", "simulate", "score", "all"])
  arg.add_argument("--out", type=Path, required=True)
  arg.add_argument("--level", default="L2", choices=["L1", "L2"])
  arg.add_argument(
    "--models",
    nargs="+",
    choices=["A2", "H50", "H25", "candidate"],
    default=["A2", "H50"],
  )
  arg.add_argument("--checkpoint", type=Path)
  arg.add_argument("--workers", type=int, default=8)
  a = arg.parse_args()
  cwd = Path(os.getenv("V2_CALL_DIR", os.getcwd()))
  root = (cwd / a.out).resolve()
  folder = root / "manifests"
  dest = root / a.level
  ckpt = cwd / a.checkpoint if a.checkpoint else None
  if len(set(a.models)) != len(a.models) or ("candidate" in a.models) != (
    ckpt is not None
  ):
    arg.error("Use distinct models and specify --checkpoint exactly for candidate")
  if a.stage == "generate" or (
    a.stage == "all" and not (folder / "freeze.json").exists()
  ):
    from .generate import generate

    generate(folder, a.workers)
    if a.stage == "generate":
      return
  m = manifest(folder)
  cal = [c for c in m["cases"] if c["suite"] == "Calibration8"]
  cases = [
    c
    for c in m["cases"]
    if c["suite"] != "Calibration8" and (a.level == "L2" or c["id"] in m["L1"])
  ]
  if a.stage in ("verify", "all"):
    from .verify import verify

    verify(folder, m, a.workers)
  if a.stage in ("simulate", "all"):
    from .endpoints import simulate

    for model in a.models:
      simulate(folder, dest, model, cal, cases, ckpt)
  if a.stage in ("score", "all"):
    from .score import score

    score(folder, dest, m, a.models, cal, cases, ckpt, a.workers)


if __name__ == "__main__":
  main()
