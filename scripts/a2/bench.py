"""Replay frozen manifests with one clock signature per endpoint and level."""

import os
import sys
from pathlib import Path

from benchmark_v1.common import read, save
from benchmark_v1.delay import calibrate
from benchmark_v1.run import manifest, rollout, select
from benchmark_v1.runtime import configure, identify


def main():
  model, level = sys.argv[1:3]
  configure()
  f = Path(os.environ["BENCH"]) / "manifests"
  d = Path(os.environ["Z"]) / "benchmark" / level
  m = manifest(f)
  save(d / "checks" / (model + ".json"), identify())
  ca = [c for c in m["cases"] if c["suite"] == "Calibration8"]
  cases = select(m, level, None)
  if len(sys.argv) == 3:
    rollout(f, d, model, ca, True)
    calibrate(f, d, model, ca)
    if level == "L1":
      rollout(f, d, model, cases, True)
  else:
    assert read(d / "calibration" / (model + ".json"))["controller"] == model
    cases = sorted(
      [c for c in cases if c["suite"] in sys.argv[3]], key=lambda x: x["ticks"]
    )
    if sys.argv[3] == "B1":
      import fcntl

      lock = (d / (model + ".b1.lock")).open("a")
      fcntl.flock(lock, fcntl.LOCK_EX)
    n = int(sys.argv[4])
    for i in range(0, len(cases), n):
      rollout(f, d, model, cases[i : i + n], True)


if __name__ == "__main__":
  main()
