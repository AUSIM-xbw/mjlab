"""Independent pairwise supports, v1.0.2 counters and fixed per-endpoint action caps."""

import os
import sys
from pathlib import Path

from benchmark_v1.common import read, save, wavepath
from benchmark_v1.run import manifest, result_dir, select
from benchmark_v1.score import score
from benchmark_v1.verify import verify

Z = Path(os.environ["Z"])
F = Path(os.environ["BENCH"]) / "manifests"


def caps(m):
  a = read(Z / "review/limits.json")
  b = {**m["limits"], "q_upper_rad": a["q_upper_rad"], "q_lower_rad": a["q_lower_rad"]}
  return {"A1": b, "H50": b, "A2": a}


def main():
  level = sys.argv[1]
  d = Z / "benchmark" / level
  m = manifest(F)
  cases = select(m, level, None)
  limits = caps(m)
  models = sys.argv[2:4]
  if len(sys.argv) > 4:
    cases = [
      c
      for c in cases
      if all(wavepath(d, k, c).with_suffix(".json").exists() for k in models)
    ]
  dst = result_dir(d, models, cases, m)
  print("Score", level, models, len(cases), dst)
  score(F, d, models, cases, limits=limits)
  z = verify(F, d, models, cases, dst / "verification", limits=limits)
  save(dst / "verification/verified.json", z)
  assert z["future_reads"] == z["H50_teacher_calls"] == 0
  if len(sys.argv) == 4:
    save(
      d / "comparisons" / ("-".join(models) + ".json"),
      dict(
        path=str(dst),
        pair=models,
        level=level,
        limits=limits,
        cases=len(cases),
        physics="P2",
        verified=z["actual"],
      ),
    )
  print(level, models, "validated", z["actual"], "checked", z["spot_checks"])


if __name__ == "__main__":
  main()
