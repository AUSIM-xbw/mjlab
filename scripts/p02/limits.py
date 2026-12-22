"""Static acceleration sweep on the accepted student force-control path, no policy."""

import numpy as np
from benchmark_v1.common import save, sha, table
from p01.base import HI, JOINTS, LO, A
from p01.plant import apply, assets, executor, validate

from .base import OUT


def main():
  dep = assets()
  q = (LO + HI) * 0.5
  pre = np.stack([q, np.zeros(16), np.zeros(16)])
  results = []
  with executor(dep) as ex:
    for requested in (-160.0, -120.0, -110.0, 110.0, 120.0, 160.0):
      a = np.full(16, requested)
      cmd = apply(ex, a, pre, 5, False)
      validate(ex, a, pre, 5, False, cmd)
      np.testing.assert_allclose(
        cmd.acceleration, np.clip(requested, -120.0, 120.0), rtol=0, atol=1e-8
      )
      np.testing.assert_allclose(
        cmd.velocity, 0.005 * cmd.acceleration, rtol=0, atol=1e-8
      )
      for j, name in enumerate(JOINTS):
        results.append(
          dict(
            joint=name,
            requested=requested,
            actual=cmd.acceleration[j],
            q=cmd.position[j],
            v=cmd.velocity[j],
            effort=cmd.effort[j],
            flag=int(ex.last_constraint_flags[j]),
            native_teacher_limit=A[j],
          )
        )
  table(OUT / "provenance/student_limits.csv", results)
  save(
    OUT / "provenance/limits_probe.json",
    dict(
      student=sha(dep[1]),
      library=sha(dep[0]),
      axis_count=len(JOINTS),
      tests=len(results),
      q0=q,
      velocity=0,
      period=0.005,
    ),
  )
  print("STATIC LIMIT PASS", len(results))


if __name__ == "__main__":
  main()
