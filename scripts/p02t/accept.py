"""Uncounted P2 controls. Uses the actual initialization, no training state."""

from time import monotonic

import numpy as np
import torch
from benchmark_v1.common import read, rows, save, sha, table, wavepath
from p01.base import benchmark
from p01.evaluate import MODEL, calibration
from p01.features import Kinematics
from p01.model import weights
from p01b.common import SOURCE
from p01b.learning import setup
from p01b.replay import record
from p01b.runtime import run

from .core import OUT, TT
from .engine import policy


def main():
  setup()
  tic = monotonic()
  net = (
    policy("N0", read(OUT / "preflight/trial-scale.json")).eval().requires_grad_(False)
  )
  by_id = {c["id"]: c for c in benchmark()["cases"]}
  picked = ["S03_x_1Hz", "S01_neutral", "B4_far_L", "B4_initial_R"]
  cases = [by_id[x] for x in picked]
  cloned = [c for c in cases for _ in range(2)]
  proof = run(SOURCE, cloned, net, steps=128, label=[False, True] * len(cases))
  evidence = []
  for i, c in enumerate(cases):
    off, on = proof[2 * i : 2 * i + 2]
    sh = on.shadow
    assert off.shadow is None and sh.issued == sh.commits == len(on.x)
    assert on.reason == off.reason and not sh.errors and sh.feedback_miss == 0
    r = dict(
      id=c["id"],
      n=len(on.x),
      issued=sh.issued,
      commits=sh.commits,
      pre=sh.diff.max(),
      reason=on.reason,
      off=0,
    )
    for k in [
      "ready",
      "admitted",
      "bypass",
      "guard",
      "source",
      "flags",
      "failed",
      "sequence",
    ]:
      np.testing.assert_array_equal(on.w[k], off.w[k])
    for k in ["request", "receipt", "body_state", "pre"]:
      delta = np.abs(on.w[k] - off.w[k])
      r[k] = delta.max()
      np.testing.assert_allclose(on.w[k], off.w[k], rtol=2e-5, atol=1e-4)
    evidence.append(r)
  table(OUT / "preflight/independence.csv", evidence)
  del proof
  cal = [c for c in by_id.values() if c["suite"] == "Calibration8"]
  root = TT / "checks/closed"
  g = Kinematics().g
  sample = cal + cases
  lanes = run(SOURCE, sample, net, label=False)
  result = []
  for lane, c in zip(lanes, sample, strict=True):
    record(root, c, lane, g, weights(net), "sandbox")
    result.append(read(wavepath(root, MODEL, c).with_suffix(".json")))
  assert result[-1]["admitted"] == 0 and result[-1]["first_ready"] is None
  assert result[-4]["admitted"] and result[-3]["admitted"]
  tau = calibration(root, cal, False)
  table(OUT / "preflight/closed.csv", result)
  table(OUT / "preflight/calibration.csv", rows(root / "fits.csv"))
  save(
    OUT / "preflight/closed.json",
    dict(
      shadow=sum(r["commits"] for r in evidence),
      cases=len(result),
      tau_ms=tau,
      init=weights(net),
      scale=sha(OUT / "preflight/trial-scale.json"),
      torch=torch.__version__,
      seconds=monotonic() - tic,
    ),
  )
  print("CLOSED", len(evidence), len(result), tau)


if __name__ == "__main__":
  main()
