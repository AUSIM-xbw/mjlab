"""Independent P2 integration check with true, unchanged receipts."""

from contextlib import ExitStack

import numpy as np
import torch
from benchmark_v1.common import save
from benchmark_v1.runtime import Physics, configure

from .base import OUT, cases_of, target
from .records import read_wave
from .snapshots import SLOTS, capture, restore


@torch.inference_mode()
def check():
  configure()
  cases = cases_of("DEV")[:16]
  eps = [target(c) for c in cases]
  receipts = np.stack([read_wave(c, ["receipt"])["receipt"] for c in cases], 1)
  rows = []
  with ExitStack() as stack:
    orig = Physics(stack, eps)
    replay = Physics(stack, eps)
    for k in range(max(SLOTS) + 2):
      if k in SLOTS:
        state = capture(orig)
        vals = [{name: x[j] for name, x in state.items()} for j in range(len(eps))]
        obs = restore(replay, vals, k)
        np.testing.assert_array_equal(orig.state, obs)
        copy = capture(replay)
        for name, x in state.items():
          np.testing.assert_array_equal(x, copy[name])
        diff = np.max(
          abs(orig.advance(receipts[k])[0] - replay.advance(receipts[k])[0]), axis=1
        )
        rows.append(
          dict(
            k=k,
            n=len(diff),
            exact=(diff == 0).sum(),
            peak=np.max(diff),
            fields=list(state),
          )
        )
        print(k, len(diff), (diff == 0).sum(), np.max(diff))
      else:
        orig.advance(receipts[k])
  assert all(row["peak"] == 0 for row in rows)
  save(OUT / "provenance/restore.json", dict(checks=rows))


if __name__ == "__main__":
  check()
