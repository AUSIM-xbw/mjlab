"""Target history ABI at 200 Hz, including delayed release and burst arrivals."""

import shutil

import numpy as np
import pytest

from mjlab.tasks.mz2603_distillation.unified.pure_mlp.features import TICK, Observer
from mjlab.tasks.mz2603_distillation.unified.pure_mlp.observer_build import (
  BUFFER_VERSION,
  check_feature_cache,
  observer_dir,
)

pytestmark = pytest.mark.skipif(shutil.which("g++") is None, reason="CPU observer")
WINDOW = 5 * TICK


def replay(stamps, arrivals, n, training=False):
  z = np.zeros((n, 98), np.float32)
  z[:, 32:50] = [0, 0, 0, 1, 0, 0, 0, 1, 0] * 2
  packets = np.zeros((len(stamps), 21), np.float32)
  packets[:, :18] = z[0, 32:50]
  packets[:, 0] = np.arange(1, len(stamps) + 1) / 10000
  packets[:, 18:20] = 1
  edges = np.r_[0, np.searchsorted(arrivals, np.arange(n) * TICK, side="right")]
  host = Observer(observer_dir(train_reacquire=training))
  try:
    x, flags = host.run(z, stamps, arrivals, packets, edges)
    return x, flags, packets
  finally:
    host.close()


@pytest.mark.parametrize("training", [False, True])
def test_exact_boundary_holds_anchor_and_never_fills_fifth_slot(training):
  s = np.arange(21) * TICK
  x, flags, p = replay(s, s, 55, training)
  np.testing.assert_array_equal(x[5:21, 230], p[:16, 0])
  np.testing.assert_array_equal(x[5:21, 250], 5)
  np.testing.assert_array_equal(x[:, 208:226], x[:, :18])
  np.testing.assert_array_equal(x[:, 226:228], 0)
  np.testing.assert_array_equal(x[:, 228], -1)
  np.testing.assert_array_equal(
    x[20, [118, 140, 162, 184, 206, 228, 250]], [0, 1, 2, 3, 4, -1, 5]
  )
  assert x[25, 118] == -1 and x[25, 230] == p[-1, 0]
  assert flags[28, 3] == 0 and flags[29, 3] == 1
  assert flags[51, 2] and x[51, 250] == -1 and x[51, 0] == 0


@pytest.mark.parametrize("training", [False, True])
def test_buffer_against_all_arrived_source_timestamps(training):
  # The first two samples straddle the left boundary by 1 ns. More than
  # five arrive together. The oldest near packet must survive as an anchor.
  start = np.array(
    [-WINDOW - 1, -WINDOW, -WINDOW + 1, -10_000_000, -7_000_000, -2000, -2, -1, 0]
  )
  rng = np.random.default_rng(42)
  s = np.r_[start, np.cumsum(rng.integers(1, 4 * TICK, size=400))]
  r = np.maximum.accumulate(s + rng.integers(0, 7 * TICK, size=len(s)))
  r[: len(start)] = 0
  r[len(start) :] = np.maximum(0, r[len(start) :])
  n = int(r[-1] // TICK) + 8
  x, flags, p = replay(s, r, n, training)
  assert not flags[:, 2].any()
  for k, row in enumerate(x):
    now = k * TICK
    accepted = np.flatnonzero(r <= now)
    near = accepted[s[accepted] > now - WINDOW][::-1][:5]
    old = accepted[s[accepted] <= now - WINDOW]
    assert row[0] == p[accepted[-1], 0]
    assert row[118] == (
      np.float32(now - s[near[0]]) / np.float32(TICK) if len(near) else -1
    )
    for j, slot in enumerate(row[120:252].reshape(6, 22)):
      idx = (
        (near[j + 1] if j + 1 < len(near) else None)
        if j < 5
        else (old[-1] if len(old) else None)
      )
      if idx is None:
        np.testing.assert_array_equal(slot[:18], row[:18])
        np.testing.assert_array_equal(slot[18:], [0, 0, -1, 0])
      else:
        np.testing.assert_array_equal(slot[:20], p[idx, :20])
        np.testing.assert_allclose(
          slot[20:], [(now - s[idx]) / TICK, (r[idx] - s[idx]) / TICK], rtol=2e-7
        )


def test_duplicate_and_reordered_sources_cannot_replace_anchor():
  s = np.array([0, TICK, TICK, 0, 2 * TICK])
  x, flags, p = replay(s, np.arange(len(s)) * TICK, 8)
  np.testing.assert_array_equal(flags[:, 1][:5], [5, 5, 1, 1, 5])
  np.testing.assert_array_equal(x[5:8, 230], p[[0, 1, 4], 0])
  assert x[6, 251] == 0 and x[7, 251] == 2


def test_stale_training_features_rejected():
  valid = {"id": 1, "target_pose_buffer": BUFFER_VERSION}
  check_feature_cache([valid])
  with pytest.raises(ValueError, match="target history"):
    check_feature_cache([valid, {"id": 2}])
