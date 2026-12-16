"""Source-aligned movement diagnostics use measured 200 Hz signals only."""

import numpy as np
import pytest
from scripts.mz2603_rl_smooth import (
  DT,
  hand_report,
  joint_signals,
  target_masks,
)


def example():
  clock = np.arange(101) * DT
  poses = np.zeros((101, 2, 7))
  poses[:, :, 6] = 1
  poses[:, 0, 0] = np.arange(101) * 0.001
  state = np.zeros((101, 59))
  state[:, 38:52] = poses.reshape(101, 14)
  target = dict(
    poses=poses, target_stamp_ns=clock.copy(), target_available_ns=clock.copy()
  )
  return clock, state, target, np.zeros(100, dtype=bool)


def test_motion_differencing_uses_velocity_and_rejects_clock_gaps():
  clock, state, _, _ = example()
  state[:, 19] = 0.5 * 21 * (clock / 1e9) ** 2
  state[:, 21] = np.arange(len(state)) ** 3
  v, a, j, _ = joint_signals(clock, state)
  np.testing.assert_allclose(j[:, 0], 21)
  np.testing.assert_array_equal(j[:, 1:], 0)
  np.testing.assert_allclose(v[1:] - v[:-1], a[1:] / 200)
  clock[17] += DT
  with pytest.raises(ValueError, match="5 ms"):
    joint_signals(clock, state)


def test_detects_stall_and_recovery_but_not_missing_input_or_turnaround():
  clock, state, target, guard = example()
  state[41:47, 38] = state[40, 38]
  v, a, j, _ = joint_signals(clock, state)

  def events():
    return hand_report(clock, state, guard, target, 0, v, a, j, {})["stalls"]

  (stall,) = events()
  assert stall["ms"] == 30
  assert stall["peak_after_m_s"] > 1
  guard[39] = True
  assert not events()
  guard[39] = False
  target["poses"][40, 0, 0] = np.nan
  assert not events()
  target["poses"][40, 0, 0] = 0.04
  target["poses"][41:, 0, 0] = 0.04 - np.arange(1, 61) * 0.001
  assert not events()
  masks, _, _ = target_masks(clock, target, guard, 0)
  assert masks["reversal"][39]
  assert target_masks(clock, target, guard, 1)[0]["hold"].sum() == 84
