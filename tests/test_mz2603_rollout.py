"""Causal timing and recovery of the independent MZ2603 student."""

import numpy as np
import pytest

from mjlab.tasks.mz2603_distillation.commands import PoseEvent
from mjlab.tasks.mz2603_distillation.evaluation import ErrorStats
from mjlab.tasks.mz2603_distillation.policy import RecurrentPreviewPolicy
from mjlab.tasks.mz2603_distillation.rollout import RawTargetSchedule, StudentRunner


def test_raw_student_schedule_start_brake_hold_and_reconnect():
  schedule = RawTargetSchedule()
  valid = np.zeros((3, 7))
  valid[:, 6] = 1
  missing = valid.copy()
  missing[0] = np.nan
  moving = np.ones(16)
  stopped = np.zeros(16)

  def observe(stamp, arrival, pose=valid):
    schedule.observe(
      PoseEvent(0, stamp * 10**6, arrival * 10**6, pose), arrival * 10**6
    )

  observe(0, 0)
  assert schedule.mode(0, stopped) == "hold"
  observe(0, 5)
  observe(10, 10, missing)
  assert schedule.mode(10 * 10**6, stopped) == "hold"
  observe(20, 20)
  assert schedule.mode(20 * 10**6, stopped) == "tracking"
  assert schedule.mode(95 * 10**6, moving) == "tracking"
  assert schedule.mode(100 * 10**6, moving) == "braking"
  assert schedule.mode(100 * 10**6, stopped) == "hold"
  # A newer stamp is still too late to splice into the issued reference.
  observe(40, 100)
  assert schedule.mode(100 * 10**6, moving) == "braking"
  assert schedule.mode(175 * 10**6, moving) == "hold"
  observe(500, 500, missing)
  assert schedule.mode(500 * 10**6, stopped) == "hold"
  # The prior valid knot still supplies slope history across this long outage.
  observe(520, 520)
  assert schedule.mode(520 * 10**6, stopped) == "tracking"


def test_evaluation_reports_real_event_errors_and_rejects_invalid_predictions():
  stats = ErrorStats((1,))
  error = np.full((256, 1), np.nan)
  error[1::4] = 2
  mask = np.isfinite(error)
  stats.add(error, mask)
  assert stats.result() == {
    "count": [64],
    "rmse": [2.0],
    "p95_sampled": [2.0],
    "max_abs": [2.0],
  }
  error[1] = np.nan
  with pytest.raises(ValueError, match="valid evaluation channel"):
    stats.add(error, mask)


def test_future_event_does_not_partially_advance_the_student():
  policy = RecurrentPreviewPolicy(hidden=32, width=32, heads=4, attention_layers=1)
  runner = StudentRunner(policy, None, np.zeros(59))
  pose = np.zeros((3, 7))
  arrivals = (PoseEvent(0, 0, 0, pose), PoseEvent(1, 1, 1, pose))
  with pytest.raises(ValueError, match="arrived targets"):
    runner.step(0, np.zeros(59), arrivals)
  assert runner.schedule.latest_stamp is None
  assert runner.sequence == 0
