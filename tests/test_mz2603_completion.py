"""Causal target completion preserves raw events and uses fixed live FK anchors."""

import numpy as np

from mjlab.tasks.mz2603_distillation.commands import PoseEvent
from mjlab.tasks.mz2603_distillation.observations import hand_features
from mjlab.tasks.mz2603_distillation.target_completion import TargetPoseCompletion


def test_fixed_live_hand_anchor_resume_and_dropout():
  completion = TargetPoseCompletion()
  target = np.zeros((3, 7))
  target[:, 6] = 1
  target[0, 0] = 0.35
  target[1, 0] = -0.35
  fk = target.copy()
  fk[:, 1] = 0.06
  feedback = np.r_[np.zeros(38), fk.ravel()]
  right_missing = target.copy()
  right_missing[1] = np.nan
  first = completion.complete((PoseEvent(0, -3, 0, right_missing),), feedback)[0]
  np.testing.assert_array_equal(first.raw_valid, [True, False])
  np.testing.assert_array_equal(first.completion_source, [1, 2])
  np.testing.assert_array_equal(first.pose[1], fk[1])
  np.testing.assert_array_equal(hand_features(first.pose)[-2:], [1, 1])
  assert (first.index, first.stamp_ns, first.available_ns) == (0, -3, 0)
  assert np.isnan(first.raw_pose[1]).all()
  feedback[45:52] += 0.1
  assert completion.complete((), feedback) == ()
  missing = right_missing.copy()
  missing[0] = np.nan
  both, second, restored = completion.complete(
    (
      PoseEvent(1, 10, 12, missing),
      PoseEvent(2, 20, 22, right_missing),
      PoseEvent(3, 30, 32, target),
    ),
    feedback,
  )
  np.testing.assert_array_equal(both.completion_source, [0, 0])
  assert np.isnan(both.pose[:2]).all()
  np.testing.assert_array_equal(second.pose[1], fk[1])
  np.testing.assert_array_equal(restored.pose, target)
  np.testing.assert_array_equal(restored.completion_source, [1, 1])
  fresh = completion.complete((PoseEvent(4, 40, 42, right_missing),), feedback)[0]
  np.testing.assert_array_equal(fresh.pose[1], feedback[45:52])


def test_prior_valid_target_fallback_remains_fixed_until_reenabled():
  completion = TargetPoseCompletion()
  target = np.zeros((3, 7))
  target[:, 6] = 1
  missing = target.copy()
  missing[0] = np.nan
  full, fallback = completion.complete(
    (PoseEvent(0, 0, 0, target), PoseEvent(1, 10, 10, missing)), None
  )
  assert fallback.completion_source.tolist() == [3, 1]
  np.testing.assert_array_equal(full.pose[0], fallback.pose[0])
  feedback = np.r_[np.zeros(38), target.ravel()]
  feedback[38] = 3
  repeated = completion.complete((PoseEvent(2, 20, 20, missing),), feedback)[0]
  np.testing.assert_array_equal(repeated.pose[0], fallback.pose[0])
  cold = TargetPoseCompletion().complete((PoseEvent(0, 0, 0, missing),), None)[0]
  assert np.isnan(cold.pose[0]).all() and cold.completion_source.tolist() == [0, 1]
