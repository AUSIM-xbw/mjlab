import numpy as np
import pytest

from mjlab.tasks.mz2603_distillation.resampling import resample_pose_stream


def test_resampling_grid_missing_poses_and_gaps():
  t = np.array([0, 20, 40, 120], dtype=np.int64) * 1_000_000 + 1_790_000_000_000_000_000
  p = np.full((4, 3, 7), np.nan)
  p[:, 0] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
  p[1:, 0, 0] = [0.02, 0.04, 0.12]
  p[1, 0, 3:] = [0.0, 0.0, 1.0, 0.0]
  p[0, 1] = p[0, 0]
  a = t + np.array([2, 4, 3, 2]) * 1_000_000
  grid, arrival, result = resample_pose_stream(t, a, p)
  np.testing.assert_array_equal(
    (grid - t[0]) // 1_000_000, [0, 5, 10, 15, 20, 25, 30, 35, 40, 120]
  )
  np.testing.assert_allclose(result[2, 0, :3], [0.01, 0, 0])
  np.testing.assert_allclose(result[2, 0, 3:], [0, 0, np.sqrt(0.5), np.sqrt(0.5)])
  assert np.isnan(result[1, 1]).all()
  np.testing.assert_array_equal(arrival[[0, 4, 8, 9]], a)
  assert (arrival >= grid).all()
  np.testing.assert_array_equal(result[[0, 4, 8, 9]], p)


def test_resampling_antipodal_and_singleton():
  p = np.tile([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], (2, 3, 1))
  p[1, :, 3:] *= -1
  _, _, q = resample_pose_stream([0, 20_000_000], [0, 20_000_000], p)
  np.testing.assert_allclose(np.abs(q[1:4, :, 6]), 1)
  assert len(resample_pose_stream([0], [0], p[:1])[0]) == 1


def test_resampling_rejects_noncausal_source():
  with pytest.raises(ValueError):
    resample_pose_stream([20, 0], [20, 21], np.zeros((2, 3, 7)))


def test_resampling_retains_rotational_waist_without_translation():
  stamps = [0, 20_000_000]
  poses = np.full((2, 3, 7), np.nan)
  poses[0, 2, 3:] = [0, 0, 0, 1]
  poses[1, 2, 3:] = [0, 1, 0, 0]
  _, _, result = resample_pose_stream(stamps, stamps, poses, orientation_only=(2,))
  assert np.isnan(result[2, :, :3]).all()
  np.testing.assert_allclose(result[2, 2, 3:], [0, np.sqrt(0.5), 0, np.sqrt(0.5)])
  assert np.isnan(result[2, :2]).all()
