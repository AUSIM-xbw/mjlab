"""Checks for mirrored reward, split exclusion and offline 200 Hz resampling."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from mjlab.tasks.mz2603_distillation.commands import TargetPoseBuffer
from mjlab.tasks.mz2603_distillation.holdout import RECORDINGS, reject_validation
from mjlab.tasks.mz2603_teleop.posture import arm_angles, wrap
from mjlab.tasks.mz2603_teleop.rewards import swivel_excess
from mjlab.tasks.mz2603_teleop.validation import resample


def test_left_reward_unchanged_and_right_mirrored():
  deg = np.linspace(-359.9, 359.9, 10000)
  theta = np.deg2rad(deg)
  old = wrap(theta - np.deg2rad(30))
  old -= np.clip(old, *np.deg2rad([-28, 34]))
  mirrored = np.column_stack((theta, wrap(np.pi - theta)))
  got = swivel_excess(mirrored)
  np.testing.assert_allclose(got[:, 0], old, atol=2e-14)
  np.testing.assert_allclose(got[:, 0], got[:, 1], atol=2e-14)
  edges = swivel_excess(
    np.deg2rad([[2.0, 178.0], [64.0, 116.0], [0.0, 180.0], [70.0, 110.0]])
  )
  np.testing.assert_allclose(
    np.rad2deg(edges), [[0, 0], [0, 0], [-2, -2], [6, 6]], atol=1e-10
  )


def test_mirrored_pose_gives_identical_weighted_cost():
  q = np.random.default_rng(17).uniform(-2, 2, (2000, 16))
  q[:, 9:] = -q[:, 2:9]
  angle, confidence = arm_angles(q)
  np.testing.assert_allclose(confidence[:, 0], confidence[:, 1], atol=1e-12)
  excess = swivel_excess(angle)
  cost = confidence * (1 - np.hypot(1, excess / np.deg2rad(20)))
  np.testing.assert_allclose(cost[:, 0], cost[:, 1], atol=1e-12)


def test_both_hands_short_arc_and_unchanged_original_knots():
  poses = np.zeros((3, 2, 7))
  poses[:, :, 0] = np.array([[0, 2], [4, -2], [0, 2]])
  q = Rotation.from_euler("z", [170, -170, 170], degrees=True).as_quat()
  poses[:, 0, 3:] = q
  poses[:, 1, 3:] = q * [[-1], [1], [-1]]
  out = resample(poses)
  assert out.shape == (9, 2, 7)
  np.testing.assert_array_equal(out[::4], poses)
  np.testing.assert_allclose(out[:, 0, 0], [0, 1, 2, 3, 4, 3, 2, 1, 0])
  np.testing.assert_allclose(out[:, 1, 0], 2 - out[:, 0, 0])
  for side in (0, 1):
    r = Rotation.from_quat(out[:, side, 3:])
    np.testing.assert_allclose(np.degrees((r[:-1].inv() * r[1:]).magnitude()), 5)
  np.testing.assert_array_equal(resample(poses[:1]), poses[:1])
  poses[1, 0, 3:] = 0
  with pytest.raises(ValueError):
    resample(poses)


def test_source_guard_applies_after_renaming_or_resampling():
  row = RECORDINGS[0]
  for ref in (
    row["sha256"],
    row["segment_sha256"],
    row["input_sha256"],
    row["session"].lower(),
  ):
    with pytest.raises(ValueError, match="Held-out"):
      reject_validation({"source_parts": [{"name": f"copy/{ref}_0.mcap"}]})
  with pytest.raises(ValueError):
    reject_validation({"split": "validation"})
  reject_validation({"id": row["id"], "split": "train", "source_sha256": "0" * 64})


def test_interpolated_packet_is_released_only_at_its_tick():
  p = np.zeros((2, 2, 7))
  p[..., 6] = 1.0
  p[1, :, 0] = [1.0, -1.0]
  y = resample(p)
  stamp = np.arange(len(y)) * 5_000_000
  expanded = np.concatenate((y, np.full((len(y), 1, 7), np.nan)), axis=1)
  buffer = TargetPoseBuffer(stamp, stamp, expanded)
  for i, ns in enumerate(stamp):
    (event,) = buffer.advance(int(ns))
    assert event.index == i and event.available_ns == event.stamp_ns == ns
    np.testing.assert_array_equal(event.pose[:2, 0], [i / 4, -i / 4])
    assert buffer.count == i + 1
  assert buffer.advance(25_000_000) == ()
