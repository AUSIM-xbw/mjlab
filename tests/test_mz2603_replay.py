"""Check endpoint velocity units, origin and reference frame independently of J."""

import runpy
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

pytest.importorskip("rosbags")
pytest.importorskip("matplotlib")

REPLAY = runpy.run_path(
  str(Path(__file__).parents[1] / "scripts" / "replay_mz2603_bag.py")
)


def test_endpoint_velocity_matches_centered_pose_derivative():
  rng = np.random.default_rng(17)
  q = rng.uniform(-0.15, 0.15, size=(6, 19))
  q[:, 1] = np.linspace(0.05, 0.4, 6)
  v = rng.uniform(-0.3, 0.3, size=q.shape)
  eps = 1e-6
  plus, minus = REPLAY["fk"](q + eps * v), REPLAY["fk"](q - eps * v)
  actual = REPLAY["endpoint_velocity"](q, v)
  linear = (plus[..., :3] - minus[..., :3]) / (2 * eps)
  # R(t+h) R(t-h)^T gives angular velocity in the fixed reference frame.
  rp = Rotation.from_quat(np.roll(plus[..., 3:], -1, axis=-1).reshape(-1, 4))
  rm = Rotation.from_quat(np.roll(minus[..., 3:], -1, axis=-1).reshape(-1, 4))
  angular = (rp * rm.inv()).as_rotvec().reshape(6, 2, 3) / (2 * eps)
  np.testing.assert_allclose(actual[..., :3], linear, atol=1e-9, rtol=0)
  np.testing.assert_allclose(actual[..., 3:], angular, atol=1e-8, rtol=0)
  np.testing.assert_array_equal(REPLAY["endpoint_velocity"](q, np.zeros_like(v)), 0)
