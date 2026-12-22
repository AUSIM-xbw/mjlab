"""Base-frame position and complete orientation bins."""

import numpy as np
from scipy.spatial.transform import Rotation


def pose_bins(p):
  pos = np.floor(p[..., :3] / 0.12).astype(int)
  r = Rotation.from_quat(p[..., 3:].reshape(-1, 4)).as_matrix()
  x, z = r[:, :, 0], r[:, :, 2]
  phi = np.arctan2(z[:, 1], z[:, 0])
  sin, cos = np.sin(phi), np.cos(phi)
  east = np.column_stack([-sin, cos, np.zeros(len(z))])
  north = np.cross(east, z)
  twist = np.arctan2((east * x).sum(1), (north * x).sum(1))

  def angle(a, n):
    return np.floor((a + np.pi) * n / (2 * np.pi)).astype(int) % n

  direction = angle(phi, 12) + 12 * np.clip(
    np.floor((z[:, 2] + 1) * 3).astype(int), 0, 5
  )
  ori = np.c_[direction, angle(twist, 8)].reshape(*pos.shape[:-1], 2)
  return np.concatenate([pos, ori], axis=-1)


def speedbin(v, bounds):
  return np.where(
    v <= 1.0e-5, 0, 1 + np.searchsorted(bounds, np.round(v, 7), side="right")
  )
