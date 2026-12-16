"""Reward geometry for MZ2603 V1.1. No additional inputs to the actor."""

import numpy as np


def _rotate(xyz, w, offset):
  return offset + 2 * np.cross(xyz, np.cross(xyz, offset) + w * offset)


def shoulder_centers(world):
  """Base, Larm02 and Rarm02 body poses in xyz + wxyz order, in world."""
  if world.ndim != 3 or world.shape[1:] != (3, 7):
    raise ValueError("Need base and both shoulder frames")
  arms = world[:, 1:]
  # The J2/J3 intersection is 41.5 mm behind each J2 origin in local z.
  at = arms[..., :3] + _rotate(arms[..., 4:], arms[..., 3:4], np.array([0, 0, -0.0415]))
  return _rotate(-world[:, :1, 4:], world[:, :1, 3:4], at - world[:, :1, :3])


def wrist_centers(target):
  """Arm09 xyz + xyzw targets to the J5/J6/J7 intersection, in base_link."""
  offset = np.array([[0.0002, 0, -0.214], [-0.0002, 0, -0.214]])
  return target[..., :3] + _rotate(target[..., 3:6], target[..., 6:7], offset)


def wrap(angle):
  return np.arctan2(np.sin(angle), np.cos(angle))


def arm_angles(compact_q):
  """Express shoulder-wrist swivel for both arms and a geometric confidence.

  Work in the shoulder yaw frame. The J1 yaw drops out of both the arm
  plane and the vertical reference. The J2 offset is mirrored on the right.
  """
  arms = compact_q[..., 2:].reshape(*compact_q.shape[:-1], 2, 7)
  j2 = arms[..., 1] * np.array([-1.0, 1.0]) + np.pi / 12
  j3, bend = arms[..., 2], arms[..., 3]
  c, s = np.cos(j2), np.sin(j2)
  # Elbow direction e = (c, 0, -s). Wrist = alpha*e + beta*R[:,1].
  alpha = 0.33 + 0.26404 * np.cos(bend)
  beta = 0.26404 * np.sin(bend)
  length = np.hypot(alpha, beta)
  ny = beta * np.cos(j3) / length
  nz = (-alpha * s + beta * c * np.sin(j3)) / length
  # Dot elbow with N x (Z x N) and Z x N. Common scale cancels in atan2.
  y = -s - alpha / length * nz
  x = -c * ny
  # Suppress the undefined swivel of a straight arm or a vertical wrist ray.
  confidence = np.clip((np.hypot(x, y) - 0.015) / 0.065, 0.0, 1.0)
  return np.arctan2(y, x), confidence


def elbow_width(xyz):
  """Signed lateral reach from the shoulder midpoint, left then right."""
  axis = xyz[:, 0] - xyz[:, 1]
  axis = axis / np.maximum(np.linalg.norm(axis, axis=-1, keepdims=True), 1.0e-8)
  offset = xyz[:, 2:4] - (xyz[:, :1] + xyz[:, 1:2]) * 0.5
  return np.einsum("nhd,nd->nh", offset, axis) * np.array([1.0, -1.0])


def braking_clearance(q, v, lower, upper, amax, dt=0.005):
  """Distance to each face after the fastest discrete stop, in radians."""
  speed = np.abs(v)
  steps = np.floor(speed / (amax * dt))
  residual = np.maximum(0.0, speed - steps * amax * dt)
  stop = 0.5 * dt * (steps * (speed + residual) + residual)
  return np.minimum(q - lower - stop * (v < 0), upper - q - stop * (v > 0))
