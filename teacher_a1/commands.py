"""Public joint order and target event for the standalone MZ2603 A1 teacher."""

from dataclasses import dataclass

import numpy as np

CONTROL_NS = 5_000_000
MPC_JOINT_NAMES = (
  "Waist1_Joint",
  "Waist2_Joint",
  "Waist3_Joint",
  *(f"Larm{i}_Joint" for i in range(1, 8)),
  *(f"Rarm{i}_Joint" for i in range(1, 8)),
)
PUBLIC_JOINT_NAMES = (*MPC_JOINT_NAMES, "Head1_Joint", "Head2_Joint")
JOINT_NAMES = tuple(name for name in MPC_JOINT_NAMES if name != "Waist3_Joint")
AXES = np.array([PUBLIC_JOINT_NAMES.index(name) for name in JOINT_NAMES])


@dataclass(frozen=True)
class PoseEvent:
  """One arrival. Both stamps are in ns relative to the same episode origin."""

  index: int
  stamp_ns: int
  available_ns: int
  pose: np.ndarray

  @classmethod
  def hands(cls, index: int, stamp_ns: int, left, right, *, available_ns=None):
    """Build a bimanual event without an explicit waist target."""
    poses = np.full((3, 7), np.nan, dtype=np.float64)
    hands = np.asarray([left, right], dtype=np.float64)
    if hands.shape != (2, 7) or not np.isfinite(hands).all():
      raise ValueError("Expected two finite [x, y, z, qx, qy, qz, qw] targets")
    if np.any(np.linalg.norm(hands[:, 3:], axis=1) < 1e-8):
      raise ValueError("Each hand needs a nonzero orientation quaternion")
    poses[:2] = hands
    arrival = stamp_ns if available_ns is None else available_ns
    return cls(index, stamp_ns, arrival, poses)
