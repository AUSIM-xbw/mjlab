"""Public joint order and target event for the standalone MZ2603 A2 teacher."""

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
    if left is None and right is None:
      raise ValueError("Expected one active hand or a pair")
    for j, p in enumerate((left, right)):
      if p is None:
        continue
      target = np.asarray(p, dtype=np.float64)
      if (
        target.shape != (7,)
        or not np.isfinite(target).all()
        or np.linalg.norm(target[3:]) < 1e-8
      ):
        raise ValueError("Malformed hand pose")
      poses[j] = target
    arrival = stamp_ns if available_ns is None else available_ns
    return cls(index, stamp_ns, arrival, poses)
