"""Causal target replay. Source stamps never move with the 200 Hz clock."""

from dataclasses import dataclass

import numpy as np

from mjlab.asset_zoo.robots.mz2603 import POLICY_JOINT_NAMES, PUBLIC_JOINT_NAMES

JOINT_NAMES = tuple(name for name in POLICY_JOINT_NAMES if name != "Waist3_Joint")
AXES = np.array([PUBLIC_JOINT_NAMES.index(name) for name in JOINT_NAMES])
CONTROL_NS = 5_000_000
TARGET_NS = 20_000_000
PLAYBACK_NS = 80_000_000
HORIZON_NS = 60_000_000
POLICY_HZ = 200
TARGET_HZ = 50
FRAME_NAMES = ("left_hand", "right_hand", "waist")
FRAME_BODIES = ("base_link", "Larm09_link", "Rarm09_link", "head02_link")


@dataclass(frozen=True)
class PoseEvent:
  index: int
  stamp_ns: int
  available_ns: int
  pose: np.ndarray


class TargetPoseBuffer:
  """Release only arrived messages; retain source stamps and episode history.

  On a 5 ms grid the newest arrival is the event submitted to IK. Ordinary
  50 Hz input produces one IK solve per frame. Bursts coalesced into a control
  tick remain in the raw event stream and are recorded by the caller.
  """

  def __init__(self, stamp_ns, available_ns, poses):
    self.stamp_ns = np.asarray(stamp_ns, dtype=np.int64)
    self.available_ns = np.asarray(available_ns, dtype=np.int64)
    self.poses = np.asarray(poses, dtype=np.float64)
    n = len(self.stamp_ns)
    if (
      n == 0
      or self.stamp_ns.shape != (n,)
      or self.available_ns.shape != (n,)
      or self.poses.shape != (n, 3, 7)
      or np.any(np.diff(self.stamp_ns) <= 0)
      or np.any(np.diff(self.available_ns) < 0)
      or np.any(self.available_ns < self.stamp_ns)
    ):
      raise ValueError("Expected ordered source and availability clocks and [N,3,7] poses")
    self.reset()

  def reset(self):
    self.count = 0
    self.decision_ns = -CONTROL_NS

  def advance(self, decision_ns: int) -> PoseEvent | None:
    if decision_ns != self.decision_ns + CONTROL_NS:
      raise ValueError("Replay must advance exactly one 5 ms control tick")
    self.decision_ns = decision_ns
    count = int(np.searchsorted(self.available_ns, decision_ns, side="right"))
    if count == self.count:
      return None
    self.count = count
    i = count - 1
    return PoseEvent(i, int(self.stamp_ns[i]), int(self.available_ns[i]), self.poses[i])

  @property
  def reference_start_ns(self) -> int:
    return self.decision_ns - PLAYBACK_NS

  @property
  def preview_slice(self) -> slice:
    # Keep two predecessor knots for a future reference encoder. The complete
    # episode event history is also recorded, so no older memory is discarded.
    begin = max(0, int(np.searchsorted(
      self.stamp_ns[:self.count], self.reference_start_ns, side="right"
    )) - 2)
    return slice(begin, self.count)
