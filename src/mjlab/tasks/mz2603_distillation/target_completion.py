"""Causal base_link hand targets shared by the online teacher and student."""

from dataclasses import dataclass
from enum import IntEnum

import numpy as np

from .commands import PoseEvent

COMPLETION_VERSION = "fk_anchor_hold_v1"


class CompletionSource(IntEnum):
  ABSENT = 0
  RAW = 1
  FK_HOLD = 2
  PREVIOUS_TARGET = 3


def pose_valid(pose):
  """The controller accepts finite xyz and a nonzero xyzw quaternion."""
  pose = np.asarray(pose)
  return np.isfinite(pose).all(axis=-1) & (
    np.linalg.norm(pose[..., 3:], axis=-1) > 1e-8
  )


@dataclass(frozen=True)
class CompletedPoseEvent(PoseEvent):
  raw_pose: np.ndarray
  raw_valid: np.ndarray
  completion_source: np.ndarray


class TargetPoseCompletion:
  """Latch both position and orientation at the first missing event per hand."""

  def __init__(self):
    self.last_raw = np.full((2, 7), np.nan)
    self.anchor = np.full((2, 7), np.nan)
    self.source = np.zeros(2, dtype=np.uint8)

  def complete(self, events, feedback):
    if not events:
      return ()
    fk = (
      np.asarray(feedback)[38:52].reshape(2, 7)
      if feedback is not None
      else np.full((2, 7), np.nan)
    )
    fk_valid = pose_valid(fk)
    result = []
    for event in events:
      raw = event.pose
      valid = pose_valid(raw[:2])
      effective = raw.copy()
      source = np.zeros(2, dtype=np.uint8)
      for hand in range(2):
        if valid[hand]:
          self.last_raw[hand] = raw[hand]
          self.source[hand] = CompletionSource.ABSENT
          source[hand] = CompletionSource.RAW
        else:
          if not self.source[hand]:
            if fk_valid[hand]:
              self.anchor[hand] = fk[hand]
              self.source[hand] = CompletionSource.FK_HOLD
            elif pose_valid(self.last_raw[hand]):
              self.anchor[hand] = self.last_raw[hand]
              self.source[hand] = CompletionSource.PREVIOUS_TARGET
          # Two absent hands never create a motion event or refresh tracking.
          if valid.any() and self.source[hand]:
            effective[hand] = self.anchor[hand]
            source[hand] = self.source[hand]
          else:
            effective[hand] = np.nan
      result.append(
        CompletedPoseEvent(
          event.index, event.stamp_ns, event.available_ns, effective, raw, valid, source
        )
      )
    return tuple(result)
