"""Detect sustained outward nominal integration at an effective physical boundary."""

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from mjlab.asset_zoo.robots.mz2603.kinematics import WaistKinematics
from mjlab.asset_zoo.robots.mz2603.mz2603_constants import MZ2603_XML
from mjlab.tasks.mz2603_distillation.commands import JOINT_NAMES

DEFAULT_CONFIG = Path(__file__).resolve().parents[4] / "configs/mz2603_dagger.yaml"


@dataclass(frozen=True)
class DetachmentRule:
  lower: np.ndarray
  upper: np.ndarray
  overshoot_rad: float
  boundary_band_rad: float
  sustained_ticks: int

  @classmethod
  def from_config(cls, path: Path = DEFAULT_CONFIG) -> "DetachmentRule":
    cfg = yaml.safe_load(path.read_text())["detachment"]
    ranges = {
      j.attrib["name"]: np.fromstring(j.attrib["range"], sep=" ")
      for j in ET.parse(MZ2603_XML).iter("joint")
      if "range" in j.attrib
    }
    lower, upper = np.stack([ranges[name] for name in JOINT_NAMES]).T
    # The commanded structural roll is zero. Intersect every parallel-waist
    # command face, including those that are soft for the measured state.
    waist = WaistKinematics("cpu")
    slopes, offsets = waist.a.numpy()[:, 0], waist.b.numpy()
    pitch = JOINT_NAMES.index("Waist2_Joint")
    lower[pitch] = max(lower[pitch], np.max(offsets[slopes < 0] / slopes[slopes < 0]))
    upper[pitch] = min(upper[pitch], np.min(offsets[slopes > 0] / slopes[slopes > 0]))
    rule = cls(lower, upper, **cfg)
    if not (
      rule.overshoot_rad > 0
      and rule.boundary_band_rad >= 0
      and rule.sustained_ticks > 0
    ):
      raise ValueError("Invalid DAgger detachment tolerances")
    return rule

  def axis_mask(self, command_q, command_v, state_q):
    """Same measured endpoint as the native receipt. Works on [16] or [T,16]."""
    gap = command_q - state_q
    upper = (
      (command_q > self.upper + self.overshoot_rad)
      & (gap > self.overshoot_rad)
      & (state_q >= self.upper - self.boundary_band_rad)
      & (command_v > 1e-7)
    )
    lower = (
      (command_q < self.lower - self.overshoot_rad)
      & (gap < -self.overshoot_rad)
      & (state_q <= self.lower + self.boundary_band_rad)
      & (command_v < -1e-7)
    )
    return upper | lower

  def sustained(self, mask):
    """Flag confirmed rows only, preserving recovery and short boundary contacts."""
    confirmed = np.zeros_like(mask, dtype=bool)
    n = self.sustained_ticks
    if len(mask) >= n:
      prefix = np.vstack((np.zeros(mask.shape[1], dtype=int), np.cumsum(mask, axis=0)))
      confirmed[n - 1 :] = prefix[n:] - prefix[:-n] == n
    return confirmed
