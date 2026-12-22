"""Frozen signed B0_TRACK r1. Geometry and future references stay outside PPO input."""

import hashlib
import json
from dataclasses import fields
from pathlib import Path

import numpy as np

from mjlab.tasks.mz2603_distillation.commands import AXES

from . import b0
from .commands import reference_grid
from .posture import wrist_centers
from .rewards import (
  ARM_VELOCITY_SCALE,
  PITCH_BAND_RAD,
  REACH_BAND_M,
  REACH_SCALE_M,
  WAIST_VELOCITY_SCALE,
  Weights,
  measured_jerk_cost,
  normalized_acceleration_mse,
  tracking_errors,
)
from .standard_motion.scoring import dynamics

SOURCE = Path(__file__).with_name("MZ2603-RL-B0-Reward.json")
SHA = "aee0b5f265dce72c596c300099493f7352cfc2aa5275cc5fd3b847dcec25fea6"
TOLERANCE = 2e-6


def design():
  data = SOURCE.read_bytes()
  if hashlib.sha256(data).hexdigest() != SHA:
    raise ValueError("B0_TRACK design changed")
  return json.loads(data)


SPEC = design()
COEF = SPEC["signed_coefficients"]
TERMS = tuple(COEF)
TRACK = SPEC["scoring"]
POS = TRACK["position"]
ROT = TRACK["rotation"]
ANGLES = np.deg2rad(ROT["scales_deg"])


def recipe():
  zeros = dict.fromkeys(SPEC["disabled"], 0.0)
  return dict(
    design(),
    design_sha256=SHA,
    effective_signed_coefficients=zeros | COEF,
    rotation_scales_rad=ANGLES.tolist(),
    arm_compact_indices=[list(range(2, 9)), list(range(9, 16))],
    arm_feedback_indices=AXES[2:].tolist(),
    radial_band_m=list(REACH_BAND_M),
    radial_scale_m=REACH_SCALE_M,
    pitch_band_rad=PITCH_BAND_RAD,
    denominator="valid hands, including valid poses without velocity",
    common_without_mismatch="total minus signed acceleration_mismatch",
    tail="no hand terms without targets, non-hand terms still active",
  )


def weights():
  """Legacy-compatible switches for histories. Only score() applies coefficients."""
  return b0.weights(**{f.name: abs(COEF.get(f.name, 0.0)) for f in fields(Weights)})


def mixture(error, scales, weights):
  return sum(
    w * np.exp(-np.square(error / s)) for s, w in zip(scales, weights, strict=True)
  )


def score(before, after, ref, rule, failed, mismatch, jerk, bend, shoulders):
  """One row per lane or transition. Inputs are post-physics, before reset."""
  if shoulders is None or shoulders.shape != (len(after), 2, 3):
    raise ValueError("Both measured shoulder centers required")
  if not np.isfinite(shoulders[~failed]).all():
    raise ValueError("Invalid measured shoulder centers")
  pos, rot, speed = tracking_errors(before, after, ref)
  valid = ref[..., 7] > 0
  count = np.maximum(1, valid.sum(1))

  def hands(x):
    return np.where(valid, x, 0).sum(1) / count

  d = np.linalg.norm(wrist_centers(ref) - shoulders, axis=-1)
  x2 = np.square((d - np.clip(d, *REACH_BAND_M)) / REACH_SCALE_M)
  q = after[:, AXES[2:]].astype(float)
  lo, hi = rule.lower[2:], rule.upper[2:]
  margins = np.minimum(q - lo, hi - q) / (hi - lo)
  m = margins.reshape(-1, 2, 7).min(2)
  low = np.clip(1 - after[:, 1].astype(float) / PITCH_BAND_RAD, 0, 1)
  # Features are unsigned. In particular, failure never cancels mismatch.
  features = dict(
    position=hands(mixture(pos * 1000, POS["scales_mm"], POS["mix"])),
    rotation=hands(mixture(rot, ANGLES, ROT["mix"])),
    velocity=hands(
      np.where(
        ref[..., 11] > 0, np.exp(-np.square(speed / TRACK["velocity"]["scale_m_s"])), 0
      )
    ),
    large_error=hands(np.hypot(1, np.maximum(pos - 0.06, 0) / 0.12) - 1),
    state_jerk=measured_jerk_cost(jerk),
    velocity_bend=bend,
    acceleration_mismatch=mismatch,
    waist_effort=np.zeros(len(after)),
    low_pitch=low**2,
    radial_margin=hands(x2 / (1 + x2)),
    joint_margin=hands(np.clip(1 - m / 0.08, 0, 1) ** 2),
    failure=failed.astype(float),
  )
  contributions = np.column_stack(
    [
      COEF[k]
      * (
        features[k]
        if k in ("failure", "acceleration_mismatch")
        else np.where(failed, 0, features[k])
      )
      for k in TERMS
    ]
  )
  total = contributions.sum(1).astype(np.float32)
  if not np.isfinite(total).all():
    raise FloatingPointError("Non-finite B0_TRACK reward")
  return total, pos, rot, valid, contributions


def rescore(ep, wave, rule, amax):
  """Reconstruct the two differences on a whole episode, never on a cut window."""
  cmd = wave["receipt"]
  state = wave["body_state"]
  time = wave["body_state_ns"]
  n = len(cmd)
  if not n or len(state) != n + 1 or not np.array_equal(time[:-1], wave["decision_ns"]):
    raise ValueError("Expected T decisions and T+1 measured states")
  _, _, jerk, delta = dynamics(time, state)
  bend = 0.25 * (np.hypot(1, delta[:, :2] / WAIST_VELOCITY_SCALE) - 1).mean(1)
  bend += 0.75 * (np.hypot(1, delta[:, 2:] / ARM_VELOCITY_SCALE) - 1).mean(1)
  ref = reference_grid(ep.stamp_ns, ep.poses, n)
  mismatch = normalized_acceleration_mse(wave["raw_acceleration"], cmd[:, 3], amax)
  failed = wave["failed"].astype(bool)
  total, _, _, valid, values = score(
    state[:-1], state[1:], ref, rule, failed, mismatch, jerk, bend, wave["shoulders"]
  )
  masks = {k: ~failed for k in TERMS}
  for k in TRACK["hand_terms"]:
    masks[k] = ~failed & valid.any(1)
  masks["velocity"] = ~failed & (valid & (ref[..., 11] > 0)).any(1)
  masks["state_jerk"] = ~failed & (np.arange(n) >= 1)
  masks["velocity_bend"] = ~failed & (np.arange(n) >= 11)
  masks["failure"] = masks["acceleration_mismatch"] = np.ones(n, bool)
  weighted = dict(zip(TERMS, values.T, strict=True))
  residual = sum(weighted.values()) - total
  if np.max(abs(residual)) > TOLERANCE:
    raise ValueError("B0_TRACK signed contributions disagree")
  common = sum(v for k, v in weighted.items() if k != "acceleration_mismatch")
  return dict(
    total=total.astype(float),
    weighted=weighted,
    masks=masks,
    ref=ref,
    common_without_mismatch=common,
    residual=residual,
  )
