"""K00/B0 is opt-in. Stored weights are magnitudes, signs live in rewards.py."""

from dataclasses import asdict, fields

from .rewards import (
  ARM_JERK_SCALE,
  ARM_VELOCITY_SCALE,
  PITCH_BAND_RAD,
  VELOCITY_LAG,
  WAIST_EFFORT_SCALE_NM,
  WAIST_JERK_SCALE,
  WAIST_VELOCITY_SCALE,
  Weights,
)

YAW_SCALE_NM = 8.0
ACTIVE = dict(
  position=1.0,
  rotation=0.35,
  velocity=0.08,
  large_error=0.18,
  state_jerk=0.12,
  velocity_bend=0.25,
  acceleration_mismatch=12.0,
  waist_effort=0.12,
  low_pitch=1.2,
  failure=10.0,
)


def weights(**overrides):
  """Explicitly zero every other field including defaults and future additions."""
  values = dict.fromkeys((f.name for f in fields(Weights)), 0.0)
  values.update(overrides or ACTIVE)
  return Weights(**values)


def recipe():
  return dict(
    name="B0",
    alias="K00",
    weights=asdict(weights()),
    yaw_scale_nm=YAW_SCALE_NM,
    pitch_scale_nm=WAIST_EFFORT_SCALE_NM,
    pitch_band_rad=PITCH_BAND_RAD,
    jerk_scales_rad_s3=[WAIST_JERK_SCALE, ARM_JERK_SCALE],
    bend_scales_rad_s=[WAIST_VELOCITY_SCALE, ARM_VELOCITY_SCALE],
    bend_lag_ticks=VELOCITY_LAG,
    waist_arm_mix=[0.25, 0.75],
    tracking_scales_mm=[10, 30, 80],
    tracking_mix=[0.5, 0.3, 0.2],
    rotation_rad=0.10,
    velocity_m_s=0.3,
    large_error_mm=[60, 120],
    dt_s=0.005,
    per_step=True,
    hold_velocity=0.0,
    failure_rule="replace regular score by -10, then subtract mismatch once",
    raw="signed unit-weight output, contributions suppressed on failure except mismatch",
  )
