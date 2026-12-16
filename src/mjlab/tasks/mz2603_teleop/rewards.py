"""Score post-forward FK on the source clock, before any per-lane reset."""

from dataclasses import dataclass

import numpy as np

from mjlab.tasks.mz2603_distillation.commands import AXES

from .posture import arm_angles, braking_clearance, wrap, wrist_centers


@dataclass
class Weights:
  position: float = 1.0
  rotation: float = 0.35
  velocity: float = 0.08
  hold: float = 0.10
  tail: float = 0.25
  delta_a: float = 0.008
  magnitude: float = 0.002
  constraint: float = 0.025
  boundary: float = 0.01
  failure: float = 10.0
  acceleration_mismatch: float = 0.25
  large_error: float = 0.18
  recovery: float = 0.16
  swivel: float = 0.08
  swivel_rate: float = 0.012
  elbow: float = 0.055
  braking: float = 0.06
  # Opt in for PPO. Keep previous training recipes and baseline scores intact.
  waist_effort: float = 0.0
  low_pitch: float = 0.0
  state_jerk: float = 0.0
  path_fidelity: float = 0.0
  velocity_bend: float = 0.0
  radial_margin: float = 0.0
  slow_tracking: float = 0.0
  stopping_error: float = 0.0


EXTRA_TERMS = (
  "large_error",
  "recovery",
  "swivel",
  "swivel_rate",
  "elbow",
  "braking",
  "waist_effort",
  "low_pitch",
  "state_jerk",
  "path_fidelity",
  "velocity_bend",
  "radial_margin",
  "slow_tracking",
  "stopping_error",
)
WAIST_CHANNELS = ("yaw", "pitch", "roll", "motor_left", "motor_right")
# A reward scale in N m, independent of command/actuator torque limits.
WAIST_EFFORT_SCALE_NM = 20.0
PITCH_BAND_RAD = 0.025
WAIST_JERK_SCALE = 150.0
ARM_JERK_SCALE = 500.0
VELOCITY_LAG = 6  # 30 ms at 200 Hz
WAIST_VELOCITY_SCALE = 0.034
ARM_VELOCITY_SCALE = 0.28
REACH_BAND_M = (0.30, 0.57)
REACH_SCALE_M = 0.04
SLOW_SPEED_M_S = 0.12
VELOCITY_ERROR_M_S = 0.05
STOPPING_TIME_S = 0.060
STOPPING_SCALE_M = 0.006
STOPPING_SPEED_M_S = 0.10


def stopping_error_cost(before, after, ref):
  """Penalize projected overshoot as the target slows or comes to rest.

  With relative velocity reduced linearly to zero in 60 ms, the remaining
  displacement is v_rel * 30 ms. Score in the moving target frame, using
  measured FK and only the target interval ending at this step. This reward
  does not extrapolate an observation or issue a braking command.
  """
  x = before[:, 38:52].reshape(-1, 2, 7)[..., :3].astype(np.float64)
  y = after[:, 38:52].reshape(-1, 2, 7)[..., :3].astype(np.float64)
  motion = y - x
  error = x + ref[..., 7:8] * motion - ref[..., :3]
  relative = 200 * motion - ref[..., 8:11]
  projected = error + (STOPPING_TIME_S / 2) * relative
  speed = np.linalg.norm(ref[..., 8:11], axis=-1)
  gain = 1 / (1 + (speed / STOPPING_SPEED_M_S) ** 4)
  cost = np.hypot(1, np.linalg.norm(projected, axis=-1) / STOPPING_SCALE_M) - 1
  valid = (ref[..., 7] > 0) & (ref[..., 11] > 0)
  return np.where(valid, gain * cost, 0).sum(1) / np.maximum(1, valid.sum(1))


def slow_tracking_cost(before, after, ref, past_ref):
  """Penalize residual hand speed during slow movement and after a stop.

  Both target speeds control the weight. This keeps full-speed tracking and
  the transition into a stop largely independent of this cost. The desired
  velocity follows the same fixed lag as path_cost. A slow moving target
  still requires motion in the right direction. No reward for freezing.
  """
  measured = (after[:, 38:52].astype(float) - before[:, 38:52]).reshape(-1, 2, 7)
  residual = 200 * measured[..., :3] - past_ref[..., 8:11]

  def gain(sample):
    valid = (sample[..., 7] > 0) & (sample[..., 11] > 0)
    speed2 = np.square(sample[..., 8:11]).sum(-1)
    return np.where(valid, 1 / (1 + speed2 / SLOW_SPEED_M_S**2), 0.0)

  gain_now = gain(ref)
  gain_past = gain(past_ref)
  cost = np.hypot(1, np.linalg.norm(residual, axis=-1) / VELOCITY_ERROR_M_S) - 1
  active = (gain_now > 0) & (gain_past > 0)
  cost = np.where(active, cost * gain_now * gain_past, 0)
  return cost.sum(1) / np.maximum(1, active.sum(1))


def radial_margin_cost(shoulders, ref):
  """Train-only soft margin about the measured shoulders, for valid targets.

  Physical radial reach is about 0.2805..0.5940 m at the elbow limits.
  This shaping cost leaves roughly 2 cm of room on either side. It neither
  changes the task-space goals nor restricts the actor or execution.
  """
  length = np.linalg.norm(wrist_centers(ref) - shoulders, axis=-1)
  margin = length - np.clip(length, *REACH_BAND_M)
  cost = np.hypot(1, margin / REACH_SCALE_M) - 1
  valid = ref[..., 7] > 0
  return np.where(valid, cost, 0).sum(1) / np.maximum(1, valid.sum(1))


class VelocityHistory:
  """Causal second difference of measured velocity over two 30 ms intervals.

  Each lane has its own episode clock. The initial feedback is kept, but the
  cost is zero until a full 60 ms window is available in that episode.
  Never feed this Train-only statistic into the host, policy or evaluator.
  """

  def __init__(self, n):
    self.ring = np.zeros((n, 2 * VELOCITY_LAG, 16), dtype=np.float64)
    self.lanes = np.arange(n)

  def step(self, steps, previous, current):
    start = steps == 0
    self.ring[start, 0] = previous[start]
    age = steps + 1
    span = 2 * VELOCITY_LAG
    delayed = self.ring[self.lanes, (age - VELOCITY_LAG) % span]
    first = self.ring[self.lanes, age % span]
    self.ring[self.lanes, age % span] = current
    bend = current - 2 * delayed + first
    bend[age < span] = 0
    waist = np.hypot(1, bend[:, :2] / WAIST_VELOCITY_SCALE) - 1
    arms = np.hypot(1, bend[:, 2:] / ARM_VELOCITY_SCALE) - 1
    return 0.25 * waist.mean(1) + 0.75 * arms.mean(1)


def measured_jerk_cost(jerk):
  """Robust cost on actual velocity second differences in rad/s³."""
  if jerk.ndim != 2 or jerk.shape[1] != 16 or not np.isfinite(jerk).all():
    raise ValueError("Expected finite 16-axis measured jerk")
  waist = np.hypot(1, jerk[:, :2] / WAIST_JERK_SCALE) - 1
  arms = np.hypot(1, jerk[:, 2:] / ARM_JERK_SCALE) - 1
  return 0.25 * waist.mean(1) + 0.75 * arms.mean(1)


def waist_effort_cost(feedback_nm, *, yaw_scale_nm=WAIST_EFFORT_SCALE_NM):
  """Mean squared measured motor contribution on the two controlled axes."""
  if feedback_nm.ndim != 2 or feedback_nm.shape[1] != len(WAIST_CHANNELS):
    raise ValueError("Expected signed waist and parallel motor feedback")
  if not np.isfinite(feedback_nm).all():
    raise FloatingPointError("Non-finite waist torque feedback")
  if not np.isfinite(yaw_scale_nm) or yaw_scale_nm <= 0:
    raise ValueError("Expected positive yaw torque normalization")
  scales = np.array([yaw_scale_nm, WAIST_EFFORT_SCALE_NM], dtype=np.float64)
  return np.square(feedback_nm[:, :2].astype(np.float64) / scales).mean(1)


def swivel_excess(angle):
  """Mirror right to left before measuring excess outside the 2..64 degree band."""
  mirrored = (angle - np.array([0.0, np.pi])) * np.array([1.0, -1.0])
  deviation = wrap(mirrored - np.deg2rad(30.0))
  return deviation - np.clip(deviation, np.deg2rad(-28.0), np.deg2rad(34.0))


def continuous_terms(
  before,
  after,
  ref,
  cmd,
  rule,
  amax,
  width,
  *,
  waist_effort_nm,
  yaw_scale_nm=WAIST_EFFORT_SCALE_NM,
  state_jerk=None,
  past_ref=None,
  velocity_bend=None,
  shoulders=None,
  slow_tracking=False,
  stopping_error=False,
):
  """Unweighted [environment, term] rewards. Both states use the same target."""
  target = ref[:, :, :3]
  valid = ref[:, :, 7] > 0
  p0 = before[:, 38:52].reshape(-1, 2, 7)[:, :, :3].astype(np.float64)
  p1 = after[:, 38:52].reshape(-1, 2, 7)[:, :, :3].astype(np.float64)
  err0 = np.linalg.norm(target - p0, axis=2)
  err1 = np.linalg.norm(target - p1, axis=2)
  residual = np.linalg.norm(target - (p0 + ref[:, :, 7:8] * (p1 - p0)), axis=2)
  tail = np.maximum(residual - 0.06, 0.0) / 0.12
  large_error = 1.0 - np.hypot(1.0, tail)
  progress = np.clip((err0 - err1) / 0.01, -1.0, 1.0)
  progress *= np.clip((err0 - 0.06) / 0.06, 0.0, 1.0)

  def hands(x):
    return np.where(valid, x, 0.0).sum(1) / np.maximum(valid.sum(1), 1)

  angle, conf = arm_angles(after[:, AXES])
  prev, old_conf = arm_angles(before[:, AXES])
  outside = swivel_excess(angle)
  swivel = conf * (1.0 - np.hypot(1.0, outside / np.deg2rad(20)))
  rate = np.maximum(np.abs(wrap(angle - prev)) / 0.005 - 3.0, 0.0)
  smooth = np.minimum(conf, old_conf) * (1.0 - np.hypot(1.0, rate / 5.0))
  outward = np.maximum(width - 0.42, 0.0) / 0.10
  q, v = cmd[:, 0], cmd[:, 1]
  margin = braking_clearance(q, v, rule.lower, rule.upper, amax)
  near = np.clip(1.0 - margin / 0.09, 0.0, 1.0)
  approaching = np.where(v > 0, rule.upper - q, q - rule.lower)
  speed = np.clip(np.abs(v) / 1.5, 0.0, 1.0)
  risk = (near**2 * speed) * (approaching <= (rule.upper - rule.lower) * 0.5)
  return np.column_stack(
    (
      hands(large_error),
      hands(progress),
      swivel.mean(1),
      smooth.mean(1),
      -np.square(outward).mean(1),
      -risk.max(1),
      -waist_effort_cost(waist_effort_nm, yaw_scale_nm=yaw_scale_nm),
      # Measured pitch after physics, never the requested or integrated pitch.
      -np.square(np.maximum(1.0 - after[:, 1].astype(float) / PITCH_BAND_RAD, 0.0)),
      -measured_jerk_cost(state_jerk)
      if state_jerk is not None
      else np.zeros(len(after)),
      -path_cost(before, after, ref, past_ref)
      if past_ref is not None
      else np.zeros(len(after)),
      -velocity_bend if velocity_bend is not None else np.zeros(len(after)),
      -radial_margin_cost(shoulders, ref)
      if shoulders is not None
      else np.zeros(len(after)),
      -slow_tracking_cost(before, after, ref, past_ref)
      if slow_tracking and past_ref is not None
      else np.zeros(len(after)),
      -stopping_error_cost(before, after, ref)
      if stopping_error
      else np.zeros(len(after)),
    )
  )


def normalized_acceleration_mse(policy, applied, limits):
  """Per-environment correction, including overrides before native execution."""
  return np.square((policy - applied) / limits).mean(axis=-1)


def tracking_errors(before, after, ref):
  """Interpolate the measured FK, never the policy's target packets."""
  x = before[:, 38:52].reshape(-1, 2, 7).astype(np.float64)
  y = after[:, 38:52].reshape(-1, 2, 7).astype(np.float64)
  w = ref[:, :, 7]
  d = y[:, :, :3] - x[:, :, :3]
  p = x[:, :, :3] + w[:, :, None] * d
  error = np.linalg.norm(p - ref[:, :, :3], axis=2)
  u, v = x[:, :, 3:], y[:, :, 3:]
  u /= np.linalg.norm(u, axis=2, keepdims=True)
  v /= np.linalg.norm(v, axis=2, keepdims=True)
  dot = (u * v).sum(2)
  v *= np.where(dot < 0, -1, 1)[:, :, None]
  angle = np.arccos(np.minimum(abs(dot), 1))
  # Slerp weights share a denominator, removed by the final normalization.
  theta = np.maximum(angle, 1.0e-9)
  quat = np.sin((1 - w) * theta)[:, :, None] * u + np.sin(w * theta)[:, :, None] * v
  quat /= np.linalg.norm(quat, axis=2, keepdims=True)
  rot = 2 * np.arccos(np.minimum(abs((quat * ref[:, :, 3:7]).sum(2)), 1))
  speed = np.linalg.norm(d * 200 - ref[:, :, 8:11], axis=2)
  return error, rot, speed


def path_cost(before, after, ref, past_ref):
  """Train-only shape regularizer at a constant, prespecified response lag.

  The main tracking reward keeps its original zero offset. No lag fitting or
  changes to actor input, command timing or evaluation are performed here.
  """
  valid = (ref[:, :, 7] > 0) & (past_ref[:, :, 7] > 0)
  pos, rot, speed = tracking_errors(before, after, past_ref)
  cost = (
    np.hypot(1, pos / 0.008)
    - 1
    + 0.3 * (np.hypot(1, rot / 0.03) - 1)
    + 0.1 * past_ref[:, :, 11] * (np.hypot(1, speed / 0.2) - 1)
  )
  return (cost * valid).sum(1) / np.maximum(valid.sum(1), 1)


def reward(
  weights,
  before,
  after,
  ref,
  previous,
  cmd,
  flags,
  rule,
  failed,
  *,
  mismatch,
  extra=None,
):
  pos, rot, speed = tracking_errors(before, after, ref)
  score = (
    0.5 * np.exp(-((pos / 0.01) ** 2))
    + 0.3 * np.exp(-((pos / 0.03) ** 2))
    + 0.2 * np.exp(-((pos / 0.08) ** 2))
  )
  velocity_valid = ref[:, :, 11]
  static = np.linalg.norm(ref[:, :, 8:11], axis=2) < 0.01
  hand = (
    weights.position * score
    + weights.rotation * np.exp(-((rot / 0.10) ** 2))
    + weights.velocity * velocity_valid * np.exp(-((speed / 0.3) ** 2))
    + weights.hold * velocity_valid * static * score
    - weights.tail * np.clip((pos - 0.06) / 0.12, 0, 1)
  )
  valid = ref[:, :, 7] > 0
  tracking = (hand * valid).sum(1) / np.maximum(valid.sum(1), 1)
  q, a = cmd[:, 0], cmd[:, 3]
  margin = np.minimum(rule.upper - q, q - rule.lower)
  penalty = (
    weights.delta_a * np.square((a - previous[:, 3]) / 10).mean(1)
    + weights.magnitude * np.square(a / 30).mean(1)
    + weights.constraint * (flags != 0).mean(1)
    + weights.boundary * np.clip(1 - margin / 0.02, 0, 1).mean(1)
  )
  if extra is not None:
    tracking += extra @ np.array([getattr(weights, name) for name in EXTRA_TERMS])
  result = np.where(failed, -weights.failure, tracking - penalty)
  result -= weights.acceleration_mismatch * mismatch
  if not np.isfinite(result).all():
    raise FloatingPointError("Non-finite reward")
  return result.astype(np.float32), pos, rot, valid
