"""Independent per-episode state for a frozen replay of the training reward."""

import numpy as np

from mjlab.tasks.mz2603_distillation.commands import AXES, CONTROL_NS

from .. import b0
from ..commands import reference_grid
from ..rewards import (
  EXTRA_TERMS,
  VelocityHistory,
  continuous_terms,
  normalized_acceleration_mse,
  reward,
)


def dynamics(clock, state):
  """Raw feedback differences, aligned to transition endpoints."""
  if (
    state.shape != (len(clock), 59)
    or not len(clock)
    or clock[0] != 0
    or np.any(np.diff(clock) != CONTROL_NS)
    or not np.isfinite(state).all()
  ):
    raise ValueError("Need consecutive finite 5 ms feedback within one reset")
  v = state[:, 19 + AXES].astype(float)
  a = np.diff(v, axis=0) / 0.005
  j = np.zeros_like(a)
  j[1:] = np.diff(a, axis=0) / 0.005
  bend = np.zeros_like(a)
  bend[11:] = v[12:] - 2 * v[6:-6] + v[:-12]
  return v[1:], a, j, bend


def bend_cost(velocity):
  history = VelocityHistory(1)
  costs = np.empty(len(velocity) - 1)
  for i in range(len(costs)):
    costs[i] = history.step(
      np.array([i]), velocity[i : i + 1], velocity[i + 1 : i + 2]
    )[0]
  return costs


def rescore(ep, wave, rule, amax):
  state = wave["body_state"]
  cmd = wave["receipt"]
  clock = wave["body_state_ns"]
  n = len(cmd)
  if (
    not n or len(state) != n + 1 or not np.array_equal(clock[:-1], wave["decision_ns"])
  ):
    raise ValueError("T actions require T+1 consecutive feedback frames")
  _, _, jerk, _ = dynamics(clock, state)
  ref = reference_grid(ep.stamp_ns, ep.poses, n)
  before, after = state[:-1], state[1:]
  bend = bend_cost(state[:, 19 + AXES])
  failed = wave["failed"].astype(bool)
  mismatch = normalized_acceleration_mse(wave["raw_acceleration"], cmd[:, 3], amax)
  # The unused elbow and constraint columns have no weight in B0. No measured
  # signal needed by an active term is inferred from a command or a legacy log.
  weights = b0.weights()
  if weights.elbow or weights.constraint:
    raise ValueError("This replay schema is only for K00")
  extra = continuous_terms(
    before,
    after,
    ref,
    cmd,
    rule,
    amax,
    np.zeros((n, 2)),
    waist_effort_nm=wave["waist_effort_nm"],
    yaw_scale_nm=b0.YAW_SCALE_NM,
    state_jerk=jerk,
    velocity_bend=bend,
  )
  previous = np.zeros_like(cmd)
  previous[0, 0] = state[0, AXES]
  previous[1:] = cmd[:-1]
  flags = wave.get("constraint_flags", np.zeros((n, 16), int))

  def shared(w):
    return reward(
      w,
      before,
      after,
      ref,
      previous,
      cmd,
      flags,
      rule,
      failed,
      mismatch=mismatch,
      extra=extra,
    )[0].astype(float)

  total = shared(weights)
  # Unit-weight probes retain the exact hand denominator and velocity mask.
  unit = {
    name: shared(b0.weights(**{name: 1.0}))
    for name in ("position", "rotation", "velocity")
  }
  for name in b0.ACTIVE.keys() & set(EXTRA_TERMS):
    unit[name] = np.where(failed, 0.0, extra[:, EXTRA_TERMS.index(name)])
  unit["acceleration_mismatch"] = -mismatch
  unit["failure"] = -failed.astype(float)
  weighted = {k: unit[k] * w for k, w in b0.ACTIVE.items()}
  valid = ref[:, :, 7] > 0
  masks = {name: ~failed for name in unit}
  for name in ("position", "rotation", "large_error"):
    masks[name] = ~failed & valid.any(1)
  masks["velocity"] = ~failed & (valid & (ref[:, :, 11] > 0)).any(1)
  masks["acceleration_mismatch"] = masks["failure"] = np.ones(n, bool)
  masks["state_jerk"] = ~failed & (np.arange(n) >= 1)
  masks["velocity_bend"] = ~failed & (np.arange(n) >= 11)
  summed = np.sum(list(weighted.values()), axis=0)
  return dict(
    unit=unit,
    weighted=weighted,
    total=total,
    masks=masks,
    ref=ref,
    common=shared(b0.weights(**(b0.ACTIVE | {"acceleration_mismatch": 0.0}))),
    residual=summed - total,
  )
