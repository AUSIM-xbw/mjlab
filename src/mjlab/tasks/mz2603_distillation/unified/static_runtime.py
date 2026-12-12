"""Use the fixed 482-input graph with the native Student execution host."""

import numpy as np
import torch

from .export import CONTRACT, HOST_BOUND_KEYS, OUTPUT_SHAPES
from .observation import JOINT_NAMES, SLICES, TICKS_NS, N, history_from_observation
from .runtime import StudentRunner, candidate_admissible


def load_host_bounds(profile):
  """Load the physical bounds already stored in the graph's checkpoint."""
  if (
    profile["policy_contract"] != CONTRACT
    or tuple(profile["joint_names"]) != JOINT_NAMES
    or profile["control_period_ns"] != TICKS_NS
  ):
    raise ValueError("Expected the fixed 200 Hz Unified Policy host profile")
  q_min, q_max, v_max = bounds = tuple(
    torch.as_tensor(profile["ik_bounds"][key], dtype=torch.float32)
    for key in HOST_BOUND_KEYS
  )
  if (
    any(value.shape != (N,) or not torch.isfinite(value).all() for value in bounds)
    or bool((q_min >= q_max).any())
    or bool((v_max <= 0).any())
  ):
    raise ValueError("Invalid checkpoint bounds in Unified Policy host profile")
  return q_min, q_max, v_max


def static_admission(observation, acceleration, ik, elbow, bounds):
  """Check graph candidates using the physical input and the trained bounds."""
  history = history_from_observation(observation)
  incoming = observation[:, SLICES["targets"]][:, -2:].bool().any(-1)
  return (
    incoming
    & candidate_admissible(
      ik,
      elbow,
      history.q[:, -1],
      *bounds,
      observation[:, SLICES["ik_dt"]][:, 0],
      initializing=history.initializing,
    )
    & torch.isfinite(acceleration).all(-1)
  )


class StaticStudentRunner(StudentRunner):
  """Run one batch-1 graph call, then apply the normal native Student guards."""

  def __init__(self, infer, profile, executor, measured_elbow, initial_feedback):
    super().__init__(None, executor, measured_elbow, initial_feedback)
    self.infer = infer
    if profile.get("execution_mechanism") == "R3-NoIKGate":
      if (
        profile.get("simulation_only") is not True
        or profile.get("stopping_constraints") is not True
        or getattr(executor, "last_constraint_flags", None) is None
      ):
        raise ValueError("R3 requires a constrained simulation executor")
      self.raw_history = True
    self.bounds = load_host_bounds(profile)

  @torch.inference_mode()
  def step(self, now, feedback, events, *, feedback_stamp_ns=None):
    frame, observation, dt = self.prepare(
      now, feedback, events, feedback_stamp_ns=feedback_stamp_ns
    )
    outputs = tuple(np.asarray(value) for value in self.infer(observation.numpy()))
    if len(outputs) != len(OUTPUT_SHAPES) or any(
      value.shape != shape or value.dtype.kind != "f"
      for value, shape in zip(outputs, OUTPUT_SHAPES, strict=True)
    ):
      raise ValueError("Unexpected batch-1 Unified Policy graph output ABI")
    raw = tuple(value[0].astype(np.float32, copy=True) for value in outputs)
    if self.raw_history:
      # The static graph already routes present raw events into R and C.
      # commit_step checks finiteness of all six tensors before integration.
      return self.commit_step(now, frame, raw, dt, frame.event is not None)
    a, ik, elbow = (torch.from_numpy(value)[None] for value in raw[:3])
    admitted = static_admission(observation, a, ik, elbow, self.bounds)
    return self.commit_step(now, frame, raw, dt, admitted[0])
