"""Simulation endpoint with a verified graph and the frozen R3 executor."""

from contextlib import contextmanager
from pathlib import Path

import numpy as np

from ...executor_native import NativeAccelerationExecutor
from ..arm_angle import MeasuredArmAngles
from ..observation import JOINT_NAMES, TICKS_NS
from .corpus import read, sha
from .host import StaticInference, TimedRunner
from .model import CONTRACT

ASSETS = (
  "selected.pt",
  "policy.onnx",
  "contract.json",
  "robot.urdf",
  "controller.yaml",
  "analytic_ik_service_node.yaml",
  "libmz2603_measured_arm_angles.so",
  "libmz2603_acceleration_executor.so",
  "execution.json",
)


class TimedController:
  """One instance per environment. State is explicit and reset per episode."""

  def __init__(self, session, runner):
    self.session = session
    self.runner = runner

  def step(self, now_ns, feedback, events, *, feedback_stamp_ns=None):
    return self.runner.step(
      self.session, now_ns, feedback, events, feedback_stamp_ns=feedback_stamp_ns
    )

  def reset(self, feedback):
    self.runner.reset(feedback)


@contextmanager
def open_policy(directory, initial_feedback):
  """Open a trusted local release. Do not share a live instance across episodes."""
  root = Path(directory).resolve()
  hashes = read(root / "SHA256.json")
  for name in ASSETS:
    if sha(root / name) != hashes[name]:
      raise ValueError(f"Asset digest mismatch: {name}")
  schema = read(root / "contract.json")
  if (
    schema["contract"] != CONTRACT
    or schema["dt_ns"] != TICKS_NS
    or tuple(schema["joints"]) != JOINT_NAMES
  ):
    raise ValueError("Mismatched timing or public joint order")
  profile = read(root / "execution.json")
  bounds = np.asarray(profile["effective_limits"], dtype=np.float64)
  if (
    bounds.shape != (16, 2)
    or not np.isfinite(bounds).all()
    or (bounds[:, 1] <= bounds[:, 0]).any()
    or profile["recovery_limit_rad"] != 0.030
  ):
    raise ValueError("Invalid command profile")
  graph = StaticInference(root, root / "selected.pt")
  with (
    MeasuredArmAngles(
      root / "libmz2603_measured_arm_angles.so", root / "analytic_ik_service_node.yaml"
    ) as seed,
    NativeAccelerationExecutor(
      root / "libmz2603_acceleration_executor.so",
      root / "controller.yaml",
      root / "robot.urdf",
      effective_limits=bounds,
      recovery_limit_rad=profile["recovery_limit_rad"],
    ) as executor,
  ):
    yield TimedController(graph.session, TimedRunner(executor, seed, initial_feedback))
