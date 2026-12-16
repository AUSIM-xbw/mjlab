"""Simulation-only host for one stateless pure MLP. No oracle dependencies."""

import warnings
from pathlib import Path
from typing import NamedTuple

import numpy as np

from ...commands import AXES
from ..timed.corpus import read, sha
from .features import TICK, Observer, measured, normalize, packets
from .observer_build import BUFFER_VERSION


class ControlStep(NamedTuple):
  receipt: object
  acceleration: np.ndarray
  request: np.ndarray
  flags: np.ndarray
  input: np.ndarray


class Host:
  """Causal packets, measured robot state, and the executed native command."""

  def __init__(self, library, executor, scale, infer, *, dim=384):
    self.library = Path(library)
    self.executor = executor
    self.scale = scale
    self.infer = infer
    self.dim = dim
    self.observer = None
    self.reset()

  def reset(self):
    self.close()
    self.observer = Observer(self.library)
    self.last_arrival = None
    self.command = np.zeros((1, 4, 16), np.float64)

  def close(self):
    if self.observer is not None:
      self.observer.close()
    self.observer = None

  def step(self, now, feedback, events=()):
    """Supply a whole current feedback vector and only packets that have arrived."""
    obs = self.observer
    if obs is None or now != obs.step * TICK:
      raise ValueError("Expected consecutive 5 ms timestamps after reset")
    state = np.asarray(feedback, dtype=np.float64)
    if state.shape != (59,) or not np.isfinite(state).all():
      raise ValueError("Invalid measured feedback")
    arrivals = tuple(events)
    s = np.array([e.stamp_ns for e in arrivals], np.int64)
    r = np.array([e.available_ns for e in arrivals], np.int64)
    if len(r) and (
      np.any(np.diff(r) < 0)
      or (self.last_arrival is not None and r[0] < self.last_arrival)
    ):
      raise ValueError("Non-monotone arrival")
    if not obs.step:
      self.command[0, 0] = state[AXES]
    z = measured(state[None], self.command)
    p = packets(np.asarray([e.pose for e in arrivals]).reshape(-1, 3, 7))
    x, signals = obs.run(z, s, r, p, [0, len(p)], online=True)
    if len(r):
      self.last_arrival = int(r[-1])
    features = np.ascontiguousarray(normalize(x, self.scale)[:, : self.dim])
    try:
      raw = np.asarray(self.infer(features), dtype=np.float64).reshape(16)
      if not np.isfinite(raw).all():
        raise FloatingPointError("Nonfinite action")
      cmd = self.command[0]
      selected = -cmd[1] / 0.005 if signals[0, 3] else raw
      receipt = self.executor.integrate(
        selected, cmd[0], cmd[1], now, sequence=obs.step
      )
      cmd[:] = np.stack(
        (receipt.position, receipt.velocity, receipt.effort, receipt.acceleration)
      )
    except Exception:
      # A partially advanced observer cannot supply a valid next command.
      self.close()
      raise
    return ControlStep(receipt, raw, selected, signals[0], features[0])


def open_policy(folder, executor):
  """Open a self-contained graph bundle with an injected acceleration executor."""
  import onnxruntime as ort

  folder = Path(folder)
  contract = read(folder / "contract.json")
  for name, digest in contract["files"].items():
    if sha(folder / name) != digest:
      raise ValueError(f"Invalid bundle file {name}")
  if not contract["graph_verified"] or contract["dt_ns"] != TICK:
    raise ValueError("Unverified interface")
  if contract.get("target_pose_buffer") != BUFFER_VERSION:
    warnings.warn(
      "This frozen policy uses historical target history semantics. "
      "Use a current export for comparisons with Validation68.",
      RuntimeWarning,
      stacklevel=2,
    )
  options = ort.SessionOptions()
  options.intra_op_num_threads = 1
  options.inter_op_num_threads = 1
  sess = ort.InferenceSession(
    str(folder / "policy.onnx"),
    sess_options=options,
    providers=["CPUExecutionProvider"],
  )
  with np.load(folder / "normalization.npz") as f:
    scale = dict(f)
  return Host(
    folder,
    executor,
    scale,
    lambda x: sess.run(["acceleration"], {"observation": x})[0],
    dim=contract["input"][1],
  )
