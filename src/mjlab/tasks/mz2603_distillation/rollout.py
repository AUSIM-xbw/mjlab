"""Teacher-free student execution on the frozen 5 ms control clock.

The raw-input scheduler is intentionally small. Its startup, timeout and gap
handling must be evaluated against native and real replay before deployment.
It never consumes TeacherTick, teacher validity or candidate commands.
"""

from dataclasses import dataclass

import numpy as np
import torch

from .commands import AXES, CONTROL_NS, PLAYBACK_NS
from .observations import EVENT_DIM, control_observation, event_observation, hand_features


@dataclass
class RawTargetSchedule:
  latest_stamp: int | None = None
  latest_arrival: int | None = None
  latest_valid_stamp: int | None = None
  latest_valid_arrival: int | None = None
  connected: bool = False
  timeout_ns: int = 150_000_000

  def observe(self, event):
    previous_stamp = event.stamp_ns if self.latest_stamp is None else self.latest_stamp
    previous_arrival = event.available_ns if self.latest_arrival is None else self.latest_arrival
    self.latest_stamp, self.latest_arrival = event.stamp_ns, event.available_ns
    if hand_features(event.pose)[18:20].all():
      stale = self.latest_valid_arrival is None or (
        event.available_ns - self.latest_valid_arrival > self.timeout_ns
      )
      if stale:
        self.connected = False
        self.latest_valid_stamp = None
      if self.latest_valid_stamp is None or event.stamp_ns > self.latest_valid_stamp:
        self.connected = self.connected or self.latest_valid_stamp is not None
        self.latest_valid_stamp = event.stamp_ns
        self.latest_valid_arrival = event.available_ns
    return previous_stamp, previous_arrival

  def mode(self, now):
    if self.latest_valid_arrival is None or now - self.latest_valid_arrival > self.timeout_ns:
      self.connected = False
      return "hold"
    if not self.connected:
      return "hold"
    if self.latest_valid_stamp is not None and self.latest_valid_stamp >= now - PLAYBACK_NS + CONTROL_NS:
      return "tracking"
    return "braking"


class StudentRunner:
  """One runtime state per world; all actuation uses the native executor."""

  def __init__(self, policy, executor, feedback):
    self.policy = policy
    self.executor = executor
    self.device = next(policy.parameters()).device
    self.q = np.asarray(feedback[AXES], dtype=np.float64).copy()
    self.v = np.zeros_like(self.q)
    self.a = np.zeros_like(self.q)
    self.endpoint = np.full(16, -PLAYBACK_NS, dtype=np.int64)
    self.sequence = 0
    self.schedule = RawTargetSchedule()
    with torch.no_grad():
      self.state = policy.initial_state(
        torch.as_tensor(self.q, device=self.device, dtype=torch.float32)[None]
      )

  @torch.inference_mode()
  def step(self, now, feedback, events, feedback_stamp_ns=None):
    rows = []
    for event in events:
      previous_stamp, previous_arrival = self.schedule.observe(event)
      rows.append(event_observation(
        event.pose, feedback[AXES], event.stamp_ns, event.available_ns,
        previous_stamp, previous_arrival,
      ))
    stamp = self.schedule.latest_stamp
    arrival = self.schedule.latest_arrival
    obs = control_observation(
      feedback, self.q, self.v, self.a, now,
      now - 1_000_000_000 if stamp is None else stamp,
      now - 1_000_000_000 if arrival is None else arrival,
      now if feedback_stamp_ns is None else feedback_stamp_ns,
    )
    out, self.state = self.policy(
      torch.as_tensor(obs, device=self.device)[None],
      torch.as_tensor(np.asarray(rows, dtype=np.float32).reshape(1, -1, EVENT_DIM), device=self.device),
      np.array([[e.stamp_ns for e in events]], dtype=np.int64),
      np.array([[e.available_ns for e in events]], dtype=np.int64),
      np.ones((1, len(events)), dtype=bool), np.array([now], dtype=np.int64),
      self.state,
    )
    action = out.acceleration[0].cpu().numpy()
    mode = self.schedule.mode(now)
    q, v = self.q, self.v
    if mode == "hold":
      selected, v = np.zeros(16), np.zeros(16)
    elif mode == "braking":
      # With the frozen stopping-distance-disabled profile, native braking
      # is acceleration-limited -v/dt, also expressible through integrate().
      selected = -v / (CONTROL_NS / 1e9)
    else:
      selected = action
    self.sequence += 1
    receipt = self.executor.integrate(selected, q, v, self.endpoint, sequence=self.sequence)
    self.q, self.v, self.a = receipt.position, receipt.velocity, receipt.acceleration
    self.endpoint = receipt.endpoint_ns
    return receipt, action, mode
