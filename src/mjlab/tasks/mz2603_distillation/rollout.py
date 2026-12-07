"""Teacher-free student execution on the frozen 5 ms control clock.

The raw-input scheduler is intentionally small. Its startup, timeout and gap
handling must be evaluated against native and real replay before deployment.
It never consumes TeacherTick, teacher validity or candidate commands.
"""

from dataclasses import dataclass
from time import perf_counter_ns

import numpy as np
import torch

from .commands import AXES, CONTROL_NS, PLAYBACK_NS
from .observations import (
  EVENT_DIM,
  control_observation,
  event_observation,
  hand_features,
)
from .policy import PolicyState
from .target_completion import CompletedPoseEvent, TargetPoseCompletion


@dataclass
class RawTargetSchedule:
  latest_stamp: int | None = None
  latest_arrival: int | None = None
  latest_valid_stamp: int | None = None
  # Streaming cubic connections keep their source-time predecessor over a gap.
  # Only a connectable valid target refreshes the native 150 ms watchdog.
  last_accepted_stamp: int | None = None
  last_accepted_arrival: int | None = None
  timeout_ns: int = 150_000_000
  connect_ns: int = 20_000_000

  def observe(self, event, now):
    previous_stamp = event.stamp_ns if self.latest_stamp is None else self.latest_stamp
    previous_arrival = (
      event.available_ns if self.latest_arrival is None else self.latest_arrival
    )
    self.latest_stamp, self.latest_arrival = event.stamp_ns, event.available_ns
    if hand_features(event.pose)[18:20].all() and (
      self.latest_valid_stamp is None or event.stamp_ns > self.latest_valid_stamp
    ):
      if (
        self.latest_valid_stamp is not None
        and event.stamp_ns > now - PLAYBACK_NS + self.connect_ns
      ):
        self.last_accepted_stamp = event.stamp_ns
        self.last_accepted_arrival = now
      self.latest_valid_stamp = event.stamp_ns
    return previous_stamp, previous_arrival

  def mode(self, now, velocity):
    if (
      self.last_accepted_arrival is None
      or now - self.last_accepted_arrival > self.timeout_ns
    ):
      return "hold"
    if (
      self.last_accepted_stamp is not None
      and self.last_accepted_stamp >= now - PLAYBACK_NS + CONTROL_NS
    ):
      return "tracking"
    return "braking" if np.any(velocity != 0) else "hold"


class StudentRunner:
  """One runtime state per world; all actuation uses the native executor."""

  def __init__(self, policy, executor, feedback):
    self.policy = policy
    self.executor = executor
    self.device = next(policy.parameters()).device
    self.q = np.asarray(feedback[AXES], dtype=np.float64).copy()
    self.v = np.zeros_like(self.q)
    self.a = np.zeros_like(self.q)
    self.selected_acceleration = self.a.copy()
    self.endpoint = np.full(16, -PLAYBACK_NS, dtype=np.int64)
    self.sequence = 0
    self.schedule = RawTargetSchedule()
    self.completion = TargetPoseCompletion()
    self.last_decision_ns = None
    self.last_inference_ns = 0
    self.batch_state = None
    self.batch_lane = -1
    with torch.no_grad():
      self.state = policy.initial_state(
        torch.as_tensor(self.q, device=self.device, dtype=torch.float32)[None]
      )

  def complete_events(self, events, feedback):
    if not events or isinstance(events[0], CompletedPoseEvent):
      return events
    return self.completion.complete(events, feedback)

  def prepare(self, now, feedback, events, feedback_stamp_ns=None):
    if self.last_decision_ns is not None and now != self.last_decision_ns + CONTROL_NS:
      raise ValueError("Student must advance on consecutive 5 ms decisions")
    events = tuple(events)
    previous_arrival = self.schedule.latest_arrival
    for event in events:
      if (
        event.stamp_ns > event.available_ns
        or event.available_ns > now
        or (previous_arrival is not None and event.available_ns < previous_arrival)
      ):
        raise ValueError("Student requires arrived targets in receipt order")
      previous_arrival = event.available_ns
    events = self.complete_events(events, feedback)
    if self.last_decision_ns is None:
      self.endpoint.fill(now - PLAYBACK_NS)
    rows = []
    for event in events:
      previous_stamp, previous_arrival = self.schedule.observe(event, now)
      rows.append(
        event_observation(
          event.pose,
          feedback[AXES],
          event.stamp_ns,
          event.available_ns,
          previous_stamp,
          previous_arrival,
        )
      )
    stamp = self.schedule.latest_stamp
    arrival = self.schedule.latest_arrival
    obs = control_observation(
      feedback,
      self.q,
      self.v,
      self.a,
      now,
      now - 1_000_000_000 if stamp is None else stamp,
      now - 1_000_000_000 if arrival is None else arrival,
      now if feedback_stamp_ns is None else feedback_stamp_ns,
    )
    return obs, rows, events

  @torch.inference_mode()
  def step(self, now, feedback, events, feedback_stamp_ns=None):
    inputs = self.prepare(now, feedback, events, feedback_stamp_ns)
    action = predict_batch([self], now, [inputs])[0]
    receipt, mode = self.execute(now, action)
    self.accept(now, receipt)
    return receipt, action, mode

  def execute(self, now, action):
    mode = self.schedule.mode(now, self.v)
    q, v = self.q, self.v
    if mode == "hold":
      selected, v = np.zeros(16), np.zeros(16)
    elif mode == "braking":
      # With the frozen stopping-distance-disabled profile, native braking
      # is acceleration-limited -v/dt, also expressible through integrate().
      selected = -v / (CONTROL_NS / 1e9)
    else:
      selected = action
    self.selected_acceleration = np.asarray(selected).copy()
    receipt = self.executor.integrate(
      selected, q, v, self.endpoint, sequence=self.sequence + 1
    )
    return receipt, mode

  def accept(self, now, receipt):
    self.sequence = receipt.sequence
    self.q, self.v, self.a = receipt.position, receipt.velocity, receipt.acceleration
    self.endpoint = receipt.endpoint_ns
    self.last_decision_ns = now


@torch.inference_mode()
def predict_batch(runners, now, inputs):
  """Return the production acceleration from each independent recurrent lane."""
  return predict_batch_output(runners, now, inputs, actions_only=True)


@torch.inference_mode()
def predict_batch_output(runners, now, inputs, *, forward=None, actions_only=False):
  """Advance all recurrent states once and expose their complete physical outputs."""
  began = perf_counter_ns()
  device, policy = runners[0].device, runners[0].policy
  batch = len(runners)
  max_events = max(len(events) for _, _, events in inputs)
  controls = np.stack([obs for obs, _, _ in inputs])
  event_obs = np.zeros((batch, max_events, EVENT_DIM), dtype=np.float32)
  stamps = np.zeros((batch, max_events), dtype=np.int64)
  arrivals = np.zeros_like(stamps)
  mask = np.zeros_like(stamps, dtype=bool)
  for i, (_, rows, events) in enumerate(inputs):
    n = len(events)
    if n:
      event_obs[i, :n] = rows
      stamps[i, :n] = [e.stamp_ns for e in events]
      arrivals[i, :n] = [e.available_ns for e in events]
      mask[i, :n] = True
  states = [r.state for r in runners]
  shared = runners[0].batch_state
  if batch == 1:
    prior = states[0]
  elif (
    shared is not None
    and shared.kinematic.shape[0] == batch
    and all(
      r.batch_state is shared and r.batch_lane == i for i, r in enumerate(runners)
    )
  ):
    prior = shared
  else:
    # Lanes collected together already share width. Permit joining independent
    # streams, padding only empty cache slots which attention masks out.
    width = max(s.nodes.shape[1] for s in states)

    def columns(name):
      return np.concatenate(
        [
          np.pad(getattr(s, name), ((0, 0), (0, width - s.nodes.shape[1])))
          for s in states
        ]
      )

    prior = PolicyState(
      torch.cat([s.kinematic for s in states]),
      torch.cat([s.control for s in states]),
      torch.cat(
        [
          torch.nn.functional.pad(s.nodes, (0, 0, 0, width - s.nodes.shape[1]))
          for s in states
        ]
      ),
      columns("stamps"),
      columns("arrivals"),
      columns("occupied"),
      np.concatenate([s.last_arrival for s in states]),
    )
  out, state = (policy if forward is None else forward)(
    torch.as_tensor(controls, device=device),
    torch.as_tensor(event_obs, device=device),
    stamps,
    arrivals,
    mask,
    np.full(batch, now, dtype=np.int64),
    prior,
  )
  result = out.acceleration.cpu().numpy() if actions_only else out
  elapsed = perf_counter_ns() - began
  for i, runner in enumerate(runners):
    sl = slice(i, i + 1)
    runner.state = (
      state
      if batch == 1
      else PolicyState(
        state.kinematic[sl],
        state.control[sl],
        state.nodes[sl],
        state.stamps[sl],
        state.arrivals[sl],
        state.occupied[sl],
        state.last_arrival[sl],
      )
    )
    runner.batch_state, runner.batch_lane = state, i
    runner.last_inference_ns = elapsed
  return result
