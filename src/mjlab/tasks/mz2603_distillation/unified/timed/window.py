"""Causal target timestamps and elapsed IK time. All clocks are relative to a decision.

The last six original packets within 25 ms include coalesced arrivals. Eight
control slots separately identify the single accepted motion used at each
decision. Missing slots have age -1, so holds never manufacture velocities.
"""

from collections import deque

import numpy as np

from ...observations import pose6d
from ..observation import TICKS_NS

SLOTS = 8
PACKETS = 6
PER_PACKET = 22  # pose6d x2, two hand flags, source age, transport delay
PER_SLOT = 3  # age, transport delay, coalesced arrivals
CLOCK_DIM = SLOTS * PER_SLOT + PACKETS * PER_PACKET


def fields(poses):
  pose, valid = pose6d(poses[..., :2, :])
  pose = np.where(valid[..., None], pose, 0).reshape(*valid.shape[:-1], 18)
  return np.concatenate((pose, valid), axis=-1).astype(np.float32)


def encode_history(clock, source, arrival, accepted, counts, reseed, original):
  """Vectorized packing for training. Subtract int64 clocks before converting."""
  n = len(clock)
  if not np.array_equal(clock, np.arange(n) * TICKS_NS):
    raise ValueError("Expected 5 ms chronological input")
  if np.any(accepted & ((source > arrival) | (arrival > clock))):
    raise ValueError("Future or malformed event")
  start = np.maximum.accumulate(np.where(reseed, np.arange(n), 0))
  ids = np.arange(n)[:, None] + np.arange(1 - SLOTS, 1)
  valid = (ids >= start[:, None]) & accepted[ids]
  slots = np.stack(
    (
      np.where(valid, (clock[:, None] - source[ids]) / TICKS_NS, -1),
      np.where(valid, (arrival[ids] - source[ids]) / TICKS_NS, 0),
      np.where(ids >= start[:, None], counts[ids], 0),
    ),
    axis=-1,
  )
  stamp, recv, poses = original
  if len(stamp) == 0 or np.any(recv < stamp) or np.any(np.diff(recv) < 0):
    raise ValueError("Invalid target timeline")
  # Each packet belongs to the tick that consumes it, even if it carries an
  # older source stamp. On reseed no previous packet may cross the boundary.
  end = np.searchsorted(recv, clock, side="right")
  ix = end[:, None] + np.arange(-PACKETS, 0)
  prev = np.where(start > 0, end[start - 1], 0)
  use = (ix >= prev[:, None]) & (ix >= 0)
  ix = np.maximum(ix, 0)
  age = (clock[:, None] - stamp[ix]) / TICKS_NS
  use &= (age >= 0) & (age <= 5)
  raw = np.concatenate(
    (fields(poses)[ix], age[..., None], ((recv[ix] - stamp[ix]) / TICKS_NS)[..., None]),
    axis=2,
  )
  empty = np.zeros(PER_PACKET)
  empty[-2] = -1
  packets = np.where(use[..., None], raw, empty)
  return np.concatenate((slots.reshape(n, -1), packets.reshape(n, -1)), axis=1).astype(
    np.float32
  )


class TargetWindow:
  """One instance per stream. The host supplies only already-arrived events."""

  def __init__(self):
    self.reset()

  def reset(self):
    self.slots = np.zeros((SLOTS, PER_SLOT), np.float32)
    self.slots[:, 0] = -1
    self.packets = deque(maxlen=PACKETS)
    self.last = None
    self.latest_arrival = None

  def advance(self, now, events, frame, admitted):
    if frame.reseed:
      self.reset()
    if self.last is not None and self.last + TICKS_NS != now:
      raise ValueError("Nonconsecutive control clock")
    self.last = now
    for event in events:
      src, received = event.stamp_ns, event.available_ns
      if not src <= received <= now or (
        self.latest_arrival is not None and received < self.latest_arrival
      ):
        raise ValueError("Expected a causal arrival batch")
      self.latest_arrival = received
      self.packets.append((src, received, fields(event.pose)))
    self.slots[:-1] = self.slots[1:]
    self.slots[:-1, 0] += self.slots[:-1, 0] >= 0
    entry = frame.event
    if admitted and entry is not None:
      self.slots[-1] = (
        (now - entry.stamp_ns) / TICKS_NS,
        (entry.available_ns - entry.stamp_ns) / TICKS_NS,
        frame.coalesced,
      )
    else:
      self.slots[-1] = (-1, 0, frame.coalesced)
    raw = np.zeros((PACKETS, PER_PACKET), np.float32)
    raw[:, -2] = -1
    for j, (src, received, values) in enumerate(reversed(self.packets), 1):
      if 0 <= now - src <= 5 * TICKS_NS:
        raw[-j, :20] = values
        raw[-j, -2:] = (now - src) / TICKS_NS, (received - src) / TICKS_NS
    return np.concatenate((self.slots.ravel(), raw.ravel()))
