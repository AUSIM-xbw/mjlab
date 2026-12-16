"""Fixed-shape, causal C1 preview layer for the 25/15/5 ms Teacher.

The state carries this policy's unconsumed reference, never command feedback.
The independent command integrator remains in the host.
"""

import torch
from torch import nn

from ..observation import DT

NODES = 4
PLAN = 5
STATE_DIM = 33 * PLAN


def _select(a, index):
  return a.gather(1, index[..., None].expand(-1, -1, a.shape[-1]))


def hermite(q0, q1, v0, v1, u, seconds):
  """Position and its analytic derivative, using local coordinate u in [0,1]."""
  delta = q1 - q0
  c = 3 * delta - seconds * (2 * v0 + v1)
  d = seconds * (v0 + v1) - 2 * delta
  q = q0 + u * (seconds * v0 + u * (c + u * d))
  v = v0 + u * (2 * c + 3 * u * d) / seconds
  return q, v


def pack_plan(q, v, valid):
  return torch.cat((q, v, valid.to(q.dtype)), dim=2)


class StreamingReference(nn.Module):
  """Compose a new cubic at the last committed point, or advance the old one.

  A point must be strictly more than two ticks in front of the anchor.
  For a stream use the last secant at the end and the first forward secant
  after each splice. A previous point can still be used for the end tangent.
  """

  order: torch.Tensor
  horizon: torch.Tensor

  def __init__(self):
    super().__init__()
    self.register_buffer("order", torch.arange(8, dtype=torch.float32).reshape(1, 1, 8))
    self.register_buffer(
      "horizon", torch.arange(1, 6, dtype=torch.float32).reshape(1, 5, 1)
    )

  def forward(self, ages, knots, previous, nominal_q, nominal_v):
    # Normalized knot clock measured from decision - 25 ms.
    time = 5 - ages[:, None, :]
    present = ages[:, None, :] >= 0
    keep = present & (time > 2)
    seq = self.order
    count = present.to(knots.dtype).sum(2)
    update = (present[:, :, -1] & (time[:, :, -1] > 2) & (count >= 2)).unsqueeze(-1)
    has = previous[:, 0:1, 32:33] > 0
    start_q = torch.where(has, previous[:, 0:1, :16], nominal_q[:, None, :])
    start_v = torch.where(has, previous[:, 0:1, 16:32], nominal_v[:, None, :])
    # First, last and centered slopes for irregular source intervals.
    before = seq < seq.transpose(1, 2)
    after = seq > seq.transpose(1, 2)
    left = torch.where(present & before, seq, -1.0).amax(2)
    right = torch.where(present & after, seq, 8.0).amin(2)
    left_keep = torch.where(keep & before, seq, -1.0).amax(2)
    i = seq[:, 0, :]
    lo = torch.where((left_keep >= 0) | (right >= 8), left, i).clamp_min(0).long()
    hi = torch.where(right < 8, right, i).long()
    times = time.transpose(1, 2)
    slope = (_select(knots, hi) - _select(knots, lo)) / (
      (_select(times, hi) - _select(times, lo)).clamp_min(0.0002) * DT
    )
    # Sample one control interval at a time, retaining the remaining plan.
    nxt = torch.where(keep & (time >= self.horizon), seq, 8.0).amin(2)
    prior = torch.where(keep & (time < self.horizon), seq, -1.0).amax(2)
    valid = nxt < 8
    left_index, right_index = prior.clamp_min(0).long(), nxt.clamp_max(7).long()
    anchor = (prior < 0).unsqueeze(-1)
    q0 = torch.where(anchor, start_q, _select(knots, left_index))
    v0 = torch.where(anchor, start_v, _select(slope, left_index))
    t0 = torch.where(anchor, 0.0, _select(times, left_index))
    h = (_select(times, right_index) - t0).clamp_min(0.0002)
    q, v = hermite(
      q0,
      _select(knots, right_index),
      v0,
      _select(slope, right_index),
      ((self.horizon - t0) / h).clamp(0, 1),
      h * DT,
    )
    present_plan = valid.unsqueeze(-1)
    candidate = pack_plan(
      torch.where(present_plan, q, start_q),
      torch.where(present_plan, v, 0.0),
      present_plan,
    )
    old = torch.cat((previous[:, 1:], torch.zeros_like(previous[:, :1])), 1)
    plan = torch.where(update, candidate, old)
    start = pack_plan(start_q, start_v, has | update)
    return torch.cat((start, plan), dim=1)
