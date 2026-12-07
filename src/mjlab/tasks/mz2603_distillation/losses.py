"""Masked, physically scaled multi-task distillation objectives."""

import torch
from torch.nn import functional as F

DEFAULT_WEIGHTS = {
  "action": 1.0,
  "ik": 0.3,
  "elbow": 0.1,
  "ref_q": 0.5,
  "ref_v": 0.3,
  "validity": 0.05,
  "rollout": 0.0,
}


def masked_terms(pred, target, mask, scale=1.0, *, squared=False):
  # Mask BEFORE subtraction: NaN * zero still poisons backward.
  mask = mask.bool()
  target = torch.where(mask, target, pred.detach())
  error = (pred - target) / scale
  loss = (
    error.square()
    if squared
    else F.huber_loss(error, torch.zeros_like(error), reduction="none", delta=1.0)
  )
  dims = tuple(range(loss.ndim - 1))
  return (loss * mask).sum(dim=dims), mask.sum(dim=dims)


class LossAccumulator:
  """Accumulate per-channel sums across time, then average represented channels."""

  def __init__(self, *, quadratic_action=False):
    self.sums = {}
    self.counts = {}
    self.quadratic_action = quadratic_action

  def add(self, name, numerator, denominator):
    self.sums[name] = self.sums.get(name, 0) + numerator
    self.counts[name] = self.counts.get(name, 0) + denominator

  def supervised(self, output, batch, t, norm):
    for name, pred, target, mask, scale, squared in (
      (
        "action",
        output.acceleration,
        batch["action"][:, t],
        batch["action_mask"][:, t],
        norm.a_scale,
        self.quadratic_action,
      ),
      (
        "ik",
        output.ik_position,
        batch["ik_position"][:, t],
        batch["ik_mask"][:, t],
        norm.q_scale,
        False,
      ),
      (
        "elbow",
        output.elbow,
        batch["elbow"][:, t],
        batch["elbow_mask"][:, t],
        1.0,
        True,
      ),
      (
        "ref_q",
        output.reference_position,
        batch["ref_q"][:, t],
        batch["ref_mask"][:, t],
        norm.q_scale,
        False,
      ),
      (
        "ref_v",
        output.reference_velocity,
        batch["ref_v"][:, t],
        batch["ref_mask"][:, t],
        norm.v_scale,
        False,
      ),
    ):
      value, count = masked_terms(pred, target, mask, scale, squared=squared)
      if name == "action" and self.quadratic_action:
        value = 0.5 * value  # Match Huber's curvature around zero.
      self.add(name, value, count)
    logits = output.reference_validity
    active = torch.as_tensor(batch["learning"][:, t], device=logits.device)[
      ..., None, None
    ]
    bce = F.binary_cross_entropy_with_logits(
      logits, batch["ref_mask"][:, t].to(logits.dtype), reduction="none"
    )
    dims = tuple(range(bce.ndim - 1))
    self.add(
      "validity", (bce * active).sum(dim=dims), active.expand_as(bce).sum(dim=dims)
    )

  def means(self):
    result = {}
    for name, num in self.sums.items():
      count = self.counts[name]
      valid = count > 0
      result[name] = ((num / count.clamp_min(1)) * valid).sum() / valid.sum().clamp_min(
        1
      )
    return result


def policy_tick(policy, batch, t, state, control=None):
  return policy(
    batch["control"][:, t] if control is None else control,
    batch["events"][:, t],
    batch["stamps"][:, t],
    batch["arrivals"][:, t],
    batch["event_mask"][:, t],
    batch["decision"][:, t],
    state,
    batch["active"][:, t],
  )


def rollout_loss(policy, executor, batch, state, start, steps, lanes):
  """A separate self-integrated branch; no off-state recorded action targets."""
  q, v, a = batch["control"][:, start, :48].split(16, dim=-1)
  active = torch.as_tensor(lanes, device=q.device)[:, None].expand_as(q)
  total = q.new_zeros(())
  for t in range(start, start + steps):
    control = torch.cat((q, v, a, batch["control"][:, t, 48:]), -1)
    out, state = policy_tick(policy, batch, t, state, control)
    q, v, a = executor(q, v, out.acceleration)
    qn, qc = masked_terms(q, batch["q_end"][:, t], active, 0.02)
    vn, vc = masked_terms(v, batch["v_end"][:, t], active, 0.2)
    total = total + qn.sum() / qc.sum().clamp_min(1) + vn.sum() / vc.sum().clamp_min(1)
  return total / steps
