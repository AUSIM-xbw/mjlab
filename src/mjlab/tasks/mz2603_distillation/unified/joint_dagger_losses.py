"""Paired causal imitation objectives for the joint DAgger experiment."""

import torch
from torch.nn import functional as F

from .joint import joint_objectives
from .losses import masked_mean
from .observation import DT, TICKS_NS

BASE_WEIGHTS = {
  "action": 1.0,
  "ik": 0.3,
  "elbow": 0.1,
  "elbow_unit": 0.01,
  "fk_position": 0.1,
  "fk_rotation": 0.1,
  "ref_q": 0.5,
  "ref_v": 0.3,
  "validity": 0.05,
}
STUDY_GROUPS = {
  "D0": "frozen",
  "B1": "bc",
  "D1": "base",
  "D2": "temporal",
  "D3": "consistency",
  "D4": "response",
  "D5": "task_weighted",
}


def dagger_action(prediction, target, mask, scale, weights):
  """Per-decision Huber averaged over labelled axes and normalized in time."""
  target = torch.where(mask, target, prediction.detach())
  error = (prediction - target) / scale
  element = F.huber_loss(error, torch.zeros_like(error), reduction="none")
  count = mask.sum(-1)
  per_row = (element * mask).sum(-1) / count.clamp_min(1)
  weights = weights.detach() * (count > 0)
  return (per_row * weights).sum() / weights.sum().clamp_min(1)


def temporal_loss(policy, prediction, batch, optimize):
  """Use adjacent observed, same-branch, source-matched native IK events."""
  clock, source = batch["now_ns"], batch["source_ns"]
  legal = (
    (clock.diff(dim=1) == TICKS_NS)
    & (source.diff(dim=1) == TICKS_NS)
    & batch["active"][:, 1:]
    & batch["active"][:, :-1]
    & batch["event_present"][:, 1:]
    & batch["event_present"][:, :-1]
    & batch["feedback_fresh"][:, 1:]
    & batch["feedback_fresh"][:, :-1]
    & ~batch["reseed"][:, 1:]
    & optimize[:, 1:]
  )
  mask = batch["ik_mask"][:, 1:] & batch["ik_mask"][:, :-1]
  label = batch["ik_q"]
  # Remove unsupervised labels prior to differentiation for NaN-safe padding.
  label = torch.where(batch["ik_mask"], label, prediction.detach())
  delta = label.diff(dim=1)
  scale = (policy.v_max * DT).clamp_min(1e-6)
  continuity = ((delta.abs() <= scale + 1e-4) | ~mask).all(-1)
  mask = mask & (legal & continuity)[..., None]
  return masked_mean(prediction.diff(dim=1), delta, mask, scale), mask.sum()


def supervised_terms(policy, fk, output, batch, *, mixture, task_weighted, temporal):
  """Normalize BC and DAgger objectives separately on the matching loss rows."""
  source_weights = {"bc": 1.0} if not mixture else {"bc": 0.75, "dagger": 0.25}
  combined, per_source, counts = {}, {}, {}
  for source, fraction in source_weights.items():
    selection = batch["loss_mask"] & (batch["dagger"] == (source == "dagger"))
    aligned = batch | {"active": batch["active"] & selection}
    terms = joint_objectives(policy, fk, output, aligned)
    if source == "dagger":
      mask = batch["action_mask"] & aligned["active"][..., None]
      weights = (
        batch["task_weight"] if task_weighted else torch.ones_like(batch["task_weight"])
      )
      terms["action"] = dagger_action(
        output.acceleration,
        batch["action"],
        mask,
        policy.a_scale,
        weights,
      )
    if temporal:
      terms["temporal"], counts[f"{source}_temporal_axis_pairs"] = temporal_loss(
        policy,
        output.ik_position,
        batch,
        selection,
      )
    per_source[source] = terms
    for key, term in terms.items():
      combined[key] = combined.get(key, 0) + fraction * term
  return combined, per_source, counts


def component_weights(group, calibration):
  weights = dict(BASE_WEIGHTS)
  if group == "D2":
    weights["temporal"] = calibration["temporal"]
  elif group == "D3":
    weights["ref_consistency"] = 0.05
  elif group == "D4":
    weights.update({key: calibration[key] for key in ("response_q", "response_v")})
  return weights
