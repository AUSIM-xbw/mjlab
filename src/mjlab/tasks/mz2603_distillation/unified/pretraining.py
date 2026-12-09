"""Teacher-forced module isolation for the three pretraining phases."""

from dataclasses import dataclass, field

import torch
from torch.nn import functional as F

from ..stage3_losses import HandKinematics, rotation_distance
from .losses import consistency_residual, masked_mean
from .observation import DT, N
from .observation import SLICES as S


def oracle_ik(observation, batch):
  last = observation[:, S["ik_q"]].reshape(-1, 7, N)[:, -1]
  ik = torch.where(batch["ik_mask"], batch["ik_q"], last)
  elbow = torch.where(
    batch["elbow_mask"], batch["ik_elbow"], observation[:, S["elbow"]]
  )
  present = batch["admitted"].reshape(-1, 1).to(observation.dtype)
  return ik, elbow, present


def oracle_reference(batch, held_ik):
  valid = batch["reference_valid"] & batch["reference_supervise"][:, None, None]
  position = torch.where(valid, batch["reference_q"], held_ik[:, None])
  velocity = torch.where(valid, batch["reference_v"], 0)
  return position, velocity, valid.to(position.dtype)


def hand_errors(fk, predicted, expected, mask):
  """A hand needs the target waist and its own seven axes for a valid FK label."""
  left = mask[:, :9].all(-1)
  right = mask[:, :2].all(-1) & mask[:, 9:].all(-1)
  use = torch.stack((left, right), -1)
  p, r = fk(predicted)
  with torch.no_grad():
    p0, r0 = fk(torch.where(mask, expected, predicted.detach()))
  return (
    torch.linalg.vector_norm(p - p0, dim=-1),
    rotation_distance(r, r0),
    use,
  )


@dataclass
class Metrics:
  squared: dict[str, float] = field(default_factory=dict)
  counts: dict[str, int] = field(default_factory=dict)

  def add(self, name, error, mask):
    mask = mask.expand_as(error)
    error = torch.where(mask, error.detach(), 0)
    self.squared[name] = self.squared.get(name, 0.0) + float(error.square().sum().cpu())
    self.counts[name] = self.counts.get(name, 0) + int(mask.sum().cpu())

  def summary(self):
    return {
      name: {
        "count": count,
        "rmse": (self.squared[name] / count) ** 0.5 if count else None,
      }
      for name, count in self.counts.items()
    }


def kinematic_objectives(policy, fk, batch, metrics=None):
  q, elbow = policy.predict_ik(batch["observation"])
  mask = batch["ik_mask"]
  elbow_mask = batch["elbow_mask"]
  pair = elbow_mask.reshape(-1, 2, 2).all(-1)
  unit_error = elbow.reshape(-1, 2, 2).square().sum(-1) - 1
  pos, rot, hand_mask = hand_errors(fk, q, batch["ik_q"], mask)
  loss = {
    "ik": masked_mean(q, batch["ik_q"], mask, policy.q_scale),
    "elbow": masked_mean(elbow, batch["ik_elbow"], elbow_mask, squared=True),
    "elbow_unit": masked_mean(
      unit_error, torch.zeros_like(unit_error), pair, squared=True
    ),
    "fk_position": masked_mean(pos, torch.zeros_like(pos), hand_mask, 0.05),
    "fk_rotation": masked_mean(rot, torch.zeros_like(rot), hand_mask, 0.25),
  }
  if metrics is not None:
    dq = q - batch["ik_q"]
    metrics.add("ik_rad", dq, mask)
    metrics.add("waist_yaw_rad", dq[:, :1], mask[:, :1])
    metrics.add("waist_pitch_rad", dq[:, 1:2], mask[:, 1:2])
    for side, name in enumerate(("left", "right")):
      metrics.add(f"{name}_fk_mm", pos[:, side] * 1000, hand_mask[:, side])
      metrics.add(f"{name}_fk_deg", torch.rad2deg(rot[:, side]), hand_mask[:, side])
    ea, eb = (x.reshape(-1, 2, 2) for x in (elbow, batch["ik_elbow"]))
    ea = F.normalize(ea, dim=-1)
    angle = torch.atan2(ea[..., 0], ea[..., 1]) - torch.atan2(eb[..., 0], eb[..., 1])
    metrics.add(
      "elbow_angle_deg", torch.rad2deg(torch.atan2(angle.sin(), angle.cos())), pair
    )
  return loss


def kinematic_increment(policy, current, previous, adjacent):
  mask = previous["ik_mask"] & current["ik_mask"] & adjacent[:, None]
  predicted = policy.predict_ik(current["observation"])[0]
  preceding = policy.predict_ik(previous["observation"])[0]
  delta = current["ik_q"] - previous["ik_q"]
  return masked_mean(predicted - preceding, delta, mask, policy.v_max * DT), int(
    mask.sum()
  )


def reference_objectives(policy, batch, metrics=None, *, current_ik=None):
  obs = batch["observation"]
  inputs = oracle_ik(obs, batch) if current_ik is None else current_ik
  q, v, logits = policy.predict_reference(obs, *inputs)
  mask = batch["reference_valid"]
  supervise = batch["reference_supervise"][:, None, None].expand_as(mask)
  keep = mask & supervise
  # Compute consistency only across actual adjacent reference knots.
  q_target = torch.where(keep, batch["reference_q"], q.detach())
  v_target = torch.where(keep, batch["reference_v"], v.detach())
  residual = consistency_residual(q - q_target, v - v_target)
  pair = keep[:, :-1] & keep[:, 1:]
  bce = F.binary_cross_entropy_with_logits(logits, mask.to(q.dtype), reduction="none")
  loss = {
    "ref_q": masked_mean(q, batch["reference_q"], keep, policy.q_scale),
    "ref_v": masked_mean(v, batch["reference_v"], keep, policy.v_scale),
    "ref_consistency": masked_mean(
      residual, torch.zeros_like(residual), pair, policy.v_scale
    ),
    "validity": (bce * supervise).sum() / supervise.sum().clamp_min(1),
  }
  if metrics is not None:
    metrics.add("reference_q_rad", q - batch["reference_q"], keep)
    metrics.add("reference_v_rad_s", v - batch["reference_v"], keep)
    metrics.add("consistency_rad_s", residual, pair)
    metrics.add("validity_disagreement", ((logits >= 0) != mask).float(), supervise)
  return loss


def control_objectives(policy, batch, metrics=None, *, substitute_reference=None):
  obs = batch["observation"]
  ik, elbow, _ = oracle_ik(obs, batch)
  reference = oracle_reference(batch, ik)
  if substitute_reference is not None:
    rows, predicted = substitute_reference
    for label, value in zip(reference, predicted, strict=True):
      label[rows] = value
  action = policy.predict_control(obs, ik, elbow, *reference)
  valid = batch["action_mask"]
  if metrics is not None:
    metrics.add("acceleration_rad_s2", action - batch["action"], valid)
    for name, axis in (
      ("waist", slice(0, 2)),
      ("left", slice(2, 9)),
      ("right", slice(9, 16)),
    ):
      metrics.add(
        f"{name}_acceleration_rad_s2",
        action[:, axis] - batch["action"][:, axis],
        valid[:, axis],
      )
  return {"action": masked_mean(action, batch["action"], valid, policy.a_scale)}


class Pretraining:
  """One trainable module and one explicit set of supervised columns."""

  SUPERVISION = {
    "kinematic": ("ik_mask", "elbow_mask"),
    "reference": ("reference_supervise", "reference_valid"),
    "control": ("action_mask",),
  }
  INPUTS = {
    "kinematic": ("ik_q", "ik_mask", "ik_elbow", "elbow_mask"),
    "reference": (
      "ik_q",
      "ik_mask",
      "ik_elbow",
      "elbow_mask",
      "admitted",
      "reference_q",
      "reference_v",
      "reference_valid",
      "reference_supervise",
    ),
    "control": (
      "ik_q",
      "ik_mask",
      "ik_elbow",
      "elbow_mask",
      "admitted",
      "reference_q",
      "reference_v",
      "reference_valid",
      "reference_supervise",
      "action",
      "action_mask",
    ),
  }

  def __init__(self, stage, policy, device):
    self.stage, self.policy = stage, policy
    self.fk = (
      HandKinematics().to(device=device, dtype=torch.float32)
      if stage == "kinematic"
      else None
    )
    policy.requires_grad_(False)
    self.parameters = list(getattr(policy, stage).parameters())
    getattr(policy, stage).requires_grad_(True)

  def losses(self, batch, metrics=None, *, current_ik=None, substitute_reference=None):
    if self.stage == "kinematic":
      return kinematic_objectives(self.policy, self.fk, batch, metrics)
    if self.stage == "reference":
      return reference_objectives(self.policy, batch, metrics, current_ik=current_ik)
    return control_objectives(
      self.policy, batch, metrics, substitute_reference=substitute_reference
    )
