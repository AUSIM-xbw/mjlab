"""Training-only objectives for the new fixed-shape Student.

Teacher labels are supplied explicitly by the trainer. Physical-state scores
without a differentiable dynamics path are deliberately not a loss here.
"""

import torch
from torch.nn import functional as F

from .observation import DT, N, SLICES as S


def masked_mean(pred, target, mask, scale=1.0, *, squared=False, weight=None):
  """Masked, per-channel mean over represented channels; NaN-safe labels.

  Axis/channel balance is preserved rather than giving longer/denser channels
  extra weight. The last dimension is the channel. Returns a scalar; callers
  must also audit the unmasked counts/exposures over a complete training epoch.
  """
  valid = mask.bool().expand_as(pred)
  # Remove missing labels before subtraction; fail for corrupt valid labels
  # and nonfinite predictions instead of silently suppressing model failure.
  target = torch.where(valid, target, pred.detach())
  error = (pred - target) / scale
  loss = 0.5 * error.square() if squared else F.huber_loss(
    error, torch.zeros_like(error), reduction="none", delta=1.0
  )
  w = valid.to(loss.dtype)
  if weight is not None:
    w = w * torch.where(valid, weight.expand_as(pred), torch.zeros_like(loss))
  loss = (loss * w).reshape(-1, loss.shape[-1]).sum(0)
  count = w.reshape(-1, w.shape[-1]).sum(0)
  channels = count > 0
  safe_count = torch.where(channels, count, torch.ones_like(count))
  return (loss / safe_count).sum() / channels.sum().clamp_min(1)


def consistency_residual(q, v):
  return q.diff(dim=-2) / DT - 0.5 * (v[..., 1:, :] + v[..., :-1, :])


def supervised_losses(policy, output, labels, *, squared_action=False):
  """Base objectives; labels are physical, invalid slots may contain NaN.

  Required keys: ik_position, ik_mask, elbow, elbow_mask, ref_q, ref_v,
  ref_mask, reference_supervise, action, action_mask. Reference supervision
  flags distinguish padding/unobserved ticks from a real empty reference.
  The trainer chooses stage-specific weights and aggregates actual exposure.
  """
  m = labels["ref_mask"].bool()
  event = labels["reference_supervise"].bool()[..., None, None]
  ref_mask = m & event
  ik_mask = labels["ik_mask"].bool()
  elbow_mask = labels["elbow_mask"].bool()
  # Mask before the finite difference, including invalid adjacent nodes.
  q_target = torch.where(ref_mask, labels["ref_q"], output.reference_position.detach())
  v_target = torch.where(ref_mask, labels["ref_v"], output.reference_velocity.detach())
  residual = consistency_residual(
    output.reference_position - q_target, output.reference_velocity - v_target
  )
  elbow_pair = elbow_mask.reshape(*elbow_mask.shape[:-1], 2, 2).all(-1)
  unit_error = output.elbow.reshape(*output.elbow.shape[:-1], 2, 2).square().sum(-1) - 1
  bce = F.binary_cross_entropy_with_logits(
    output.reference_logits, m.to(output.reference_logits.dtype), reduction="none"
  )
  # BCE is a loss already, so do not pass it through Huber.
  valid_weight = event.expand_as(bce).to(bce.dtype)
  validity = (bce * valid_weight).sum() / valid_weight.sum().clamp_min(1)
  return {
    "ik": masked_mean(output.ik_position, labels["ik_position"], ik_mask, policy.q_scale),
    "elbow": masked_mean(output.elbow, labels["elbow"], elbow_mask, squared=True),
    "elbow_unit": masked_mean(unit_error, torch.zeros_like(unit_error), elbow_pair,
                              squared=True),
    "ref_q": masked_mean(output.reference_position, labels["ref_q"], ref_mask,
                         policy.q_scale),
    "ref_v": masked_mean(output.reference_velocity, labels["ref_v"], ref_mask,
                         policy.v_scale),
    "ref_consistency": masked_mean(
      residual, torch.zeros_like(residual),
      ref_mask[..., 1:, :] & ref_mask[..., :-1, :], policy.v_scale,
    ),
    "validity": validity,
    "action": masked_mean(output.acceleration, labels["action"],
                          labels["action_mask"], policy.a_scale,
                          squared=squared_action),
  }


def fk_pair_losses(fk, predicted_q, target_q, mask, *, position_scale, rotation_scale):
  """Reuse the existing differentiable HandKinematics; select valid poses first."""
  admitted = mask.bool().all(-1)
  if not bool(admitted.any()):
    zero = predicted_q.sum() * 0
    return zero, zero
  p, r = fk(predicted_q[admitted])
  with torch.no_grad():
    p0, r0 = fk(target_q[admitted])
  pos = torch.linalg.vector_norm(p - p0, dim=-1)
  relative = r0.transpose(-2, -1) @ r
  skew = relative - relative.transpose(-2, -1)
  sine = 0.5 * torch.linalg.vector_norm(
    torch.stack((skew[..., 2, 1], skew[..., 0, 2], skew[..., 1, 0]), -1), -1
  )
  cosine = 0.5 * (relative.diagonal(dim1=-2, dim2=-1).sum(-1) - 1)
  rot = torch.atan2(sine, cosine)
  return (
    F.huber_loss(pos / position_scale, torch.zeros_like(pos)),
    F.huber_loss(rot / rotation_scale, torch.zeros_like(rot)),
  )


def task_fk_losses(fk, command_q, target_position, target_rotation, valid,
                   *, position_scale, rotation_scale):
  """Differentiable command-FK proxy on a fixed, caller-aligned source clock.

  target_position/rotation are already aligned by the frozen command delay.
  Invalid or unreachable targets are masked. Never pass future physical
  feedback into this helper or treat it as an actual-body-state gradient.
  """
  p, r = fk(command_q)
  valid = valid.bool()
  target_position = torch.where(valid[..., None], target_position, p.detach())
  target_rotation = torch.where(valid[..., None, None], target_rotation, r.detach())
  pos = torch.linalg.vector_norm(p - target_position, dim=-1)
  relative = target_rotation.transpose(-2, -1) @ r
  skew = relative - relative.transpose(-2, -1)
  sine = 0.5 * torch.linalg.vector_norm(
    torch.stack((skew[..., 2, 1], skew[..., 0, 2], skew[..., 1, 0]), -1), -1
  )
  cosine = 0.5 * (relative.diagonal(dim1=-2, dim2=-1).sum(-1) - 1)
  rot = torch.atan2(sine, cosine)
  return (
    masked_mean(pos, torch.zeros_like(pos), valid, position_scale),
    masked_mean(rot, torch.zeros_like(rot), valid, rotation_scale),
  )


def control_response(policy, obs, ik, elbow, q_ref, v_ref, probability, column, delta):
  """Central derivative for one nominal q/v coordinate per sample.

  column: [B], 0..15 for q_cmd and 16..31 for v_cmd; delta: [B] in
  rad or rad/s. Freeze reference/kinematic tensors and physical feedback.
  Rebuild ALL explicit error and margin features on each perturbed side.
  The caller supplies actual new-Teacher derivative vectors and masks; this
  function makes no assumption that cross-axis derivatives are zero.
  """
  column, delta = column.reshape(-1).long(), delta.reshape(-1, 1)
  if not bool(((column >= 0) & (column < 2 * N)).all()):
    raise ValueError("Response column must name a nominal q/v coordinate")
  if not bool((torch.isfinite(delta) & (delta > 0)).all()):
    raise ValueError("Response delta must be positive and finite")
  obs = obs.detach()  # Stage 3-style Control-only response supervision.
  start, end = S["command_q"].start, S["command_v"].stop
  d = F.one_hot(column, 2 * N).to(obs.dtype) * delta
  x = obs[:, start:end]
  frozen = tuple(t.detach() for t in (ik, elbow, q_ref, v_ref, probability))
  plus = torch.cat((obs[:, :start], x + d, obs[:, end:]), -1)
  minus = torch.cat((obs[:, :start], x - d, obs[:, end:]), -1)
  return (policy.predict_control(plus, *frozen) -
          policy.predict_control(minus, *frozen)) / (2 * delta)


def response_loss(predicted, teacher, valid, scale):
  return masked_mean(predicted, teacher, valid, scale)


def recovery_loss(policy, action, teacher_action, valid, weight):
  return masked_mean(action, teacher_action, valid, policy.a_scale,
                     squared=True, weight=weight)


def integration_losses(policy, q, v, target_q, target_v, valid):
  """Nominal rollout only. Inputs are consecutive differentiable receipts."""
  return {
    "rollout_q": masked_mean(q, target_q, valid, policy.q_scale, squared=True),
    "rollout_v": masked_mean(v, target_v, valid, policy.v_scale, squared=True),
  }
