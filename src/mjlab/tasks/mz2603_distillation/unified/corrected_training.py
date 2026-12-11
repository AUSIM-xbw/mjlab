"""D6 loss and gradient protection for causal BC and fixed DAgger observations."""

import torch
from torch.nn import functional as F

from .joint import joint_objectives
from .observation import SLICES, N
from .pretraining import hand_errors

MODULES = ("kinematic", "reference", "control")


def target_axes(observation):
  hands = observation[..., SLICES["targets"]][..., -2:].bool()
  return torch.cat(
    (
      hands.any(-1, keepdim=True).expand(*hands.shape[:-1], 2),
      hands.repeat_interleave(7, dim=-1),
    ),
    dim=-1,
  )


def ik_limit_loss(raw, lower, upper, mask, scale):
  """Penalty on the raw candidate, including valid events rejected by the host."""
  error = (raw - upper).relu().square() + (lower - raw).relu().square()
  return torch.where(mask, error / (scale * scale), 0).sum(), mask.sum()


def fixed_observation_forward(policy, obs, projection):
  """Never replay or insert model-derived history into a captured observation."""
  raw, elbow = policy.predict_ik(obs)
  result = projection.assess(
    raw,
    elbow,
    obs[:, SLICES["ik_q"]][:, -N:],
    policy.q_min,
    policy.q_max,
    policy.v_max,
    obs[:, SLICES["ik_dt"]][:, 0],
    initializing=obs[:, SLICES["initializing"]][:, 0].bool(),
    incoming=obs[:, SLICES["targets"]][:, -2:].bool().any(-1),
  )
  return policy.from_ik(
    obs, result.projected, elbow, admitted=result.admitted
  )._replace(ik_position=raw), result


def _regression(prediction, target, mask, denominator, scale=1.0, *, squared=False):
  """Missing labels stay zero, with a denominator independent of mask density."""
  error = (prediction - torch.where(mask, target, prediction.detach())) / scale
  if squared:
    loss = 0.5 * error.square()
  else:
    loss = F.huber_loss(error, torch.zeros_like(error), reduction="none")
  capacity = prediction[0].numel()
  return torch.where(mask, loss, 0).sum() / (denominator * capacity)


def dagger_terms(policy, fk, output, batch, total_samples):
  """Normalize each DAgger sum over the mixed batch's possible label slots."""
  ik_mask = batch["ik_mask"]
  p, r, hands = hand_errors(fk, output.ik_position, batch["ik_q"], ik_mask)
  elbow_pairs = output.elbow.reshape(-1, 2, 2)
  unit = elbow_pairs.square().sum(-1) - 1
  valid_prediction = batch["observation"][:, SLICES["targets"]][
    :, -2:
  ].bool() & torch.isfinite(elbow_pairs).all(-1)
  m = batch["reference_valid"]
  validity = F.binary_cross_entropy_with_logits(
    output.reference_logits,
    m.to(output.reference_logits.dtype),
    reduction="none",
  )
  return {
    "action": _regression(
      output.acceleration,
      batch["action"],
      batch["action_mask"],
      total_samples,
      policy.a_scale,
    ),
    "ik": _regression(
      output.ik_position, batch["ik_q"], ik_mask, total_samples, policy.q_scale
    ),
    "elbow": _regression(
      output.elbow,
      batch["ik_elbow"],
      batch["elbow_mask"],
      total_samples,
      squared=True,
    ),
    "elbow_unit": _regression(
      unit,
      torch.zeros_like(unit),
      valid_prediction,
      total_samples,
      squared=True,
    ),
    "fk_position": _regression(p, torch.zeros_like(p), hands, total_samples, 0.05),
    "fk_rotation": _regression(r, torch.zeros_like(r), hands, total_samples, 0.25),
    "ref_q": _regression(
      output.reference_position,
      batch["reference_q"],
      m,
      total_samples,
      policy.q_scale,
    ),
    "ref_v": _regression(
      output.reference_velocity,
      batch["reference_v"],
      m,
      total_samples,
      policy.v_scale,
    ),
    "validity": torch.where(batch["validity_mask"], validity, 0).sum()
    / (total_samples * output.reference_logits[0].numel()),
  }, {
    "action": batch["action_mask"].sum(),
    "ik": ik_mask.sum(),
    "elbow": batch["elbow_mask"].sum(),
    "elbow_unit": valid_prediction.sum(),
    "fk_position": hands.sum(),
    "fk_rotation": hands.sum(),
    "ref_q": m.sum(),
    "ref_v": m.sum(),
    "validity": batch["validity_mask"].sum(),
  }


def losses(
  policy, fk, bc_output, bc_batch, dagger_output, dagger_batch, projection, config
):
  use = bc_batch["active"] & bc_batch["loss_mask"]
  n_bc, n_d = int(use.sum()), len(dagger_output.acceleration)
  total_samples = n_bc + n_d
  if not n_bc or not n_d:
    raise ValueError("Each update needs both supervised BC and DAgger visits")
  bc = joint_objectives(policy, fk, bc_output, bc_batch | {"active": use})
  bc = {name: value * (n_bc / total_samples) for name, value in bc.items()}
  d, d_counts = dagger_terms(policy, fk, dagger_output, dagger_batch, total_samples)
  lo = torch.maximum(policy.q_min, projection.lower.to(policy.q_min))
  hi = torch.minimum(policy.q_max, projection.upper.to(policy.q_max))
  scale = config["ik_limit_scale_rad"]
  bc_mask = (
    target_axes(bc_batch["observation"]) & (use & bc_batch["feedback_fresh"])[..., None]
  )
  d_mask = target_axes(dagger_batch["observation"])
  bc_limit, _ = ik_limit_loss(bc_output.ik_position, lo, hi, bc_mask, scale)
  d_limit, _ = ik_limit_loss(dagger_output.ik_position, lo, hi, d_mask, scale)
  limit = (bc_limit + d_limit) / (total_samples * N)

  def weighted(terms):
    return sum(terms[name] * coef for name, coef in config["base_weights"].items())

  return (
    (weighted(bc), weighted(d) * config["dagger_loss_multiplier"], limit),
    {
      "bc": {name: float(bc[name].detach()) for name in config["base_weights"]},
      "dagger": {name: float(d[name].detach()) for name in config["base_weights"]},
      "ik_limit": float(limit.detach()),
      "ik_limit_source_sums": {
        "bc": float(bc_limit.detach()),
        "dagger": float(d_limit.detach()),
      },
      "ik_limit_axes": {"bc": int(bc_mask.sum()), "dagger": int(d_mask.sum())},
      "bc_valid": {
        key: int(
          (
            bc_batch[key] & use.reshape(*use.shape, *([1] * (bc_batch[key].ndim - 2)))
          ).sum()
        )
        for key in (
          "action_mask",
          "ik_mask",
          "elbow_mask",
          "reference_valid",
          "reference_supervise",
        )
      },
      "dagger_valid": {name: int(value) for name, value in d_counts.items()},
      "bc_samples": n_bc,
      "dagger_samples": n_d,
    },
  )


def parameter_groups(policy):
  return {name: tuple(getattr(policy, name).parameters()) for name in MODULES}


def gradient_norm(values):
  norms = [value.detach().norm() for value in values if value is not None]
  return float(torch.stack(norms).norm()) if norms else 0.0


def protect(bc_loss, dagger_loss, ik_limit, modules, config, *, assign):
  """Measure per-module source gradients and use one bounded combined update."""
  params = tuple(p for values in modules.values() for p in values)
  g_bc, g_d, g_l = [
    torch.autograd.grad(
      loss,
      params,
      retain_graph=i < 2,
      allow_unused=True,
    )
    for i, loss in enumerate((bc_loss, dagger_loss, ik_limit))
  ]
  pos = 0
  information = {}
  for name, group in modules.items():
    sl = slice(pos, pos + len(group))
    pos = sl.stop
    b, d, limit = g_bc[sl], g_d[sl], g_l[sl]
    bc_norm, d_norm, limit_norm = map(gradient_norm, (b, d, limit))
    valid_bc = bc_norm > config["bc_gradient_zero_floor"]
    bound = config["dagger_module_gradient_cap"] * bc_norm if valid_bc else 0.0
    factor = min(1.0, bound / d_norm) if d_norm else 0.0
    dot_terms = [
      (x.detach() * y.detach()).sum()
      for x, y in zip(b, d, strict=True)
      if x is not None and y is not None
    ]
    dot = float(torch.stack(dot_terms).sum()) if dot_terms else 0.0
    combined = []
    for p, x, y, z in zip(group, b, d, limit, strict=True):
      gradient = torch.zeros_like(p)
      if x is not None:
        gradient.add_(x.detach())
      if y is not None:
        gradient.add_(y.detach(), alpha=factor)
      if z is not None:
        gradient.add_(z.detach(), alpha=config["ik_limit_weight"])
      if assign:
        p.grad = gradient
      combined.append(gradient)
    information[name] = {
      "bc_norm": bc_norm,
      "weighted_dagger_before_cap_norm": d_norm,
      "weighted_dagger_after_cap_norm": gradient_norm(
        y.detach() * factor for y in d if y is not None
      ),
      "dagger_max_allowed_norm": bound,
      "dagger_scale": factor,
      "bc_dagger_cosine": max(-1.0, min(1.0, dot / (bc_norm * d_norm)))
      if bc_norm and d_norm
      else None,
      "ik_limit_raw_norm": limit_norm,
      "ik_limit_weighted_norm": limit_norm * config["ik_limit_weight"],
      "combined_before_global_clip": gradient_norm(combined),
    }
  return information
