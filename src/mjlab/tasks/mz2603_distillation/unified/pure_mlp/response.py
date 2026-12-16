"""Train-only sensitivity fit to resampled native MPC solutions."""

import numpy as np
import torch

from .features import Q_GAP, V_GAP


def estimate(path):
  """Use the first 10 Train recordings only, reserve the other probes for audit."""
  with np.load(path) as f:
    ids = np.unique(f["recording"])
    choose = np.isin(f["recording"], ids[:10])
    values = (f["plus"] - f["minus"]) / (2 * f["delta"])
    slopes = []
    for k in range(3):
      valid = choose[:, None] & (f["feature"][:, None] == k) & f["mask"]
      slope = np.median(values[valid])
      if not np.isfinite(slope):
        raise RuntimeError("Missing native sensitivity")
      slopes.append(float(slope))
  return dict(ids=ids[:10].tolist(), audit_ids=ids[10:].tolist(), slopes=slopes)


class LocalResponse:
  """Act only on full, interior grid labels. Perturb one of q, v, previous a."""

  def __init__(self, scale, config, device="cuda"):
    self.n = config["pairs"] // 3
    self.gain = torch.tensor(config["slopes"], device=device)[:, None, None]
    self.unit = torch.tensor(np.stack((Q_GAP, V_GAP, scale["a_scale"])), device=device)[
      :, None
    ]
    self.amplitude = torch.tensor([1.8, 0.9, 0.52], device=device)[:, None, None]
    self.denominator = (self.amplitude * self.unit * self.gain).abs().clamp_min(0.18)
    self.a = torch.tensor(scale["a_scale"], device=device)
    self.limit = torch.tensor(
      [30.0, 30.0] + ([60.0] * 5 + [80.0] * 2) * 2, device=device
    )
    self.size = self.n * 3

  def augment(self, x):
    n = self.n
    delta = (torch.rand((3, n, 16), device=x.device) * 2 - 1) * self.amplitude
    obs = x[: self.size].clone()
    for k in range(3):
      obs[k * n : (k + 1) * n, 70 + 16 * k : 86 + 16 * k] += delta[k]
    return torch.cat((x, obs), 0), delta

  def loss(self, output, delta, labels):
    n = self.n
    change = (output[-self.size :].float() - output[: self.size].float()).reshape(
      3, n, 16
    ) * self.a
    desired = self.gain * self.unit * delta
    rows = labels[: self.size].reshape(3, n, -1)
    valid = (rows[:, :, 196:260].reshape(3, n, 4, 16).amin(2) > 0) & (
      rows[:, :, 16:32] > 0
    )
    valid = valid & (abs(rows[:, :, :16] * self.a) + abs(desired) < 0.90 * self.limit)
    d = (change - desired) / self.denominator
    return (((1 + d.square()).sqrt() - 1) * valid).sum() / valid.sum().clamp_min(1)


def displacement_response(slopes, steps):
  """Train-only linearization from a persistent one-unit residual to position."""
  q = v = a = 0.0
  for _ in range(steps):
    a = 1.0 + slopes[0] * q + slopes[1] * v + slopes[2] * a
    q += 0.005 * v + 0.0000125 * a
    v += 0.005 * a
  return q


class MotionResponse(LocalResponse):
  """Train-only consistency on coherent shifts of *observed* state and history.

  FK is evaluated on perturbed input measurements before the policy call.
  This is a local regularizer, not an extra source of native oracle labels.
  """

  def __init__(self, scale, config, device="cuda"):
    from ...stage3_losses import HandKinematics
    from .features import POSE_ERROR

    super().__init__(scale, config, device)
    self.fk = HandKinematics().float().to(device)
    self.stats = {
      k: torch.tensor(v, device=device)
      for k, v in dict(**scale, pose_error=POSE_ERROR).items()
    }
    self.amplitude = torch.tensor([2.4, 1.35, 0.9], device=device)[:, None, None]
    self.denominator = (self.amplitude * self.unit * self.gain).abs().clamp_min(0.18)
    self.motion = config.get("motion", 768)
    self.separate = config.get("separate", False)
    self.projection = float(config.get("projection", 0))
    self.recovery = float(config.get("recovery", 0.0))
    if self.recovery:
      if not self.separate or config["recovery_steps"] < 1:
        raise ValueError("Use isolated position perturbations and positive horizon")
      self.distance = displacement_response(config["slopes"], config["recovery_steps"])
    self.coherent_scale = config.get("coherent_scale", 1.0)
    self.increment = torch.tensor(
      [[0.008, 0.008] + [0.055] * 14, [0.08, 0.08] + [0.58] * 14], device=device
    )
    self.increment = (
      torch.cat((self.increment, self.a[None] * 0.74), 0)[:, None] * self.coherent_scale
    )

  def measured_fk(self, q):
    p, r = self.fk(q)
    return torch.cat((p, r[:, :, :, 0], r[:, :, :, 1]), 2).flatten(1)

  @torch.no_grad()
  def augment(self, x):
    local, noise = super().augment(x)
    m = self.motion
    obs = x[:m].clone()
    stats = self.stats
    z = (torch.rand(3, m, 16, device=x.device) * 2 - 1) * self.increment
    if self.separate:
      # Half the batch isolates q. A combined shift alone is dominated by
      # velocity and acceleration and weakly constrains position restoration.
      z[1:, : m // 2] = 0
      z[0, : m // 4] *= 0.35
      z[0, m // 2 : 3 * m // 4] = 0
      z[2, m // 2 : 3 * m // 4] = 0
    dq, dv, da = z.unbind()
    measured = obs[:, 20:36] * stats["q_scale"] + stats["q_mean"]
    before, after = self.measured_fk(torch.cat((measured, measured + dq))).chunk(2)
    df = after - before
    obs[:, :18] -= df / stats["pose_error"]
    obs[:, 20:36] += dq / stats["q_scale"]
    obs[:, 36:52] += dv / stats["v_scale"]
    obs[:, 52:70] += df / stats["pose_scale"]
    obs[:, 102:118] += da / self.a
    for k, age in ((256, 1), (304, 4), (352, 12), (368, 40)):
      t = 0.005 * age
      active = min(0.020, t)
      obs[:, k : k + 16] += (-t * dv + da * active * (t - 0.5 * active)) / (
        t * stats["v_scale"]
      )
      if age <= 4:
        obs[:, k + 16 : k + 32] -= active * da / (0.1 * np.sqrt(age) * stats["v_scale"])
        obs[:, k + 32 : k + 48] += da / self.a
    return torch.cat((local, obs.clamp(-12, 12))), (noise, z, measured)

  def loss(self, output, delta, labels):
    noise, z, measured = delta
    m = self.motion
    base = super().loss(output[:-m], noise, labels)
    adjustment = (self.gain * z).sum(0)
    labels = labels[:m]
    valid = (labels[:, 196:260].reshape(m, 4, 16).amin(1) > 0) & (labels[:, 16:32] > 0)
    valid = valid & ((labels[:, :16] * self.a + adjustment).abs() < 0.90 * self.limit)
    observed = output[-m:].float() - output[:m].float()
    error = observed - adjustment / self.a
    reg = (((error.square() + 1).sqrt() - 1) * valid).sum() / valid.sum().clamp_min(1)
    if self.separate:
      reg = (
        reg
        + 1.3
        * (
          ((1 + ((observed * self.a - adjustment) / 0.55).square()).sqrt() - 1) * valid
        )[: m // 2].mean()
      )
    if self.projection:
      # Penalize the task-space projection of action residuals at the measured
      # pose. No reference, corrected action, or FK is returned to the policy.
      diff = output[:m].float() - labels[:, :16]
      delta = 0.005 * self.a * torch.cat((diff, error), 0) * valid.repeat(2, 1)
      q = measured.repeat(2, 1)
      before = self.measured_fk(q)
      after = self.measured_fk(q + delta)
      residual = (after - before).view(2 * m, 2, 9)
      linear = ((1 + (residual[:, :, :3] / 0.0015).square()).sqrt() - 1).mean((1, 2))
      angular = ((1 + (residual[:, :, 3:] / 0.003).square()).sqrt() - 1).mean((1, 2))
      reg = reg + self.projection * (linear + 0.5 * angular).mean()
    if self.recovery:
      # For the position-only perturbations ask for a small final wrist
      # displacement under a persistent local correction. This is an
      # auxiliary robustness loss. It does not relabel any real action.
      count = m // 2
      residual = z[0, :count] + self.distance * observed[:count] * self.a
      start = measured[:count]
      shifted = self.measured_fk(start + residual)
      endpoint = (shifted - self.measured_fk(start)).reshape(count, 2, 9)
      pos = ((1 + (endpoint[:, :, :3] / 0.004).square()).sqrt() - 1).mean((1, 2))
      rot = ((1 + (endpoint[:, :, 3:] / 0.009).square()).sqrt() - 1).mean((1, 2))
      eligible = valid[:count].all(1)
      restore = ((pos + 0.9 * rot) * eligible).sum() / eligible.sum().clamp_min(1)
      reg = reg + self.recovery * restore
    return base + 1.5 * reg
