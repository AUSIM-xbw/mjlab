"""Training only. Unroll the executed nominal state with measured feedback fixed."""

import torch
from torch import nn

from ...stage3_losses import HandKinematics
from ..timed.integral import ConstrainedStep
from .features import Q_GAP, V_GAP


class CommandLoss(nn.Module):
  """No simulator gradient. Teacher receipt targets are independent of the Student."""

  def __init__(self, stats, truncate=0):
    super().__init__()
    self.truncate = truncate
    self.integral = ConstrainedStep()
    self.fk = HandKinematics().float()
    for k, v in dict(**stats, q_gap=Q_GAP, v_gap=V_GAP).items():
      self.register_buffer(k, torch.as_tensor(v, dtype=torch.float32))

  def update_input(self, z, q, v, a, past, step):
    feedback_q = z[:, 20:36] * self.q_scale + self.q_mean
    feedback_v = z[:, 36:52] * self.v_scale
    values = torch.cat(
      (
        (q.float() - feedback_q) / self.q_gap,
        (v.float() - feedback_v) / self.v_gap,
        a.float() / self.a_scale,
      ),
      1,
    ).clamp(-12, 12)
    # At decision i-1 the last *available* action is the one executed at i-2.
    prev1 = past[step - 1] if step >= 1 else z[:, 288:304]
    prev4 = past[step - 4] if step >= 4 else z[:, 336:352]
    return torch.cat(
      (z[:, :70], values, z[:, 118:288], prev1, z[:, 304:336], prev4, z[:, 352:384]), 1
    )

  def forward(self, policy, rows):
    # [H,B,580]. Skip invalid starts in the sampler, never cross a reset.
    first = rows[0]
    h = len(rows)
    q = (
      first[:, 20:36] * self.q_scale + self.q_mean + first[:, 70:86] * self.q_gap
    ).double()
    v = (first[:, 36:52] * self.v_scale + first[:, 86:102] * self.v_gap).double()
    a = first[:, 102:118] * self.a_scale
    teach = rows[:, :, 548:564] * self.a_scale
    tv = v[None] + 0.005 * teach.double().cumsum(0)
    tq = q[None] + 0.005 * tv.cumsum(0) - 0.0000125 * teach.double().cumsum(0)
    qs, vs, acts, valid, history = [], [], [], [], []
    for i in range(h):
      if self.truncate and i and i % self.truncate == 0:
        # Bound the backward path only. Preserve every executed forward value.
        q, v, a = q.detach(), v.detach(), a.detach()
        history = [t.detach() for t in history]
      x = self.update_input(rows[i], q, v, a, history, i)
      history.append((a.float() / self.a_scale).clamp(-12, 12))
      with torch.autocast("cuda", dtype=torch.bfloat16):
        raw = policy(x)
      q, v, a, okay = self.integral(q, v, raw.float() * self.a_scale)
      qs.append(q.float())
      vs.append(v.float())
      acts.append(a.float())
      valid.append(okay.all(1))
    pred_q = torch.stack(qs)
    pred_v = torch.stack(vs)
    pred_a = torch.stack(acts)
    mask = torch.stack(valid).float().cumprod(0)

    def metric(error, weight):
      return (
        (((1 + error.square()).sqrt() - 1).mean(-1)) * weight
      ).sum() / weight.sum().clamp_min(1)

    err_q = pred_q - tq.float()
    err_v = pred_v - tv.float()
    action = metric((pred_a - teach) / self.a_scale, mask)
    velocity = metric(err_v / 0.09, mask)
    position = metric(err_q / 0.006, mask)
    # FK of completed command endpoints for supervision only. No FK output
    # enters an MLP layer or replaces measured feedback in the next decision.
    stride = min(h, 4)
    pred = pred_q[stride - 1 :: stride]
    target = tq[stride - 1 :: stride].float()
    fm = mask[stride - 1 :: stride]
    p, r = self.fk(torch.cat((pred, target), 0))
    pe, te = p.chunk(2, 0)
    re, rt = r.chunk(2, 0)
    xyz = metric(((pe - te) / 0.0025).flatten(2), fm)
    rot = metric(((re - rt) / 0.006).flatten(2), fm)
    means = torch.stack(
      (
        action,
        velocity,
        position,
        xyz,
        rot,
        mask.mean(),
        err_q.abs().mean(),
        err_v.abs().mean(),
      )
    )
    # Stabilize the gradient scale as horizon increases.
    loss = 0.4 * action + (
      0.20 * velocity + 0.16 * position + 0.25 * xyz + 0.13 * rot
    ) * min(1.0, 8.0 / h)
    return loss, means.detach()


class WindowLoss(nn.Module):
  """Training-only estimate of accumulated bias from Teacher-forced actions.

  Propagate a small prediction residual on the nominal-trajectory linearization
  fitted on Train perturbations. This loss is distinct from both autoregressive
  command training and measured physical validation. Nothing is fed back to the
  MLP or appended to its deployment graph.
  """

  def __init__(self, stats, slopes, horizon):
    super().__init__()
    self.fk = HandKinematics().float()
    for k, v in dict(**stats, q_gap=Q_GAP, v_gap=V_GAP).items():
      self.register_buffer(k, torch.as_tensor(v, dtype=torch.float32))
    # Each column represents a single unit prediction error at one decision.
    eye = torch.eye(horizon, dtype=torch.float64)
    q = v = a = torch.zeros(horizon, dtype=torch.float64)
    mq, mv = [], []
    for impulse in eye:
      a = impulse + slopes[0] * q + slopes[1] * v + slopes[2] * a
      q = q + 0.005 * v + 0.0000125 * a
      v = v + 0.005 * a
      mq.append(q)
      mv.append(v)
    self.register_buffer("position", torch.stack(mq).float())
    self.register_buffer("velocity", torch.stack(mv).float())

  def forward(self, policy, rows):
    h, b = rows.shape[:2]
    with torch.autocast("cuda", dtype=torch.bfloat16):
      out = policy(rows[:, :, :384].reshape(h * b, 384)).float().view(h, b, 16)
    residual = (out - rows[:, :, 384:400]) * self.a_scale
    # Use native executed position to compute the training-only FK penalty.
    q = rows[:, :, 20:36] * self.q_scale + self.q_mean + rows[:, :, 70:86] * self.q_gap
    v = rows[:, :, 36:52] * self.v_scale + rows[:, :, 86:102] * self.v_gap
    command = q + 0.005 * v + 0.0000125 * rows[:, :, 548:564] * self.a_scale
    dq = (self.position @ residual.flatten(1)).view(h, b, 16)
    dv = (self.velocity @ residual.flatten(1)).view(h, b, 16)
    pick = slice(7, h, 8)
    pts, mat = self.fk(torch.cat(((command + dq)[pick], command[pick]), 0))

    def robust(x):
      return ((1 + x.square()).sqrt() - 1).mean()

    xyz = robust((pts.chunk(2)[0] - pts.chunk(2)[1]) / 0.0018)
    rot = robust((mat.chunk(2)[0] - mat.chunk(2)[1]) / 0.004)
    action = robust(residual / self.a_scale)
    vel = robust(dv / 0.06)
    pos = robust(dq / 0.006)
    loss = 0.08 * action + 0.08 * vel + 0.05 * pos + 0.45 * xyz + 0.32 * rot
    metrics = torch.stack(
      (
        action,
        vel,
        pos,
        xyz,
        rot,
        torch.ones_like(action),
        dq.abs().mean(),
        dv.abs().mean(),
      )
    )
    return loss, metrics.detach()
