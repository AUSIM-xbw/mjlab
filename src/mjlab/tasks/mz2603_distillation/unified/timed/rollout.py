"""Short BPTT over policy-owned IK, reference and constrained q/v/a.

The measured feedback sequence comes from Train demonstrations. This is a
command rollout objective. Physical autonomy is assessed only by mjlab E3.
"""

import torch
from torch import nn

from ..observation import DT
from .integral import ConstrainedStep
from .training import prior_plan, robust, unpack


def advance(obs, ik, e, accepted, dt):
  """Recurrent update in the same order as IKHistory.advance()."""
  prev = obs[:, 450:466]
  last = torch.where(accepted, ik, prev)
  elbow = torch.where(accepted, e, obs[:, 473:477])
  elapsed = torch.where(accepted, dt.clamp_min(1.0e-6), obs[:, 480:481])
  speed = torch.where(obs[:, 481:482] > 0, 0.0, (last[:, :2] - prev[:, :2]) / elapsed)
  speed = torch.where(accepted, speed, obs[:, 477:479])
  init = (obs[:, 481:482] > 0) & ~accepted
  return torch.cat(
    (obs[:, 370:466], last, obs[:, 467:473], accepted, elbow, speed, elapsed, init), 1
  )


class SequenceLoss(nn.Module):
  def __init__(self, model):
    super().__init__()
    self.policy = model
    self.step = ConstrainedStep()

  def forward(self, source, index, window, prior, stage):
    model = self.policy
    episode = unpack(source[index[:, None] + torch.arange(window, device=index.device)])
    first = episode["obs"][:, 0]
    q = first[:, 306:322].double()
    v = first[:, 322:338].double()
    a = first[:, 338:354].double()
    active = torch.ones_like(q[:, :1], dtype=torch.bool)
    state = prior_plan(prior, episode["reset"][:, 0])
    hist = None
    records = []
    for j in range(window):
      o = episode["obs"][:, j]
      reset = episode["reset"][:, j] > 0
      state = torch.where(reset[..., None], 0.0, state)
      if hist is not None:
        suffix = torch.cat((hist[:, :125], o[:, 479:480], hist[:, 125:]), 1)
        o = torch.cat((o[:, :354], torch.where(reset, o[:, 354:], suffix)), 1)
      dt = o[:, 479:480]
      if stage != "joint":
        o = torch.cat((o[:, :306], q.float(), v.float(), a.float(), o[:, 354:]), 1)
      ik, e, admit = model.kinematics(o)
      out = model.after_ik(o, episode["clock"][:, j], state, ik, e, admit)
      state = out.next_reference.reshape(-1, 5, 33)
      hist = advance(o, ik, e, admit > 0, dt)
      request = torch.where(out.ready > 0, out.acceleration, -v / DT)
      if stage == "joint":
        q, v, a = (
          o[:, 306:322].double(),
          o[:, 322:338].double(),
          o[:, 338:354].double(),
        )
      q, v, a, ok = self.step(q, v, request)
      active = active & ok.all(1, keepdim=True)
      records.append(
        (
          ik,
          e,
          out.q_ref,
          out.v_ref,
          out.acceleration,
          q.float(),
          v.float(),
          a.float(),
          active,
        )
      )
    ik, elbow, ref, vel, raw, q, v, a, active = [
      torch.stack(col, 1) for col in zip(*records, strict=True)
    ]
    obs = episode["obs"]
    aim = episode["applied"]
    target_v = obs[:, :, 322:338] + DT * aim
    target_q = obs[:, :, 306:322] + 0.5 * DT * (target_v + obs[:, :, 322:338])
    action = episode["a_mask"] * active
    event = episode["ik_mask"] * active
    valid = episode["valid"].reshape_as(ref) * active[..., None]
    valid_v = valid[:, :, 1:]
    # The immutable boundary was determined on the preceding decision.
    ik_loss = robust(ik - episode["ik"], event, model.step_scale)
    e_mask = event[:, :, [2, 9]].repeat_interleave(2, -1)
    elbow_loss = robust(elbow - episode["elbow"], e_mask, 0.03)
    v_loss = robust(
      vel[:, :, 1:] - episode["vel"].reshape_as(vel)[:, :, 1:], valid_v, 0.25
    )
    q_loss = robust(ref - episode["ref"].reshape_as(ref), valid, 0.012)
    act_loss = robust(raw - episode["a"], action, 3.0)
    p, r = model.geometry(q.reshape(-1, 16))
    gt_p, gt_r = model.geometry(target_q.reshape(-1, 16))
    fk_mask = action.amin(-1).reshape(-1, 1, 1)
    fk_loss = robust(p - gt_p, fk_mask.expand_as(p), 0.0008)
    orient = robust(r - gt_r, fk_mask[..., None].expand_as(r), 0.002)
    losses = dict(
      ik=ik_loss,
      elbow=elbow_loss,
      ref_v=v_loss,
      ref_q=q_loss,
      action=act_loss,
      fk=fk_loss,
      rotation=orient,
      command_q=robust(q - target_q, action, 0.001),
      command_v=robust(v - target_v, action, 0.045),
      applied=robust(a - aim, action, 3.0),
      invalid=(~active).sum().float(),
    )
    loss = 0.20 * ik_loss + 0.03 * elbow_loss + 0.4 * v_loss + 0.15 * q_loss + act_loss
    if stage != "joint":
      loss = (
        loss
        + 0.25 * losses["applied"]
        + 0.4 * losses["command_q"]
        + 0.3 * losses["command_v"]
        + 0.6 * fk_loss
        + 0.4 * orient
      )
    return loss, losses, action.sum()
