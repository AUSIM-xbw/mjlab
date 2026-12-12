"""Joint supervised objectives with state carried across episode chunks."""

from dataclasses import dataclass

import torch

from .losses import integration_losses, masked_mean, supervised_losses
from .model import PolicyOutput
from .observation import DT, N, replace_command
from .pretraining import hand_errors
from .runtime import GAP_NS
from .student_history import CausalHistory


@dataclass(frozen=True)
class NominalState:
  q: torch.Tensor
  v: torch.Tensor
  a: torch.Tensor

  def detach(self):
    return NominalState(self.q.detach(), self.v.detach(), self.a.detach())


def joint_chunk(
  policy,
  batch,
  history: CausalHistory,
  *,
  executor=None,
  nominal=None,
  kinematic_bptt=None,
  projection=None,
):
  """Run a contiguous [B,T] chunk without resetting independent history.

  If an executor is given, advance from the preceding differentiable q/v/a.
  The supplied body feedback remains recorded in either case. End-to-end
  physical evaluation must use the independent native Student runner.
  Shorter IK gradient boundaries carry the same numerical history and leave
  the differentiable nominal integral connected.
  """
  if (executor is None) != (nominal is None):
    raise ValueError("An executor and initial nominal receipt are required together")
  if kinematic_bptt is not None and kinematic_bptt < 1:
    raise ValueError("Kinematic BPTT steps must be positive")
  outputs, receipts, admissions, tracking = [], [], [], []
  for i in range(batch["active"].shape[1]):
    if kinematic_bptt is not None and i and i % kinematic_bptt == 0:
      history = history.detach()
    active = batch["active"][:, i]
    obs = batch["observation"][:, i]
    if nominal is not None:
      obs = replace_command(obs, nominal.q, nominal.v, nominal.a)
    now = batch["now_ns"][:, i]
    event = batch["event_present"][:, i]
    fresh = batch["feedback_fresh"][:, i]
    obs, ik, elbow, accepted, history = history.step(
      policy,
      obs,
      now_ns=now,
      source_ns=batch["source_ns"][:, i],
      arrival_ns=batch["target_arrival_ns"][:, i],
      event_present=event,
      feedback_fresh=fresh,
      reseed=batch["reseed"][:, i],
      measured_elbow=batch["measured_elbow"][:, i],
      active=active,
      projection=projection,
    )
    use_raw = projection is None or getattr(projection, "raw_history", False)
    candidate = ik if use_raw else history.state.q[:, -1]
    choice = policy.from_ik(obs, candidate, elbow, admitted=accepted)
    outputs.append(choice._replace(ik_position=ik))
    admissions.append(accepted)
    can_track = (
      active
      & fresh
      & (accepted | ~event)
      & (history.last_arrival_ns >= 0)
      & (now - history.last_arrival_ns <= GAP_NS)
      & ~batch["forced_hold"][:, i]
    )
    tracking.append(can_track)
    if nominal is not None and executor is not None:
      brake = -nominal.v / DT
      command = torch.where(can_track[:, None], choice.acceleration, brake)
      new = executor(nominal.q, nominal.v, command)
      nominal = NominalState(
        *(
          torch.where(active[:, None], after, before)
          for before, after in zip((nominal.q, nominal.v, nominal.a), new, strict=True)
        )
      )
      receipts.append(torch.stack((nominal.q, nominal.v, nominal.a), dim=-2))
  out = PolicyOutput(*(torch.stack(x, 1) for x in zip(*outputs, strict=True)))
  return (
    out,
    history,
    nominal,
    torch.stack(admissions, 1),
    torch.stack(tracking, 1),
    torch.stack(receipts, 1) if receipts else None,
  )


def joint_objectives(policy, fk, output, batch):
  active = batch["active"]
  mask = batch["ik_mask"] & active[..., None]
  labels = {
    "ik_position": batch["ik_q"],
    "ik_mask": mask,
    "elbow": batch["ik_elbow"],
    "elbow_mask": batch["elbow_mask"] & active[..., None],
    "ref_q": batch["reference_q"],
    "ref_v": batch["reference_v"],
    "ref_mask": batch["reference_valid"],
    "reference_supervise": batch["reference_supervise"] & active,
    "action": batch["action"],
    "action_mask": batch["action_mask"] & active[..., None],
  }
  losses = supervised_losses(policy, output, labels)
  p, r, valid = hand_errors(
    fk,
    output.ik_position.reshape(-1, N),
    batch["ik_q"].reshape(-1, N),
    mask.reshape(-1, N),
  )
  losses["fk_position"] = masked_mean(p, torch.zeros_like(p), valid, 0.05)
  losses["fk_rotation"] = masked_mean(r, torch.zeros_like(r), valid, 0.25)
  return losses


def nominal_objectives(policy, receipts, batch, horizons):
  """Compare only consecutive actual Teacher tracking commands at a horizon."""
  clean = batch["genuinely_executed_teacher"] & batch["action_mask"].all(-1)
  clean &= batch["active"]
  q, v = receipts[:, :, 0], receipts[:, :, 1]
  out = {}
  for horizon in horizons:
    if q.shape[1] < horizon:
      continue
    valid = clean[:, :horizon].all(1)
    losses = integration_losses(
      policy,
      q[:, horizon - 1],
      v[:, horizon - 1],
      batch["command_q"][:, horizon - 1],
      batch["command_v"][:, horizon - 1],
      valid[:, None],
    )
    out.update({f"{key}_{horizon}": value for key, value in losses.items()})
  return out
