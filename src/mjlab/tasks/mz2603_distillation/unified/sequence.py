"""Training primitives for self-history recurrence and nominal rollouts.

This does not simulate physical body_state. Exogenous observation fields must
come from causal data; an executor compatible with the new native receipt is
provided by the caller. Do not apply multi-step Teacher trajectory labels to
a concatenation of counterfactual DAgger labels.
"""

import torch

from .model import PolicyOutput
from .observation import DT, OBS_DIM, IKHistory, SLICES as S, replace_command, replace_history


def sequence_forward(policy, observations, initial_history: IKHistory,
                     *, accepted, elapsed, active=None, executor=None, check=True):
  """Run [B,T,482] in time order with Student-owned history.

  accepted/elapsed must describe the Student admission decisions, not Teacher
  success flags. For BC, the caller may explicitly force history in a
  separate pretraining path. No history is detached inside this loop.
  If executor is supplied, nominal q/v/a become the preceding executed receipt;
  recorded physical q/v/FK stay exogenous. Only use this as a nominal proxy.
  The local scheduler must split at resync/initialization boundaries and
  handle timeout, rejection and padding before native execution. This helper
  is for normal consecutive windows, not for unsupervised physical deployment.
  """
  if observations.ndim != 3 or observations.shape[-1] != OBS_DIM:
    raise ValueError("Expected [B,T,482] observations")
  b, steps, _ = observations.shape
  if steps == 0 or accepted.shape != (b, steps) or elapsed.shape != (b, steps):
    raise ValueError("One admission and interval per sequence slot is required")
  if active is None:
    active = torch.ones_like(accepted, dtype=torch.bool)
  if active.shape != accepted.shape:
    raise ValueError("One activity flag per sequence slot is required")
  present = observations[..., S["targets"]].reshape(b, steps, 8, 20)[..., -1, 18:20].bool().any(-1)
  if check and bool((accepted.bool() & active.bool() & ~present).any()):
    raise ValueError("Cannot admit a slot without a new valid hand target")
  if check and bool((active.bool() & (~torch.isfinite(elapsed) | (elapsed <= 0))).any()):
    raise ValueError("Active intervals must be positive and finite")
  state = initial_history
  outputs, receipts = [], []
  initial = observations[:, 0]
  q, v, a = (initial[:, S[name]] for name in ("command_q", "command_v", "previous_a"))
  for t in range(steps):
    obs = replace_history(observations[:, t], state)
    # Elapsed is measured against the Student's last accepted event, and not
    # inferred from Teacher success. The nominal-grid scheduler supplies it.
    interval = torch.where(active[:, t:t+1].bool(), elapsed[:, t:t+1],
                           torch.full_like(elapsed[:, t:t+1], DT))
    obs = torch.cat((
      obs[:, :S["ik_dt"].start], interval,
      obs[:, S["ik_dt"].start + 1:],
    ), dim=-1)
    if executor is not None:
      obs = replace_command(obs, q, v, a)
    admitted = accepted[:, t].bool() & active[:, t].bool()
    out = policy.from_ik(obs, *policy.predict_ik(obs), admitted=admitted)
    outputs.append(out)
    state = state.advance(out.ik_position, out.elbow, admitted,
                          interval, active=active[:, t], check=check)
    if executor is not None:
      nq, nv, na = executor(q, v, out.acceleration)
      mask = active[:, t:t+1].bool()
      q, v, a = (torch.where(mask, new, old) for new, old in
                 ((nq, q), (nv, v), (na, a)))
      receipts.append(torch.stack((q, v, a), dim=-2))
  stacked = PolicyOutput(*(torch.stack(items, dim=1) for items in zip(*outputs, strict=True)))
  return stacked, state, torch.stack(receipts, dim=1) if receipts else None
