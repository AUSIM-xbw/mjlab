"""Tensor Student history for complete episode replay and recurrent training."""

from dataclasses import dataclass, fields

import torch

from .observation import DT, IKHistory, replace_history
from .observation import SLICES as S
from .runtime import TIMEOUT_NS, candidate_admissible


@dataclass(frozen=True)
class CausalHistory:
  state: IKHistory
  last_source_ns: torch.Tensor
  last_arrival_ns: torch.Tensor

  @classmethod
  def reset(cls, measured_q, measured_elbow):
    index = torch.full(
      (len(measured_q),), -1, dtype=torch.int64, device=measured_q.device
    )
    return cls(IKHistory.reset(measured_q, measured_elbow), index, index.clone())

  def detach(self):
    return CausalHistory(self.state.detach(), self.last_source_ns, self.last_arrival_ns)

  def step(
    self,
    policy,
    observation,
    *,
    now_ns,
    source_ns,
    arrival_ns,
    event_present,
    feedback_fresh,
    reseed,
    measured_elbow,
    active,
    projection=None,
  ):
    """Use observed packets and independent candidate checks at one decision.

    source_ns and arrival_ns are integer clocks, on the same epoch as now_ns.
    measured_elbow must come from actual q, including on a timeout reseed.
    """
    timeout = (self.last_arrival_ns >= 0) & (now_ns - self.last_arrival_ns > TIMEOUT_NS)
    reset = active & feedback_fresh & (reseed | timeout)
    q = observation[:, S["state_q"]].reshape(len(observation), 4, -1)[:, -1]
    seed = IKHistory.reset(q, measured_elbow)
    state = IKHistory(
      *(
        torch.where(
          reset.reshape(-1, *([1] * (len(getattr(seed, f.name).shape) - 1))),
          getattr(seed, f.name),
          getattr(self.state, f.name),
        )
        for f in fields(IKHistory)
      )
    )
    previous_stamp = torch.where(reset, -1, self.last_source_ns)
    previous_arrival = torch.where(reset, -1, self.last_arrival_ns)
    event = event_present & feedback_fresh & active
    forward = (previous_stamp < 0) | (source_ns > previous_stamp)
    interval = torch.where(
      event & (previous_stamp >= 0) & forward,
      (source_ns - previous_stamp).to(observation.dtype) * 1e-9,
      DT,
    )
    obs = replace_history(observation, state)
    start = S["ik_dt"].start
    obs = torch.cat((obs[:, :start], interval[:, None], obs[:, start + 1 :]), dim=-1)
    ik, elbow = policy.predict_ik(obs)
    if projection is None:
      candidate = ik
      admitted = (
        event
        & forward
        & candidate_admissible(
          ik,
          elbow,
          state.q[:, -1],
          policy.q_min,
          policy.q_max,
          policy.v_max,
          interval,
          initializing=state.initializing,
        )
      )
    else:
      candidate, admitted, _ = projection.assess(
        ik,
        elbow,
        state.q[:, -1],
        policy.q_min,
        policy.q_max,
        policy.v_max,
        interval,
        initializing=state.initializing,
        incoming=event & forward,
      )
    next_state = state.advance(
      candidate, elbow, admitted, interval, active=active, check=False
    )
    following = CausalHistory(
      next_state,
      torch.where(admitted, source_ns, previous_stamp),
      torch.where(admitted, arrival_ns, previous_arrival),
    )
    return obs, ik, elbow, admitted, following
