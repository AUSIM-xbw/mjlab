"""Causal Student state survives truncated-BPTT chunk boundaries."""

import torch

from mjlab.tasks.mz2603_distillation.unified.joint import NominalState, joint_chunk
from mjlab.tasks.mz2603_distillation.unified.model import UnifiedPolicy
from mjlab.tasks.mz2603_distillation.unified.observation import OBS_DIM, TICKS_NS, N
from mjlab.tasks.mz2603_distillation.unified.student_history import CausalHistory


def test_joint_continuation_matches_a_single_chunk():
  policy = UnifiedPolicy(
    pose_mean=torch.zeros(18),
    pose_scale=torch.ones(18),
    q_mean=torch.zeros(N),
    q_scale=torch.ones(N),
    v_scale=torch.ones(N),
    a_scale=torch.ones(N),
    q_min=-torch.ones(N),
    q_max=torch.ones(N),
    v_max=torch.ones(N),
    width=16,
  )
  angles = torch.tensor([[0.0, 1.0, 0.0, 1.0]])
  with torch.no_grad():
    policy.kinematic[-1].weight.zero_()
    policy.kinematic[-1].bias.copy_(torch.cat((torch.full((N,), 0.03), angles[0])))
  zeros = torch.zeros(1, N)
  history = CausalHistory.reset(zeros, angles)
  nominal = NominalState(zeros, zeros, zeros)
  ticks = torch.arange(5, dtype=torch.long)[None] * TICKS_NS
  observation = torch.zeros(1, 5, OBS_DIM)
  event = torch.tensor([[True, True, False, True, True]])
  observation[..., 159] = event
  batch = {
    "observation": observation,
    "now_ns": ticks,
    "source_ns": ticks,
    "target_arrival_ns": ticks,
    "event_present": event,
    "feedback_fresh": torch.ones_like(event),
    "reseed": torch.zeros_like(event),
    "measured_elbow": angles[:, None, :].expand(-1, 5, -1),
    "active": torch.tensor([[True, True, True, True, False]]),
    "forced_hold": torch.tensor([[False, False, True, False, False]]),
  }

  def executor(q, v, a):
    return q + 0.005 * v + 0.5 * 0.005**2 * a, v + 0.005 * a, a

  full = joint_chunk(policy, batch, history, executor=executor, nominal=nominal)
  short_ik = joint_chunk(
    policy, batch, history, executor=executor, nominal=nominal, kinematic_bptt=2
  )
  torch.testing.assert_close(short_ik[5], full[5])
  torch.testing.assert_close(short_ik[1].state.q, full[1].state.q)
  first = joint_chunk(
    policy,
    {k: v[:, :2] if isinstance(v, torch.Tensor) else v for k, v in batch.items()},
    history,
    executor=executor,
    nominal=nominal,
  )
  assert first[2] is not None
  second = joint_chunk(
    policy,
    {k: v[:, 2:] if isinstance(v, torch.Tensor) else v for k, v in batch.items()},
    first[1].detach(),
    executor=executor,
    nominal=first[2].detach(),
  )
  assert full[3].tolist() == [[True, True, False, True, False]]
  assert full[4].tolist() == [[True, True, False, True, False]]
  assert full[5] is not None and first[5] is not None and second[5] is not None
  torch.testing.assert_close(torch.cat((first[5], second[5]), dim=1), full[5])
  torch.testing.assert_close(second[1].state.q, full[1].state.q)
  torch.testing.assert_close(second[1].last_source_ns, full[1].last_source_ns)
  second[5].square().sum().backward()
  for net in (policy.kinematic, policy.reference, policy.control):
    assert any(
      p.grad is not None and bool(p.grad.abs().sum() > 0) for p in net.parameters()
    )
