"""Pure tensor tests. No GPU/native Teacher/checkpoint required."""

import numpy as np
import pytest
import torch

from mjlab.tasks.mz2603_distillation.unified.labels import reference_labels
from mjlab.tasks.mz2603_distillation.unified.losses import (
  control_response, integration_losses, masked_mean, supervised_losses,
)
from mjlab.tasks.mz2603_distillation.unified.model import (
  PARAMETER_COUNT, UnifiedPolicy, continuous_reference,
)
from mjlab.tasks.mz2603_distillation.unified.observation import (
  DT, JOINT_NAMES, OBS_DIM, SLICES as S, IKHistory, pack_observation,
  replace_command, replace_history,
)
from mjlab.tasks.mz2603_distillation.unified.sequence import sequence_forward


def make_policy(width=32):
  torch.manual_seed(2603)
  return UnifiedPolicy(
    pose_mean=torch.zeros(18), pose_scale=torch.ones(18),
    q_mean=torch.zeros(16), q_scale=torch.linspace(.5, 1.5, 16),
    v_scale=torch.linspace(.4, 2., 16), a_scale=torch.full((16,), 12.),
    q_min=torch.full((16,), -3.), q_max=torch.full((16,), 3.),
    v_max=torch.full((16,), 6.), width=width,
  )


def example(batch=2):
  q = torch.arange(batch * 16, dtype=torch.float32).reshape(batch, 16) / 100
  v = torch.ones_like(q) * .3
  targets = torch.randn(batch, 8, 20) * .2
  targets[..., -2:] = 1
  fk = torch.randn(batch, 18) * .2
  history = IKHistory.reset(q, torch.tensor([[0., 1., 0., 1.]]).expand(batch, 4))
  dt = torch.full((batch, 1), DT)
  obs = pack_observation(
    targets, q[:, None].expand(-1, 4, -1),
    v[:, None].expand(-1, 4, -1), fk, q, v, torch.zeros_like(q),
    history, dt,
  )
  return obs, history


def test_frozen_dimensions_and_joint_order():
  policy = make_policy(512)
  obs, _ = example()
  assert OBS_DIM == 482 and obs.shape == (2, 482)
  assert JOINT_NAMES[:2] == ("Waist1_Joint", "Waist2_Joint")
  assert JOINT_NAMES[2:9] == tuple(f"Larm{i}_Joint" for i in range(1, 8))
  assert JOINT_NAMES[9:] == tuple(f"Rarm{i}_Joint" for i in range(1, 8))
  assert sum(p.numel() for p in policy.parameters()) == PARAMETER_COUNT == 3_942_628
  out = policy(obs)
  assert [tuple(x.shape) for x in out] == [
    (2, 16), (2, 16), (2, 4), (2, 4, 16), (2, 4, 16), (2, 4, 16),
  ]
  assert all(torch.isfinite(x).all() for x in out)
  assert policy.control[0].in_features == 918


def test_layout_and_normalization():
  obs, history = example()
  torch.testing.assert_close(obs[:, S["ik_q"]].reshape(2, 7, 16), history.q)
  torch.testing.assert_close(obs[:, S["ik_dt"]], torch.full((2, 2), DT))
  policy = make_policy()
  normalized = policy._normalized_obs(obs)
  assert normalized.shape == obs.shape
  torch.testing.assert_close(normalized[:, S["ik_dt"]], torch.ones((2, 2)))
  with pytest.raises(ValueError, match="bounds"):
    UnifiedPolicy(
      pose_mean=torch.zeros(18), pose_scale=torch.ones(18),
      q_mean=torch.zeros(16), q_scale=torch.ones(16),
      v_scale=torch.ones(16), a_scale=torch.ones(16),
      q_min=torch.ones(16), q_max=torch.zeros(16), v_max=torch.ones(16),
    )


def test_c1_reference_parameterization():
  # Analytic check with nontrivial scales. Independent endpoint and derivative
  # evaluation of each polynomial; the next segment starts at exactly that state.
  p = torch.randn(2, 16, 8, dtype=torch.float64, requires_grad=True)
  mean = torch.randn(16, dtype=p.dtype)
  qs = torch.linspace(.1, 2., 16, dtype=p.dtype)
  vs = torch.linspace(.2, 3., 16, dtype=p.dtype)
  q, v = continuous_reference(p, mean, qs, vs)
  torch.testing.assert_close(q[:, 0], p[..., 0] * qs + mean)
  torch.testing.assert_close(v[:, 0], p[..., 1] * vs)
  for i in range(3):
    c = p[..., 2 + 2*i] * DT * vs
    d = p[..., 3 + 2*i] * DT * vs
    torch.testing.assert_close(q[:, i+1], q[:, i] + DT*v[:, i] + c + d)
    torch.testing.assert_close(v[:, i+1], v[:, i] + (2*c + 3*d)/DT)
  (q.square().mean() + v.square().mean()).backward()
  assert torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0


def test_state_carry_reset_padding_and_gradients():
  obs, h0 = example()
  candidate = (h0.q[:, -1] + .01).clone().requires_grad_()
  angle = h0.elbow + .02
  h1 = h0.advance(candidate, angle, torch.tensor([True, False]),
                  torch.full((2,), DT))
  assert h1.valid[0, -1] and not h1.valid[1, -1]
  torch.testing.assert_close(h1.q[1, -1], h0.q[1, -1])
  torch.testing.assert_close(h1.waist_v, torch.zeros_like(h1.waist_v))
  second = candidate + .02
  h2 = h1.advance(second, angle, torch.tensor([True, True]),
                  torch.tensor([.01, DT]), active=torch.tensor([True, False]))
  torch.testing.assert_close(h2.waist_v[0], torch.full((2,), 2.0))
  torch.testing.assert_close(h2.q[1], h1.q[1])
  torch.testing.assert_close(h2.previous_dt[0], torch.tensor([.01]))
  torch.testing.assert_close(replace_history(obs, h2)[:, S["ik_dt"]][:, 1:],
                             h2.previous_dt)
  h2.q.sum().backward()
  assert candidate.grad is not None and candidate.grad[0].abs().sum() > 0
  assert not h2.detach().q.requires_grad


def test_missing_event_holds_and_rejection_path():
  p = make_policy()
  obs, h = example()
  # Last frame has no new valid target; completed held pose remains finite.
  obs = obs.clone()
  obs[0, 7*20 + 18:7*20 + 20] = 0
  ik, elbow = p.predict_ik(obs)
  node, angle, valid = p.current_node(obs, ik, elbow, admitted=torch.tensor([True, False]))
  torch.testing.assert_close(node, h.q[:, -1])
  torch.testing.assert_close(angle, h.elbow)
  assert not valid.bool().any()
  out = p.from_ik(obs, ik, elbow, admitted=torch.tensor([True, False]))
  assert torch.isfinite(out.acceleration).all()


def test_action_gradient_reaches_all_modules():
  p = make_policy()
  obs, _ = example()
  out = p(obs)
  out.acceleration.square().mean().backward()
  for net in (p.kinematic, p.reference, p.control):
    assert sum(x.grad.abs().sum().item() for x in net.parameters()
               if x.grad is not None) > 0


def test_response_rebuilds_derived_features_and_only_trains_control():
  p = make_policy()
  obs, _ = example()
  out = p(obs)
  args = (out.ik_position, out.elbow, out.reference_position,
          out.reference_velocity, out.reference_logits.sigmoid())
  obs_shift = replace_command(obs, obs[:, S["command_q"]] + .01,
                              obs[:, S["command_v"]], obs[:, S["previous_a"]])
  f0 = p.control_features(obs, *args)
  f1 = p.control_features(obs_shift, *args)
  assert f0.shape == f1.shape == (2, 918)
  # Reference-position error block begins after raw obs, IK and references.
  offset = 482 + 20 + 192
  torch.testing.assert_close((f1-f0)[:, offset:offset+64],
                             (-.01/p.q_scale).repeat(2, 4),
                             atol=2e-7, rtol=1e-4)
  col = torch.tensor([0, 17])
  delta = torch.tensor([.005, .05])
  response = control_response(p, obs, *args, col, delta)
  assert response.shape == (2, 16) and torch.isfinite(response).all()
  response.square().mean().backward()
  assert any(x.grad is not None for x in p.control.parameters())
  assert all(x.grad is None for x in p.kinematic.parameters())
  assert all(x.grad is None for x in p.reference.parameters())


def test_masked_nan_labels_and_zero_counts():
  pred = torch.tensor([[1., 2.], [3., 4.]], requires_grad=True)
  label = torch.tensor([[0., float("nan")], [float("nan"), float("nan")]])
  valid = torch.isfinite(label)
  loss = masked_mean(pred, label, valid)
  torch.testing.assert_close(loss, torch.tensor(.5))
  loss.backward()
  torch.testing.assert_close(pred.grad, torch.tensor([[1., 0.], [0., 0.]]))
  p = make_policy()
  obs, _ = example()
  out = p(obs)
  invalid = lambda x: torch.full_like(x, float("nan"))
  false = lambda x: torch.zeros_like(x, dtype=torch.bool)
  labels = {
    "ik_position": invalid(out.ik_position), "ik_mask": false(out.ik_position),
    "elbow": invalid(out.elbow), "elbow_mask": false(out.elbow),
    "ref_q": invalid(out.reference_position), "ref_v": invalid(out.reference_velocity),
    "ref_mask": false(out.reference_position),
    "reference_supervise": torch.tensor([True, False]),
    "action": out.acceleration.detach() + .1,
    "action_mask": torch.ones_like(out.acceleration, dtype=torch.bool),
  }
  terms = supervised_losses(p, out, labels)
  assert all(torch.isfinite(x) for x in terms.values())
  assert terms["ik"] == 0 and terms["ref_q"] == 0 and terms["validity"] > 0
  sum(terms.values()).backward()
  assert all(x.grad is None or torch.isfinite(x.grad).all() for x in p.parameters())


def test_exact_reference_label_slots():
  clock = np.array([100_000_000, 105_000_000], dtype=np.int64)
  stamps = np.full((2, 16, 13), -1, np.int64)
  q = np.full(stamps.shape, np.nan)
  v = q.copy()
  count = np.zeros((2, 16), np.int32)
  stamps[0, 0, :3] = [75_000_000, 85_000_000, 90_000_000]
  q[0, 0, :3], v[0, 0, :3] = [1, 2, 3], [4, 5, 6]
  count[0, 0] = 3
  stamps[1, 1, 0], q[1, 1, 0], v[1, 1, 0] = 80_000_001, 7, 8
  count[1, 1] = 1
  r = reference_labels(clock, stamps, count, q, v)
  assert r.position.shape == (2, 4, 16)
  np.testing.assert_array_equal(r.valid[0, :, 0], [True, False, True, True])
  np.testing.assert_array_equal(r.position[0, :, 0], [1, 0, 2, 3])
  assert r.declared_nodes == 4 and r.unmatched_nodes == 1
  np.testing.assert_array_equal(r.supervise, [True, False])
  stamps[0, 0, 1] = stamps[0, 0, 0]
  with pytest.raises(ValueError, match="Duplicate"):
    reference_labels(clock, stamps, count, q, v)
  count[0, 0] = 5
  with pytest.raises(ValueError, match="200 Hz"):
    reference_labels(clock, stamps, count, q, v)


def test_nominal_unroll_has_recurrence_and_no_teacher_override():
  p = make_policy()
  obs, state = example()
  seq = obs[:, None].expand(-1, 4, -1).clone()
  accepted = torch.ones((2, 4), dtype=torch.bool)
  elapsed = torch.full((2, 4), DT)
  active = accepted.clone()
  active[1, -1] = False
  def integrate(q, v, a):
    return q + DT*v + .5*DT**2*a, v + DT*a, a
  out, end, receipt = sequence_forward(
    p, seq, state, accepted=accepted, elapsed=elapsed, active=active,
    executor=integrate,
  )
  assert out.acceleration.shape == (2, 4, 16) and receipt.shape == (2, 4, 3, 16)
  torch.testing.assert_close(end.q[0, -1], out.ik_position[0, -1])
  torch.testing.assert_close(end.q[1, -1], out.ik_position[1, -2])
  torch.testing.assert_close(receipt[1, -1], receipt[1, -2])
  terms = integration_losses(
    p, receipt[..., 0, :], receipt[..., 1, :],
    torch.zeros_like(receipt[..., 0, :]), torch.zeros_like(receipt[..., 1, :]),
    active[..., None],
  )
  sum(terms.values()).backward()
  assert all(any(x.grad is not None and x.grad.abs().sum() > 0
                 for x in net.parameters()) for net in (p.kinematic, p.reference, p.control))
