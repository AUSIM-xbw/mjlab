"""Causal placement, normalization, and no-op equivalence of the diagnostic interventions."""

from dataclasses import fields
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from mjlab.tasks.mz2603_distillation.commands import CONTROL_NS, PLAYBACK_NS
from mjlab.tasks.mz2603_distillation.oracle import OracleValues
from mjlab.tasks.mz2603_distillation.policy import RecurrentPreviewPolicy


def inputs():
  policy = RecurrentPreviewPolicy(hidden=32, width=32, heads=4, attention_layers=1)
  policy.eval()
  norm = policy.normalizer
  norm.q_mean.copy_(torch.linspace(-0.4, 0.4, 16))
  norm.q_scale.copy_(torch.linspace(0.2, 1.2, 16))
  norm.v_scale.copy_(torch.linspace(0.5, 2.0, 16))
  control = torch.randn(2, 102)
  events = torch.randn(2, 1, 39)
  stamps = np.array([[0], [0]], dtype=np.int64)
  now = np.full(2, 5_000_000, np.int64)
  valid = np.ones((2, 1), bool)
  state = policy.initial_state(torch.randn(2, 16))
  return policy, (control, events, stamps, stamps, valid, now), state


def same(a, b):
  for key in fields(a):
    left, right = getattr(a, key.name), getattr(b, key.name)
    if isinstance(left, torch.Tensor):
      torch.testing.assert_close(left, right, rtol=0, atol=0)
    else:
      np.testing.assert_array_equal(left, right)


@torch.inference_mode()
def test_disabled_oracle_reproduces_recurrent_production_outputs():
  torch.manual_seed(777)
  p, args, prod = inputs()
  diag = prod
  for _ in range(5):
    ctrl, events, s, a, mask, now = args
    args = (ctrl, events, s + CONTROL_NS, a + CONTROL_NS, mask, now + CONTROL_NS)
    out, prod = p(*args, prod)
    ref, diag = OracleValues().forward(p, *args, diag)
    same(out, ref)
    same(prod, diag)


@torch.inference_mode()
def test_ik_oracle_changes_cached_channels_while_preserving_kinematic_hidden():
  torch.manual_seed(778)
  p, args, state = inputs()
  q = torch.randn(2, 1, 16)
  elbow = torch.randn(2, 1, 4)
  qmask, emask = (
    torch.ones_like(q, dtype=torch.bool),
    torch.ones_like(elbow, dtype=torch.bool),
  )
  qmask[1], emask[1] = False, False
  raw, original = p(*args, state)
  out, new = OracleValues(q, qmask, elbow, emask).forward(p, *args, state)
  torch.testing.assert_close(original.kinematic, new.kinematic, rtol=0, atol=0)
  torch.testing.assert_close(
    original.nodes[..., :148], new.nodes[..., :148], rtol=0, atol=0
  )
  torch.testing.assert_close(
    new.nodes[0, -1, 148:164], (q[0, 0] - p.normalizer.q_mean) / p.normalizer.q_scale
  )
  torch.testing.assert_close(new.nodes[0, -1, 164:168], elbow[0, 0])
  torch.testing.assert_close(out.ik_position[0], q[0])
  torch.testing.assert_close(new.nodes[1], original.nodes[1], rtol=0, atol=0)
  torch.testing.assert_close(raw.acceleration[1], out.acceleration[1], rtol=0, atol=0)
  assert not torch.equal(raw.acceleration[0], out.acceleration[0])


@torch.inference_mode()
def test_preview_oracle_recomputes_physical_error_at_fusion():
  torch.manual_seed(779)
  p, args, state = inputs()
  q, v = torch.randn(2, 13, 16), torch.randn(2, 13, 16)
  mask = torch.zeros_like(q, dtype=torch.bool)
  mask[0, 2:5, 1:7] = True
  captured = []
  hook = p.fusion.register_forward_pre_hook(
    lambda module, input: captured.append(input[0].clone())
  )
  p(*args, state)
  for bv in (False, True):
    OracleValues(q_ref=q, v_ref=v, ref_mask=mask, replace_validity=bv).forward(
      p, *args, state
    )
  hook.remove()
  cut = 17 * p.width
  baseline = captured[0][:, cut:].reshape(2, 13, 48)
  for item, bv in zip(captured[1:], (False, True), strict=True):
    torch.testing.assert_close(item[:, :cut], captured[0][:, :cut], rtol=0, atol=0)
    err = item[:, cut:].reshape(2, 13, 48)
    expected_q = (q - args[0][:, None, :16]) / p.normalizer.q_scale
    expected_v = (v - args[0][:, None, 16:32]) / p.normalizer.v_scale
    for j, expected in ((0, expected_q), (16, expected_v)):
      torch.testing.assert_close(err[..., j : j + 16][mask], expected[mask])
      torch.testing.assert_close(
        err[..., j : j + 16][~mask], baseline[..., j : j + 16][~mask], rtol=0, atol=0
      )
    torch.testing.assert_close(
      err[..., 32:], mask.float() if bv else baseline[..., 32:], rtol=0, atol=0
    )


def test_physical_oracle_requires_exact_reference_clocks_and_event_identity():
  now = 100_000_000
  stamp = np.full((16, 13), -1, np.int64)
  stamp[3, :3] = [
    now - PLAYBACK_NS,
    now - PLAYBACK_NS + CONTROL_NS + 1,
    now - PLAYBACK_NS + 13 * CONTROL_NS,
  ]
  counts = np.array([3 if i == 3 else 0 for i in range(16)])
  target = SimpleNamespace(index=2, stamp_ns=now, available_ns=now)
  teacher = SimpleNamespace(event_id=3, stamp_ns=now, admitted=True, result=1)
  tick = SimpleNamespace(
    reference_stamp_ns=stamp,
    reference_position=stamp.astype(float),
    reference_velocity=stamp.astype(float),
    reference_count=counts,
    ik_events=[teacher],
  )
  values = OracleValues.from_ticks("B2", now, [[target]], [tick], "cpu")
  assert values.ref_mask is not None and values.ref_mask.sum() == 1
  assert values.ref_mask[0, 0, 3]
  with pytest.raises(ValueError, match="does not belong"):
    OracleValues.from_ticks("B1", now, [[target]], [tick], "cpu")
