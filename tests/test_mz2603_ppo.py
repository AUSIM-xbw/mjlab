"""Stochastic training paths are never needed in the deployment MLP."""

import numpy as np
import pytest
import torch

from mjlab.tasks.mz2603_distillation.unified.pure_mlp.model import MLP
from mjlab.tasks.mz2603_teleop.paired import (
  PostureActor,
  TargetHistoryActor,
  TemporalActor,
  WaistActor,
  exploration_scale,
  paired_advantage,
  tied_actor,
)
from mjlab.tasks.mz2603_teleop.rewards import waist_effort_cost


def test_separate_effort_scales_only_change_yaw_cost():
  feedback = np.array([[8, 0, 0, 0, 0], [0, -20, 0, 5, 7]], dtype=np.float32)
  np.testing.assert_allclose(waist_effort_cost(feedback), [0.08, 0.5])
  np.testing.assert_allclose(waist_effort_cost(feedback, yaw_scale_nm=8), [0.5, 0.5])
  with pytest.raises(ValueError):
    waist_effort_cost(feedback, yaw_scale_nm=0)


def test_exploration_preserves_power_and_ratios():
  scale = torch.arange(1.0, 17.0)
  std = exploration_scale(scale, 2.5)
  torch.testing.assert_close(std.square().mean().sqrt(), torch.tensor(2.5))
  torch.testing.assert_close(std / std[0], scale / scale[0])
  for wrong in (scale[:15], -scale, scale * torch.nan):
    with pytest.raises(ValueError):
      exploration_scale(wrong, 1.0)


@pytest.mark.parametrize(
  "profile", ["baseline", "temporal", "waist", "target", "posture"]
)
def test_tied_actor_starts_at_h50_and_folds_exactly(profile):
  with torch.random.fork_rng(devices=[]):
    torch.manual_seed(17)
    base = MLP()
    tied = tied_actor(base, profile)
    x = torch.randn(41, 384)
    torch.testing.assert_close(tied(x), base(x), atol=0, rtol=0)
    tied(x).square().mean().backward()
    assert all(p.grad is None for p in base.parameters())
    grad = tied.delta.grad
    assert grad is not None and torch.all(grad.abs() > 0)
    with torch.no_grad():
      if isinstance(tied, WaistActor):
        assert tied.waist_delta.grad is not None
        assert tied.waist_delta.grad.abs().sum(1).min() > 0
        tied.waist_delta.uniform_(-1.0, 1.0)
        tied.project()
        assert tied.waist_delta.abs().max() == tied.limit
        torch.testing.assert_close(tied(x)[:, 2:], base(x)[:, 2:], atol=0, rtol=0)
        assert not torch.equal(tied(x)[:, :2], base(x)[:, :2])
      if isinstance(tied, TargetHistoryActor):
        assert tied.target_delta.grad is not None
        assert tied.target_delta.grad.abs().sum((0, 2)).min() > 0
        tied.target_delta.uniform_(-1.0, 1.0)
        tied.project()
        assert tied.target_delta.abs().max() == tied.limit
        assert not torch.equal(tied(x), base(x))
        held = x.clone()
        for packet in range(120, 252, 22):
          held[:, packet : packet + 18] = 0
        torch.testing.assert_close(tied(held), base(held), atol=0, rtol=0)
        count = 45078 if isinstance(tied, PostureActor) else 27670
        assert sum(p.numel() for p in tied.parameters() if p.requires_grad) == count
        if isinstance(tied, PostureActor):
          assert tied.posture_delta.grad is not None
          assert tied.posture_delta.grad.abs().sum(0).min() > 0
          tied.posture_delta.uniform_(-1, 1)
          tied.project()
          assert tied.posture_delta.abs().max() == tied.limit
          assert not torch.equal(tied(held), base(held))
          held[:, 20:36] = 0
          held[:, 52:70] = 0
          torch.testing.assert_close(tied(held), base(held), atol=0, rtol=0)
      tied.delta.copy_(torch.linspace(-0.1, 0.2, len(tied.names)))
    assert not torch.equal(tied(x), base(x))
    torch.testing.assert_close(tied(x), tied.fold()(x), atol=0, rtol=0)


def test_project_only_training_parameters():
  actor = TemporalActor(MLP())
  before = actor.source.spatial[0].weight.clone()
  optimizer = torch.optim.Adam([actor.delta], lr=2.0)
  optimizer.register_step_post_hook(lambda *_: actor.project())
  actor.delta.grad = torch.where(torch.arange(len(actor.delta)) % 2 == 0, 1.0, -1.0)
  optimizer.step()
  assert torch.equal(actor.radius, actor.delta.abs())
  assert torch.equal(before, actor.source.spatial[0].weight)
  assert torch.all((actor.directions != 0).sum(dim=0) <= 1)
  assert actor.fold().layout.size == 5_568_528


def test_paired_advantage_never_crosses_episode_or_external_lane():
  r = torch.tensor([[3, 2, 0, 0], [6, 4, 0, 0], [5, 1, 4, 4]], dtype=torch.float32)
  done = torch.zeros_like(r, dtype=torch.bool)
  done[1, :2] = True
  raw = paired_advantage(r, done, 0.5, center=False)
  np.testing.assert_allclose(raw[:, 0], [2, 2, 4])
  np.testing.assert_allclose(raw[:, 1], -raw[:, 0])
  np.testing.assert_allclose(raw[:, 2:], 0)
  np.testing.assert_allclose(paired_advantage(r, done, 0.5)[:, 0], [2, 1, 4])
  done[0, 0] = True
  with pytest.raises(ValueError, match="Asynchronous"):
    paired_advantage(r, done, 0.5)


def test_cross_fitted_baseline_excludes_own_actions_and_old_episode():
  g = torch.Generator().manual_seed(430)
  r = torch.randn(50, 10, generator=g)
  done = torch.zeros_like(r, dtype=torch.bool)
  done[18, :2] = True

  def baseline(values):
    plain = paired_advantage(values, done, 0.96, center=False)
    return plain - paired_advantage(values, done, 0.96, cross_fit=True)

  pred = baseline(r)
  torch.testing.assert_close(pred[:, ::2], -pred[:, 1::2])
  assert pred[0].abs().max().item() == pred[19, 0].item() == 0
  assert pred[1:].abs().max().item() > 0
  changed = r.clone()
  # Even future rewards in the same fold cannot change this pre-action prediction.
  changed[35:, ::4] += 1.5
  changed[:19, 1] -= 2
  torch.testing.assert_close(
    pred[19:36, 0], baseline(changed)[19:36, 0], atol=5e-6, rtol=0
  )
  with pytest.raises(ValueError, match="two recording pairs"):
    paired_advantage(r[:, :2], done[:, :2], 0.96, cross_fit=True)


def test_shared_offset_is_removed_without_predicting_other_lanes_noise():
  g = torch.Generator().manual_seed(8)
  r = torch.randn(1, 128, generator=g) + 0.4 * torch.randn(80, 128, generator=g)
  diagnostics = {}
  adv = paired_advantage(
    r, torch.zeros_like(r), 0.96, cross_fit=True, diagnostics=diagnostics
  )
  rms = adv.square().mean().sqrt()
  assert 0 < rms < diagnostics["paired_center_rms"] < diagnostics["paired_raw_rms"]
