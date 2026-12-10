from types import SimpleNamespace

import numpy as np
import torch

from mjlab.tasks.mz2603_distillation.resampling import resample_pose_stream
from mjlab.tasks.mz2603_distillation.unified.joint_dagger_data import reset_new_lanes
from mjlab.tasks.mz2603_distillation.unified.joint_dagger_losses import (
  dagger_action,
  temporal_loss,
)
from mjlab.tasks.mz2603_distillation.unified.observation import OBS_DIM, SLICES, N


def test_task_weight_changes_only_eligible_action_gradient():
  action = torch.tensor([[[0.25, 0.5], [0.25, 0.5], [0.25, 0.5]]], requires_grad=True)
  target = torch.tensor([[[0.0, 0.0], [0.0, float("nan")], [0.0, 0.0]]])
  valid = torch.tensor([[[True, True], [True, False], [False, False]]])
  weight = torch.tensor([[1.0, 3.0, 3.0]], requires_grad=True)
  loss = dagger_action(action, target, valid, torch.ones(2), weight)
  loss.backward()
  torch.testing.assert_close(
    action.grad, torch.tensor([[[0.03125, 0.0625], [0.1875, 0.0], [0.0, 0.0]]])
  )
  assert weight.grad is None


def test_temporal_excludes_constructed_ik_branch_jump():
  q = torch.zeros((1, 3, N))
  q[0, 1, 0], q[0, 2, 0] = 0.01, 0.5
  prediction = q.clone()
  prediction[0, 1, 0] = 0.02
  prediction.requires_grad_()
  times = torch.tensor([[100_000_000, 105_000_000, 110_000_000]])
  okay = torch.ones((1, 3), dtype=torch.bool)
  batch = {
    "now_ns": times,
    "source_ns": times,
    "active": okay,
    "event_present": okay,
    "feedback_fresh": okay,
    "reseed": ~okay,
    "ik_q": q,
    "ik_mask": torch.ones_like(q, dtype=torch.bool),
  }
  value, axes = temporal_loss(
    SimpleNamespace(v_max=torch.full((N,), 6.0)), prediction, batch, okay
  )
  assert axes == N
  value.backward()
  gradient = prediction.grad
  assert gradient is not None
  assert gradient[0, 1, 0] != 0
  assert not gradient[0, 2].any()


def test_chunk_boundary_resets_only_new_recording_lanes():
  old = {
    "observation": torch.zeros((2, 1, OBS_DIM)),
    "measured_elbow": torch.ones((2, 1, 4)),
  }
  history = reset_new_lanes(None, old, np.array([True, True]))
  new = {
    "observation": old["observation"].clone(),
    "measured_elbow": old["measured_elbow"] * 2,
  }
  new["observation"][:, :, SLICES["state_q"]] = 1
  current = reset_new_lanes(history, new, np.array([True, False]))
  assert current.state.q[0].eq(1).all()
  assert current.state.q[1].eq(0).all()
  assert current.state.elbow[0].eq(2).all()
  assert current.state.elbow[1].eq(1).all()


def test_source_time_resample_matches_feedback_grid_without_delay():
  stamp = np.array([1_000_000_000, 1_020_000_000, 1_090_000_000])
  pose = np.zeros((len(stamp), 3, 7))
  pose[..., -1] = 1
  pose[:, :, 0] = np.array([0, 1, 2])[:, None]
  grid, _, sampled = resample_pose_stream(
    stamp, stamp, pose, grid_origin_ns=1_002_000_000
  )
  np.testing.assert_array_equal(
    grid, np.array([1_002, 1_007, 1_012, 1_017]) * 1_000_000
  )
  np.testing.assert_allclose(sampled[:, 0, 0], [0.1, 0.35, 0.6, 0.85])
