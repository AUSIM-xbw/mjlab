"""Independent observation, receipt, training history and graph invariants."""

import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from mjlab.tasks.mz2603_distillation.commands import PoseEvent
from mjlab.tasks.mz2603_distillation.native import ExecutionReceipt
from mjlab.tasks.mz2603_distillation.unified.pure_mlp.features import (
  TICK,
  Observer,
  measured,
  normalize,
  offline,
  packets,
)
from mjlab.tasks.mz2603_distillation.unified.pure_mlp.host import Host
from mjlab.tasks.mz2603_distillation.unified.pure_mlp.model import Layout, TrainingModel
from mjlab.tasks.mz2603_distillation.unified.pure_mlp.packed import compress, expand
from mjlab.tasks.mz2603_distillation.unified.pure_mlp.rollout import CommandLoss


@pytest.fixture(scope="module")
def native_observer(tmp_path_factory):
  compiler = shutil.which("g++")
  if not compiler:
    pytest.skip("g++ is required for the CPU observer")
  folder = tmp_path_factory.mktemp("observer")
  source = Path(__file__).resolve().parents[1] / "scripts/mz2603_mlp_observer.cpp"
  subprocess.run(
    [
      compiler,
      "-std=c++17",
      "-O2",
      "-shared",
      "-fPIC",
      str(source),
      "-o",
      str(folder / "observer.so"),
    ],
    check=True,
  )
  return folder


def feedback(n):
  state = np.zeros((n, 59), np.float32)
  state[:, [44, 51, 58]] = 1
  return state


def stats():
  return dict(
    pose_mean=np.zeros(18, np.float32),
    pose_scale=np.ones(18, np.float32),
    q_mean=np.zeros(16, np.float32),
    q_scale=np.ones(16, np.float32),
    v_scale=np.ones(16, np.float32),
    a_scale=np.full(16, 8.0, np.float32),
  )


@pytest.mark.parametrize(
  "width,count", [(640, 4355216), (768, 5568528), (960, 7757136)]
)
def test_deploy_graph_contains_only_affine_relu_and_residuals(width, count):
  net = TrainingModel(Layout(384, width)).eval()
  policy = net.policy.export_model(stats()["a_scale"])
  assert sum(p.numel() for p in policy.parameters()) == count
  assert all(
    isinstance(m, (nn.Linear, nn.ReLU))
    for m in policy.modules()
    if not list(m.children())
  )
  x = torch.randn(3, 384)
  a, ik, ref = net(x)
  assert ik.shape == (3, 20) and ref.shape == (3, 192)
  torch.testing.assert_close(policy(x), a * 8)
  assert not any("ik" in k or "ref" in k for k in policy.state_dict())


def test_replay_and_stream_use_only_arrived_events_and_receipts(native_observer):
  n = 48
  state = feedback(n)
  state[:, 0] = np.arange(n) * 0.001
  rc = np.zeros((n, 4, 16))
  rc[:, 3] = np.arange(n)[:, None]
  z = measured(state, rc)
  s = np.arange(12) * TICK
  r = s.copy()
  r[1] = r[2]
  target = np.repeat(state[:1, 38:].reshape(-1, 3, 7), 12, axis=0)
  target[:, 0, 0] = np.arange(12) * 0.005
  target[5:8, 1] = np.nan
  reference, flags = offline(native_observer, z, s, r, target)
  obs = Observer(native_observer)
  result = []
  for i in range(n):
    take = np.flatnonzero((r <= (i * TICK)) & (r > (i - 1) * TICK))
    x, _ = obs.run(
      z[i : i + 1], s[take], r[take], packets(target[take]), [0, len(take)], online=True
    )
    result.append(x[0])
  obs.close()
  np.testing.assert_array_equal(reference, np.stack(result))
  assert flags[1, 0] == -1 and flags[2, 0] == 2
  assert reference[2, 253] == 1
  assert reference[9, 118] == 0 and reference[9, 120] == target[8, 0, 0]
  assert reference[9, 230] == target[4, 0, 0]  # inclusive anchor
  assert reference[9, 288] == 8 and reference[9, 336] == 5
  assert flags[42, 2] == 1 and flags[42, 3] == 1
  assert reference[42, 368] == state[42, 0]
  assert reference[42, 118] == -1
  altered = target.copy()
  altered[9:, 0, 0] += 0.01
  changed, _ = offline(native_observer, z, s, r, altered)
  np.testing.assert_array_equal(changed[:9], reference[:9])
  assert np.isfinite(normalize(reference, stats())).all()


def test_host_requires_receipt_and_uses_applied_not_requested(native_observer):
  def execute(a, q, v, now, sequence):
    applied = np.clip(a, -2, 2)
    return ExecutionReceipt(
      sequence,
      q + 0.005 * v + 0.0000125 * applied,
      v + 0.005 * applied,
      np.zeros(16),
      applied,
      np.full(16, now + TICK),
    )

  h = Host(
    native_observer,
    SimpleNamespace(integrate=execute),
    stats(),
    lambda _: np.full(16, 80.0),
  )
  state = feedback(1)[0]
  event = PoseEvent(0, 0, 0, state[38:].reshape(3, 7))
  with pytest.raises(ValueError, match="Future"):
    h.step(0, state, [PoseEvent(1, 1, 1, event.pose)])
  first = h.step(0, state, [event])
  second = h.step(TICK, state)
  np.testing.assert_allclose(first.receipt.acceleration, 2)
  np.testing.assert_allclose(second.input[102:118], 2 / 8)
  h.reset()
  again = h.step(0, state, [event])
  np.testing.assert_array_equal(again.input, first.input)
  h.close()


def test_lossless_mask_packing():
  rng = np.random.default_rng(7)
  data = rng.normal(size=(35, 792)).astype(np.float16)
  for start, size in ((528, 16), (564, 16), (708, 64)):
    data[:, start : start + size] = rng.integers(0, 2, (len(data), size))
  packed = torch.tensor(compress(data)).float()
  expanded = expand(packed, 1 << torch.arange(8))
  np.testing.assert_array_equal(
    expanded.numpy(), np.column_stack((data[:, :384], data[:, 512:]))
  )


def test_command_training_has_gradients_without_teacher_hidden_state():
  cost = CommandLoss(stats())
  rows = torch.zeros(4, 2, 580)
  net = TrainingModel().policy
  loss, parts = cost(net, rows)
  loss.backward()
  assert torch.isfinite(parts).all() and parts[5] > 0
  assert all(
    p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters()
  )
  z = rows[0, :, :384]
  history = [torch.full((2, 16), float(i)) for i in range(5)]
  now = cost.update_input(z, z[:, :16], z[:, :16], z[:, :16], history, 5)
  assert (now[:, 288:304] == 4).all() and (now[:, 336:352] == 1).all()


def test_response_loss_excludes_unsupported_axes_and_does_not_change_features():
  from mjlab.tasks.mz2603_distillation.unified.pure_mlp.response import MotionResponse

  helper = MotionResponse(
    stats(),
    dict(
      pairs=12,
      motion=8,
      slopes=[-24.5, -7.14, 0.82],
      separate=True,
      projection=0.03,
      recovery=0.18,
      recovery_steps=32,
    ),
    device="cpu",
  )
  original = torch.zeros(16, 384)
  inputs, offset = helper.augment(original)
  assert inputs.shape == (36, 384)
  assert not original.count_nonzero()
  assert not offset[1][1:, :4].count_nonzero()
  labels = torch.zeros(16, 280)
  output = torch.randn(36, 16, requires_grad=True)
  masked = helper.loss(output, offset, labels)
  assert masked.item() == 0
  labels[:, 16:32] = 1
  labels[:, 196:260] = 1
  loss = helper.loss(output, offset, labels)
  loss.backward()
  assert loss.item() > 0 and output.grad is not None
  assert torch.isfinite(output.grad).all() and output.grad.abs().sum() > 0


def test_host_brakes_after_gap_and_rejects_malformed_input(native_observer):
  def integrate(a, q, v, now, sequence):
    next_v = v + 0.005 * a
    return ExecutionReceipt(
      sequence,
      q + 0.0025 * (v + next_v),
      next_v,
      np.zeros_like(v),
      a,
      np.full(16, now + TICK),
    )

  host = Host(
    native_observer,
    SimpleNamespace(integrate=integrate),
    stats(),
    lambda _: np.ones(16),
  )
  state = feedback(1)[0]
  event = PoseEvent(0, 0, 0, state[38:].reshape(3, 7))
  with pytest.raises(ValueError):
    host.step(TICK, state, [event])
  host.step(0, state, [event])
  for i in range(1, 9):
    tracked = host.step(i * TICK, state, [])
    np.testing.assert_array_equal(tracked.request, tracked.acceleration)
  gap = host.step(9 * TICK, state, [])
  assert gap.flags[3] == 1
  np.testing.assert_allclose(gap.receipt.velocity, 0, atol=1e-12)
  with pytest.raises(ValueError):
    host.step(10 * TICK, state[:47])
  host.close()


def test_clearance_penalty_only_acts_along_the_selected_direction():
  from mjlab.tasks.mz2603_distillation.unified.pure_mlp.training import clearance_loss

  data = torch.zeros(2, 417)
  data[:, 384:400] = 0.5
  data[:, 406] = -1
  data[:, 416] = 1.5
  output = torch.full((2, 16), 0.5)
  output[1, 6] -= 1
  output.requires_grad_()
  loss = clearance_loss(output, data, torch.full((16,), 2.0))
  assert loss.item() == pytest.approx(0.5)
  loss.backward()
  assert output.grad is not None and output.grad[0, 6] > 0
  assert torch.count_nonzero(output.grad).item() == 1
