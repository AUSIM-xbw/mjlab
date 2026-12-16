"""The raw teleop clock, reference state and execution receipt are independent."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from mjlab.tasks.mz2603_distillation.native import ExecutionReceipt
from mjlab.tasks.mz2603_distillation.unified.model import UnifiedPolicy
from mjlab.tasks.mz2603_distillation.unified.observation import DT, TICKS_NS
from mjlab.tasks.mz2603_distillation.unified.runtime import BODY_AXES, ArrivedTarget
from mjlab.tasks.mz2603_distillation.unified.timed.corpus import dump, sha
from mjlab.tasks.mz2603_distillation.unified.timed.deploy import open_policy
from mjlab.tasks.mz2603_distillation.unified.timed.geometry import (
  WristGeometry,
  symmetric_layer,
)
from mjlab.tasks.mz2603_distillation.unified.timed.host import (
  BatchInference,
  TimedRunner,
)
from mjlab.tasks.mz2603_distillation.unified.timed.integral import ConstrainedStep
from mjlab.tasks.mz2603_distillation.unified.timed.model import (
  INPUT_DIM,
  Config,
  Output,
  TimedPolicy,
)
from mjlab.tasks.mz2603_distillation.unified.timed.reference import (
  StreamingReference,
  hermite,
)
from mjlab.tasks.mz2603_distillation.unified.timed.response import MotionResidual
from mjlab.tasks.mz2603_distillation.unified.timed.visits import labels
from mjlab.tasks.mz2603_distillation.unified.timed.window import (
  TargetWindow,
  encode_history,
)


def feedback():
  x = np.zeros(2 * BODY_AXES + 21)
  fk = x[2 * BODY_AXES :].reshape(3, 7)
  fk[:, 6] = 1
  fk[:2, 0] = [0.35, -0.35]
  return x, fk.copy()


def test_packed_window_matches_stream_after_holds_reseed_and_coalescing():
  _, pose = feedback()
  window = TargetWindow()
  clock = np.arange(15) * TICKS_NS
  arrival = (
    np.array([0, 5, 6, 7, 10, 25, 26, 27, 28, 29, 30, 31, 32, 33, 54, 63]) * 1_000_000
  )
  stamp = arrival - 159_799
  poses = np.repeat(pose[None], len(stamp), 0)
  poses[2, 0] = np.nan
  poses[:, 1, 0] += np.arange(len(stamp)) * 0.0007
  ids = np.searchsorted(clock, arrival)
  src, av, cnt, reset, accepted, online = [], [], [], [], [], []
  for i, t in enumerate(clock):
    packet = [
      ArrivedTarget(j, stamp[j], arrival[j], poses[j]) for j in np.flatnonzero(ids == i)
    ]
    chosen = packet[-1] if packet else None
    src.append(chosen.stamp_ns if chosen else -1)
    av.append(chosen.available_ns if chosen else -1)
    reset.append(i in (0, 9))
    cnt.append(max(len(packet) - 1, 0))
    accepted.append(bool(packet))
    frame = SimpleNamespace(event=chosen, reseed=reset[-1], coalesced=cnt[-1])
    online.append(window.advance(t, packet, frame, accepted[-1]))
  args = [np.asarray(a) for a in (clock, src, av, accepted, cnt, reset)]
  cached = encode_history(*args, (stamp, arrival, poses))
  np.testing.assert_allclose(cached, online, rtol=0, atol=1e-6)
  assert np.isfinite(cached).all()
  assert (cached[9, 0:24:3] == -1).all()
  assert (cached[9, 24:].reshape(6, 22)[:, -2] == -1).all()
  assert cached[6, 23] == 4
  assert cached[7, 21] == pytest.approx((clock[7] - stamp[13]) / TICKS_NS)
  earlier = encode_history(
    clock, np.asarray(src) - 100_000, *args[2:], (stamp - 100_000, arrival, poses)
  )
  assert not np.array_equal(earlier, cached)
  with pytest.raises(ValueError, match="causal"):
    window.advance(
      clock[-1] + TICKS_NS,
      [ArrivedTarget(16, 0, clock[-1] + 2 * TICKS_NS, pose)],
      frame,
      False,
    )


def test_cubic_boundary_holds_and_no_preview_until_two_events():
  k = torch.arange(8, dtype=torch.float32)[None, :, None].expand(-1, -1, 16) * DT
  preview = StreamingReference()
  state = torch.zeros(1, 5, 33)
  age = torch.full((1, 8), -1.0)
  q = torch.full((1, 16), 0.01)
  v = torch.ones_like(q)
  age[0, -1] = 0
  assert not preview(age, k, state, q, v)[:, :, 32].any()
  age[0, -3:] = torch.tensor([2.0, 1.0, 0.0])
  result = preview(age, k, state, q, v)
  torch.testing.assert_close(result[:, :, :16], k[:, 2:])
  torch.testing.assert_close(result[:, :, 16:32], torch.ones_like(k[:, 2:]))
  assert result[:, :, 32].all()
  # No arrivals: consume one already issued point without extrapolation.
  held = preview(torch.full_like(age, -1.0), k, result[:, 1:], q + 1, v)
  torch.testing.assert_close(held[:, :-1], result[:, 1:])
  assert not held[:, -1, 32].any()
  spliced = preview(age, k, result[:, 1:], q + 1, v)
  torch.testing.assert_close(spliced[:, 0], result[:, 1])
  for u in (0.0, 1.0):
    h, w = hermite(q, q + 0.1, v, 2 * v, u, 0.015)
    torch.testing.assert_close(h, q + 0.1 * u)
    torch.testing.assert_close(w, v * (1 + u), atol=3.0e-6, rtol=1.0e-5)


def test_geometric_prior_improves_fk_and_has_finite_gradients():
  torch.manual_seed(8)
  geometry = WristGeometry().double()
  q = torch.randn(12, 16, dtype=torch.double) * 0.35
  q.requires_grad_(True)
  position, r = geometry(q)
  target = torch.cat(
    (position.detach() + 0.001, r.detach().transpose(-1, -2)[:, :, :2].flatten(-2)), 2
  )
  out = geometry.correct(q, target, -torch.ones(16) * 2, torch.ones(16) * 2)
  p, _ = geometry(out)
  assert (target[:, :, :3] - p).norm() < (target[:, :, :3] - position).norm()
  torch.testing.assert_close(out[:, :2], q[:, :2])
  p.norm().backward()
  assert q.grad is not None and torch.isfinite(q.grad).all()
  a = torch.randn(18, 6, 6, dtype=torch.double)
  a = a @ a.transpose(1, 2) + 0.001 * torch.eye(6)
  b = torch.randn(18, 6, 1, dtype=torch.double)
  torch.testing.assert_close(symmetric_layer(a, b), torch.linalg.solve(a, b))


def test_constrained_gradient_preserves_receipts_at_acceleration_saturation():
  step = ConstrainedStep()
  q = (step.lower + step.upper) / 2
  v = torch.zeros_like(q)
  a = torch.linspace(0, 140, 16, dtype=torch.double, requires_grad=True)
  next_q, next_v, applied, ok = step(q, v, a)
  assert ok.all()
  torch.testing.assert_close(applied, torch.minimum(a, step.amax))
  torch.testing.assert_close(next_q, q + next_v * 0.5 * DT)
  torch.testing.assert_close(next_v, DT * applied)
  next_v.sum().backward()
  assert a.grad is not None
  assert a.grad[-1] == 0 and a.grad[0] == DT


class Limited:
  def integrate(self, a, q, v, now, sequence):
    actual = np.clip(a, -1.0, 1.0)
    return ExecutionReceipt(
      sequence,
      q + DT * v + 0.5 * DT * DT * actual,
      v + DT * actual,
      np.zeros(16),
      actual,
      np.full(16, now + TICKS_NS),
    )


def test_host_uses_applied_receipt_and_clears_all_stream_state():
  x, pose = feedback()
  runner = TimedRunner(Limited(), lambda q: np.array([0, 1, 0, 1], np.float32), x)

  def event(i):
    return ArrivedTarget(i, i * TICKS_NS, i * TICKS_NS, pose)

  z = runner.observe(0, x, [event(0)])
  assert z.shape == (803,) and z[-165:].sum() == 0
  y = Output(
    *(np.ones(t, np.float32) for t in (16, 16, 4, (4, 16), (4, 16), (4, 16), 165, 16))
  )
  with pytest.raises(RuntimeError, match="Pending"):
    runner.observe(0, x, [])
  step = runner.apply(y._replace(acceleration=y.acceleration * 30))
  z = runner.observe(TICKS_NS, x, [event(1)])
  for i, a in enumerate(
    (step.receipt.position, step.receipt.velocity, step.receipt.acceleration)
  ):
    np.testing.assert_array_equal(z[306 + i * 16 : 322 + i * 16], a.astype(np.float32))
  assert z[338] == 1 and z[450] == 1 and z[-1] == 1
  runner.apply(y)
  runner.reset(x)
  z = runner.observe(0, x, [])
  assert not z[306:473].any() and z[481] and not z[-165:].any()
  with pytest.raises(FloatingPointError):
    runner.apply(y._replace(acceleration=np.full(16, np.nan)))


def test_static_single_policy_cpu_batch_and_recurrent_gradients():
  base = UnifiedPolicy(
    pose_mean=torch.zeros(18),
    pose_scale=torch.ones(18),
    q_mean=torch.zeros(16),
    q_scale=torch.ones(16),
    v_scale=torch.ones(16),
    a_scale=torch.ones(16),
    q_min=torch.full((16,), -3.0),
    q_max=torch.full((16,), 3.0),
    v_max=torch.full((16,), 6.0),
    width=32,
  )
  model = TimedPolicy(
    base, Config(response=1.0, direct_response=True, splice_only=True)
  )
  assert model.axis is not None
  with torch.no_grad():
    model.axis.coefficients.fill_(0.001)
  obs = torch.zeros(2, INPUT_DIM)
  obs[:, 158:160] = 1
  obs[:, 472] = 1
  obs[:, 482:506:3] = -1
  obs[:, 500] = 1
  obs[:, 503] = 0
  obs[:, 479:481] = DT
  obs[:, 140] = 0.5
  out = model(obs)
  assert out.ready.all()
  out.acceleration.square().mean().backward()
  for block in (model.delta, model.refinement, model.axis.net):
    gradients = [p.grad for p in block.parameters() if p.grad is not None]
    assert gradients and all(torch.isfinite(g).all() for g in gradients)
    assert sum(float(g.abs().sum()) for g in gradients) > 0
  with torch.inference_mode():
    check = BatchInference(model, 2, device="cpu")(obs.numpy())[0]
    for actual, expected in zip(check, out, strict=True):
      np.testing.assert_allclose(actual, expected[0].detach().numpy(), atol=2e-6)


def test_dagger_rejects_nonexecuted_prior_and_different_branch():
  n = 3
  w = dict(
    observation=np.zeros((n, 803), np.float32),
    decision_ns=np.arange(n) * TICKS_NS,
    sequence=np.arange(1, n + 1),
    teacher_time_ns=np.arange(n)[:, None] * TICKS_NS - 25_000_000,
    ik_admitted=np.ones(n, bool),
    teacher_admitted=np.ones(n, bool),
    ik_reseed=np.zeros(n, bool),
    teacher_status=np.ones((n, 16), int),
    tracking=np.ones((n, 16), bool),
    body_cmd=np.zeros((n, 16, 3)),
  )
  for name in (
    "teacher_q",
    "teacher_v",
    "teacher_previous_a",
    "teacher_a",
    "teacher_ik",
    "ik_q",
    "raw_acceleration",
    "applied_acceleration",
  ):
    w[name] = np.zeros((n, 16))
  w["teacher_ik"][0, 3] = 1.0
  w["teacher_ik"][1, 0] = 1.0
  w["teacher_status"][2, 4] = 2
  rows, ticks, summary = labels(w)
  assert list(ticks) == [0, 2] and summary["used_axes"] == 24
  assert not rows[0, -14:-7].any()
  w["teacher_previous_a"][1, 3] = 2.0
  with pytest.raises(AssertionError):
    labels(w)


def test_motion_residual_needs_complete_preview_and_respects_action_budgets():
  layer = MotionResidual()
  with torch.no_grad():
    layer.gain.fill_(1.0)
  velocity = torch.zeros(2, 4, 16)
  velocity[:, 3, :] = 10.0
  valid = torch.ones_like(velocity)
  valid[0, 2, :] = 0.0
  raw = torch.zeros(2, 16)
  raw[:, 0] = 29.5
  maximum = torch.full((16,), 30.0)
  actual = layer(raw, velocity, valid, maximum)
  torch.testing.assert_close(actual[0], raw[0])
  assert actual[1, 0] == 30.0
  assert (actual - raw).abs().max() == 1.5
  slow = layer(raw, velocity * 0.01, valid, maximum)
  slow.sum().backward()
  assert layer.gain.grad is not None and (layer.gain.grad > 0).all()


def test_policy_load_rejects_corrupted_graph_before_loading_native_libraries(tmp_path):
  (tmp_path / "selected.pt").write_bytes(b"ckpt")
  (tmp_path / "policy.onnx").write_bytes(b"truncated")
  dump(
    tmp_path / "SHA256.json",
    {"selected.pt": sha(tmp_path / "selected.pt"), "policy.onnx": "old"},
  )
  with pytest.raises(ValueError, match="digest mismatch"):
    with open_policy(tmp_path, feedback()[0]):
      pytest.fail("Should never reach execution")
