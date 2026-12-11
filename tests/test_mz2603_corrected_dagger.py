"""Regressions for projected IK, bounded native receipts, and source gradients."""

import hashlib
import os
import signal
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import mz2603_train_corrected_d6 as d6
import numpy as np
import pytest
import torch
from mz2603_prepare_corpus import write_json
from mz2603_train_corrected_d6 import atomic_checkpoint
from mz2603_train_joint_dagger import record_history, restore_history, retain_log_prefix

from mjlab.tasks.mz2603_distillation.detachment import DetachmentRule
from mjlab.tasks.mz2603_distillation.executor_native import NativeAccelerationExecutor
from mjlab.tasks.mz2603_distillation.native import ExecutionReceipt
from mjlab.tasks.mz2603_distillation.unified.corrected_training import (
  ik_limit_loss,
  protect,
)
from mjlab.tasks.mz2603_distillation.unified.ik_constraints import (
  ExecutionMechanism,
  IKDecision,
  IKProjectionGuard,
)
from mjlab.tasks.mz2603_distillation.unified.model import PolicyOutput
from mjlab.tasks.mz2603_distillation.unified.observation import SLICES, TICKS_NS, N
from mjlab.tasks.mz2603_distillation.unified.runtime import (
  BODY_AXES,
  FEEDBACK_SIZE,
  ArrivedTarget,
  StudentRunner,
  step_students,
)
from mjlab.tasks.mz2603_distillation.unified.student_history import CausalHistory

REPO = Path(__file__).resolve().parents[1]
PROFILES = REPO / "configs/mz2603_unified_constraints.yaml"
CONTROLLER = REPO / "configs/mz2603_teacher_20261208/controller.yaml"
URDF = REPO / (
  "src/mjlab/asset_zoo/robots/mz2603/xmls/"
  "source_8bb48fbbefb0152869187336a8f2e1db63cf2fff0c07d82d5267b6a88de9e80f.urdf"
)


class ProbePolicy(torch.nn.Module):
  def __init__(self, bounds, target):
    super().__init__()
    self.q_min = torch.as_tensor(bounds.lower, dtype=torch.float32)
    self.q_max = torch.as_tensor(bounds.upper, dtype=torch.float32)
    self.v_max = torch.full((N,), 4.0)
    self.q = torch.nn.Parameter(target)
    self.ik_for_reference = None
    self.history_seen = None

  def predict_ik(self, obs):
    self.history_seen = obs[:, SLICES["ik_q"]][:, -N:].clone()
    return self.q[None].expand(len(obs), -1), obs.new_tensor([[0, 1, 0, 1]]).expand(
      len(obs), -1
    )

  def from_ik(self, obs, q, elbow, *, admitted):
    previous = obs[:, SLICES["ik_q"]][:, -N:]
    self.ik_for_reference = torch.where(admitted[:, None], q, previous)
    r = self.ik_for_reference[:, None].expand(-1, 4, -1)
    return PolicyOutput(self.ik_for_reference, q, elbow, r, r * 0, r * 0)


def guard_and_bounds():
  bounds = DetachmentRule.from_config()
  profile = ExecutionMechanism.load(PROFILES, "R2-3mrad")
  assert profile.projection is not None
  return IKProjectionGuard(profile.projection, bounds), bounds


def test_small_projection_feeds_reference_control_and_next_history():
  guard, bounds = guard_and_bounds()
  feedback = np.zeros(FEEDBACK_SIZE, dtype=np.float64)
  hand_pose = feedback[2 * BODY_AXES :].reshape(3, 7)
  hand_pose[:, 6] = 1
  hand_pose[:2, 0] = 0.38
  q = torch.zeros(N)
  q[1] = -0.002
  policy = ProbePolicy(bounds, q)

  class Executor:
    def integrate(self, a, q, v, now, *, sequence):
      return ExecutionReceipt(
        sequence, q, v, np.zeros_like(q), a, np.full(N, now + TICKS_NS)
      )

  with torch.inference_mode():
    runner = StudentRunner(
      policy,
      Executor(),
      lambda _: np.array([0, 1, 0, 1], np.float32),
      feedback,
      projection=guard,
    )
    first = step_students(
      [runner], 0, [feedback], [[ArrivedTarget(0, 0, 0, hand_pose)]]
    )[0]
    assert first.ik_admitted and first.projection_decision == IKDecision.PROJECTED
    assert first.raw[1][1] == pytest.approx(-0.002)
    assert first.projected_ik[1] == first.used_ik[1] == 0
    assert first.raw[0][1] == first.raw[3][0, 1] == 0
    assert runner.history.q[0, -1, 1] == 0
    step_students([runner], TICKS_NS, [feedback], [[]])
    assert policy.history_seen is not None
    assert policy.history_seen[0, 1] == 0


def test_projection_keeps_safety_checks():
  guard, bounds = guard_and_bounds()
  low = torch.as_tensor(bounds.lower, dtype=torch.float32)
  high = torch.as_tensor(bounds.upper, dtype=torch.float32)
  home = (low + high) / 2
  raw = home.repeat(5, 1)
  raw[:, 1] = torch.tensor([-0.002, -0.006, -0.001, -0.001, float("nan")])
  elbow = raw.new_tensor([[0, 1, 0, 1]]).repeat(5, 1)
  prev = raw.nan_to_num().clone()
  prev[2, 1] = 0.5
  elbow[3, :2] = 0
  result = guard.assess(
    raw,
    elbow,
    prev,
    low,
    high,
    torch.ones(N) * 6,
    torch.ones(5) * 0.005,
    initializing=torch.zeros(5, dtype=torch.bool),
    incoming=torch.ones(5, dtype=torch.bool),
  )
  assert result.reason.tolist() == [
    IKDecision.PROJECTED,
    IKDecision.OUTSIDE_REPAIR,
    IKDecision.CONTINUITY_OR_ELBOW,
    IKDecision.CONTINUITY_OR_ELBOW,
    IKDecision.OUTSIDE_REPAIR,
  ]
  guard.geometry.correction = lambda *_: (0.0, 0.0, -0.002)
  result = guard.assess(
    raw[:1],
    elbow[:1],
    prev[:1],
    low,
    high,
    torch.ones(N) * 6,
    torch.ones(1) * 0.005,
    initializing=torch.zeros(1, dtype=torch.bool),
    incoming=torch.ones(1, dtype=torch.bool),
  )
  assert result.reason.item() == IKDecision.COLLISION


def test_limit_gradient_and_per_module_zero_baseline_protection():
  raw = torch.nn.Parameter(torch.tensor([[-0.04, -0.05, 0.2]]))
  ref, control = (torch.nn.Parameter(torch.tensor(1.0)) for _ in range(2))
  bc_loss = raw[0, 2] + control
  dagger = 20 * raw[0, 2] + 40 * ref - 30 * control
  limit, count = ik_limit_loss(
    raw,
    torch.zeros(3),
    torch.ones(3),
    torch.tensor([[True, False, True]]),
    0.03,
  )
  result = protect(
    bc_loss,
    dagger,
    limit,
    {"kinematic": (raw,), "reference": (ref,), "control": (control,)},
    {
      "bc_gradient_zero_floor": 1e-12,
      "dagger_module_gradient_cap": 0.5,
      "ik_limit_weight": 0.01,
    },
    assign=True,
  )
  assert int(count) == 2
  assert ref.grad is not None and raw.grad is not None and control.grad is not None
  assert ref.grad.item() == 0 and result["reference"]["dagger_scale"] == 0
  assert raw.grad[0].tolist() == pytest.approx([-0.8888889, 0, 1.5])
  assert control.grad.item() == pytest.approx(0.5)
  assert result["control"]["bc_dagger_cosine"] == -1


def test_native_position_stop_recovery_and_feedforward():
  native = os.environ.get("MZ2603_CORRECTED_NATIVE_TEST")
  if native is None:
    pytest.skip("Set MZ2603_CORRECTED_NATIVE_TEST to the rebuilt executor")
  assert native is not None
  bounds = DetachmentRule.from_config()
  with (
    NativeAccelerationExecutor(Path(native), CONTROLLER, URDF) as legacy,
    NativeAccelerationExecutor(
      Path(native),
      CONTROLLER,
      URDF,
      effective_limits=np.column_stack((bounds.lower, bounds.upper)),
    ) as constrained,
  ):
    q, v, req = (bounds.lower + bounds.upper) / 2, np.zeros(N), np.zeros(N)
    q[1], req[1] = bounds.upper[1] - 0.001, 30
    for step in range(25):
      now = step * TICKS_NS
      preview = constrained.preview(req, q, v, now)
      applied = constrained.integrate(req, q, v, now, sequence=step + 1)
      again = legacy.integrate(preview.acceleration, q, v, now, sequence=step + 1)
      assert applied.position[1] <= bounds.upper[1] + 1.1e-10
      np.testing.assert_array_equal(preview.position, applied.position)
      np.testing.assert_array_equal(preview.velocity, applied.velocity)
      np.testing.assert_array_equal(preview.acceleration, applied.acceleration)
      np.testing.assert_array_equal(again.effort, applied.effort)
      q, v = applied.position, applied.velocity
    q[1], v[1], req[1] = -0.002, 0, 0
    for step in range(3):
      a = constrained.integrate(req, q, v, step * TICKS_NS, sequence=step + 1)
      assert constrained.last_constraint_flags is not None
      assert constrained.last_constraint_flags[1] == 2
      assert a.position[1] > q[1]
      assert a.position[1] == pytest.approx(
        q[1] + 0.005 * v[1] + 0.0000125 * a.acceleration[1]
      )
      q, v = a.position, a.velocity
    assert q[1] >= bounds.lower[1]
    q[1], v[1] = -0.04, 0
    with pytest.raises(RuntimeError, match="recoverable_envelope"):
      constrained.integrate(req, q, v, 0, sequence=1)


def test_d6_checkpoint_resume_roundtrip_on_isolated_model(tmp_path):
  policy = torch.nn.Linear(2, 1)
  optimizer = torch.optim.AdamW(policy.parameters(), lr=3e-6)
  features, expected = torch.tensor([[1.0, -2.0]]), torch.tensor([[0.5]])
  history = CausalHistory.reset(torch.zeros((1, N)), torch.tensor([[0, 1, 0, 1.0]]))
  metrics = tmp_path / "training_metrics.jsonl"
  first = b'{"update":1}\n'
  metrics.write_bytes(first)

  def update(model, opt):
    opt.zero_grad(set_to_none=True)
    (model(features) - expected).square().sum().backward()
    opt.step()

  update(policy, optimizer)
  pointer = atomic_checkpoint(
    tmp_path,
    {
      "step": 1,
      "policy_state_dict": policy.state_dict(),
      "optimizer_state_dict": optimizer.state_dict(),
      "causal_history": record_history(history),
      "normalization": {"q_scale": torch.ones(N)},
    },
    "interrupted",
  )
  assert (tmp_path / "latest.json").is_file()
  restart = torch.load(
    tmp_path / pointer["path"], map_location="cpu", weights_only=True
  )
  assert restart["optimizer_state_dict"]["state"]
  restored = torch.nn.Linear(2, 1)
  restored.load_state_dict(restart["policy_state_dict"])
  restored_opt = torch.optim.AdamW(restored.parameters(), lr=3e-6)
  restored_opt.load_state_dict(restart["optimizer_state_dict"])
  got_history = restore_history(restart["causal_history"], "cpu")
  torch.testing.assert_close(got_history.state.q, history.state.q, rtol=0, atol=0)
  torch.testing.assert_close(restart["normalization"]["q_scale"], torch.ones(N))
  update(restored, restored_opt)
  update(policy, optimizer)
  for actual, uninterrupted in zip(
    restored.parameters(), policy.parameters(), strict=True
  ):
    torch.testing.assert_close(actual, uninterrupted, rtol=0, atol=0)
  tail = b'{"update":2}\n'
  metrics.write_bytes(first + tail)
  retain_log_prefix(
    metrics, len(first), hashlib.sha256(first).hexdigest(), tmp_path, "audit"
  )
  assert metrics.read_bytes() == first
  assert (tmp_path / "interrupted-audit.jsonl").read_bytes() == tail


@pytest.mark.parametrize("controlled_checkpoint", [False, True])
def test_manual_driver_restores_committed_milestones(
  tmp_path,
  monkeypatch,
  controlled_checkpoint,
):
  learning_rates = {"kinematic": 3e-6, "reference": 9e-6, "control": 3e-6}
  settings = {
    "updates": 4,
    "checkpoint_period": 2,
    "gradient_clip": 1.0,
    "learning_rates": learning_rates,
    "ik_limit_weight": 0.05,
    "ik_limit_scale_rad": 0.030,
    "base_weights": {},
    "dagger_module_gradient_cap": 0.5,
    "bc_gradient_zero_floor": 1e-12,
    "weight_decay": 0.0001,
  }
  recipe = {"settings": settings}
  recipe_file = tmp_path / "recipe.json"
  write_json(recipe_file, recipe)
  write_json(
    tmp_path / "PLANNED_EXPOSURE.json",
    {
      "planned_bc_presentation": 76,
      "planned_dagger_presentation": 4,
    },
  )
  history = CausalHistory.reset(torch.zeros((1, N)), torch.tensor([[0, 1, 0, 1.0]]))
  monkeypatch.setattr(d6, "MeasuredArmAngles", lambda *_: nullcontext(None))

  def instance(*, pause=False):
    policy = torch.nn.ParameterDict(
      {
        name: torch.nn.Parameter(torch.tensor(float(i + 1)))
        for i, name in enumerate(learning_rates)
      }
    )
    modules = {name: (policy[name],) for name in learning_rates}

    def forward(step, store, previous):
      output = torch.stack(tuple(policy.values()))
      if pause and step == 2:
        handler = signal.getsignal(signal.SIGINT)
        assert callable(handler)
        handler(signal.SIGINT, None)
      generated = (
        (output - 0.25 * step).square().sum(),
        (2 * output + step).square().sum(),
        policy["kinematic"].square(),
      )
      return generated, {"bc_samples": 19, "dagger_samples": 1}, previous or history

    return SimpleNamespace(
      root=tmp_path,
      recipe=recipe,
      settings=settings,
      checkpoint=recipe_file,
      policy=policy,
      modules=modules,
      trainable=tuple(policy.values()),
      forward=forward,
      sampling=lambda step: {"toy": step},
      angle_path=tmp_path,
      records=[],
      draw={
        key: np.arange(4)
        for key in (
          "bc_index",
          "dagger_rows",
          "dagger_recording_id",
          "dagger_tick",
          "dagger_offsets",
        )
      },
    )

  complete, pending = tmp_path / "uninterrupted", tmp_path / "resumed"
  complete.mkdir()
  pending.mkdir()
  original = instance()
  interrupted = instance(pause=not controlled_checkpoint)
  restored = instance()

  def run(study, out, resume=False, through=None):
    d6.execute(
      SimpleNamespace(
        out=out, recipe=recipe_file, resume=resume, device="cpu", through=through
      ),
      study,
    )

  run(original, complete)
  run(interrupted, pending, through=2 if controlled_checkpoint else None)
  assert not (pending / "result.json").exists()
  if controlled_checkpoint:
    pointer = d6.read(pending / "latest.json")
    assert pointer["step"] == 2
    assert pointer["path"] == "step-000002.pt"
  run(restored, pending, resume=True)
  result = d6.read(pending / "result.json")
  assert [item["step"] for item in result["checkpoints"]] == [2, 4]
  assert len((pending / "training_metrics.jsonl").read_text().splitlines()) == 4
  for key, expected in original.policy.state_dict().items():
    torch.testing.assert_close(
      restored.policy.state_dict()[key], expected, rtol=0, atol=0
    )
