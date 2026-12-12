"""Regression tests for the opt-in, simulation-only raw Student history."""

from pathlib import Path

import numpy as np
import pytest
import torch

from mjlab.tasks.mz2603_distillation.detachment import DetachmentRule
from mjlab.tasks.mz2603_distillation.native import ExecutionReceipt
from mjlab.tasks.mz2603_distillation.unified.corrected_training import (
  fixed_observation_forward,
)
from mjlab.tasks.mz2603_distillation.unified.ik_constraints import ExecutionMechanism
from mjlab.tasks.mz2603_distillation.unified.joint import joint_chunk
from mjlab.tasks.mz2603_distillation.unified.model import PolicyOutput
from mjlab.tasks.mz2603_distillation.unified.observation import (
  OBS_DIM,
  SLICES,
  TICKS_NS,
  N,
)
from mjlab.tasks.mz2603_distillation.unified.runtime import (
  BODY_AXES,
  FEEDBACK_SIZE,
  ArrivedTarget,
  StudentRunner,
  step_students,
)
from mjlab.tasks.mz2603_distillation.unified.student_history import CausalHistory

PROFILES = Path(__file__).resolve().parents[1] / "configs/mz2603_no_ik_gate.yaml"


def rule(mode="R3-NoIKGate"):
  mechanism = ExecutionMechanism.load(PROFILES, mode)
  assert mechanism.stopping_constraints
  return mechanism.event_rule(DetachmentRule.from_config())


class Probe(torch.nn.Module):
  def __init__(self):
    super().__init__()
    bounds = DetachmentRule.from_config()
    self.q_min = torch.tensor(bounds.lower, dtype=torch.float32)
    self.q_max = torch.tensor(bounds.upper, dtype=torch.float32)
    self.v_max = torch.full((N,), 4.0)
    self.target = torch.nn.Parameter(torch.zeros(N))
    self.fail = False

  def predict_ik(self, obs):
    # The Markov input makes the temporal gradient directly observable.
    raw = self.target[None] + obs[:, SLICES["ik_q"]][:, -N:] * 0.5
    return raw, obs.new_zeros((len(obs), 4))

  def from_ik(self, obs, ik, elbow, *, admitted):
    current = torch.where(admitted[:, None], ik, obs[:, SLICES["ik_q"]][:, -N:])
    ref = current[:, None].expand(-1, 4, -1)
    logits = torch.full_like(ref, torch.nan) if self.fail else ref
    return PolicyOutput(current, ik, elbow, ref, ref, logits)


class Sink:
  def integrate(self, a, q, v, now, *, sequence):
    assert np.isfinite(a).all()
    return ExecutionReceipt(
      sequence, q, v, np.zeros_like(q), a, np.full(N, now + TICKS_NS)
    )


def world():
  feedback = np.zeros(FEEDBACK_SIZE)
  pose = feedback[2 * BODY_AXES :].reshape(3, 7)
  pose[:, 6] = 1
  policy = Probe()
  host = StudentRunner(
    policy,
    Sink(),
    lambda _: np.array([0, 1, 0, 1], np.float32),
    feedback,
    projection=rule(),
  )
  return host, feedback, pose


@torch.no_grad()
def test_raw_history_survives_long_rejections_then_true_gap_and_bad_output():
  host, state, pose = world()
  for i in range(40):
    now = i * TICKS_NS
    host.policy.target[1] = -0.0002 if i == 0 else -0.3
    last = host.history.q[0, -1, 1].item()
    step = step_students([host], now, [state], [[ArrivedTarget(i, now, now, pose)]])[0]
    assert not step.frame.reseed and step.mode == "tracking"
    assert step.used_ik is not None and step.projected_ik is None
    assert step.used_ik[1] == step.raw[1][1] == step.raw[0][1] == step.raw[3][0, 1]
    assert step.used_ik[1] == host.history.q[0, -1, 1] < 0
    assert not host.history.elbow.any() and not host.history.initializing.any()
    assert host.history.valid[0, -1]
    assert host.history.waist_v[0, 1].item() == pytest.approx(
      (step.used_ik[1] - last) / 0.005 if i else 0
    )
  for i in range(40, 71):
    step = step_students([host], i * TICKS_NS, [state], [[]])[0]
    assert not step.ik_admitted
  assert step.frame.reseed and host.history.initializing.all()
  host.policy.fail = True
  now = 71 * TICKS_NS
  failed = step_students([host], now, [state], [[ArrivedTarget(71, now, now, pose)]])[0]
  assert failed.nonfinite_output and failed.mode == "hold" and not failed.ik_admitted
  assert (
    host.history.initializing.all() and np.isfinite(failed.receipt.acceleration).all()
  )


def test_fixed_observation_and_bc_keep_direct_and_temporal_gradients():
  policy = Probe()
  with torch.no_grad():
    policy.target[1] = -0.3
  obs = torch.zeros((1, OBS_DIM))
  obs[:, 158:160] = 1
  obs[:, 479:481] = 0.005
  for mode, norm in (("R2-0.5mrad", 0), ("R3-NoIKGate", 1)):
    out, _ = fixed_observation_forward(policy, obs, rule(mode))
    derivative = torch.autograd.grad(out.acceleration[0, 1], policy.target)[0]
    assert derivative[1].item() == norm
  n = 6
  clock = torch.arange(n)[None] * TICKS_NS
  active = torch.ones((1, n), dtype=torch.bool)
  batch = {
    "observation": obs[:, None].expand(-1, n, -1),
    "now_ns": clock,
    "source_ns": clock,
    "target_arrival_ns": clock,
    "active": active,
    "event_present": active,
    "reseed": ~active,
    "forced_hold": ~active,
    "feedback_fresh": active,
    "measured_elbow": torch.zeros(1, n, 4),
  }
  history = CausalHistory.reset(torch.zeros(1, N), torch.zeros(1, 4))
  output, history, _, accepted, tracking, _ = joint_chunk(
    policy, batch, history, projection=rule(), kinematic_bptt=4
  )
  assert accepted.all() and tracking.all()
  assert torch.equal(output.acceleration, output.ik_position)
  assert torch.equal(history.state.q[:, -1], output.ik_position[:, -1])
  for tick, slope in ((3, 1.875), (4, 1), (5, 1.5)):
    gradient = torch.autograd.grad(
      output.acceleration[0, tick, 1], policy.target, retain_graph=True
    )[0]
    assert gradient[1].item() == slope


def test_finite_invalid_history_never_becomes_a_teacher_label_by_itself():
  from types import SimpleNamespace

  from mjlab.tasks.mz2603_distillation.unified.corrected_capture import (
    branch_compatibility,
  )

  obs = np.zeros(OBS_DIM)
  obs[479] = 0.005
  obs[451] = -0.03
  obs[SLICES["elbow"]] = [0, 1, 0, 1]
  label = {
    "teacher_ik_mask": np.ones(N, bool),
    "teacher_elbow_mask": np.ones(4, bool),
    "teacher_ik_q": np.zeros(N),
    "teacher_ik_elbow": obs[SLICES["elbow"]].copy(),
  }

  def status():
    return branch_compatibility(
      obs,
      label,
      np.zeros(N),
      np.ones(N),
      np.ones(N),
      SimpleNamespace(elbow_cosine_min=0.5),
      SimpleNamespace(clearance=lambda q: 0.1),
    )

  assert status() == "compatible"
  label["teacher_ik_q"][1] = -0.01
  assert status() == "position_ik"
  label["teacher_ik_q"][1] = 0.30
  assert status() == "continuous_ik"
  label["teacher_ik_q"][1] = 0.01
  label["teacher_ik_elbow"] *= -1
  assert status() == "elbow_branch"


def test_static_host_requires_constrained_executor_and_uses_raw_history():
  from mjlab.tasks.mz2603_distillation.unified.export import host_profile
  from mjlab.tasks.mz2603_distillation.unified.static_runtime import StaticStudentRunner

  host, state, pose = world()
  profile = host_profile(host.policy) | {
    "execution_mechanism": "R3-NoIKGate",
    "simulation_only": True,
    "stopping_constraints": True,
  }

  def infer(observation):
    values = np.full((1, N), -0.04, dtype=np.float32)
    refs = np.broadcast_to(values[:, None], (1, 4, N))
    return values, values, np.zeros((1, 4)), refs, refs, refs

  with pytest.raises(ValueError, match="constrained"):
    StaticStudentRunner(infer, profile, Sink(), host.measured_elbow, state)

  class ConstrainedSink(Sink):
    last_constraint_flags = np.zeros(N)

  runtime = StaticStudentRunner(
    infer, profile, ConstrainedSink(), host.measured_elbow, state
  )
  first = runtime.step(0, state, [ArrivedTarget(0, 0, 0, pose)])
  second = runtime.step(TICKS_NS, state, [])
  assert first.mode == "tracking" and not second.ik_admitted
  assert second.observation is not None
  assert second.observation[SLICES["ik_q"]][-1] == pytest.approx(-0.04)
