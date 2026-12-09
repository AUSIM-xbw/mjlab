"""Causal input and independent receipt regression tests for the 200 Hz host."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from mjlab.tasks.mz2603_distillation.native import ExecutionReceipt
from mjlab.tasks.mz2603_distillation.unified.export import CONTRACT, OUTPUT_SHAPES
from mjlab.tasks.mz2603_distillation.unified.observation import (
  DT,
  JOINT_NAMES,
  SLICES,
  TICKS_NS,
  N,
)
from mjlab.tasks.mz2603_distillation.unified.oracle_diagnostic import admitted_ik
from mjlab.tasks.mz2603_distillation.unified.runtime import (
  BODY_AXES,
  ArrivedTarget,
  ObservationHistory,
  StudentRunner,
  candidate_admissible,
)
from mjlab.tasks.mz2603_distillation.unified.static_runtime import StaticStudentRunner


def measured():
  feedback = np.zeros(2 * BODY_AXES + 21)
  fk = feedback[2 * BODY_AXES :].reshape(3, 7)
  fk[:, 6] = 1
  fk[:2, 0] = [0.4, -0.4]
  return feedback, fk.copy()


def event(i, source, receive, pose):
  return ArrivedTarget(i, source * TICKS_NS, receive * TICKS_NS, pose)


def test_native_ik_substitution_keeps_unmatched_student_values():
  current_q = np.arange(N, dtype=np.float32)
  current_elbow = np.array([0.1, 0.9, 0.3, 0.7], dtype=np.float32)
  event = SimpleNamespace(
    index=11, stamp_ns=5_000_000, raw_valid=np.array([True, False])
  )
  frame = SimpleNamespace(event=event)
  proposal = SimpleNamespace(
    event_id=11,
    stamp_ns=event.stamp_ns,
    admitted=True,
    result=1,
    position=np.full(N, 20.0, dtype=np.float32),
    elbow_angle=np.array([0.0, 0.0], dtype=np.float32),
  )
  proposal.position[3] = np.nan
  fallback = (current_q, current_elbow)
  q, elbow, matched = admitted_ik(
    frame, SimpleNamespace(ik_events=[proposal]), None, fallback=fallback
  )
  assert matched
  expected = current_q.copy()
  expected[[0, 1, 2, 4, 5, 6, 7, 8]] = 20
  np.testing.assert_array_equal(q, expected)
  np.testing.assert_array_equal(elbow, [0.0, 1.0, *current_elbow[2:]])
  np.testing.assert_array_equal(current_q, np.arange(N, dtype=np.float32))

  old_event = SimpleNamespace(ik_events=[SimpleNamespace(event_id=10)])
  q, elbow, matched = admitted_ik(frame, old_event, None, fallback=fallback)
  assert not matched
  np.testing.assert_array_equal(q, current_q)
  np.testing.assert_array_equal(elbow, current_elbow)


def test_latest_admissible_packet_uses_one_slot_and_original_bits():
  feedback, hands = measured()
  host = ObservationHistory(feedback)
  startup = host.advance(0, feedback, [])
  assert not startup.targets[:, -2:].any()
  assert startup.state_q.shape == (4, 16)
  first, second = hands.copy(), hands.copy()
  first[0, 0] += 0.02
  second[0, 0] += 0.03
  out = host.advance(
    TICKS_NS, feedback, [event(0, 0, 1, first), event(1, 1, 1, second)]
  )
  assert out.event.index == 1 and out.coalesced == 1
  assert out.targets[-1, 0] == pytest.approx(second[0, 0])
  assert out.targets[-1, -2:].all() and not out.targets[:-1, -2:].any()
  no_event = host.advance(2 * TICKS_NS, feedback, [])
  assert not no_event.targets[-1, -2:].any()
  np.testing.assert_array_equal(no_event.targets[-1, :18], out.targets[-1, :18])
  duplicate = host.advance(3 * TICKS_NS, feedback, [event(2, 1, 3, hands)])
  assert duplicate.event is None and duplicate.guard_reason == "old_or_duplicate_source"


def test_missing_hands_hold_anchors_and_reject_target_jumps():
  feedback, hands = measured()
  host = ObservationHistory(feedback)
  first = hands.copy()
  first[1] = np.nan
  frame = host.advance(0, feedback, [event(0, 0, 0, first)])
  assert frame.targets[-1, -2:].tolist() == [1, 0]
  assert frame.targets[-1, 9] == pytest.approx(hands[1, 0])
  jumped = hands.copy()
  jumped[0, 0] += 0.5
  out = host.advance(TICKS_NS, feedback, [event(1, 1, 1, jumped)])
  assert out.event is None and out.guard_reason == "target_jump"
  out = host.advance(2 * TICKS_NS, feedback, [event(2, 2, 2, hands * np.nan)])
  assert out.event is None and out.guard_reason == "all_hands_missing"
  assert np.isfinite(out.targets).all() and not out.targets[-1, -2:].any()


def test_dropout_and_stale_feedback_reseed_without_advancing_stale_history():
  feedback, hands = measured()
  host = ObservationHistory(feedback)
  host.advance(0, feedback, [event(0, 0, 0, hands)])
  for i in range(1, 22):
    frame = host.advance(i * TICKS_NS, feedback, [], feedback_stamp_ns=0)
  assert not frame.feedback_fresh
  rejected = host.advance(
    22 * TICKS_NS, feedback, [event(1, 22, 22, hands)], feedback_stamp_ns=0
  )
  assert rejected.guard_reason == "stale_feedback" and rejected.event is None
  recovered = host.advance(23 * TICKS_NS, feedback, [event(2, 23, 23, hands)])
  assert recovered.reseed and recovered.event.index == 2
  for i in range(24, 55):
    frame = host.advance(i * TICKS_NS, feedback, [])
  assert frame.reseed and not frame.targets[:, -2:].any()
  with pytest.raises(ValueError, match="arrived"):
    host.advance(55 * TICKS_NS, feedback, [event(3, 55, 56, hands)])


def test_candidate_guard_accepts_only_finite_continuous_in_bounds_candidates():
  q = torch.zeros(3, 16)
  q[1, 0] = 0.2
  q[2, 0] = torch.nan
  elbows = torch.tensor([[0, 1, 0, 1]]).expand(3, -1).float()
  allowed = candidate_admissible(
    q,
    elbows,
    torch.zeros_like(q),
    torch.full((16,), -1.0),
    torch.ones(16),
    torch.full((16,), 8.0),
    torch.full((3,), 0.005),
    initializing=torch.zeros(3, dtype=torch.bool),
  )
  assert allowed.tolist() == [True, False, False]


def test_empty_slot_keeps_previous_accepted_interval_separate():
  feedback, hands = measured()
  runner = StudentRunner(
    None, None, lambda _: np.array([0, 1, 0, 1], np.float32), feedback
  )
  for tick in range(5):
    events = [event(tick, tick, tick, hands)] if tick in (0, 4) else []
    frame, _, dt = runner.prepare(tick * TICKS_NS, feedback, events)
    accepted = frame.event is not None
    runner.history = runner.history.advance(
      runner.history.q[:, -1],
      runner.history.elbow,
      torch.tensor([accepted]),
      torch.tensor([[dt]]),
    )
    if accepted:
      runner.last_accepted_stamp = frame.event.stamp_ns
      runner.last_accepted_arrival = frame.event.available_ns
  assert dt == pytest.approx(0.020)
  frame, obs, dt = runner.prepare(5 * TICKS_NS, feedback, [])
  assert frame.event is None and dt == DT
  assert obs[0, SLICES["ik_dt"]].tolist() == pytest.approx([DT, 0.020])


def test_static_graph_uses_the_host_guard_and_actual_receipt():
  class Executor:
    def integrate(self, action, q, v, now, *, sequence):
      applied = np.clip(action, -2.0, 2.0)
      return ExecutionReceipt(
        sequence,
        q + DT * v + 0.5 * DT**2 * applied,
        v + DT * applied,
        np.zeros(N),
        applied,
        np.full(N, now + TICKS_NS),
      )

  observation_rows = []

  def infer(observation):
    observation_rows.append(observation.copy())
    output = [np.zeros(shape, dtype=np.float32) for shape in OUTPUT_SHAPES]
    output[2][0] = [0, 1, 0, 1]
    tick = len(observation_rows) - 1
    output[0].fill(5.0 if tick < 2 else 0.25)
    if tick == 1:
      output[1][0, 0] = 2.0
    if tick == 3:
      output[0][0, 0] = np.nan
    return output

  profile = {
    "policy_contract": CONTRACT,
    "joint_names": JOINT_NAMES,
    "control_period_ns": TICKS_NS,
    "ik_bounds": {"q_min": [-1.0] * N, "q_max": [1.0] * N, "v_max": [4.0] * N},
  }
  feedback, hands = measured()
  runner = StaticStudentRunner(
    infer, profile, Executor(), lambda _: np.array([0, 1, 0, 1], np.float32), feedback
  )
  results = [
    runner.step(i * TICKS_NS, feedback, [] if i == 2 else [event(i, i, i, hands)])
    for i in range(4)
  ]
  assert [step.ik_admitted for step in results] == [True, False, False, False]
  assert [step.mode for step in results] == [
    "tracking",
    "braking",
    "tracking",
    "braking",
  ]
  assert runner.last_accepted_stamp == 0
  assert len(observation_rows) == 4
  assert all(obs.shape == (1, 482) for obs in observation_rows)
  np.testing.assert_array_equal(results[1].raw[0], np.full(N, 5.0))
  np.testing.assert_array_equal(
    results[1].selected_acceleration, -results[0].receipt.velocity / DT
  )
  np.testing.assert_array_equal(
    observation_rows[1][0, SLICES["previous_a"]], np.full(N, 2.0)
  )
  np.testing.assert_array_equal(runner.history.q, np.zeros((1, 7, N)))
