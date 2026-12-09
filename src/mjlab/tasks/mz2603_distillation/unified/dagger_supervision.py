"""Audit exact same-state DAgger supervision and pair equal-budget samples."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..native import Status
from .labels import TEACHER_PLAYBACK_NS, reference_labels
from .observation import DT, OBS_DIM, SLICES, TICKS_NS, N, history_from_observation
from .runtime import AXES, BODY_AXES, FEEDBACK_SIZE, candidate_admissible

COUNTERFACTUAL_CONTRACT = "unified_dagger_same_visited_v1"


def archive(path: Path):
  with np.load(path, allow_pickle=False) as data:
    return dict(data)


def verify_trajectory_clocks(student, expert):
  """Verify that both observers joined the same physically executed receipts."""
  obs = student["observation_482"]
  n = len(obs)
  clock = np.arange(n, dtype=np.int64) * TICKS_NS
  sequence = np.arange(1, n + 1, dtype=np.int64)
  if (
    n == 0
    or obs.shape != (n, OBS_DIM)
    or obs.dtype != np.float32
    or not np.isfinite(obs).all()
    or not np.array_equal(student["body_state_ns"], np.arange(n + 1) * TICKS_NS)
    or student["body_state"].shape != (n + 1, FEEDBACK_SIZE)
    or student["body_cmd"].shape != (n, N, 3)
    or student["applied_acceleration"].shape != (n, N)
    or student["shadow_receipt_committed"].shape != (n,)
    or not student["shadow_receipt_committed"].all()
    or not all(
      np.array_equal(data["decision_ns"], clock)
      and np.array_equal(data["execution_sequence"], sequence)
      for data in (student, expert)
    )
  ):
    raise ValueError(
      "Student observations and Teacher labels need one complete 5 ms join"
    )
  for data in (student, expert):
    if not all(
      np.array_equal(data[k], student[k])
      for k in (
        "source_sha256",
        "input_sha256",
        "target_origin_ns",
        "split",
        "joint_names",
      )
    ):
      raise ValueError("Student and Teacher metadata disagree on their visited episode")
  for key in ("genuinely_executed_teacher", "eligible_for_teacher_nominal_rollout"):
    if expert[key].shape != (n,) or expert[key].any():
      raise ValueError(
        "These labels cannot claim consecutive executed Teacher rollout status"
      )
  end = student["command_endpoint_ns"]
  required = {
    "student_end": clock + TICKS_NS,
    "teacher_integration_start_ns": clock - TEACHER_PLAYBACK_NS,
    "teacher_reference_endpoint_ns": clock + TICKS_NS - TEACHER_PLAYBACK_NS,
    "teacher_feedback_stamp_ns": clock,
  }
  for key, times in required.items():
    actual = end if key == "student_end" else expert[key]
    if not np.array_equal(actual, np.broadcast_to(times[:, None], (n, N))):
      raise ValueError(f"Mismatched decision clock in {key}")
  state = student["body_state"]
  q = state[:-1, AXES]
  v = state[:-1, BODY_AXES + AXES]
  if not (
    np.isfinite(state).all()
    and np.array_equal(obs[:, SLICES["state_q"]][:, -N:], q)
    and np.array_equal(obs[:, SLICES["state_v"]][:, -N:], v)
  ):
    raise ValueError(
      "Student observation does not contain the measured q/v at decision"
    )
  cmd, applied = student["body_cmd"], student["applied_acceleration"]
  axes_zero = np.zeros(N)
  expected = (
    np.vstack((q[0], cmd[:-1, :, 0])),
    np.vstack((axes_zero, cmd[:-1, :, 1])),
    np.vstack((axes_zero, applied[:-1])),
  )
  for key, teacher_key, values in zip(
    ("command_q", "command_v", "previous_a"),
    (
      "teacher_nominal_start_q",
      "teacher_nominal_start_v",
      "teacher_previous_applied_a",
    ),
    expected,
    strict=True,
  ):
    if not (
      np.array_equal(expert[teacher_key], values)
      and np.array_equal(obs[:, SLICES[key]], values.astype(np.float32))
    ):
      raise ValueError(
        f"Student and Teacher nominal {key} differ from the applied receipt"
      )
  q0, v0, _ = expected
  if not (
    np.isfinite(cmd).all()
    and np.allclose(
      cmd[..., 0], q0 + DT * v0 + 0.5 * DT**2 * applied, atol=1e-10, rtol=0
    )
    and np.allclose(cmd[..., 1], v0 + DT * applied, atol=1e-10, rtol=0)
  ):
    raise ValueError(
      "The stored Student receipt does not follow the native 5 ms integral"
    )
  indexes = student["target_index"]
  event = indexes >= 0
  stamps, arrivals = student["target_stamp_ns"], student["target_available_ns"]
  bits = student["raw_target_valid"]
  if (
    not np.array_equal(obs[:, SLICES["targets"]][:, -2:].astype(bool), bits)
    or not np.array_equal(bits.any(1), event)
    or np.any(event & ((stamps > arrivals) | (arrivals > clock)))
  ):
    raise ValueError("Recorded Student input uses ambiguous or future target clocks")
  feed_stamps = student["received_target_stamp_ns"]
  feed_arrivals = student["received_target_available_ns"]
  if (
    np.any(indexes[event] >= len(feed_stamps))
    or not np.array_equal(stamps[event], feed_stamps[indexes[event]])
    or not np.array_equal(arrivals[event], feed_arrivals[indexes[event]])
  ):
    raise ValueError(
      "The Student input event does not match the received target stream"
    )


def counterfactual_targets(
  student, expert, ik_events, *, verify_ik, recorded_rows=None
):
  """Verify the native tracking/grid masks before exposing supervised tensors."""
  fresh = student["feedback_fresh"]
  if recorded_rows is None:
    recorded_rows = np.ones_like(fresh)
  native_refs = reference_labels(
    student["decision_ns"],
    expert["teacher_reference_stamp_ns"],
    expert["teacher_reference_count"],
    expert["teacher_raw_reference_q"],
    expert["teacher_raw_reference_v"],
  )
  ref_supervise = native_refs.supervise & fresh
  ref_mask = native_refs.valid & ref_supervise[:, None, None]
  values = expert["teacher_counterfactual_a"]
  a_mask = (
    expert["teacher_command_valid"][:, None]
    & (expert["teacher_status"] == Status.TRACKING)
    & (expert["teacher_integration_period_ns"] == TICKS_NS)
    & np.isfinite(values)
    & (ref_mask.sum(1) >= 2)
  )
  for key, actual in (
    ("teacher_reference_supervise", ref_supervise & recorded_rows),
    ("teacher_reference_mask", ref_mask & recorded_rows[:, None, None]),
    ("teacher_reference_q", native_refs.position),
    ("teacher_reference_v", native_refs.velocity),
    ("teacher_counterfactual_a_mask", a_mask & recorded_rows[:, None]),
  ):
    if not np.array_equal(expert[key], actual):
      raise ValueError(f"Native label mask or arithmetic mismatch in {key}")
  ik_mask, elbow_mask = expert["teacher_ik_mask"], expert["teacher_elbow_mask"]
  if verify_ik:
    ik_mask, elbow_mask = verify_ik_matches(
      student, expert, ik_events, recorded_rows=recorded_rows
    )
  return {
    "observation": student["observation_482"],
    "action": values.astype(np.float32),
    "action_mask": a_mask,
    "ik_q": expert["teacher_ik_q"],
    "ik_mask": ik_mask,
    "ik_elbow": expert["teacher_ik_elbow"],
    "elbow_mask": elbow_mask,
    "reference_q": native_refs.position,
    "reference_v": native_refs.velocity,
    "reference_valid": ref_mask,
    "reference_supervise": ref_supervise,
  }


def verify_ik_matches(student, expert, ik_events, *, recorded_rows):
  clocks = ik_events.get("decision_ns", ())
  indexes = ik_events.get("event_id", ())
  lookup = {(t, k): i for i, (t, k) in enumerate(zip(clocks, indexes, strict=True))}
  if len(lookup) != len(clocks):
    raise ValueError("Repeated native IK event identity in counterfactual labels")
  q_valid = np.zeros_like(expert["teacher_ik_mask"])
  elbow_valid = np.zeros_like(expert["teacher_elbow_mask"])
  for i, (t, k) in enumerate(
    zip(student["decision_ns"], student["target_index"], strict=True)
  ):
    j = lookup.get((t, k))
    qmask, emask = expert["teacher_ik_mask"][i], expert["teacher_elbow_mask"][i]
    if j is None or (
      ik_events["stamp_ns"][j] != student["target_stamp_ns"][i]
      or not ik_events["admitted"][j]
      or ik_events["result"][j] not in (1, 2)
    ):
      if qmask.any() or emask.any():
        raise ValueError("IK labels do not come from the matching visited input event")
      continue
    sides = student["raw_target_valid"][i]
    q = ik_events["position"][j]
    elbow = ik_events["elbow_angle"][j]
    use_q = np.isfinite(q) & np.r_[sides.any(), sides.any(), np.repeat(sides, 7)]
    use_elbow = sides & np.isfinite(elbow)
    theta = elbow[use_elbow]
    encoded = np.stack((np.sin(theta), np.cos(theta)), -1).ravel().astype(np.float32)
    q_valid[i] = use_q
    elbow_valid[i] = np.repeat(use_elbow, 2)
    if (
      not np.array_equal(qmask, q_valid[i] & recorded_rows[i])
      or not np.array_equal(emask, elbow_valid[i] & recorded_rows[i])
      or not np.array_equal(
        expert["teacher_ik_q"][i, use_q], q[use_q].astype(np.float32)
      )
      or not np.array_equal(expert["teacher_ik_elbow"][i, elbow_valid[i]], encoded)
    ):
      raise ValueError("IK supervision differs from the matched native IK result")
  return q_valid, elbow_valid


@dataclass(frozen=True)
class RowSource:
  name: str
  arrays: dict[str, np.ndarray]
  eligible: np.ndarray


def paired_indices(seed, steps, batch_size, replacement, genuine, dagger):
  """Yield common rehearsal rows and equal-budget per-step substitutions."""
  genuine_rng, dagger_rng, mask_rng = [
    np.random.default_rng(child) for child in np.random.SeedSequence(seed).spawn(3)
  ]

  def draw(rng, pool, count):
    sources = rng.integers(len(pool), size=count)
    rows = [rng.choice(pool[i].eligible) for i in sources]
    return np.column_stack((sources, rows))

  for _ in range(steps):
    rehearsal = draw(genuine_rng, genuine, batch_size)
    mixed = rehearsal.copy()
    replace = mask_rng.choice(batch_size, size=replacement, replace=False)
    on_policy = draw(dagger_rng, dagger, replacement)
    on_policy[:, 0] += len(genuine)
    mixed[replace] = on_policy
    yield rehearsal, mixed


def student_output(policy, obs):
  """Recompute the admission gate from the exact visited observation."""
  history = history_from_observation(obs)
  q, elbow = policy.predict_ik(obs)
  bits = obs[:, SLICES["targets"]][:, -2:].bool().any(-1)
  dt = obs[:, SLICES["ik_dt"]][:, 0]
  admitted = bits & candidate_admissible(
    q,
    elbow,
    history.q[:, -1],
    policy.q_min,
    policy.q_max,
    policy.v_max,
    dt,
    initializing=history.initializing,
  )
  return policy.from_ik(obs, q, elbow, admitted=admitted)
