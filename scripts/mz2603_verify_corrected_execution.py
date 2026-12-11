"""Verify native constraint invariants, recovery, and unchanged legacy receipts."""

import argparse
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from mz2603_collect import ASSET_URDF, digest
from mz2603_prepare_corpus import write_json
from mz2603_teacher_acceptance import CONFIG

from mjlab.tasks.mz2603_distillation.detachment import DetachmentRule
from mjlab.tasks.mz2603_distillation.differentiable_executor import (
  DifferentiableExecutor,
)
from mjlab.tasks.mz2603_distillation.executor_native import NativeAccelerationExecutor
from mjlab.tasks.mz2603_distillation.unified.observation import DT, TICKS_NS, N


def assert_integral(result, q, v, now):
  np.testing.assert_array_equal(result.endpoint_ns, np.full(N, now + TICKS_NS))
  np.testing.assert_allclose(
    result.position,
    q + DT * v + 0.5 * DT**2 * result.acceleration,
    atol=1e-12,
    rtol=0,
  )
  np.testing.assert_allclose(
    result.velocity, v + DT * result.acceleration, atol=1e-12, rtol=0
  )


def recovery(executor, center, q_pitch, v_pitch):
  q, v, a = center.copy(), np.zeros(N), np.zeros(N)
  q[1], v[1] = q_pitch, v_pitch
  initial = [q_pitch, v_pitch]
  rows = []
  for i in range(16):
    now = i * TICKS_NS
    result = executor.integrate(a, q, v, now, sequence=i + 1)
    assert_integral(result, q, v, now)
    q, v = result.position, result.velocity
    rows.append(
      [
        float(q[1]),
        float(v[1]),
        float(result.acceleration[1]),
        int(executor.last_constraint_flags[1]),
      ]
    )
    if q[1] >= 0:
      break
  if q[1] < 0 or not any(row[3] == 2 for row in rows):
    raise AssertionError("Expected native bounded recovery without resetting q or v")
  return {"initial_pitch_q_v": initial, "visited_pitch_q_v_a_flag": rows}


def verify(args):
  ctrl = CONFIG / "controller.yaml"
  bounds = DetachmentRule.from_config()
  cap = DifferentiableExecutor(ctrl)
  a_max, v_max = cap.a_max.numpy(), cap.v_max.numpy()
  center = (bounds.lower + bounds.upper) / 2
  q, v = center.copy(), np.zeros(N)
  flags, records = np.zeros(3, dtype=int), []
  worst = np.zeros(3)
  rng = np.random.default_rng(26031211)
  with ExitStack() as stack:
    original = stack.enter_context(
      NativeAccelerationExecutor(args.original, ctrl, ASSET_URDF)
    )
    compatibility = stack.enter_context(
      NativeAccelerationExecutor(args.executor, ctrl, ASSET_URDF)
    )
    constrained = stack.enter_context(
      NativeAccelerationExecutor(
        args.executor,
        ctrl,
        ASSET_URDF,
        effective_limits=np.column_stack((bounds.lower, bounds.upper)),
      )
    )
    for i in range(12_000):
      now = i * TICKS_NS
      req = rng.uniform(-2, 2, N) * a_max
      if i < 500:
        req = 2 * a_max
      elif i < 1200:
        req = -2 * a_max
      preview = constrained.preview(req, q, v, now)
      given = preview.acceleration
      assert_integral(preview, q, v, now)
      time = np.divide(-v, given, out=np.zeros(N), where=given != 0).clip(0, DT)
      apex = q + time * v + 0.5 * time**2 * given
      positions = np.stack((q, apex, preview.position))
      worst = np.maximum(
        worst,
        [
          np.maximum(bounds.lower - positions, positions - bounds.upper).max(),
          (np.abs(preview.velocity) - v_max).max(),
          (np.abs(given) - a_max).max(),
        ],
      )
      flags += np.bincount(preview.flags, minlength=len(flags))
      records.append((req, preview.position, preview.velocity, given, preview.flags))
      if i % 61 == 0:
        prior = original.integrate(req, q, v, now, sequence=i + 1)
        rebuilt = compatibility.integrate(req, q, v, now, sequence=i + 1)
        for key in ("position", "velocity", "effort", "acceleration", "endpoint_ns"):
          np.testing.assert_array_equal(getattr(prior, key), getattr(rebuilt, key))
        actual = constrained.integrate(req, q, v, now, sequence=i + 1)
        via_frozen = original.integrate(given, q, v, now, sequence=i + 1)
        for key in ("position", "velocity", "acceleration", "endpoint_ns"):
          np.testing.assert_array_equal(getattr(actual, key), getattr(preview, key))
        # The authoritative q/v/a drives the exact same frozen Pinocchio call.
        np.testing.assert_array_equal(actual.effort, via_frozen.effort)
      q, v = preview.position, preview.velocity
    if np.any(worst > [1.1e-10, 1e-10, 1e-10]):
      raise AssertionError(
        f"Stopped native positions/velocities/accelerations exceeded limits: {worst}"
      )
    recoveries = [
      recovery(constrained, center, -0.002, 0),
      recovery(constrained, center, 0.0003, -0.3),
    ]
    bad = center.copy()
    bad[1] = -0.04
    try:
      constrained.preview(np.zeros(N), bad, np.zeros(N), 0)
    except RuntimeError as error:
      if "nominal_state_outside_recoverable_envelope" not in str(error):
        raise
    else:
      raise AssertionError("Large excursion was not rejected")
  args.out.mkdir(parents=True, exist_ok=False)
  waveform = args.out / "native-constraint-trace.npz"
  np.savez_compressed(
    waveform,
    allow_pickle=False,
    **{
      name: np.stack(rows)
      for name, rows in zip(
        ("request_a", "q", "v", "applied_a", "flags"),
        zip(*records, strict=True),
        strict=True,
      )
    },
  )
  write_json(
    args.out / "NATIVE_VERIFICATION.json",
    {
      "executor_sha256": digest(args.executor),
      "original_sha256": digest(args.original),
      "effective_lower_rad": bounds.lower.tolist(),
      "effective_upper_rad": bounds.upper.tolist(),
      "seed": 26031211,
      "control_ns": TICKS_NS,
      "decisions": len(records),
      "flags": flags.tolist(),
      "actual_feedforward_parity_steps": len(range(0, len(records), 61)),
      "frozen_legacy_parity_steps": len(range(0, len(records), 61)),
      "max_position_overrun_rad": float(worst[0]),
      "max_velocity_overrun_rad_s": float(worst[1]),
      "max_acceleration_overrun_rad_s2": float(worst[2]),
      "recoveries": recoveries,
      "fault_outside_30_mrad_recovery_envelope": True,
      "waveform_sha256": digest(waveform),
    },
  )


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  for name in ("original", "executor", "out"):
    parser.add_argument(f"--{name}", type=Path, required=True)
  verify(parser.parse_args())


if __name__ == "__main__":
  main()
