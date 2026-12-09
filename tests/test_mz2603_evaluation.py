from importlib import import_module
from pathlib import Path

import numpy as np
import pytest

from mjlab.tasks.mz2603_distillation.evaluation import (
  endpoint_errors,
  first_sustained_deviation,
  held_hand_metrics,
)


def test_hold_drift_uses_receipt_and_matched_original_time():
  # A delayed older pose arrives last. Until the newer pose arrives,
  # the first anchor remains the latest causal playback goal.
  ms = 1_000_000
  stamps = np.array([0, 40, 20]) * ms
  arrivals = np.array([0, 120, 130]) * ms
  clock = np.arange(80, 151, 5) * ms
  fk = np.zeros((len(clock), 2, 7))
  fk[..., 6] = 1
  goals = np.zeros((3, 2, 7))
  goals[..., 6] = 1
  goals[0, 0, 0] = 0.1
  source = np.array([[2, 1], [1, 1], [2, 1]])
  result = held_hand_metrics(stamps, arrivals, goals, source, clock, fk)
  assert result["left_hand"]["samples"] == 9
  assert result["left_hand"]["position_mm"]["p95"] == pytest.approx(100)
  assert result["right_hand"]["samples"] == 0


def test_deviation_is_sustained_on_poststep_clock():
  error = np.zeros((50, 16))
  error[3:21] = 1
  error[25:45] = 1
  assert first_sustained_deviation(error) == 0.13
  assert first_sustained_deviation(error[:25]) is None


def test_fixed_lag_compares_same_valid_source_targets():
  ms = 1_000_000
  clock = np.arange(5, 705, 5) * ms
  raw_clock = np.arange(0, 701, 20) * ms
  raw = np.zeros((len(raw_clock), 7))
  raw[:, 0] = raw_clock / 1e9
  raw[:, 6] = 1
  raw[3] = np.nan
  measured = np.zeros((len(clock), 7))
  measured[:, 0] = (clock - 80 * ms) / 1e9
  measured[:, 6] = 1
  scores = endpoint_errors(raw_clock, raw, clock, measured)
  assert scores["fitted_for_evaluation"][0] == 80 * ms
  assert scores["playback_80_ms"][1].max() < 1e-8
  assert np.allclose(scores["source_clock"][1], 80)


@pytest.mark.parametrize(
  ("translation_lag_ms", "orientation_lag_ms", "expected_lag_ms", "slerp_calls"),
  [(80, 35, 80, 3), (190, 35, 150, 3), (None, 115, 115, 154)],
)
def test_teacher_delay_grid_uses_only_fitting_component(
  monkeypatch, translation_lag_ms, orientation_lag_ms, expected_lag_ms, slerp_calls
):
  monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
  scoring = import_module("mz2603_teacher_acceptance")
  real_slerp = scoring.Slerp
  calls = []

  def count_slerp(clock, rotations):
    interpolate = real_slerp(clock, rotations)

    def query(times):
      calls.append(times.size)
      return interpolate(times)

    return query

  monkeypatch.setattr(scoring, "Slerp", count_slerp)
  ms = 1_000_000
  clock = np.arange(0, 1_000, 5) * ms
  stamps = np.arange(0, 700, 20) * ms
  target = np.zeros((len(stamps), 7))
  feedback = np.zeros((len(clock), 7))
  target[:, 3:] = scoring.Rotation.from_euler("z", stamps / 1e9).as_quat()
  feedback[:, 3:] = scoring.Rotation.from_euler(
    "z", (clock - orientation_lag_ms * ms) / 1e9
  ).as_quat()
  if translation_lag_ms is not None:
    target[:, 0] = stamps / 1e9
    feedback[:, 0] = (clock - translation_lag_ms * ms) / 1e9
  target[3] = np.nan
  target[5, 3:] = 0

  scores = scoring.endpoint(stamps, target, clock, feedback)

  assert scores["samples"] == len(stamps) - 2
  assert scores["fitted"]["delay_ms"] == expected_lag_ms
  assert scores["fitted"]["orientation_deg"]["mean"] == pytest.approx(
    np.rad2deg(abs(expected_lag_ms - orientation_lag_ms) / 1_000), abs=1e-12
  )
  assert calls == [scores["samples"]] * slerp_calls


def test_recovery_ignores_brief_reversals_and_censors_last_interval():
  from mjlab.tasks.mz2603_distillation.stage2_evaluation import deviation_recovery

  errors = np.zeros((140, 16))
  errors[0:19] = 1
  errors[25:50] = 1
  errors[53:75] = 1
  errors[100:135] = 1
  scored = deviation_recovery(errors)
  assert scored["first_deviation_s"] == pytest.approx(0.13)
  assert scored["first_recovery_s"] == pytest.approx(0.38)
  assert scored["completed_recovery_times_s"] == pytest.approx([0.25])
  assert scored["sustained_deviations"] == 2
  assert scored["recovered_deviations"] == 1
  assert scored["deviated_ticks"] == 90


def test_waist_soft_excursion_and_outward_nominal_detachment():
  from mjlab.tasks.mz2603_distillation.commands import AXES
  from mjlab.tasks.mz2603_distillation.detachment import DetachmentRule
  from mjlab.tasks.mz2603_distillation.stage2_evaluation import physical_diagnostics

  rule = DetachmentRule.from_config()
  n = rule.sustained_ticks + 3
  q = np.broadcast_to((rule.lower + rule.upper) * 0.5, (n, len(AXES))).copy()
  q[:, 1] = rule.upper[1] + 0.001
  q[:, 2] = rule.upper[2]
  state = np.zeros((n, 59))
  state[:, AXES] = q
  nominal = q.copy()
  nominal[:, 2] += 0.2
  cmd = np.stack([nominal, np.ones_like(nominal)], axis=-1)
  result = physical_diagnostics(cmd, state, rule)
  assert result["severe_ticks"] == 4
  assert result["first_severe_s"] == pytest.approx(rule.sustained_ticks * 0.005)
  assert result["pitch_soft_upper_exceedance_ticks"] == n
  assert result["physical_hard_violation_ticks"] == 0
  state[:, AXES[2]] += 0.05
  assert physical_diagnostics(cmd, state, rule)["physical_hard_violation_ticks"] == n
