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
