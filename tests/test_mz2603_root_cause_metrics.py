import numpy as np
import pytest

from mjlab.tasks.mz2603_distillation.root_cause_metrics import (
  aggregate,
  paired_endpoints,
)


def test_fitted_and_fixed_teacher_share_target_rows_on_distinct_clock_coverage():
  origin = 1_900_000_000_000_000_000
  clock = origin + np.arange(300, dtype=np.int64) * 5_000_000
  stamps = clock[3::4] + 1_000_000
  target = np.zeros((len(stamps), 2, 7))
  target[..., 6] = 1
  target[:, 0, 0] = (stamps - origin) / 1e9
  target[4, 0] = np.nan
  state = np.zeros((len(clock), 3, 7))
  state[..., 6] = -1  # The target and feedback can use opposite quaternion signs.
  teacher = state.copy()
  teacher[:, 0, 0] = (clock - origin - 140_000_000) / 1e9
  student = state.copy()
  student[:, 0, 0] = (clock - origin - 155_000_000) / 1e9
  endpoints = paired_endpoints(
    stamps,
    target,
    {"teacher": (clock, teacher), "student": (clock[8:-4], student[8:-4])},
  )
  left = endpoints["student"]["left_hand"]
  assert left["own_fit"]["offset_ms"] == 155
  assert left["own_fit"]["position_mean_mm"] == pytest.approx(0, abs=1e-10)
  assert left["teacher_fit"]["offset_ms"] == 140
  assert left["teacher_fit"]["position_mean_mm"] == pytest.approx(15)
  keep = (stamps >= clock[8]) & (stamps + 300_000_000 <= clock[-5])
  assert left["teacher_fit"]["samples"] == keep.sum() - 1
  assert left["source_clock"]["orientation_mean_deg"] == 0
  right = endpoints["student"]["right_hand"]
  assert right["fit"]["status"] == "low_excitation"
  assert "own_fit" not in right


def test_pooled_error_uses_samples_and_lag_uses_recordings():
  def row(n, lag, value):
    return {
      "endpoints": {
        "teacher": {
          "left_hand": {
            "fit": {"status": "identified", "grid_argmin_ms": lag},
            "own_fit": {
              "samples": n,
              "position_mean_mm": value,
              "position_rmse_mm": value,
              "orientation_mean_deg": value,
              "orientation_rmse_deg": value,
            },
          },
        },
      },
    }

  left = aggregate([row(1, 100, 1), row(3, 150, 3)])["teacher"]["left_hand"]
  assert left["lag_mean_ms"] == 125
  assert left["lag_median_ms"] == 125
  assert left["own_fit"]["position_mean_mm"] == pytest.approx(2.5)
  assert left["own_fit"]["position_rmse_mm"] == pytest.approx(np.sqrt(7))
