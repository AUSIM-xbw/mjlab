"""Data clocks, label masks, and split leakage checks for the unified policy."""

from pathlib import Path

import numpy as np
import pytest

from mjlab.tasks.mz2603_distillation.unified.dataset import (
  UnifiedEpisode,
  fit_normalization,
  load_episode,
  native_labels,
)
from mjlab.tasks.mz2603_distillation.unified.observation import OBS_DIM, TICKS_NS, N


def test_native_labels_reconstruct_only_proven_tracking_clocks():
  clock = np.array([0, TICKS_NS], dtype=np.int64)
  playback = np.repeat(clock[:, None] - 25_000_000, N, axis=1)
  native_ns = playback[..., None] + TICKS_NS * np.arange(4)
  count = np.full((2, N), 4, dtype=np.int32)
  # One off-grid node and a single held axis must not be compacted or inferred.
  native_ns[1, 0, 3] += 1
  status = np.ones((2, N), dtype=np.int32)
  status[1, 1] = 2
  count[1, 1] = 0
  payload = {
    "decision_ns": clock,
    "reference_ns": native_ns,
    "reference_count": count,
    "reference_q": np.ones((2, N, 4)),
    "reference_v": np.ones((2, N, 4)),
    "status": status,
    "reference_playback_ns": playback,
    "body_cmd_reference_endpoint_ns": playback + TICKS_NS,
  }
  labels, tracking, start, period, reconstructed = native_labels(payload, 2)
  assert labels.unmatched_nodes == 1 and not labels.supervise[1]
  assert labels.valid[1, :3, 0].all() and not labels.valid[1, 3, 0]
  assert reconstructed and tracking[0].all()
  assert start[1, 0] == period[1, 0] == -1
  assert start[1, 1] == period[1, 1] == -1
  payload["reference_playback_ns"] = playback + 1
  with pytest.raises(ValueError, match="playback clock"):
    native_labels(payload, 2)


def test_normalization_requires_unique_train_sources():
  labels = {
    "observation": np.zeros((2, OBS_DIM)),
    "state_fk": np.zeros((2, 18)),
    "state_q": np.zeros((2, N)),
    "state_v": np.ones((2, N)),
    "action": np.full((2, N), 2.0),
    "action_mask": np.ones((2, N), dtype=bool),
    "decision_ns": np.arange(2) * TICKS_NS,
  }
  train = UnifiedEpisode(Path("train.npz"), "train", "unique_source", labels)
  val = UnifiedEpisode(Path("val.npz"), "validation", "another_source", labels)
  normal = fit_normalization([train], {})
  np.testing.assert_allclose(normal["a_scale"], 2.0)
  with pytest.raises(ValueError, match="unique Train"):
    fit_normalization([train, train], {})
  with pytest.raises(ValueError, match="unique Train"):
    fit_normalization([train, val], {})


def test_load_episode_rejects_legacy_manifest(tmp_path):
  path = tmp_path / "old_trace.npz"
  np.savez(path, schema_version="legacy", nominal_q=np.zeros(N))
  with pytest.raises(ValueError, match="new 200 Hz Teacher"):
    load_episode(path)
