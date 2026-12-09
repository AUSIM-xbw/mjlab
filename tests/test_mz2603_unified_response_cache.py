"""Audit response-only exclusions without changing the primary Train cohort."""

import hashlib
import json

import numpy as np
import pytest

from mjlab.tasks.mz2603_distillation.native import Status
from mjlab.tasks.mz2603_distillation.unified.dataset import (
  CONTRACT,
  DATA_CONTRACT,
  TEACHER_COMMIT,
  UnifiedEpisode,
)
from mjlab.tasks.mz2603_distillation.unified.observation import JOINT_NAMES, TICKS_NS, N
from mjlab.tasks.mz2603_distillation.unified.response import (
  CACHE_CONTRACT,
  EMPTY_RESPONSE_COUNTS,
  NO_ELIGIBLE_RESPONSE_TICKS,
  CachedResponses,
)


@pytest.fixture
def response_cohort(tmp_path):
  clock = np.arange(2) * TICKS_NS
  arrays = {
    "decision_ns": clock,
    "action_mask": np.ones((2, N), bool),
    "reference_valid": np.ones((2, 4, N), bool),
    "reference_supervise": np.ones(2, bool),
    "status": np.full((2, N), Status.TRACKING),
    "raw_acceleration": np.zeros((2, N)),
  }
  sources = [
    {"source_sha256": letter * 64, "pack_sha256": str(i) * 64}
    for i, letter in enumerate("abcd")
  ]
  episodes = [
    UnifiedEpisode(tmp_path / f"pack_{i}.npz", "train", source["source_sha256"], arrays)
    for i, source in enumerate(sources)
  ]
  metadata = {
    "cache_contract": CACHE_CONTRACT,
    "data_contract": DATA_CONTRACT,
    "policy_contract": CONTRACT,
    "teacher_commit": TEACHER_COMMIT,
    "joint_names": JOINT_NAMES,
    "split": "train",
    "episodes": [],
  }
  for i, source in enumerate(sources):
    entry: dict[str, object] = dict(source)
    if i == 3:
      entry.update(
        dict.fromkeys(EMPTY_RESPONSE_COUNTS, 0),
        train_vectors_by_column=[0] * (2 * N),
        response_exclusion=NO_ELIGIBLE_RESPONSE_TICKS,
      )
    else:
      path = tmp_path / f"response_{i}.npz"
      acceleration = np.ones((2, N))
      np.savez(
        path,
        tick_index=np.arange(2),
        decision_ns=clock,
        column=np.array([0, N]),
        delta=np.ones(2),
        derivative=acceleration,
        train_mask=np.full((2, N), i != 2, bool),
        recorded_acceleration=np.zeros((2, N)),
        constrained_mask=np.zeros((2, N), bool),
        one_sided_mask=np.zeros((2, N), bool),
        nonsmooth_mask=np.zeros((2, N), bool),
        cold_warm_parity_mask=np.full((2, N), i != 2, bool),
        plus_acceleration=acceleration,
        minus_acceleration=-acceleration,
      )
      by_column = [0] * (2 * N)
      by_column[0] = by_column[N] = int(i != 2)
      entry.update(
        path=path.name,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        train_vectors=sum(by_column),
        train_vectors_by_column=by_column,
      )
    metadata["episodes"].append(entry)

  def load(held_source=None, indices=(0, 1, 2, 3)):
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(metadata))
    selected_sources = [sources[i] for i in indices]
    selected_episodes = [episodes[i] for i in indices]
    offsets = np.arange(len(indices) + 1) * len(clock)
    return CachedResponses(
      path, selected_sources, selected_episodes, offsets, held_source
    )

  return load, metadata, sources


def test_response_exclusions_preserve_indices_and_report_sources(response_cohort):
  load, _, sources = response_cohort
  cache = load(indices=(0, 3, 2, 1))
  assert (
    cache.held_episode == 3 and cache.reserved_source == sources[1]["source_sha256"]
  )
  np.testing.assert_array_equal(cache.data_rows, [0, 1, 6, 7])
  np.testing.assert_array_equal(cache.episode_rows, [0, 0, 3, 3])
  assert len(cache.files) == 3
  assert cache.exposure(np.zeros(4, dtype=int))["source_coverage"] == {
    "cohort_sources": 4,
    "usable_sources": 2,
    "excluded_sources": [
      sources[3] | {"reason": NO_ELIGIBLE_RESPONSE_TICKS},
      sources[2] | {"reason": "no_valid_response_vectors"},
    ],
  }
  with pytest.raises(ValueError, match="q and v responses"):
    load(held_source=sources[3]["source_sha256"])
  with pytest.raises(ValueError, match="No valid response vectors"):
    load(indices=(2, 3))


@pytest.mark.parametrize(
  ("entry", "change", "message"),
  [
    (3, {"response_exclusion": None}, "without an audited exclusion"),
    (3, {"eligible_ticks": 1}, "without an audited exclusion"),
    (3, {"pack_sha256": "mismatch"}, "paired Train fingerprint"),
    (0, {"path": "absent.npz"}, "Missing or invalid populated response file"),
    (0, {"sha256": "mismatch"}, "file fingerprint differs"),
    (0, {"train_vectors": 0}, "coverage differs"),
    (2, {"path": "absent.npz"}, "Missing or invalid populated response file"),
  ],
)
def test_response_cache_rejects_unverified_exclusions_and_files(
  response_cohort, entry, change, message
):
  load, metadata, _ = response_cohort
  metadata["episodes"][entry].update(change)
  with pytest.raises(ValueError, match=message):
    load()
