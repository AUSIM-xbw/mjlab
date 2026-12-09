"""The formal-scale cache preserves exact optimizer rows and pack identities."""

import hashlib
from pathlib import Path

import numpy as np
import pytest

from mjlab.tasks.mz2603_distillation.unified.dataset import (
  DATA_CONTRACT,
  LABEL_SHAPES,
  TEACHER_COMMIT,
  load_episode,
)
from mjlab.tasks.mz2603_distillation.unified.observation import JOINT_NAMES, TICKS_NS
from mjlab.tasks.mz2603_distillation.unified.storage import (
  load_mapped_episode,
  mapped_columns,
  write_replay_rows,
)


def _pack(path: Path, split: str, ticks: int, seed: int):
  rng = np.random.default_rng(seed)
  arrays = {
    key: rng.normal(size=(ticks, *shape)).astype(np.float32)
    for key, shape in LABEL_SHAPES.items()
  }
  arrays["ik_mask"] = arrays["ik_mask"] > 0
  arrays["ik_q"][0, 0] = np.nan
  arrays["decision_ns"] = np.arange(ticks, dtype=np.int64) * TICKS_NS
  np.savez_compressed(
    path,
    allow_pickle=False,
    data_contract=DATA_CONTRACT,
    teacher_commit=TEACHER_COMMIT,
    joint_names=JOINT_NAMES,
    source_sha256=f"{seed:064x}",
    split=split,
    **arrays,
  )


def test_mapped_columns_preserve_sampled_rows_and_episode_order(tmp_path):
  paths = (tmp_path / "one.npz", tmp_path / "two.npz")
  for index, path in enumerate(paths):
    _pack(path, "train", 4 + index, index)
  eager = [load_episode(path) for path in paths]
  cache = tmp_path / "cache"
  episodes = [load_mapped_episode(path, cache) for path in paths]
  columns = ("observation", "ik_mask", "ik_q", "decision_ns")
  rows = np.array([0, 7, 4, 2, 7, 5], dtype=np.int64)
  for actual, expected in zip(episodes, eager, strict=True):
    assert actual.path == expected.path
    assert actual.source_sha256 == expected.source_sha256
    assert actual.split == expected.split
    assert len(actual) == len(expected)
    for key in actual.arrays:
      np.testing.assert_array_equal(actual.arrays[key], expected.arrays[key])
  for order in (slice(None), slice(None, None, -1)):
    expected = eager[order]
    mapped = mapped_columns(episodes[order], columns, cache)
    reopened = mapped_columns(episodes[order], columns, cache)
    for key in columns:
      joined = np.concatenate([ep.arrays[key] for ep in expected])
      assert not mapped[key].flags.writeable
      np.testing.assert_array_equal(mapped[key][rows], joined[rows])
      np.testing.assert_array_equal(reopened[key], joined)
  subsets = ("decision_ns", "observation")
  reused = mapped_columns(episodes, subsets, cache)
  assert tuple(reused) == subsets
  assert len(list((cache / "rows").glob("*/observation.npy"))) == 2
  joined = np.concatenate([ep.arrays["observation"] for ep in eager])
  np.testing.assert_array_equal(reused["observation"][rows], joined[rows])


def test_mapped_storage_rejects_changed_identity_or_payload(tmp_path):
  train = tmp_path / "train.npz"
  validation = tmp_path / "validation.npz"
  _pack(train, "train", 2, 0)
  _pack(validation, "validation", 2, 1)
  cache = tmp_path / "cache"
  digest = hashlib.sha256(train.read_bytes()).hexdigest()
  with pytest.raises(ValueError, match="pack digest"):
    load_mapped_episode(train, cache, expected_sha256="0" * 64)
  first = load_mapped_episode(train, cache, expected_sha256=digest)
  second = load_mapped_episode(validation, cache)
  with pytest.raises(ValueError, match="one split"):
    mapped_columns([first, second], ["observation"], cache)
  path = first.arrays.root / "observation.npy"
  with path.open("ab") as handle:
    handle.write(b"changed")
  with pytest.raises(ValueError, match="Corrupted cached array observation"):
    load_mapped_episode(train, cache, expected_sha256=digest)


def test_replay_columns_keep_episode_offsets_and_reject_incomplete_coverage(tmp_path):
  offsets = np.asarray([0, 2, 5, 6], dtype=np.int64)
  suffix = np.arange(6 * 128, dtype=np.float32).reshape(6, 128)
  admitted = np.asarray([False, True, True, False, True, True])

  def chunk(rows):
    rows = np.asarray(rows, dtype=np.int64)
    return rows, {
      "observation_suffix": suffix[rows],
      "student_admitted": admitted[rows],
    }

  replay, digests = write_replay_rows(
    tmp_path / "complete", offsets, iter((chunk([0, 2, 5]), chunk([1, 3, 4])))
  )
  rows = [2, 1, 5, 0, 2]
  np.testing.assert_array_equal(replay["episode_offsets"], offsets)
  np.testing.assert_array_equal(replay["observation_suffix"][rows], suffix[rows])
  np.testing.assert_array_equal(replay["student_admitted"][rows], admitted[rows])
  assert set(digests) == set(replay)
  with pytest.raises(ValueError, match="did not cover"):
    write_replay_rows(tmp_path / "incomplete", offsets, iter((chunk([0, 2, 5]),)))
  assert not (tmp_path / "incomplete" / "sha256.json").exists()
