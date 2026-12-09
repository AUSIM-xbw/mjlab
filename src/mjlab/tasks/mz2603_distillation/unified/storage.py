"""Verified disk-backed arrays for the full 200 Hz Teacher corpus."""

import errno
import hashlib
import json
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .dataset import DATA_CONTRACT, load_episode


def _sha256(path: Path) -> str:
  with path.open("rb") as file:
    return hashlib.file_digest(file, "sha256").hexdigest()


class MappedArrays(Mapping[str, NDArray[Any]]):
  """Open read-only NPY views on access so a corpus need not hold every mapping."""

  def __init__(self, root: Path, keys: Sequence[str]):
    self.root = root
    self.keys_in_order = tuple(keys)
    self.key_set = frozenset(keys)

  def __getitem__(self, key: str) -> NDArray[Any]:
    if key not in self.key_set:
      raise KeyError(key)
    return np.load(self.root / f"{key}.npy", mmap_mode="r", allow_pickle=False)

  def __iter__(self) -> Iterator[str]:
    return iter(self.keys_in_order)

  def __len__(self) -> int:
    return len(self.keys_in_order)


@dataclass(frozen=True)
class MappedEpisode:
  path: Path
  split: str
  source_sha256: str
  pack_sha256: str
  ticks: int
  arrays: MappedArrays

  def __len__(self) -> int:
    return self.ticks


def _materialize(
  destination: Path,
  identity: dict[str, Any],
  build: Callable[[Path], tuple[Sequence[str], dict[str, Any]]],
) -> tuple[MappedArrays, dict[str, Any]]:
  """Publish a complete cache atomically, then verify the opened payloads."""
  destination.parent.mkdir(parents=True, exist_ok=True)
  if not destination.exists():
    with TemporaryDirectory(prefix=".writing-", dir=destination.parent) as temporary:
      staging = Path(temporary) / "arrays"
      staging.mkdir()
      keys, extra = build(staging)
      index = {
        "identity": identity,
        "arrays": {key: _sha256(staging / f"{key}.npy") for key in keys},
        "extra": extra,
      }
      (staging / "index.json").write_text(json.dumps(index) + "\n")
      try:
        staging.rename(destination)
      except OSError as exc:
        # A concurrent writer may have already published the same cache.
        if exc.errno not in (errno.EEXIST, errno.ENOTEMPTY) or not destination.is_dir():
          raise
  manifest = json.loads((destination / "index.json").read_text())
  if manifest["identity"] != identity or not manifest["arrays"]:
    raise ValueError(f"Mismatched cache identity at {destination}")
  for key, digest in manifest["arrays"].items():
    if not key.isidentifier() or _sha256(destination / f"{key}.npy") != digest:
      raise ValueError(f"Corrupted cached array {key} at {destination}")
  return MappedArrays(destination, tuple(manifest["arrays"])), manifest["extra"]


def load_mapped_episode(
  path: Path | str,
  cache_root: Path,
  *,
  expected_sha256: str | None = None,
) -> MappedEpisode:
  """Audit one original pack, then retain read-only arrays addressable by its SHA."""
  original = Path(path)
  digest = _sha256(original)
  if expected_sha256 is not None and digest != expected_sha256:
    raise ValueError(f"Unexpected pack digest for {original}")
  identity = {"format": 1, "contract": DATA_CONTRACT, "pack_sha256": digest}

  def build(directory: Path) -> tuple[Sequence[str], dict[str, Any]]:
    episode = load_episode(original)
    for key, array in episode.arrays.items():
      if not key.isidentifier():
        raise ValueError(f"Unexpected pack array name {key!r} in {original}")
      np.save(directory / f"{key}.npy", array, allow_pickle=False)
    if _sha256(original) != digest:
      raise ValueError(f"Pack changed during extraction: {original}")
    return tuple(episode.arrays), {
      "split": episode.split,
      "source_sha256": episode.source_sha256,
      "ticks": len(episode),
    }

  arrays, metadata = _materialize(cache_root / "episodes" / digest, identity, build)
  return MappedEpisode(
    original,
    metadata["split"],
    metadata["source_sha256"],
    digest,
    metadata["ticks"],
    arrays,
  )


def mapped_columns(
  episodes: Sequence[MappedEpisode],
  columns: Sequence[str],
  cache_root: Path,
) -> dict[str, NDArray[Any]]:
  """Concatenate by original episode order into writable-on-disk, read-only views."""
  columns = tuple(columns)
  if not episodes or not columns or len(set(columns)) != len(columns):
    raise ValueError("A row cache requires episodes and unique columns")
  if any(not key.isidentifier() for key in columns):
    raise ValueError("Unexpected column name")
  if len({ep.split for ep in episodes}) != 1 or len(
    {ep.source_sha256 for ep in episodes}
  ) != len(episodes):
    raise ValueError("A row cache requires one split and unique source recordings")
  identity = {
    "format": 1,
    "contract": DATA_CONTRACT,
    "pack_sha256": [ep.pack_sha256 for ep in episodes],
  }
  # Every training stage reads the same observation rows. Cache them once for
  # this ordered cohort and keep each stage's supervision columns together.
  if "observation" in columns and len(columns) > 1:
    shared = _column_group(episodes, ("observation",), cache_root, identity)
    labels = tuple(key for key in columns if key != "observation")
    arrays = shared | _column_group(episodes, labels, cache_root, identity)
    return {key: arrays[key] for key in columns}
  return _column_group(episodes, columns, cache_root, identity)


def _column_group(episodes, columns, cache_root, identity):
  identity = identity | {"columns": list(columns)}
  cache_key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()

  def build(directory: Path) -> tuple[Sequence[str], dict[str, Any]]:
    total = sum(map(len, episodes))
    for key in columns:
      template = episodes[0].arrays[key]
      view = np.lib.format.open_memmap(
        directory / f"{key}.npy",
        mode="w+",
        dtype=template.dtype,
        shape=(total, *template.shape[1:]),
      )
      offset = 0
      for episode in episodes:
        current = episode.arrays[key]
        if (
          current.shape != (len(episode), *template.shape[1:])
          or current.dtype != template.dtype
        ):
          raise ValueError(f"Inconsistent row column {key} in {episode.path}")
        view[offset : offset + len(episode)] = current
        offset += len(episode)
      view.flush()
    return columns, {}

  arrays, _ = _materialize(cache_root / "rows" / cache_key, identity, build)
  return {key: arrays[key] for key in columns}


def write_replay_rows(
  destination: Path,
  offsets: NDArray[np.int64],
  chunks: Iterable[tuple[NDArray[np.int64], Mapping[str, NDArray[Any]]]],
) -> tuple[MappedArrays, dict[str, str]]:
  """Write replay chunks in global decision order and hash the complete arrays."""
  destination.mkdir()
  offsets = np.asarray(offsets, dtype=np.int64)
  if (
    offsets.ndim != 1 or len(offsets) < 2 or offsets[0] or np.any(np.diff(offsets) <= 0)
  ):
    raise ValueError("Replay offsets must cover complete, nonempty episodes")
  total = int(offsets[-1])
  seen = np.zeros(total, dtype=bool)
  arrays: dict[str, np.memmap] = {}
  for rows, chunk in chunks:
    if (
      not chunk
      or "episode_offsets" in chunk
      or any(not k.isidentifier() for k in chunk)
    ):
      raise ValueError("Unexpected replay columns")
    if (
      rows.dtype != np.int64
      or rows.ndim != 1
      or not len(rows)
      or rows[0] < 0
      or rows[-1] >= total
      or np.any(np.diff(rows) <= 0)
      or np.any(seen[rows])
    ):
      raise ValueError("Replay rows must address distinct global decision offsets")
    count = len(rows)
    if not arrays:
      arrays = {
        key: np.lib.format.open_memmap(
          destination / f"{key}.npy",
          mode="w+",
          dtype=value.dtype,
          shape=(total, *value.shape[1:]),
        )
        for key, value in chunk.items()
      }
    if chunk.keys() != arrays.keys():
      raise ValueError("Replay chunk does not match the output row layout")
    for key, value in chunk.items():
      array = arrays[key]
      if value.dtype != array.dtype or value.shape != (count, *array.shape[1:]):
        raise ValueError(f"Unexpected replay row layout for {key}")
      array[rows] = value
    seen[rows] = True
  if not seen.all():
    raise ValueError("Replay chunks did not cover the source episode offsets")
  for array in arrays.values():
    array.flush()
  np.save(destination / "episode_offsets.npy", offsets, allow_pickle=False)
  digests = {
    key: _sha256(destination / f"{key}.npy") for key in (*arrays, "episode_offsets")
  }
  (destination / "sha256.json").write_text(json.dumps(digests, indent=2) + "\n")
  return MappedArrays(destination, tuple(digests)), digests
