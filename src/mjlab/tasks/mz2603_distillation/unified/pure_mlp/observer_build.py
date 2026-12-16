"""Versioned C++ target history for new experiments. Frozen bundles stay intact."""

import hashlib
import os
import platform
import subprocess
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

BUFFER_VERSION = "target-history-v2"
SOURCE = Path(__file__).resolve().parents[6] / "scripts/mz2603_mlp_observer.cpp"


@cache
def observer_dir(*, train_reacquire: bool = False) -> Path:
  """Build once per source and mode, never reuse an old release's observer."""
  opts = ["-O3", "-std=c++17", "-Wall", "-Wextra", "-fPIC", "-shared"]
  if train_reacquire:
    opts.append("-DMZ2603_TRAIN_REACQUIRE")
  content = SOURCE.read_bytes()
  key = hashlib.sha256(content + " ".join(opts).encode()).hexdigest()
  home = Path(os.getenv("MZ2603_LAB_HOME", Path.home() / "mjlab_mz2603"))
  root = Path(os.getenv("MZ2603_OBSERVER_CACHE", home / "artifacts/mz2603_observers"))
  folder = root / platform.machine() / key
  lib = folder / "observer.so"
  if not lib.is_file():
    folder.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder) as tmp:
      binary = Path(tmp) / lib.name
      subprocess.run(
        ["g++", *opts, "-x", "c++", "-", "-o", str(binary)], input=content, check=True
      )
      binary.replace(lib)
  return folder


def check_feature_cache(rows):
  """Reject stale prepacked observations before allocating training tensors."""
  for row in rows:
    if row.get("target_pose_buffer") != BUFFER_VERSION:
      raise ValueError(
        f"Incompatible target history for recording {row['id']}. "
        "Build a new feature cache from raw data."
      )
