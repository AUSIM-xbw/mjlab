"""Validation-only MZ2603 recordings, resampled offline on a causal 5 ms clock."""

import csv
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from mjlab.asset_zoo.robots.mz2603 import PUBLIC_JOINT_NAMES
from mjlab.tasks.mz2603_distillation.commands import FRAME_NAMES
from mjlab.tasks.mz2603_distillation.holdout import LOCK, RECORDINGS
from mjlab.tasks.mz2603_distillation.unified.pure_mlp.features import TICK
from mjlab.tasks.mz2603_distillation.unified.timed.corpus import sha

from .commands import ARTIFACTS, TAIL_NS, checked

NAME = "validation68"
METHOD = "50hz_to_200hz_linear_short_arc_slerp_v1"
EPOCH = 1_000_000_000


def resample(poses):
  """Include both ends, preserve every source knot, xyzw shortest-path rotation."""
  p = np.asarray(poses, np.float64)
  if p.ndim != 3 or p.shape[1:] != (2, 7) or not len(p):
    raise ValueError("Expected at least one pair of xyz+xyzw poses")
  if not np.isfinite(p).all() or np.any(np.linalg.norm(p[..., 3:], axis=-1) < 1e-8):
    raise ValueError("Invalid bilateral target poses")
  n = 4 * (len(p) - 1) + 1
  out = np.empty((n, 2, 7), np.float64)
  if len(p) > 1:
    knots = np.arange(0, n, 4)
    for offset in (1, 2, 3):
      out[offset::4, :, :3] = p[:-1, :, :3] + (offset / 4) * np.diff(
        p[:, :, :3], axis=0
      )
    for h in (0, 1):
      curve = Slerp(knots, Rotation.from_quat(p[:, h, 3:]))
      out[:, h, 3:] = curve(np.arange(n)).as_quat()
  out[::4] = p
  return out


def episode_values(src, row, lock):
  if (int(row["source_id"]), row["session"], row["source_sha256"]) != (
    lock["id"],
    lock["session"],
    lock["sha256"],
  ):
    raise ValueError("Changed validation recording identity")
  with np.load(checked(src / row["segment_npz"], lock["segment_sha256"])) as segment:
    p, state = segment["poses"], segment["state"]
  if state.shape != (len(p), 2, 19) or not np.isfinite(state[0]).all():
    raise ValueError("Invalid initial body state")
  poses = resample(p)
  if len(poses) != int(row["steps_200hz"]) or len(poses) != lock["ticks"]:
    raise ValueError("Validation duration changed")
  stamp = EPOCH + np.arange(len(poses), dtype=np.int64) * TICK
  return dict(
    split="validation",
    source_sha256=lock["sha256"],
    frame_id="base_link",
    frame_names=FRAME_NAMES[:2],
    joint_names=PUBLIC_JOINT_NAMES,
    q0=state[0, 0],
    v0=state[0, 1],
    initial_stamp_ns=EPOCH,
    availability_source=METHOD,
    target_stamp_ns=stamp,
    target_available_ns=stamp,
    poses=poses,
    original_target_stamp_ns=stamp[::4],
    original_target_available_ns=stamp[::4],
    original_poses=p,
  )


def prepare(source=None, cache=None):
  """Only segment NPZs are needed. Never use the old teacher_q or its masks."""
  src = Path(
    source
    or os.getenv("MZ2603_VALIDATION_SOURCE", Path.home() / "data/MZ2603_validation_68")
  )
  dst = Path(
    cache
    or os.getenv("MZ2603_VALIDATION_CACHE", ARTIFACTS / "mz2603_validation_68_slerp")
  )
  index = checked(src / "index.csv", LOCK["index_sha256"])
  checked(src / "windows.json", LOCK["windows_sha256"])
  dst.mkdir(parents=True, exist_ok=True)
  with index.open(encoding="utf-8-sig") as f:
    records = list(csv.DictReader(f))
  rows: list[dict[str, Any]] = []
  for row, lock in zip(records, RECORDINGS, strict=True):
    values = episode_values(src, row, lock)
    path = dst / f"{lock['id']}.npz"
    if not path.exists():
      with NamedTemporaryFile(dir=dst) as tmp:
        np.savez(tmp, **values)
        tmp.flush()
        try:
          os.link(tmp.name, path)
        except FileExistsError:
          pass
    with np.load(path, allow_pickle=False) as z:
      if set(z.files) != set(values) or any(
        not np.array_equal(z[k], v) for k, v in values.items()
      ):
        raise ValueError(f"Changed validation input {path}")
    rows.append(
      dict(
        id=lock["id"],
        order=int(row["order"]),
        cohort=NAME,
        split="validation",
        session=lock["session"],
        input=str(path.resolve()),
        input_sha256=sha(path),
        source_sha256=lock["sha256"],
        samples=lock["ticks"],
        ticks=lock["ticks"] - 1 + TAIL_NS // TICK,
        resampling=METHOD,
      )
    )
  if sum(r["samples"] for r in rows) != 871224 or len(rows) != 68:
    raise ValueError("Incomplete Validation68")
  return rows
