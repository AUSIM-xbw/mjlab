"""Paths, units and lossless numeric shards shared by all production passes."""

import os
from pathlib import Path

import numpy as np
from benchmark_v1.common import read, sha, table

ROOT = Path(os.environ["P02"])
OUT = ROOT / "review"
Z = Path(os.environ["Z"])
PRIOR = Path(os.environ["PB"])
LIBRARY = ROOT / "bank"
REFERENCE = Z / "benchmark/L2"
BENCH = Path(os.environ["BENCH"]) / "manifests"
RUNTIME = read(Z / "p01/review/p2_runtime.json")
SEED = 260220261222
N = 4000
DT = 5_000_000
HANDS = ("left", "right")
AX = np.r_[0, 1, 3:17]
BATCHES = [f"B{i:02}" for i in range(1, 5)]
LEVELS = ["small", "medium", "large"]
PARTS = ["local", "multi", "waist", "coupled", "bimanual"]
LIN = [5, 20, 100, 300, 800, 1500]
ANG = [5, 15, 30, 90, 180]


def stage(batch):
  return ROOT / ("dev" if batch == "DEV" else "formal") / batch


def artifact(path, **a):
  path.parent.mkdir(parents=True, exist_ok=True)
  part = path.with_suffix(".partial")
  with part.open("wb") as f:
    np.savez(f, **a)
  part.replace(path)
  return sha(path)


def packed(path, **arrays):
  """Single-trajectory compressed NPZ. No cross-trajectory dictionaries."""
  path.parent.mkdir(parents=True, exist_ok=True)
  part = path.with_suffix(".part")
  with part.open("wb") as f:
    np.savez_compressed(f, **arrays)
  part.replace(path)
  return sha(path)


def pose_key(p):
  # Base XYZ in m, tool +Z direction on 6 equal-height bands x 8 azimuths.
  x, y, z, w = np.moveaxis(p[..., 3:], -1, 0)
  u, v, h = 2 * (x * z + y * w), 2 * (y * z - x * w), 1 - 2 * (x * x + y * y)
  phi = np.where(u * u + v * v > 1.0e-24, np.arctan2(v, u), 0.0)
  east = np.stack((-np.sin(phi), np.cos(phi), np.zeros_like(phi)), axis=-1)
  north = np.cross(east, np.stack((u, v, h), -1))
  tool = np.stack(
    (1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)), -1
  )
  turn = np.arctan2((east * tool).sum(-1), (north * tool).sum(-1))

  def b(a, n):
    return (np.floor((a + np.pi) * (n / (2 * np.pi))) % n).astype("i2")

  d = b(phi, 8) + 8 * np.clip(np.floor((h + 1) * 3), 0, 5).astype("i2")
  return np.concatenate(
    (np.floor(p[..., :3] * 40).astype("i2"), d[..., None], b(turn, 12)[..., None]), -1
  )


def xyzcode(key, step):
  x, y, z = np.moveaxis(key[..., :3].astype("i8") // step + 256, -1, 0)
  return (x * 512 + y) * 512 + z


def region(p):
  return np.where(p < 0, 0, np.where(p < 0.025, 1, 2))


def rated(x, cuts):
  return np.where(
    x <= 1e-5, 0, 1 + np.searchsorted(cuts, np.round(x, 7), side="right")
  ).astype("i1")


def runs(x):
  ix = np.flatnonzero(np.diff(np.r_[False, x, False]))
  return ix.reshape(-1, 2)


def offset(x):
  return int(max(np.diff(runs(x), axis=1).ravel(), default=0))


def environment():
  import sys

  return {
    m: str(Path(str(u.__file__)).resolve())
    for m, u in list(sys.modules.items())
    if getattr(u, "__file__", None)
    and m.split(".")[0]
    in (
      "mjlab",
      "p02",
      "p01",
      "p01b",
      "a2",
      "pilot06",
      "benchmark_v1",
      "mz2603_mlp_collect",
    )
  }


def indexes(path, items):
  table(path, items)
  return dict(path=path, sha256=sha(path), count=len(items))


def caltime():
  return float(read(REFERENCE / "calibration/A2.json")["tau_ms"])


def cases_of(batch):
  from benchmark_v1.common import checked

  root = stage(batch)
  return read(checked(root / "manifest.json", read(root / "freeze.json")["sha256"]))[
    "cases"
  ]


def target(c):
  from dataclasses import replace

  from benchmark_v1.common import episode

  ep = episode(stage(c["batch_id"]), c)
  if c.get("initial_override"):
    ep = replace(ep, q0=np.array(c["q0"]))
  assert np.array_equal(ep.q0, c["q0"])
  return ep
