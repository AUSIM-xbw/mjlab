"""Content and clock contracts for P1. T03 supplies only input files and frozen assets."""

import csv
import gzip
import hashlib
import json
import os
from pathlib import Path

import numpy as np

DT = 5_000_000
HANDS = ("left", "right")
MODELS = ("A1", "H50")
SOURCE = Path(os.environ["T03"]) / "references/P1"
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SUITES = ("Calibration8", "B1", "B2", "B3", "B4")
B1 = (
  570000,
  730000,
  130000,
  1320000,
  2950000,
  3050000,
  2030000,
  1300000,
  2560000,
  930000,
)


def sha(p):
  with open(p, "rb") as f:
    return hashlib.file_digest(f, "sha256").hexdigest()


def read(p):
  return json.loads(Path(p).read_text())


def clean(o):
  if isinstance(o, Path):
    return str(o)
  if isinstance(o, np.ndarray):
    return o.tolist()
  if isinstance(o, np.generic):
    return o.item()
  raise TypeError(type(o))


def digest(o):
  return hashlib.sha256(
    json.dumps(o, sort_keys=True, default=clean, allow_nan=False).encode()
  ).hexdigest()


def save(p, data):
  p.parent.mkdir(exist_ok=True, parents=True)
  t = p.with_suffix(".part")
  t.write_text(
    json.dumps(data, ensure_ascii=False, indent=2, default=clean, allow_nan=False)
    + "\n"
  )
  t.replace(p)


def table(p, rows):
  p.parent.mkdir(exist_ok=True, parents=True)
  rows = list(rows)
  with (gzip.open if p.suffix == ".gz" else open)(
    p, "wt", encoding="utf8", newline=""
  ) as f:
    w = csv.DictWriter(
      f, fieldnames=list(dict.fromkeys(k for x in rows for k in x)), lineterminator="\n"
    )
    w.writeheader()
    w.writerows(rows)


def rows(p):
  with (gzip.open if p.suffix == ".gz" else open)(
    p, "rt", encoding="utf8", newline=""
  ) as f:
    return list(csv.DictReader(f))


def checked(p, h):
  p = Path(p)
  if sha(p) != h:
    raise ValueError(f"Invalid content {p}")
  return p


def load(p):
  with np.load(p, allow_pickle=False) as z:
    return dict(z)


def wavepath(dest, model, c):
  return dest / "waves" / model / c["suite"] / (c["id"] + ".npz")


def input_path(folder, c):
  return folder / c["input"]


def episode(folder, c):
  from mjlab.tasks.mz2603_distillation.dataset import Episode, read_npz

  f = checked(input_path(folder, c), c["input_sha256"])
  if c["suite"] == "B1":
    return read_npz(f)
  x = load(f)
  return Episode(
    "BenchmarkV1",
    1_000_000_000,
    0,
    "synthetic",
    x["stamp_ns"],
    x["available_ns"],
    x["poses"],
    x["q0"],
    x["v0"],
    None,
  )


def angle(a, b):
  # Quaternion double cover. Inputs xyzw.
  dot = (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1))
  return np.rad2deg(2 * np.arccos(np.clip(abs(dot), 0, 1)))


def norm(x):
  return np.linalg.norm(x, axis=-1)
