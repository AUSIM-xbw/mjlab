"""Small I/O contracts shared across replay, standalone analysis and verification."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ROLES = ("teacher", "baseline", "candidate")
SIDES = ("left", "right")
METRICS = ("position_mm", "angle_deg", "aligned_mm", "aligned_deg", "delay_ms")
PAIRS = ((1, 0), (2, 1), (2, 0))
DT = 5_000_000


def sha(p):
  with Path(p).open("rb") as f:
    return hashlib.file_digest(f, "sha256").hexdigest()


def read(p):
  return json.loads(Path(p).read_text())


def check(p, digest):
  if sha(p) != digest:
    raise ValueError(f"Fingerprint mismatch: {p}")
  return Path(p)


def default(v):
  if isinstance(v, np.generic):
    return v.item()
  if isinstance(v, np.ndarray):
    return v.tolist()
  raise TypeError(type(v))


def encode(obj):
  return json.dumps(
    obj,
    sort_keys=True,
    default=default,
    allow_nan=False,
    ensure_ascii=False,
    separators=(",", ":"),
  )


def fingerprint(obj):
  return hashlib.sha256(encode(obj).encode()).hexdigest()


def save(p, obj):
  tmp = p.with_name(p.name + ".partial")
  tmp.write_text(
    json.dumps(obj, default=default, indent=2, allow_nan=False, ensure_ascii=False)
    + "\n"
  )
  tmp.replace(p)


def seal(p):
  p.with_suffix(".sha256").write_text(sha(p) + "  " + p.name + "\n")


def sealed(p):
  return read(check(p, p.with_suffix(".sha256").read_text().split()[0]))


def table(p, rows):
  keys = list(dict.fromkeys(k for r in rows for k in r))
  with p.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


def read_table(p):
  with p.open(encoding="utf-8-sig") as f:
    return list(csv.DictReader(f))


def load(p):
  with np.load(p, allow_pickle=False) as f:
    return dict(f)


def names(manifest):
  return [manifest["models"][role]["name"] for role in ROLES]


def cache_key(contract, model):
  # Candidate identity and analysis/display settings never affect a reference.
  return fingerprint([contract, model["name"], model["sha256"]])


def wave_path(dest, role, row):
  return dest / role / f"{row['id']}.npz"


def identity(row):
  return {k: row[k] for k in ("session", "id", "input_sha256")}


def verify_record(dest, m, role, row):
  p = wave_path(dest, role, row)
  meta = read(p.with_suffix(".json"))
  model = m["models"][role]
  expected = dict(
    identity(row),
    role=role,
    controller=model["name"],
    model_sha256=model["sha256"],
    key=cache_key(m["contract"], model),
  )
  if any(meta[k] != v for k, v in expected.items()):
    raise ValueError(f"Unpaired record {p}")
  check(p, meta["sha256"])
  return meta


def input_data(row):
  return load(check(row["input"], row["input_sha256"]))
