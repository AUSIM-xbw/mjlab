"""Validate a clean Git preview, including its portable CSV and binary samples."""

import argparse
import base64
import csv
import gzip
import json
from pathlib import Path

import numpy as np

from .shared import ROLES, check, read, sealed, sha, table


def unpack(spec, compressed):
  dtype, shape, raw = spec
  data = base64.b64decode(raw, validate=True)
  return np.frombuffer(gzip.decompress(data) if compressed else data, dtype).reshape(
    shape
  )


def packet(root, key, prefix):
  text = (root / "data" / f"{key}.js").read_text().strip()
  if not text.startswith(prefix) or not text.endswith(")"):
    raise ValueError(f"Bad packet {key}")
  return json.loads(text[len(prefix) : -1])


def evidence(root, info, clip):
  key = clip["event_id"]
  data = packet(root, key, "window.accept68(")
  if data["key"] != key or not data["compressed"]:
    raise ValueError(key)
  arrays = {k: unpack(v, True) for k, v in data["fields"].items()}
  grid = np.arange(data["offset"], data["end"] + 1) * 5
  mask = (grid >= clip["start_ms"]) & (grid < clip["end_ms"])
  with gzip.open(root / f"samples/{key}.csv.gz", "rt") as f:
    records = list(csv.DictReader(f))
  if len(records) != 4 * len(grid):
    raise ValueError("CSV missing samples")
  for i, name in enumerate(["Target", *info["models"]]):
    rows = records[i::4]
    for t, row in zip(grid, rows, strict=True):
      if (
        row["event_id"],
        row["controller"],
        int(row["t_ms"]),
        int(row["id"]),
        row["session"],
      ) != (key, name, t, clip["id"], clip["session"]):
        raise ValueError(key)
    prefix = f"{i - 1}_"
    pose = arrays[prefix + "pose" if i else "target"]
    m = min(len(pose), len(grid))
    pose_csv = np.asarray(
      [
        [
          r[f"{h}_{k}"]
          for h in ("left", "right")
          for k in ("x", "y", "z", "qx", "qy", "qz", "qw")
        ]
        for r in rows[:m]
      ],
      dtype=float,
    )
    np.testing.assert_array_equal(pose_csv, pose[:m].reshape(m, 14))
    if i == 0:
      continue
    for col in ("q", "aux", "v", "cmd", "pre", "raw", "selected", "waist", "reward"):
      if prefix + col not in arrays:
        continue
      y = arrays[prefix + col]
      samples = np.asarray(
        [[r[f"{col}_{j}"] for j in range(y.shape[1])] for r in rows[: len(y)]],
        dtype=float,
      )
      np.testing.assert_array_equal(samples, y)
    result = dict(
      event_id=key,
      id=clip["id"],
      session=clip["session"],
      hand=clip["hand"],
      start_ms=clip["start_ms"],
      end_ms=clip["end_ms"],
      controller=name,
      ticks=int(mask.sum()),
      coverage=clip["coverage"],
    )
    if (
      prefix + "flags" in arrays
      and len(arrays[prefix + "flags"]) >= np.flatnonzero(mask)[-1] + 1
    ):
      flags = arrays[prefix + "flags"]
      take = np.flatnonzero(mask)
      for j, label in enumerate(info["flags"]):
        if label != "ik_failure" or i == 1:
          result[label + "_ticks"] = int(flags[take, j].sum())
      cmd = arrays[prefix + "cmd"][take]
      change = abs(cmd[:, 48:64] - arrays[prefix + "raw"][take])
      result["max_correction_rad_s2"] = float(change.max())
      result["axis"] = (
        info["axes"][int(change.max(0).argmax())] if result["corrected_ticks"] else None
      )
      for axis, field in enumerate(["yaw", "pitch"]):
        result[field + "_range_rad"] = np.ptp(
          arrays[prefix + "q"][np.r_[take, take[-1] + 1], axis]
        )
      result["B0"] = arrays[prefix + "reward"][take, 0].mean()
    yield result


def verify(root, dest):
  products = sealed(root / "products.json")
  site = sealed(root / "site.json")
  for bundle in (products, site):
    for rel, digest in bundle["files"].items():
      check(root / rel, digest)
  check(root / "products.json", read(root / "verification.json")["products"])
  info = read(root / "review.json")
  rows = read(root / "manifest.json")["rows"]
  if len(info["models"]) != len(ROLES) or len(info["matrix"]) != len(ROLES) * len(rows):
    raise ValueError("Incomplete summary")
  for row in rows:
    idx = row["id"]
    frame = packet(root, f"{idx}-overview", f"window.overview68({idx},")
    ticks = frame["ticks"]
    if ticks[0] != 0 or ticks[-1] != row["samples"] - 1 or np.any(np.diff(ticks) <= 0):
      raise ValueError("Bad overview times")
    for key, width, count in [("xyz", 6, 4), ("joints", 19, 3)]:
      if len(frame[key]) != count:
        raise ValueError("Missing layer")
      for spec in frame[key]:
        a = unpack(spec, False)
        if len(a) > len(ticks) or a.shape[1] != width or not np.isfinite(a).all():
          raise ValueError(key)
  by_id = {x["event_id"]: x for x in info["clips"] if x["preview"]}
  signals = [r for key in info["preview"] for r in evidence(root, info, by_id[key])]
  if dest:
    table(dest, signals)
  print(
    "Preview checked",
    len(rows),
    "overviews",
    len(by_id),
    "clips",
    sha(root / "site.json"),
  )


if __name__ == "__main__":
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("root", type=Path)
  p.add_argument("--signals", type=Path)
  args = p.parse_args()
  verify(args.root, args.signals)
