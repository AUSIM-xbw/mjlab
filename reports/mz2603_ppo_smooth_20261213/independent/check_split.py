"""Read-only duplicate-motion screen on Train and development Validation. Never read Test.

View a second of each individual hand, each possible starting index, on the
existing 5 ms input grid. Keep complete, finite xyz windows whose 250 ms anchors
include at least 50 mm of displacement from the first point. Compare all 201
rounded positions for any two windows with matching fingerprints. An empty
intersection excludes copies under this precise rule only, not similar motions.
"""

import csv
import hashlib
import io
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def sha(path):
  return hashlib.sha256(path.read_bytes()).hexdigest()


def windows(t, p, h):
  pos = p[:, h, :3]
  valid = np.isfinite(pos).all(1)
  xyz = np.rint(np.where(valid[:, None], pos, 0) * 1000).astype(np.int64)
  ticks = np.r_[0, np.cumsum(np.diff(t) != 5_000_000)]
  gaps = np.r_[0, np.cumsum(~valid)]
  complete = (ticks[200:] == ticks[:-200]) & (gaps[201:] == gaps[:-201])
  first = xyz[:-200]
  far = np.zeros(len(first), bool)
  for j in (50, 100, 150, 200):
    d = xyz[j : j + len(first)] - first
    far |= np.einsum("ij,ij->i", d, d) >= 2500
  ids = np.flatnonzero(complete & far)
  # Fixed-size prefilter only. Same windows always produce the same keys.
  keys = np.full(len(ids), 14695981039346656037, dtype=np.uint64)
  for j in (0, 50, 100, 150, 200):
    for channel in xyz[ids + j].T:
      keys ^= channel.view(np.uint64)
      keys *= np.uint64(1099511628211)
  return xyz, ids, keys, int(complete.sum())


def scan(folder):
  manifest = folder / "ARTIFACT_MANIFEST.json"
  external = folder / "analysis/external_inputs.csv"
  index = json.loads(manifest.read_bytes())["files"]
  if sha(external) != index["analysis/external_inputs.csv"]["sha256"]:
    raise RuntimeError("Changed inputs inventory")
  with external.open(newline="") as f:
    refs = list(csv.DictReader(f))
  val = [r for r in refs if r["kind"] == "validation"]
  train = [r for r in refs if r["kind"] in ("train_used", "train_other")]
  if len(val) != 60 or len(train) != 3812:
    raise ValueError("Unexpected inventory")
  check = set(r["source_sha256"] for r in val) & set(r["source_sha256"] for r in train)
  if check:
    raise ValueError("Shared source")
  summary = defaultdict(Counter)
  known = [defaultdict(list), defaultdict(list)]
  archive = {}
  hits = []
  keyset = []
  for phase, items in (("validation", val), ("train", train)):
    if phase == "train":
      keyset = [np.array(sorted(m), dtype=np.uint64) for m in known]
      if not all(len(v) > 0 for v in keyset):
        raise ValueError("Empty reference")
    for step, row in enumerate(items):
      if step % 500 == 0:
        print(phase, step, len(hits), file=sys.stderr, flush=True)
      binary = Path(row["path"]).read_bytes()
      if hashlib.sha256(binary).hexdigest() != row["sha256"]:
        raise ValueError(row["path"])
      with np.load(io.BytesIO(binary), allow_pickle=False) as f:
        t = f["target_stamp_ns"]
        p = f["poses"]
      for h in (0, 1):
        xyz, starts, keys, available = windows(t, p, h)
        label = row["kind"] + "/" + ("left", "right")[h]
        counts = summary[label]
        counts["recordings"] += 1
        counts["continuous_windows"] += available
        counts["moving_windows"] += len(starts)
        rid = int(row["id"])
        if phase == "validation":
          archive[rid, h] = xyz
          for k, i in zip(keys.tolist(), starts.tolist(), strict=True):
            known[h][k].append((rid, i))
          continue
        where = np.searchsorted(keyset[h], keys)
        possible = np.where(keyset[h][np.minimum(where, len(keyset[h]) - 1)] == keys)[0]
        counts["anchor_matches"] += len(possible)
        for b in possible:
          begin = int(starts[b])
          for v, i in known[h][int(keys[b])]:
            if np.array_equal(archive[v, h][i : i + 201], xyz[begin : begin + 201]):
              hits.append(
                dict(
                  validation=v, validation_start=i, train=rid, train_start=begin, side=h
                )
              )
              counts["equal_window_pairs"] += 1
  return {
    "manifest_sha256": sha(manifest),
    "script_sha256": sha(Path(__file__)),
    "rule": "Same hand, sliding 201-packet 5ms window, all xyz finite, at least one quarter-second anchor >=50mm from the first after rounding xyz to the nearest mm. Exact comparison of all 201 xyz samples after a five-anchor prefilter. All Train files including unused portions. No train augmentations, no temporal warping, rotation ignored.",
    "source_digest_overlap": 0,
    "summary": summary,
    "full_matches": len(hits),
    "first_100_pairs": hits[:100],
  }


if __name__ == "__main__":
  print(json.dumps(scan(Path(sys.argv[1])), indent=2, allow_nan=False))
