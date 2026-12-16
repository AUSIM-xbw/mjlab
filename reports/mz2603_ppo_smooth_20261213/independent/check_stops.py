"""Read only. Check settling times over 27 definitions without changing selection."""

import csv
import hashlib
import io
import json
import sys
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np


def sha(data):
  return hashlib.sha256(data).hexdigest()


def check(ok, label):
  if not ok:
    raise ValueError(label)


def speed(hand):
  linear = np.linalg.norm(np.diff(hand[:, :3], axis=0), axis=1) * 200000
  q = hand[:, 3:]
  q /= np.linalg.norm(q, axis=1)[:, None]
  chord = np.minimum(
    np.linalg.norm(q[1:] - q[:-1], axis=1),
    np.linalg.norm(q[1:] + q[:-1], axis=1),
  )
  return np.stack((linear, 800 * np.arcsin(chord / 2)))


def settle(data, linear, angular, duration_ms):
  width = duration_ms // 5
  still = (data[:, 0] < linear) & (data[:, 1] < angular)
  intervals = np.lib.stride_tricks.sliding_window_view(still, width, axis=1)
  found = intervals.all(axis=2)
  return np.where(found.any(axis=1), found.argmax(axis=1) * 5, 1500)


def scan(root):
  manifest = (root / "ARTIFACT_MANIFEST.json").read_bytes()
  files = json.loads(manifest)["files"]

  def verified(rel):
    data = (root / rel).read_bytes()
    check(sha(data) == files[rel]["sha256"], rel)
    return data

  traces = defaultdict(dict)
  for cohort in ("fixed", "new"):
    raw = verified(f"report/stops-{cohort}.csv")
    recipe = json.loads(verified(f"endurance/stops/{cohort}/recipe.json"))
    check(not recipe["test_opened"] and not recipe["teacher_calls"], cohort)
    cuts = {str(r["id"]): r for r in recipe["rows"]}
    for row in csv.DictReader(io.StringIO(raw.decode())):
      case = int(row["case"])
      tag, k = row["tag"], row["key"]
      r = cuts[k]
      index = (tag, row["variant"])
      check(r["case"] == case and r["condition"] == index[1], index)
      check("LR"[r["side"]] == row["side"] and case not in traces[index], case)
      pack = verified(f"endurance/stops/{cohort}/{tag}/{k}.npz")
      with np.load(io.BytesIO(pack), allow_pickle=False) as f:
        t = f["body_state_ns"]
        check(np.all(np.diff(t) == 5_000_000), k)
        i = int(np.searchsorted(t, r["source_ns"]))
        check(0 <= t[i] - r["source_ns"] < 5_000_000, k)
        j = 38 + 7 * r["side"]
        series = speed(f["body_state"][i : i + 301, j : j + 7].astype(float))
      check(series.shape == (2, 300) and np.isfinite(series).all(), k)
      original = int(row["first_quiet_ms"] or 1500)
      traces[index][case] = (series, original)
  check(len(traces) == 18, len(traces))
  values = {}
  for key, trace in traces.items():
    check(sorted(trace) == list(range(1, 97)), key)
    data, ref = zip(*(trace[i] for i in sorted(trace)), strict=True)
    values[key] = np.stack(data)
    check(np.array_equal(settle(values[key], 50, 0.25, 100), ref), key)
  results = []
  for variant in ("both", "one", "repeat"):
    for v, w, ms in product((35, 50, 75), (0.15, 0.25, 0.35), (50, 100, 150)):
      times = {
        tag: settle(x, v, w, ms) for (tag, arm), x in values.items() if arm == variant
      }
      ref = times["H50"]
      for tag, x in sorted(times.items()):
        results.append(
          dict(
            variant=variant,
            linear_mm_s=v,
            angular_rad_s=w,
            duration_ms=ms,
            tag=tag,
            median_ms=float(np.median(x)),
            h50_median_ms=float(np.median(ref)),
            missed=int(np.sum(x == 1500)),
            by300=int(np.sum(x <= 300)),
            earlier=int(np.sum(x < ref)),
            later=int(np.sum(x > ref)),
            paired_median_delta_ms=float(np.median(x - ref)),
          )
        )
  return {
    "script_sha256": sha(Path(__file__).read_bytes()),
    "manifest_sha256": sha(manifest),
    "traces_checked": sum(map(len, traces.values())),
    "method": "First sustained quiet window in 1500 ms. Misses assigned 1500 ms for ranks. Equal weight for the 96 cases. No Trial re-selection.",
    "grid": results,
  }


if __name__ == "__main__":
  print(json.dumps(scan(Path(sys.argv[1])), indent=2, allow_nan=False))
