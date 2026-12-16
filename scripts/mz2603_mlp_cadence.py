"""Quantify native track/hold/brake changes when replaying original arrivals."""

import argparse
from pathlib import Path

import numpy as np

from mjlab.tasks.mz2603_distillation.unified.timed.corpus import dump, read, sha


def cadence(root):
  protocol = read(root / "freeze/protocol.json")
  summary = {}
  for cohort, rows in protocol["validation"].items():
    metrics = {}
    for mode in ("canonical", "original"):
      values = []
      intervals = []
      for row in rows:
        if mode == "canonical":
          path = row["A0"]["path"]
          digest = row["A0"]["sha256"]
          source = Path(protocol["base"]) / "reference" / cohort / f"{row['id']}.npz"
          input_sha = row["sha256"]
        else:
          meta = read(root / "runs/rawTeacher/Teacher" / f"{row['id']}.json")
          assert meta["complete"] and meta["source_sha256"] == row["source_sha256"]
          path = meta["pack"]
          digest = meta["sha256"]
          source = meta["input"]
          input_sha = meta["input_sha256"]
        assert sha(path) == digest and sha(source) == input_sha
        with np.load(path) as f, np.load(source) as inp:
          status = f["status"] if mode == "canonical" else f["teacher"][:, 64:80]
          assert status.shape == (len(f["decision_ns"]), 16)
          intervals.append(np.diff(inp["target_stamp_ns"]) * 1e-6)
          values.append(status.astype(np.int8))
      states = np.concatenate(values)
      metrics[mode] = dict(
        ticks=len(states),
        source_p50_ms=float(np.median(np.concatenate(intervals))),
        all_tracking=int((states == 1).all(1).sum()),
        any_braking=int((states == 3).any(1).sum()),
        any_hold=int((states == 2).any(1).sum()),
        per_axis=np.bincount(states.flatten(), minlength=5).tolist(),
      )
      print(cohort, mode, metrics[mode])
    summary[cohort] = metrics
  return summary


if __name__ == "__main__":
  parser = argparse.ArgumentParser()
  parser.add_argument("root", type=Path)
  args = parser.parse_args()
  dump(args.root / "reports/arrival_status.json", cadence(args.root))
