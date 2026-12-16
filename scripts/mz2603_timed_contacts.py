"""Attribute flagged GPU contact ticks to candidate body pairs in CPU snapshots.

Each GPU tick spans five physics substeps. A pose at its endpoint cannot recover
the full history. The official count always comes from the GPU sensor.
"""

import argparse
from collections import Counter
from pathlib import Path

import mujoco
import numpy as np

from mjlab.asset_zoo.robots.mz2603 import PUBLIC_JOINT_NAMES
from mjlab.asset_zoo.robots.mz2603.mz2603_constants import get_spec
from mjlab.tasks.mz2603_distillation.unified.timed.corpus import dump, read, sha


def attribute(model, data, idx, q):
  data.qpos[idx] = q
  mujoco.mj_fwdPosition(model, data)
  contacts = [c for c in data.contact if c.dist < 0]
  if not contacts:
    return "no_endpoint_overlap"
  deepest = min(contacts, key=lambda c: c.dist)
  pair = [model.geom(g).name for g in deepest.geom]
  return " / ".join(sorted(pair))


def analyze(study, cohort, run, tag):
  root = study / "rollouts" / run / cohort / tag
  dest = study / "scores" / run / cohort / tag
  report = read(dest / "report.json")
  model = get_spec(hold_roll=True).compile()
  data = mujoco.MjData(model)
  mujoco.mj_resetDataKeyframe(model, data, 0)
  idx = [model.joint(j).qposadr[0] for j in PUBLIC_JOINT_NAMES]
  counts = Counter()
  by_record: list[dict] = []
  for num in report["ids"]:
    score = read(dest / (str(num) + ".json"))
    if not score["counts"]["self_contact_gt1mm_ticks"]:
      continue
    path = root / str(num) / "waveform.npz"
    if sha(path) != score["sha256"]:
      raise ValueError("Waveform changed")
    with np.load(path) as w:
      depth = w["penetration_mm"]
      ticks = np.flatnonzero(depth > 1)
      q = w["body_state"][ticks + 1, : len(idx)]
      pairs = Counter(attribute(model, data, idx, v) for v in q)
      counts.update(pairs)
      by_record.append(
        dict(
          id=num,
          count=len(ticks),
          max_mm=float(depth.max()),
          max_at_s=float(w["body_state_ns"][depth.argmax() + 1] / 1e9),
          longest_ms=score["longest_contact_ms"],
          pairs=dict(pairs),
        )
      )
  assert counts.total() == report["counts"]["self_contact_gt1mm_ticks"]
  out = dict(
    sensor_gt1mm=counts.total(),
    deepest_pair_at_endpoint=dict(counts.most_common()),
    recordings=sorted(by_record, key=lambda row: row["count"], reverse=True),
  )
  dump(dest / "contact_endpoints.json", out)
  print(tag, cohort, counts.total(), counts.most_common(5))


if __name__ == "__main__":
  parser = argparse.ArgumentParser()
  parser.add_argument("study", type=Path)
  parser.add_argument("cohort", choices=["fixed", "new"])
  parser.add_argument("run")
  parser.add_argument("tag")
  args = parser.parse_args()
  analyze(args.study, args.cohort, args.run, args.tag)
