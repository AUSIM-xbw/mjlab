"""Check if exact preview and nominal state suffice for a simple supervised law."""

import argparse
import json
from pathlib import Path

import numpy as np
import yaml
from mz2603_collect import CONTROLLER_CONFIG
from mz2603_root_cause_baseline import FIXED, STAGE
from mz2603_root_cause_feedback import action_comparison

from mjlab.tasks.mz2603_distillation.commands import AXES, JOINT_NAMES
from mjlab.tasks.mz2603_distillation.sequence_dataset import reference_labels

N = len(JOINT_NAMES)
WIDTH = 26  # 12 future q/v errors, previous execution a, and intercept.


def limits():
  config = yaml.safe_load(CONTROLLER_CONFIG.read_text())["/**"]["ros__parameters"]
  joints = config["trajectory_mpc"]["common"]["joints"]
  return (
    np.array([joints[name]["max_acceleration"] for name in JOINT_NAMES]),
    np.array([joints[name]["max_velocity"] for name in JOINT_NAMES]),
  )


def stream(paths, start, stop, stride):
  cols = (
    "decision_ns",
    "reference_count",
    "reference_stamp_ns",
    "reference_position",
    "reference_velocity",
    "position_start",
    "velocity_start",
    "previous_acceleration",
    "acceleration",
    "label_valid",
    "body_state",
  )
  offset = 0
  for path in paths:
    with np.load(path, allow_pickle=False) as w:
      length = len(w["decision_ns"])
      sampled = slice(max(0, start - offset), min(length, stop - offset), stride)
      if offset < stop and offset + length > start:
        yield {k: w[k][sampled] for k in cols}
      offset += length


def features(data):
  q_ref, v_ref, matches = reference_labels(data)
  q, v = data["position_start"], data["velocity_start"]
  prev_a = data["previous_acceleration"]
  x = np.concatenate(
    (
      (q_ref - q[:, None])[:, 1:].transpose(0, 2, 1),
      (v_ref - v[:, None])[:, 1:].transpose(0, 2, 1),
      prev_a[..., None],
      np.ones_like(prev_a)[..., None],
    ),
    axis=-1,
  )
  return x, matches.all(axis=1) & data["label_valid"]


def fit(catalog, rng, max_per_origin):
  rows = json.loads(catalog.read_text())
  by_origin = {}
  for row in rows:
    by_origin.setdefault(row["origin"], []).append(row)
  draw = [
    group[int(i)]
    for group in by_origin.values()
    for i in rng.choice(len(group), size=min(max_per_origin, len(group)), replace=False)
  ]
  gram = np.zeros((N, WIDTH, WIDTH))
  rhs = np.zeros((N, WIDTH))
  used = np.zeros(N, int)
  a_limit, v_limit = limits()
  for row in draw:
    files = sorted(Path(row["path"]).glob("trace_*.npz"))
    for data in stream(files, row["start"], row["end"], 4):
      x, valid = features(data)
      y = data["acceleration"]
      valid &= (np.abs(y) < a_limit - 0.1) & (
        np.abs(data["velocity_start"]) < v_limit - 0.4
      )
      for axis in range(N):
        z, t = x[valid[:, axis], axis], y[valid[:, axis], axis]
        gram[axis] += z.T @ z
        rhs[axis] += z.T @ t
        used[axis] += len(t)
  weights = np.linalg.solve(gram + np.eye(WIDTH) * 1e-3, rhs[..., None])[..., 0]
  return weights, used, [row["id"] for row in draw]


def evaluate(weights, root, ids):
  data = []
  rows = {}
  a_limit, v_limit = limits()
  for rec in ids:
    out = []
    path = root / str(rec)
    summary = json.loads((path / "meta.json").read_text())
    if summary["result"] != "complete":
      raise ValueError(f"Missing completed B0 recording {rec}")
    for piece in stream(sorted(path.glob("trace_*.npz")), 0, summary["ticks"], 1):
      x, mask = features(piece)
      predicted = np.einsum("tjk,jk->tj", x, weights)
      teacher = piece["acceleration"]
      free = (np.abs(teacher) < a_limit - 0.1) & (
        np.abs(piece["velocity_start"]) < v_limit - 0.4
      )
      gap = np.sqrt(
        np.mean((piece["position_start"] - piece["body_state"][:, AXES]) ** 2, axis=-1)
      )
      out.append((predicted, teacher, mask, free, gap))
    batch = tuple(map(np.concatenate, zip(*out, strict=True)))
    data.append(batch)
    rows[str(rec)] = score(*batch)
  return {
    "pooled": score(*map(np.concatenate, zip(*data, strict=True))),
    "recordings": rows,
  }


def score(predicted, teacher, mask, free, gap):
  return {
    name: action_comparison(predicted, teacher, subset)
    for name, subset in {
      "all_full_grid": mask,
      "interior": mask & free,
      "constrained_candidate": mask & ~free,
      "nominal_feedback_gap_at_least_0p1_rad": mask & (gap[:, None] >= 0.10),
      "nominal_feedback_gap_below_0p1_rad": mask & (gap[:, None] < 0.10),
    }.items()
  }


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--root", type=Path, default=STAGE / "root_cause")
  parser.add_argument("--ids", nargs="+", type=int, default=list(FIXED))
  args = parser.parse_args()
  seed = 26040833
  weights, used, indices = fit(
    args.root / "training/catalog.json", np.random.default_rng(seed), 48
  )
  np.savez_compressed(
    args.root / "linear_control_probe.npz", weights=weights, train_indices=indices
  )
  result = {
    "seed": seed,
    "axes": JOINT_NAMES,
    "train_catalog_indices": indices,
    "train_axis_labels": used.tolist(),
    "validation": evaluate(weights, args.root / "oracle/B0", args.ids),
    "notes": "48 Train windows per source at most, sampling every fourth tick. Diagonal fit with exact full grid and interior labels. Output is never executed or clipped.",
  }
  (args.root / "linear_control_probe.json").write_text(
    json.dumps(result, indent=2, allow_nan=False) + "\n"
  )


if __name__ == "__main__":
  main()
