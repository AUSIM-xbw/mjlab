"""Reproduce the motion-stratified 15-source Unified Policy Train cohort."""

import argparse
import hashlib
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np
from rosbags.rosbag2 import Reader
from rosbags.typesys import Stores, get_typestore

from mjlab.tasks.mz2603_distillation.unified.observation import JOINT_NAMES

if TYPE_CHECKING:
  from rosbags.typesys.stores.ros2_humble import sensor_msgs__msg__JointState

FEATURES = ("duration_s", "bilateral_direction_excursion_rad", "arm_speed_rad_s")
PILOT_IDS = {329, 334, 664, 801, 1149, 1197}
SEED = 26031208
# Midpoint of both arm1 axes in the neutral source URDF waist configuration.
SHOULDER_MIDPOINT_M = np.array([0.00073909, 0.0, 0.5066906350947])


def measured_features(row):
  store = get_typestore(Stores.ROS2_HUMBLE)
  waist, arm_speed = [], []
  last_stamp = -1
  names, indices = None, None
  with Reader(Path(row["source"])) as reader:
    topics = [
      c
      for c in reader.connections
      if c.topic == "/body_state" and c.msgtype == "sensor_msgs/msg/JointState"
    ]
    if not topics:
      return row | {"excluded": "No measured body-state stream"}
    for connection, _, raw in reader.messages(connections=topics):
      msg = cast(
        "sensor_msgs__msg__JointState", store.deserialize_cdr(raw, connection.msgtype)
      )
      stamp = int(msg.header.stamp.sec) * 1_000_000_000 + int(msg.header.stamp.nanosec)
      if stamp <= last_stamp or not (
        len(msg.position) == len(msg.velocity) == len(msg.name)
      ):
        continue
      if msg.name != names:
        names = msg.name
        indices = (
          np.array([names.index(name) for name in JOINT_NAMES])
          if set(JOINT_NAMES) <= set(names)
          else None
        )
      if indices is None:
        continue
      q, v = msg.position[indices[:2]], msg.velocity[indices[2:]]
      if np.isfinite(q).all() and np.isfinite(v).all():
        waist.append(q)
        arm_speed.append(np.max(np.abs(v)))
        last_stamp = stamp
  if not arm_speed:
    return row | {"excluded": "No finite measured waist and arm-speed samples"}
  width = np.diff(np.quantile(waist, (0.05, 0.95), axis=0), axis=0).ravel()
  return row | {
    "body_state_rows": len(arm_speed),
    "duration_s": row["source_duration_ns"] / 1e9,
    "waist_yaw_90pct_range_rad": float(width[0]),
    "waist_pitch_90pct_range_rad": float(width[1]),
    "waist_excursion_rad": float(max(width)),
    "arm_speed_rad_s": float(np.quantile(arm_speed, 0.95)),
  }


def workspace_features(path):
  with np.load(path, allow_pickle=False) as source:
    valid = source["original_target_valid"][:, :2].all(axis=1)
    center = source["original_poses"][valid, :2, :3].mean(axis=1) - SHOULDER_MIDPOINT_M
  x, y, z = center[np.linalg.norm(center, axis=1) > 1e-3].T
  if len(x) < 2:
    return {}
  azimuth = np.arctan2(y, x)
  center_angle = np.angle(np.exp(1j * azimuth).mean())
  azimuth = np.angle(np.exp(1j * (azimuth - center_angle)))
  elevation = np.arctan2(z, np.hypot(x, y))
  a, e = (float(np.diff(np.quantile(v, (0.05, 0.95)))[0]) for v in (azimuth, elevation))
  return {
    "bilateral_original_pose_rows": len(x),
    "azimuth_90pct_range_rad": a,
    "elevation_90pct_range_rad": e,
    "bilateral_direction_excursion_rad": max(a, e),
  }


def freeze_selection(rows):
  bins = {"duration_s": [60, 65]} | {
    key: np.quantile([row[key] for row in rows], (1 / 3, 2 / 3)).tolist()
    for key in FEATURES[1:]
  }
  for row in rows:
    row["bin"] = [
      int(np.searchsorted(bins[key], row[key], side="right")) for key in FEATURES
    ]
  remaining, chosen = rows.copy(), []
  cross, counts, dates = Counter(), Counter(), Counter()

  def priority(row):
    stratum = tuple(row["bin"])
    marginal = [counts[i, b] for i, b in enumerate(stratum)]
    date = Path(row["source"]).parts[-6]
    tie = hashlib.sha256(f"{SEED}/{row['source_sha256']}".encode()).hexdigest()
    return cross[stratum], max(marginal), sum(marginal), dates[date], tie

  for _ in range(15):
    picked = min(remaining, key=priority)
    remaining.remove(picked)
    chosen.append(picked | {"priority_at_selection": priority(picked)})
    cross[tuple(picked["bin"])] += 1
    for axis, index in enumerate(picked["bin"]):
      counts[axis, index] += 1
    dates[Path(picked["source"]).parts[-6]] += 1
  return {
    "features_in_bin_order": FEATURES,
    "bin_thresholds": bins,
    "tie_break_seed": SEED,
    "rule": "Prefer least-covered cross-bin, then balance marginal bins and dates. Fixed source SHA resolves ties.",
    "eligible_count": len(rows),
    "all_eligible_axis_bin_counts": {
      key: [sum(r["bin"][i] == b for r in rows) for b in range(3)]
      for i, key in enumerate(FEATURES)
    },
    "distinct_selected_joint_bins": len(cross),
    "selected_axis_bin_counts": {
      key: [counts[i, b] for b in range(3)] for i, key in enumerate(FEATURES)
    },
    "selected": chosen,
    "raw_candidates": rows,
  }


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--prepared-train", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument("--workers", type=int, default=6)
  args = parser.parse_args()
  index = args.prepared_train / "selection.json"
  index_data = index.read_bytes()
  sources = json.loads(index_data)
  if len(sources) != 341 or {r["split"] for r in sources} != {"train"}:
    raise ValueError("Expected the frozen 341-source Train selection")
  with ProcessPoolExecutor(max_workers=args.workers) as workers:
    measured = list(workers.map(measured_features, sources))
  max_waist = max(r["waist_excursion_rad"] for r in measured if "excluded" not in r)
  if max_waist > 0.01:
    raise ValueError(
      "The source no longer matches the near-zero measured waist profile"
    )
  eligible = []
  for row in measured:
    if row["id"] in PILOT_IDS or "excluded" in row:
      continue
    geometry = workspace_features(args.prepared_train / row["input"])
    if geometry:
      eligible.append(row | geometry)
  if len(eligible) < 15:
    raise ValueError(
      "Need at least fifteen distinct recordings with valid raw features"
    )
  result = {
    "frozen": True,
    "scope": "Train only. Uses recorded duration, measured arm speed and original bilateral pose geometry.",
    "prepared_train_index_sha256": hashlib.sha256(index_data).hexdigest(),
    "excluded_prior_pilot_or_smoke_ids": sorted(PILOT_IDS),
    "source_count": len(sources),
    "all_raw_measured_waist_max_rad": max_waist,
    "geometry_proxy": "Maximum P95-P05 azimuth or elevation of the wrist midpoint relative to the neutral shoulder midpoint.",
    "shoulder_midpoint_m": SHOULDER_MIDPOINT_M.tolist(),
  } | freeze_selection(eligible)
  with args.out.open("x") as store:
    store.write(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
  main()
