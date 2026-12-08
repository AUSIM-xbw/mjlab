"""Create separate 200 Hz synthetic target NPZs from historical recordings."""

import argparse
import json
from pathlib import Path

import numpy as np

from mjlab.asset_zoo.robots.mz2603 import PUBLIC_JOINT_NAMES
from mjlab.tasks.mz2603_distillation.commands import FRAME_NAMES, JOINT_NAMES
from mjlab.tasks.mz2603_distillation.dataset import discover_episodes, read_episode
from mjlab.tasks.mz2603_distillation.resampling import resample_pose_stream


def first_recorded_feedback(source, first_arrival):
  from rosbags.rosbag2 import Reader
  from rosbags.typesys import Stores, get_typestore

  store = get_typestore(Stores.ROS2_HUMBLE)
  with Reader(source) as bag:
    connections = [c for c in bag.connections if c.topic == "/body_state"]
    for conn, arrival, raw in bag.messages(
      connections=connections,
      start=first_arrival,
      stop=first_arrival + 100_000_000,
    ):
      msg = store.deserialize_cdr(raw, conn.msgtype)
      stamp = int(msg.header.stamp.sec) * 10**9 + int(msg.header.stamp.nanosec)
      if not 0 <= arrival - stamp <= 100_000_000:
        continue
      names = tuple(msg.name)
      if (
        set(JOINT_NAMES) <= set(names)
        and len(set(names)) == len(names)
        and len(msg.position) == len(msg.velocity) == len(names)
        and np.isfinite([msg.position, msg.velocity]).all()
      ):
        return {
          "joint_names": np.asarray(names),
          "q0": np.asarray(msg.position),
          "v0": np.asarray(msg.velocity),
          "initial_stamp_ns": np.asarray(stamp),
          "initial_available_ns": np.asarray(arrival),
        }
  return {}


def convert(source, output):
  episode = read_episode(source)
  stamps = episode.stamp_ns + episode.origin_ns
  arrivals = episode.available_ns + episode.origin_ns
  # The rotational waist target carries orientation even with NaN xyz.
  grid, available, poses = resample_pose_stream(
    stamps, arrivals, episode.poses, orientation_only=(2,)
  )

  def valid(pose):
    translation = np.isfinite(pose[..., :3]).all(-1)
    translation[:, 2] = True
    return (
      translation
      & np.isfinite(pose[..., 3:]).all(-1)
      & (np.linalg.norm(pose[..., 3:], axis=-1) > 1e-8)
    )

  payload = {
    "frame_names": np.asarray(FRAME_NAMES),
    "frame_id": np.asarray("base_link"),
    "target_stamp_ns": grid,
    "target_available_ns": available,
    "poses": poses,
    "target_valid": valid(poses),
    "availability_source": np.asarray("offline_resampled_200hz"),
    "original_target_stamp_ns": stamps,
    "original_target_available_ns": arrivals,
    "original_poses": episode.poses,
    "original_target_valid": valid(episode.poses),
  }
  if episode.initial_state_source == "measured":
    q0 = episode.q0.copy()
    if episode.measured_initial_roll is not None:
      q0[PUBLIC_JOINT_NAMES.index("Waist3_Joint")] = episode.measured_initial_roll
    payload.update(
      joint_names=np.asarray(PUBLIC_JOINT_NAMES),
      q0=q0,
      v0=episode.v0,
      initial_stamp_ns=np.asarray(episode.origin_ns + episode.initial_stamp_ns),
    )
  elif source.suffix != ".npz":
    feedback = first_recorded_feedback(source, int(arrivals[0]))
    if feedback:
      # Preserve raw packets. Controller input waits for measured initialization.
      payload.update(feedback)
      payload["target_available_ns"] = np.maximum(
        available, feedback["initial_available_ns"]
      )
  with output.open("xb") as f:
    np.savez_compressed(f, **payload)
  output.with_suffix(".json").write_text(
    json.dumps(
      {
        "source": str(source.resolve()),
        "source_target_count": len(stamps),
        "resampled_target_count": len(grid),
        "period_ns": 5_000_000,
        "max_gap_ns": 40_000_000,
        "availability": "synthetic interpolation of source arrival offsets",
        "initial_state_source": (
          "first_feedback_after_start"
          if "initial_available_ns" in payload
          else episode.initial_state_source
        ),
        "initial_feedback_wait_ns": (
          int(payload["initial_available_ns"] - arrivals[0])
          if "initial_available_ns" in payload
          else 0
        ),
        "original_measured_roll": episode.measured_initial_roll,
        "real_latency_evidence": False,
      },
      indent=2,
    )
    + "\n"
  )


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("inputs", nargs="+", type=Path)
  p.add_argument("--out", required=True, type=Path)
  a = p.parse_args()
  sources = discover_episodes(a.inputs)
  a.out.mkdir(parents=True, exist_ok=False)
  for i, source in enumerate(sources):
    convert(source, a.out / f"{i:06d}_{source.stem}.npz")


if __name__ == "__main__":
  main()
