"""Create separate 200 Hz synthetic target NPZs from historical recordings."""

import argparse
import json
from pathlib import Path

import numpy as np

from mjlab.asset_zoo.robots.mz2603 import PUBLIC_JOINT_NAMES
from mjlab.tasks.mz2603_distillation.commands import FRAME_NAMES
from mjlab.tasks.mz2603_distillation.dataset import discover_episodes, read_episode
from mjlab.tasks.mz2603_distillation.resampling import resample_pose_stream


def convert(source, output):
  episode = read_episode(source)
  stamps = episode.stamp_ns + episode.origin_ns
  arrivals = episode.available_ns + episode.origin_ns
  grid, available, poses = resample_pose_stream(stamps, arrivals, episode.poses)
  payload = {
    "frame_names": np.asarray(FRAME_NAMES),
    "frame_id": np.asarray("base_link"),
    "target_stamp_ns": grid,
    "target_available_ns": available,
    "poses": poses,
    "availability_source": np.asarray("offline_resampled_200hz"),
    "original_target_stamp_ns": stamps,
    "original_target_available_ns": arrivals,
    "original_poses": episode.poses,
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
        "initial_state_source": episode.initial_state_source,
        "original_measured_roll": episode.measured_initial_roll,
        "real_latency_evidence": False,
      },
      indent=2,
    ) + "\n"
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
