"""Read continuous real teleoperation episodes without relabeling time."""

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from mjlab.asset_zoo.robots.mz2603 import PUBLIC_JOINT_NAMES
from mjlab.asset_zoo.robots.mz2603.mz2603_constants import MZ2603_XML

from .commands import (
  CONTROL_NS,
  FRAME_NAMES,
  JOINT_NAMES,
  PLAYBACK_NS,
  TargetPoseBuffer,
)


@dataclass
class Episode:
  source: str
  origin_ns: int
  initial_stamp_ns: int
  availability_source: str
  stamp_ns: np.ndarray
  available_ns: np.ndarray
  poses: np.ndarray
  q0: np.ndarray
  v0: np.ndarray
  measured_initial_roll: float | None
  skipped_initial_targets: int = 0
  initial_state_source: str = "measured"

  @property
  def steps(self):
    last = max(int(self.available_ns[-1]), int(self.stamp_ns.max()) + PLAYBACK_NS)
    return (last + CONTROL_NS - 1) // CONTROL_NS + 1

  def buffer(self):
    return TargetPoseBuffer(self.stamp_ns, self.available_ns, self.poses)


def _initial_state(names, q, v):
  names = tuple(names)
  q, v = np.asarray(q, dtype=np.float64), np.asarray(v, dtype=np.float64)
  if (
    q.shape != (len(names),)
    or v.shape != q.shape
    or len(set(names)) != len(names)
    or not set(JOINT_NAMES) <= set(names)
  ):
    raise ValueError("Initial state must contain all 16 controlled axes by name")
  q0, v0 = np.zeros(len(PUBLIC_JOINT_NAMES)), np.zeros(len(PUBLIC_JOINT_NAMES))
  for i, name in enumerate(PUBLIC_JOINT_NAMES):
    if name in names:
      q0[i], v0[i] = q[names.index(name)], v[names.index(name)]
  if not np.isfinite([q0, v0]).all():
    raise ValueError("Initial body state must be finite")
  roll = PUBLIC_JOINT_NAMES.index("Waist3_Joint")
  measured_roll = float(q0[roll])
  q0[roll] = v0[roll] = 0
  return q0, v0, measured_roll


def default_initial_state():
  root = ET.parse(MZ2603_XML)
  home = root.find("keyframe/key[@name='home']")
  if home is None:
    raise ValueError("Missing MZ2603 home keyframe")
  names = [j.attrib["name"] for j in root.findall("worldbody//joint")]
  by_name = dict(zip(names, map(float, home.attrib["qpos"].split()), strict=True))
  q = np.array([by_name[name] for name in PUBLIC_JOINT_NAMES])
  return q, np.zeros_like(q)


def _episode(
  path,
  stamps,
  availability,
  poses,
  names,
  q,
  v,
  initial_stamp,
  availability_source,
  *,
  skipped_initial_targets=0,
):
  stamps = np.asarray(stamps, dtype=np.int64)
  availability = np.asarray(availability, dtype=np.int64)
  poses = np.asarray(poses, dtype=np.float64)
  if len(stamps) == 0:
    raise ValueError("No target poses in episode")
  if poses.shape == (len(stamps), 2, 7):
    poses = np.concatenate((poses, np.full((len(stamps), 1, 7), np.nan)), axis=1)
  origin = int(availability[0])
  stamp_ns, available_ns = stamps - origin, availability - origin
  # The native bridge uses a 1 s positive ROS epoch. Large/negative
  # source-to-arrival offsets indicate different clocks, not extra preview.
  if np.any((availability - stamps < 0) | (availability - stamps >= 1_000_000_000)):
    raise ValueError("Source and availability timestamps need a common clock mapping")
  initial_source = "measured"
  try:
    if initial_stamp is None or not 0 <= origin - int(initial_stamp) <= 100_000_000:
      raise ValueError("No fresh initial feedback")
    q0, v0, roll = _initial_state(names, q, v)
  except (TypeError, ValueError):
    q0, v0 = default_initial_state()
    roll, initial_stamp, initial_source = None, origin, "simulation_home"
  TargetPoseBuffer(stamp_ns, available_ns, poses)
  return Episode(
    str(path.resolve()),
    origin,
    int(initial_stamp) - origin,
    availability_source,
    stamp_ns,
    available_ns,
    poses,
    q0,
    v0,
    roll,
    skipped_initial_targets,
    initial_source,
  )


def read_npz(path: Path):
  """Canonical episode: absolute ns clocks, raw poses and one measured initial state."""
  with np.load(path, allow_pickle=False) as data:
    frames = tuple(data["frame_names"].tolist())
    if (
      frames not in (FRAME_NAMES, FRAME_NAMES[:2])
      or str(data["frame_id"].item()) != "base_link"
    ):
      raise ValueError(
        "Expected base_link left/right hand and optional waist poses, not head FK"
      )
    return _episode(
      path,
      data["target_stamp_ns"],
      data["target_available_ns"],
      data["poses"],
      data["joint_names"].tolist() if "joint_names" in data else (),
      data.get("q0"),
      data.get("v0"),
      data["initial_stamp_ns"].item() if "initial_stamp_ns" in data else None,
      str(data["availability_source"].item())
      if "availability_source" in data else "provided",
    )


def read_rosbag(path: Path):
  """Read a ROS2 bag directory or standalone MCAP on the original time axis."""
  from rosbags.rosbag2 import Reader
  from rosbags.typesys import Stores, get_typestore

  store = get_typestore(Stores.ROS2_HUMBLE)
  stamps, available, poses = [], [], []
  initial = latest = None
  with Reader(path) as reader:
    connections = [
      c for c in reader.connections if c.topic in ("/target_pose", "/body_state")
    ]
    for connection, arrival, raw in reader.messages(connections=connections):
      if connection.topic == "/body_state" and stamps:
        continue
      msg: Any = store.deserialize_cdr(raw, connection.msgtype)
      stamp = int(msg.header.stamp.sec) * 1_000_000_000 + int(msg.header.stamp.nanosec)
      if connection.topic == "/body_state":
        latest = (
          tuple(msg.name),
          np.array(msg.position),
          np.array(msg.velocity),
          stamp,
        )
        continue
      if not stamps:
        initial = latest
      if msg.header.frame_id != "base_link" or len(msg.poses) not in (2, 3):
        raise ValueError(
          "Expected source /target_pose in base_link with two hands and optional waist"
        )
      frame = np.full((3, 7), np.nan)
      for i, p in enumerate(msg.poses):
        frame[i] = (
          p.position.x,
          p.position.y,
          p.position.z,
          p.orientation.x,
          p.orientation.y,
          p.orientation.z,
          p.orientation.w,
        )
      stamps.append(stamp)
      available.append(arrival)
      poses.append(frame)
  names, q, v, initial_stamp = (
    initial if initial is not None else ((), None, None, None)
  )
  return _episode(
    path,
    stamps,
    available,
    poses,
    names,
    q,
    v,
    initial_stamp,
    "rosbag_record_time",
  )


def read_episode(path: Path):
  return read_npz(path) if path.suffix == ".npz" else read_rosbag(path)


def discover_episodes(paths):
  """Keep files indexed by the same bag metadata in one episode."""
  episodes = set()
  for path in paths:
    if path.is_dir() and not (path / "metadata.yaml").is_file():
      bags = {p.parent for p in path.rglob("metadata.yaml")}
      episodes.update(bags)
      episodes.update(p for p in path.rglob("*.mcap") if p.parent not in bags)
      episodes.update(path.rglob("*.npz"))
    else:
      episodes.add(path)
  if not episodes:
    raise ValueError("No NPZ, MCAP or ROS2 bag episodes found")
  return sorted(episodes)
