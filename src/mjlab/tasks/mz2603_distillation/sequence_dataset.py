"""Trace v2 sequence reader. No hidden state or teacher latent is stored."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .commands import AXES, CONTROL_NS, JOINT_NAMES, PLAYBACK_NS
from .observations import (
  EVENT_DIM,
  REFERENCE_COUNT,
  N,
  control_observation,
  event_observation,
  hand_features,
)
from .target_completion import COMPLETION_VERSION, pose_valid

OBSERVATION_FIELDS = (
  "decision_ns",
  "body_state",
  "position_start",
  "velocity_start",
  "previous_acceleration",
  "feedback_stamp_ns",
)
TRACE_FIELDS = OBSERVATION_FIELDS + (
  "integration_period_ns",
  "reference_stamp_ns",
  "reference_count",
  "reference_position",
  "reference_velocity",
  "acceleration",
  "label_valid",
  "status",
  "body_cmd",
  "applied_acceleration",
  "integration_end_ns",
  "body_state_next",
  "contact_penetration_mm",
)


class TraceEpisode:
  def __init__(self, directory):
    self.directory = Path(directory)
    self.meta = json.loads((self.directory / "meta.json").read_text())
    if (
      self.meta["schema_version"] != 2 or tuple(self.meta["joint_names"]) != JOINT_NAMES
    ):
      raise ValueError(f"Expected 16-axis Trace v2: {directory}")
    self.ticks = int(self.meta["ticks"])
    with np.load(self.directory / "targets.npz", allow_pickle=False) as data:
      self.stamps, self.arrivals, self.raw_poses, self.q0, self.v0 = (
        data[k] for k in ("stamp_ns", "available_ns", "poses", "q0", "v0")
      )
      completion = self.meta.get("target_completion")
      if completion is not None and completion != COMPLETION_VERSION:
        raise ValueError(f"Unknown target completion contract: {completion}")
      if completion == COMPLETION_VERSION:
        self.poses = data["effective_poses"]
        self.raw_valid = data["raw_valid"]
        self.completion_source = data["completion_source"]
      else:
        self.poses = self.raw_poses
        self.raw_valid = pose_valid(self.raw_poses[:, :2])
        self.completion_source = self.raw_valid.astype(np.uint8)
    with np.load(self.directory / "ik_events.npz", allow_pickle=False) as data:
      self.ik = {key: data[key] for key in data.files}
    # The collector records an event row for every raw target, including failures.
    self.event_rows = np.full(len(self.stamps), -1, dtype=np.int64)
    self.event_rows[self.ik["event_id"]] = np.arange(len(self.ik["event_id"]))
    self.shards = sorted(self.directory.glob("trace_*.npz"))
    lengths = []
    for shard in self.shards:
      with np.load(shard, allow_pickle=False) as data:
        lengths.append(len(data["decision_ns"]))
    self.offsets = np.r_[0, np.cumsum(lengths)]
    if self.offsets[-1] != self.ticks:
      raise ValueError(f"Incomplete trace: {directory}")
    self._cached_index = -1
    self._cached = {}

  def read(self, start, stop, fields=TRACE_FIELDS):
    stop = min(stop, self.ticks)
    parts = []
    i = int(np.searchsorted(self.offsets, start, side="right") - 1)
    while start < stop:
      if i != self._cached_index:
        self._cached.clear()
        self._cached_index = i
      missing = [k for k in fields if k not in self._cached]
      if missing:
        with np.load(self.shards[i], allow_pickle=False) as data:
          self._cached.update({key: data[key] for key in missing})
      end = min(stop, int(self.offsets[i + 1]))
      parts.append(
        {
          k: self._cached[k][start - self.offsets[i] : end - self.offsets[i]]
          for k in fields
        }
      )
      start = end
      i += 1
    if not parts:
      raise ValueError("Cannot read an empty trace slice")
    return {key: np.concatenate([part[key] for part in parts]) for key in fields}

  def release_cache(self):
    self._cached_index = -1
    self._cached.clear()

  def chunk(self, start, stop, *, context_only=False):
    data = self.read(start, stop, OBSERVATION_FIELDS if context_only else TRACE_FIELDS)
    clock = data["decision_ns"]
    counts = np.searchsorted(self.arrivals, clock, side="right")
    first = np.searchsorted(self.arrivals, clock - CONTROL_NS, side="right")
    # At the first decision the full arrived prefix is available.
    if start == 0:
      first[0] = 0
    e = int((counts - first).max(initial=0))
    rows = len(clock)
    event_x = np.zeros((rows, e, EVENT_DIM), dtype=np.float32)
    event_stamp = np.zeros((rows, e), dtype=np.int64)
    event_arrival = np.zeros_like(event_stamp)
    event_mask = np.zeros((rows, e), dtype=bool)
    # One vectorized operation per chunk; each event still uses the measured
    # state from its own causal decision, even when multiple arrivals coincide.
    slots = np.arange(e)[None, :]
    tt, ee = np.nonzero(slots < (counts - first)[:, None])
    ids = first[tt] + ee
    previous = np.maximum(ids - 1, 0)
    event_x[tt, ee] = event_observation(
      self.poses[ids],
      data["body_state"][tt[:, None], AXES],
      self.stamps[ids],
      self.arrivals[ids],
      self.stamps[previous],
      self.arrivals[previous],
    )
    event_stamp[tt, ee], event_arrival[tt, ee] = self.stamps[ids], self.arrivals[ids]
    event_mask[tt, ee] = True
    ii = self.event_rows[ids]
    if np.any(ii < 0) or not np.all(self.ik["decision_ns"][ii] == clock[tt]):
      raise ValueError("IK event does not match the causal decision clock")
    latest = np.maximum(counts - 1, 0)
    stamp = np.where(counts > 0, self.stamps[latest], clock - 1_000_000_000)
    arrival = np.where(counts > 0, self.arrivals[latest], clock - 1_000_000_000)
    ctrl = control_observation(
      data["body_state"],
      data["position_start"],
      data["velocity_start"],
      data["previous_acceleration"],
      clock,
      stamp,
      arrival,
      data["feedback_stamp_ns"].min(axis=-1),
    )
    # The complete prefix advances both GRUs and all causal events. Recovery
    # traces label both actors inside their recorded intervention window.
    ticks = np.arange(start, start + rows)
    learning = (ticks >= supervision_start(self.meta)) & (
      ticks < self.meta.get("student_stop_tick", self.ticks)
    )
    observations = {
      "control": ctrl,
      "events": event_x,
      "stamps": event_stamp,
      "arrivals": event_arrival,
      "event_mask": event_mask,
      "decision": clock,
      "active": np.ones(rows, dtype=bool),
      "learning": learning,
    }
    if context_only:
      # All lanes in this chunk precede takeover. The recurrent pass uses
      # every observation but never transfers a large unused MPC label grid.
      return observations | {"rollout_mask": np.zeros(rows, dtype=bool)}
    ik_q = np.zeros((rows, e, N), dtype=np.float32)
    ik_mask = np.zeros_like(ik_q, dtype=bool)
    elbow = np.zeros((rows, e, 4), dtype=np.float32)
    elbow_mask = np.zeros_like(elbow, dtype=bool)
    accepted = np.isin(self.ik["result"][ii], (1, 2)) & self.ik["admitted"][ii]
    pos, angle = self.ik["position"][ii], self.ik["elbow_angle"][ii]
    sc = np.stack((np.sin(angle), np.cos(angle)), -1).reshape(len(ii), 4)
    ik_q[tt, ee] = pos
    ik_mask[tt, ee] = accepted[:, None] & np.isfinite(pos)
    elbow[tt, ee] = sc
    elbow_mask[tt, ee] = accepted[:, None] & np.isfinite(sc)
    ref_q, ref_v, ref_mask = reference_labels(data)
    cmd = data["body_cmd"]
    ik_mask &= learning[:, None, None]
    elbow_mask &= learning[:, None, None]
    ref_mask &= learning[:, None, None]
    return observations | {
      "ik_position": ik_q,
      "ik_mask": ik_mask,
      "elbow": elbow,
      "elbow_mask": elbow_mask,
      "ref_q": ref_q,
      "ref_v": ref_v,
      "ref_mask": ref_mask,
      "action": data["acceleration"].astype(np.float32),
      "action_mask": data["label_valid"].astype(bool) & learning[:, None],
      "q_end": cmd[..., 0].astype(np.float32),
      "v_end": cmd[..., 1].astype(np.float32),
      "rollout_mask": (self.meta.get("data_source") != "dagger")
      & np.all(
        data["label_valid"]
        & (data["status"] == 1)
        & (data["integration_period_ns"] == CONTROL_NS),
        axis=-1,
      ),
    }


def reference_labels(data):
  """Match each native reference node by its integer timestamp, not index."""
  clock = data["decision_ns"]
  stamps = data["reference_stamp_ns"]
  rel = stamps - (clock[:, None, None] - PLAYBACK_NS)
  slot = rel // CONTROL_NS
  valid = (
    (np.arange(stamps.shape[-1]) < data["reference_count"][..., None])
    & (rel % CONTROL_NS == 0)
    & (slot >= 0)
    & (slot < REFERENCE_COUNT)
    & np.isfinite(data["reference_position"])
    & np.isfinite(data["reference_velocity"])
  )
  t, j, i = np.where(valid)
  shape = (len(clock), REFERENCE_COUNT, N)
  q, v = np.zeros(shape, dtype=np.float32), np.zeros(shape, dtype=np.float32)
  mask = np.zeros(shape, dtype=bool)
  indices = (t, slot[t, j, i], j)
  q[indices] = data["reference_position"][t, j, i]
  v[indices] = data["reference_velocity"][t, j, i]
  mask[indices] = True
  return q, v, mask


CPU_FIELDS = {
  "stamps",
  "arrivals",
  "event_mask",
  "decision",
  "active",
  "learning",
  "rollout_mask",
}
EVENT_FIELDS = {
  "events",
  "stamps",
  "arrivals",
  "event_mask",
  "ik_position",
  "ik_mask",
  "elbow",
  "elbow_mask",
}


def pack(chunks, device, *, left_pad=None):
  """Pad shorter lanes and variable event counts without creating labels."""
  b = len(chunks)
  left_pad = [0] * b if left_pad is None else left_pad
  t = max(
    left_pad[i] + len(c["decision"]) for i, c in enumerate(chunks) if c is not None
  )
  e = max(c["events"].shape[1] for c in chunks if c is not None)
  example = next(c for c in chunks if c is not None)
  batch = {}
  for key, value in example.items():
    if key in EVENT_FIELDS:
      shape = (b, t, e, *value.shape[2:])
    else:
      shape = (b, t, *value.shape[1:])
    out = np.zeros(shape, dtype=value.dtype)
    for lane, c in enumerate(chunks):
      if c is None:
        continue
      v = c[key]
      first = left_pad[lane]
      rows = slice(first, first + len(v))
      if key in EVENT_FIELDS:
        out[lane, rows, : v.shape[1]] = v
      else:
        out[lane, rows] = v
    # Padded lanes retain a monotonically progressing decision clock.
    if key == "decision":
      for lane, c in enumerate(chunks):
        first = left_pad[lane] if c is not None else 0
        if first:
          out[lane, :first] = c["decision"][0] + np.arange(-first, 0) * CONTROL_NS
        end = 0 if c is None else first + len(c["decision"])
        start = 0 if end == 0 else int(out[lane, end - 1]) + CONTROL_NS
        out[lane, end:] = start + np.arange(t - end) * CONTROL_NS
    batch[key] = out if key in CPU_FIELDS else torch.as_tensor(out, device=device)
  return batch


def supervision_start(meta):
  return meta.get("supervision_start_tick", meta.get("student_start_tick", 0))


def episode_groups(episodes, batch_size, rng=None, *, align_takeovers=False):
  """Length-bucket independent episodes; recurrent lanes never change mid-group."""
  indices = np.arange(len(episodes))
  if rng is not None:
    rng.shuffle(indices)

  def length(index):
    episode = episodes[index]
    if align_takeovers:
      student = episode.ticks - supervision_start(episode.meta)
      return student.bit_length(), episode.ticks
    return episode.ticks

  groups = []
  for i in range(0, len(indices), 8 * batch_size):
    bucket = sorted(indices[i : i + 8 * batch_size], key=length)
    groups.extend(
      [bucket[k : k + batch_size] for k in range(0, len(bucket), batch_size)]
    )
  if rng is not None:
    rng.shuffle(groups)
  for group in groups:
    yield [episodes[i] for i in group]


def group_chunks(group, steps, device, *, start=0, align_takeovers=False):
  episode_names = [str(e.directory.resolve()) for e in group]
  recordings = [
    e.meta.get("source", name) for e, name in zip(group, episode_names, strict=True)
  ]
  group_hash = hashlib.sha256("\0".join(episode_names).encode()).hexdigest()
  # Align supervision starts while replaying every prefix on its own clock
  # and measured reset pose.
  starts = [supervision_start(e.meta) if align_takeovers else 0 for e in group]
  longest = max(starts)
  delays = [longest - tick for tick in starts]
  end = max(e.ticks + delay for e, delay in zip(group, delays, strict=True))
  try:
    for offset in range(start, end, steps):
      lane_offsets = [offset - delay for delay in delays]
      context_only = align_takeovers and offset + steps <= longest
      chunks = [
        e.chunk(max(0, local), local + steps, context_only=context_only)
        if -steps < local < e.ticks
        else None
        for e, local in zip(group, lane_offsets, strict=True)
      ]
      batch = pack(chunks, device, left_pad=[max(0, -local) for local in lane_offsets])
      if align_takeovers and offset == 0:
        initial_q = np.stack(
          [e.read(0, 1, ("body_state",))["body_state"][0, AXES] for e in group]
        )
        batch["initial_q"] = torch.as_tensor(
          initial_q, device=device, dtype=torch.float32
        )
      if align_takeovers and offset and not context_only:
        lanes = [i for i, local in enumerate(lane_offsets) if -steps < local <= 0]
        if lanes:
          rows = [-lane_offsets[i] for i in lanes]
          batch["delayed_resets"] = (lanes, batch["control"][lanes, rows, 48:64])
      batch["episode_offsets"] = lane_offsets
      batch["episode_names"] = episode_names
      batch["recording_sources"] = recordings
      batch["group_sha256"] = group_hash
      batch["tick_offset"] = offset
      yield batch
  finally:
    for episode in group:
      episode.release_cache()


def load_split(manifest, split, recording_ids=None):
  manifest = Path(manifest)
  payload = json.loads(manifest.read_text())
  entries = payload[split]
  if recording_ids is not None:
    by_id = dict(zip(payload["groups"][split], entries, strict=True))
    absent = [i for i in recording_ids if i not in by_id]
    if absent:
      raise ValueError(f"Recording IDs unavailable in {split}: {absent}")
    entries = [by_id[i] for i in recording_ids]
  paths = [Path(p) for p in entries]
  episodes = [
    TraceEpisode(p if p.is_absolute() else manifest.parent / p) for p in paths
  ]
  contracts = {
    (
      episode.meta.get("target_completion"),
      episode.meta.get("provenance", {}).get("ik_config"),
    )
    for episode in episodes
  }
  expected = (payload.get("target_completion"), payload.get("ik_config_sha256"))
  if len(contracts) > 1 or (all(expected) and contracts and contracts != {expected}):
    raise ValueError("Mixed or incompatible target completion / IK supervision")
  return episodes


def build_split(collection, quality, output, groups, seed=2603):
  """Group by recording session before assigning approximate 17/2/2-hour splits."""
  collection, output = Path(collection), Path(output)
  quality = json.loads(Path(quality).read_text())
  grouping = json.loads(Path(groups).read_text())
  by_group = {}
  for name in quality["usable_episodes"]:
    directory = (collection / name).resolve()
    meta = json.loads((directory / "meta.json").read_text())
    group = grouping[name]  # Explicit session mapping, no filename heuristics.
    by_group.setdefault(group, []).append((directory, int(meta["ticks"])))
  if len(by_group) < 3:
    raise ValueError("Provide at least three independent recording groups")
  rng = np.random.default_rng(seed)
  names = sorted(by_group)
  rng.shuffle(names)
  total = sum(t for items in by_group.values() for _, t in items)
  targets = {
    "train": total * 17 / 21,
    "validation": total * 2 / 21,
    "test": total * 2 / 21,
  }
  counts = dict.fromkeys(targets, 0)
  result = {k: [] for k in targets}
  for name in sorted(names, key=lambda n: -sum(t for _, t in by_group[n])):
    split = max(targets, key=lambda s: (targets[s] - counts[s]) / targets[s])
    for path, ticks in by_group[name]:
      result[split].append(str(path))
      counts[split] += ticks
  if not all(result.values()):
    raise ValueError("Recording group sizes cannot produce three nonempty splits")
  output.parent.mkdir(parents=True, exist_ok=True)
  output.write_text(
    json.dumps(
      {
        **result,
        "seed": seed,
        "ticks": counts,
        "groups": {
          s: sorted({grouping[Path(p).name] for p in paths})
          for s, paths in result.items()
        },
      },
      indent=2,
    )
    + "\n"
  )


def fit_normalizer(model, episodes):
  """Bounded deterministic subsampling from TRAIN only; scales frozen in checkpoint."""
  poses, q, v, a = [], [], [], []
  for episode in episodes:
    p = hand_features(episode.poses[::8])
    poses.append(np.where(p[:, 18:20].repeat(9, axis=1) > 0, p[:, :18], np.nan))
    for start in range(0, episode.ticks, 4096):
      data = episode.read(start, start + 4096)
      rows = slice(None, None, 32)
      q.append(data["position_start"][rows].astype(np.float32))
      v.append(data["velocity_start"][rows].astype(np.float32))
      a.append(
        np.where(data["label_valid"][rows], data["acceleration"][rows], np.nan).astype(
          np.float32
        )
      )
    episode.release_cache()
  p = np.concatenate(poses)
  q, v, a = map(np.concatenate, (q, v, a))
  pm, ps = np.zeros(18), np.ones(18)
  xyz = [0, 1, 2, 9, 10, 11]
  pm[xyz] = np.nanmean(p[:, xyz], axis=0)
  ps[xyz] = np.maximum(np.nanstd(p[:, xyz], axis=0), 0.01)
  values = {
    "pose_mean": pm,
    "pose_scale": ps,
    "q_mean": np.nanmean(q, axis=0),
    "q_scale": np.maximum(np.nanstd(q, axis=0), 0.05),
    "v_scale": np.maximum(np.nanstd(v, axis=0), 0.1),
    "a_scale": np.maximum(np.nanpercentile(np.abs(a), 95, axis=0), 1.0),
  }
  for key, value in values.items():
    if not np.isfinite(value).all():
      raise ValueError(f"Training split has no usable values for {key}")
    target = getattr(model.normalizer, key)
    target.copy_(torch.as_tensor(value, device=target.device, dtype=target.dtype))
