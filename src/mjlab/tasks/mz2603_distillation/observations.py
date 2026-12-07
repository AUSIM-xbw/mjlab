"""Deployable observations shared by sequence replay and live policy execution."""

import numpy as np
import torch
from torch import nn

from .commands import AXES, CONTROL_NS, PLAYBACK_NS, TARGET_NS

EVENT_DIM = 39
CONTROL_DIM = 102
TOKEN_DIM = 170
PREVIEW_NS = 80_000_000
QUERY_COUNT = PREVIEW_NS // CONTROL_NS + 1
REFERENCE_COUNT = 13
TIME_SCALE_NS = TARGET_NS
N = 16


def pose6d(poses):
  """xyz + xyzw -> xyz + first two rotation columns, plus per-pose validity."""
  poses = np.asarray(poses, dtype=np.float64)
  quat = poses[..., 3:]
  norm = np.linalg.norm(quat, axis=-1)
  valid = np.isfinite(poses).all(axis=-1) & (norm > 1e-8)
  quat = np.where(valid[..., None], quat, [0, 0, 0, 1])
  quat = quat / np.linalg.norm(quat, axis=-1, keepdims=True)
  x, y, z, w = np.moveaxis(quat, -1, 0)
  columns = np.stack(
    (
      1 - 2 * (y * y + z * z),
      2 * (x * y + z * w),
      2 * (x * z - y * w),
      2 * (x * y - z * w),
      1 - 2 * (x * x + z * z),
      2 * (y * z + x * w),
    ),
    axis=-1,
  )
  out = np.concatenate((poses[..., :3], columns), axis=-1)
  return np.where(valid[..., None], out, 0).astype(np.float32), valid


def hand_features(poses):
  values, valid = pose6d(np.asarray(poses)[..., :2, :])
  return np.concatenate(
    (values.reshape(*values.shape[:-2], 18), valid), axis=-1
  ).astype(np.float32)


def time_feature(ns):
  # Linear in the normal control range; bound very long stale ages only in
  # the neural feature, never in the scheduler or stored timestamps.
  return np.clip(np.asarray(ns, dtype=np.float64) / TIME_SCALE_NS, -50, 50).astype(
    np.float32
  )


def event_observation(
  poses, q, stamp_ns, available_ns, previous_stamp_ns, previous_available_ns
):
  dt_source = time_feature(np.asarray(stamp_ns) - previous_stamp_ns)
  dt_arrival = time_feature(np.asarray(available_ns) - previous_available_ns)
  delay = time_feature(np.asarray(available_ns) - stamp_ns)
  return np.concatenate(
    (
      hand_features(poses),
      np.asarray(q),
      np.stack((dt_source, dt_arrival, delay), axis=-1),
    ),
    axis=-1,
  ).astype(np.float32)


def control_observation(
  body_state,
  q,
  v,
  previous_a,
  decision_ns,
  latest_stamp_ns,
  latest_available_ns,
  feedback_stamp_ns,
  period_ns=CONTROL_NS,
):
  """Trace v2 feedback is 19 q + 19 v + 3 poses; only two hand FKs are used."""
  feedback = np.asarray(body_state)
  fk = feedback[..., 38:].reshape(*feedback.shape[:-1], 3, 7)
  geometry, _ = pose6d(fk[..., :2, :])
  shape = feedback.shape[:-1]
  decision_ns = np.broadcast_to(decision_ns, shape)
  timing = np.stack(
    (
      time_feature(np.broadcast_to(period_ns, shape)),
      time_feature(decision_ns - latest_stamp_ns),
      time_feature(decision_ns - latest_available_ns),
      time_feature(decision_ns - feedback_stamp_ns),
    ),
    axis=-1,
  )
  return np.concatenate(
    (
      q,
      v,
      previous_a,
      feedback[..., AXES],
      feedback[..., 19 + AXES],
      geometry.reshape(*shape, 18),
      timing,
    ),
    axis=-1,
  ).astype(np.float32)


def causal_window_indices(stamps, occupied, decision_ns):
  """Return padded arrival-order indices into each lane's causal event buffer."""
  reference = np.asarray(decision_ns)[:, None] - PLAYBACK_NS
  past = occupied & (stamps <= reference)
  # Stable source-time order preserves the latest arrivals among equal stamps.
  order = np.argsort(stamps, axis=1, kind="stable")
  sorted_past = np.take_along_axis(past, order, axis=1)
  later_count = np.cumsum(sorted_past[:, ::-1], axis=1)[:, ::-1]
  keep = occupied & ~past
  rr, cc = np.nonzero(sorted_past & (later_count <= 2))
  keep[rr, order[rr, cc]] = True
  counts = keep.sum(axis=1)
  slots = max(1, int(counts.max(initial=0)))
  valid = np.arange(slots)[None, :] < counts[:, None]
  index = np.zeros(valid.shape, dtype=np.int64)
  index[valid] = np.nonzero(keep)[1]
  return index, valid


def causal_window(stamps, occupied, decision_ns):
  """Two source-time predecessors plus subsequent already-arrived target nodes."""
  index, valid = causal_window_indices(stamps[None], occupied[None], [decision_ns])
  return index[0, valid[0]]


class Normalizer(nn.Module):
  """Fixed training-set statistics stored in the policy state_dict."""

  pose_mean: torch.Tensor
  pose_scale: torch.Tensor
  q_mean: torch.Tensor
  q_scale: torch.Tensor
  v_scale: torch.Tensor
  a_scale: torch.Tensor

  def __init__(self):
    super().__init__()
    for name, value in (
      ("pose_mean", torch.zeros(18)),
      ("pose_scale", torch.ones(18)),
      ("q_mean", torch.zeros(N)),
      ("q_scale", torch.ones(N)),
      ("v_scale", torch.ones(N)),
      ("a_scale", torch.ones(N)),
    ):
      self.register_buffer(name, value)

  def event(self, x):
    pose = (x[..., :18] - self.pose_mean) / self.pose_scale
    valid = x[..., 18:20].repeat_interleave(9, dim=-1)
    pose = pose * valid
    return torch.cat(
      (pose, x[..., 18:20], (x[..., 20:36] - self.q_mean) / self.q_scale, x[..., 36:]),
      dim=-1,
    )

  def control(self, x):
    return torch.cat(
      (
        (x[..., :16] - self.q_mean) / self.q_scale,
        x[..., 16:32] / self.v_scale,
        x[..., 32:48] / self.a_scale,
        (x[..., 48:64] - self.q_mean) / self.q_scale,
        x[..., 64:80] / self.v_scale,
        (x[..., 80:98] - self.pose_mean) / self.pose_scale,
        x[..., 98:],
      ),
      dim=-1,
    )
