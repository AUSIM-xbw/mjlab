"""Align new-Teacher auxiliary targets without importing old 80/60 ms constants.

Native ABI capacity (13) is not the effective node count (0..4). For each
axis, align by the recorded source timestamp on the frozen Teacher's nominal
t-25 ms grid. Never compact shorter grids to the left or round unmatched nodes.
This is label construction only, never part of Student inference.
"""

from dataclasses import dataclass

import numpy as np

from .observation import N, REF_NODES, TICKS_NS

TEACHER_PLAYBACK_NS = 25_000_000
TEACHER_HORIZON_NS = 15_000_000


@dataclass(frozen=True)
class ReferenceLabels:
  position: np.ndarray
  velocity: np.ndarray
  valid: np.ndarray
  unmatched_nodes: int
  nonfinite_nodes: int
  declared_nodes: int
  supervise: np.ndarray  # [T]: no malformed/unmapped declared node on this tick


def reference_labels(decision_ns, stamps, count, position, velocity):
  """Inputs: [T] clock, [T,16,K] native arrays, [T,16] counts.

  Unmatched/nonfinite labels are omitted and counted for explicit audit.
  Duplicate matches or a wrong native horizon raise rather than overwrite.
  """
  clock = np.asarray(decision_ns, dtype=np.int64)
  stamps = np.asarray(stamps, dtype=np.int64)
  count = np.asarray(count, dtype=np.int64)
  q, v = np.asarray(position), np.asarray(velocity)
  if (
    clock.ndim != 1 or stamps.ndim != 3 or
    stamps.shape[:2] != (len(clock), N) or count.shape != stamps.shape[:2] or
    q.shape != stamps.shape or v.shape != stamps.shape or
    np.any(count < 0) or np.any(count > min(REF_NODES, stamps.shape[-1]))
  ):
    raise ValueError("Expected new 200 Hz Teacher reference arrays (0..4 nodes)")
  declared = np.arange(stamps.shape[-1]) < count[..., None]
  rel = stamps - (clock[:, None, None] - TEACHER_PLAYBACK_NS)
  slot = rel // TICKS_NS
  matched = (
    declared & (rel % TICKS_NS == 0) & (slot >= 0) & (slot < REF_NODES)
  )
  finite = np.isfinite(q) & np.isfinite(v)
  keep = matched & finite
  t, j, i = np.where(matched)
  shape = (len(clock), REF_NODES, N)
  flat = np.ravel_multi_index((t, slot[t, j, i], j), shape)
  if len(np.unique(flat)) != len(flat):
    raise ValueError("Duplicate Teacher reference timestamp on the same axis")
  t, j, i = np.where(keep)
  indices = (t, slot[t, j, i], j)
  q_out, v_out = np.zeros(shape, np.float32), np.zeros(shape, np.float32)
  mask = np.zeros(shape, bool)
  q_out[indices], v_out[indices] = q[t, j, i], v[t, j, i]
  mask[indices] = True
  return ReferenceLabels(
    q_out, v_out, mask,
    int((declared & ~matched).sum()), int((declared & ~finite).sum()),
    int(declared.sum()), (~(declared & ~keep)).all(axis=(1, 2)),
  )
