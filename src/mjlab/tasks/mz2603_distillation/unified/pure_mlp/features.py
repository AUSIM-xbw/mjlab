"""Causal host features. Neither the packet window nor normalization is learned."""

import ctypes as C
from pathlib import Path

import numpy as np

from ...commands import AXES
from ...observations import pose6d
from ..timed.corpus import read, sha

TICK = 5_000_000
DIMS = (256, 352, 384, 512)
# Relative scalings are fixed physical units. No hidden estimated IK or MPC state.
POSE_ERROR = np.tile(np.r_[[0.018] * 3, [0.045] * 6], 2).astype(np.float32)
POSE_CHANGE = np.tile(np.r_[[0.003] * 3, [0.008] * 6], 2).astype(np.float32)
Q_GAP = np.array([0.005] * 2 + [0.012] * 14, np.float32)
V_GAP = np.array([0.04] * 2 + [0.22] * 14, np.float32)
AUX_POS = np.array([0.005] * 2 + [0.025] * 14, np.float32)
AUX_VEL = np.array([0.08] * 2 + [0.55] * 14, np.float32)


def stats(root):
  import torch

  parent = read(root / "freeze/protocol.json")["parent"]
  if sha(parent["path"]) != parent["sha256"]:
    raise ValueError("Changed D6 parent")
  w = torch.load(parent["path"], map_location="cpu", weights_only=True)[
    "policy_state_dict"
  ]
  return {
    k: w[k].numpy().copy()
    for k in ("pose_mean", "pose_scale", "q_mean", "q_scale", "v_scale", "a_scale")
  }


def normalize(raw, scale):
  """Change coordinate basis on *observed* inputs only. Timing stays explicit."""
  x = raw.copy()
  q, v, fk = raw[:, 20:36], raw[:, 36:52], raw[:, 52:70]
  vscale = scale["v_scale"]
  x[:, :18] = (raw[:, :18] - fk) / POSE_ERROR
  x[:, 20:36] = (q - scale["q_mean"]) / scale["q_scale"]
  x[:, 36:52] = v / vscale
  x[:, 52:70] = (fk - scale["pose_mean"]) / scale["pose_scale"]
  x[:, 70:86] = (raw[:, 70:86] - q) / Q_GAP
  x[:, 86:102] = (raw[:, 86:102] - v) / V_GAP
  x[:, 102:118] /= scale["a_scale"]
  x[:, 118:120] /= 5
  packets = x[:, 120:252].reshape(-1, 6, 22)
  packets[:, :, :18] = (packets[:, :, :18] - raw[:, None, :18]) / POSE_CHANGE
  packets[:, :, 20:] /= 5
  x[:, 255] /= 40
  for k, age in (
    (256, 1),
    (304, 4),
    (352, 12),
    (368, 40),
    (384, 2),
    (416, 8),
    (448, 20),
    (480, 30),
  ):
    x[:, k : k + 16] = (raw[:, k : k + 16] - q) / (0.005 * age * vscale)
    if k not in (352, 368):
      x[:, k + 16 : k + 32] = (raw[:, k + 16 : k + 32] - v) / (
        0.1 * np.sqrt(age) * vscale
      )
    if k in (256, 304):
      x[:, k + 32 : k + 48] /= scale["a_scale"]
  if not np.isfinite(x).all():
    raise ValueError("Nonfinite host input")
  return np.clip(x, -12, 12)


def packets(poses):
  poses = poses[:, :2]
  p, valid = pose6d(poses)
  malformed = np.isinf(poses).any((1, 2)) | (np.isfinite(poses).all(2) & ~valid).any(1)
  return np.column_stack((p.reshape(len(p), 18), valid, malformed)).astype(np.float32)


def measured(state, receipt):
  fk, ok = pose6d(state[:, 38:52].reshape(-1, 2, 7))
  if not ok.all():
    raise ValueError("Invalid FK")
  return np.ascontiguousarray(
    np.column_stack(
      (
        state[:, AXES],
        state[:, 19 + AXES],
        fk.reshape(-1, 18),
        receipt[:, 0],
        receipt[:, 1],
        receipt[:, 3],
      )
    ),
    np.float32,
  )


class Observer:
  """Same host state machine in batched execution and sequential offline packing."""

  def __init__(self, root: Path, batch=1):
    self.lib = C.CDLL(str((root / "observer.so").resolve()))
    self.lib.host_create.argtypes = [C.c_int]
    self.lib.host_create.restype = C.c_void_p
    self.lib.host_destroy.argtypes = [C.c_void_p]
    self.lib.host_destroy.restype = None
    self.lib.observe.argtypes = [C.c_void_p, C.c_int, C.c_int] + [C.c_void_p] * 7
    self.lib.observe.restype = None
    self.batch = batch
    self.ptr = self.lib.host_create(batch)
    self.step = 0

  def close(self):
    if self.ptr:
      self.lib.host_destroy(self.ptr)
    self.ptr = None

  def run(self, z, stamp, arrival, p, edges, *, online=False):
    n = len(z)
    if (
      not self.ptr
      or n != (self.batch if online else n)
      or (not online and self.batch != 1)
    ):
      raise ValueError("Observer batch mismatch")
    s, r = (np.ascontiguousarray(a, np.int64) for a in (stamp, arrival))
    edges = np.ascontiguousarray(edges, np.int32)
    p, z = (np.ascontiguousarray(x, np.float32) for x in (p, z))
    if not (
      edges.shape == (n + 1,)
      and z.shape == (n, 98)
      and s.shape == r.shape == (len(p),)
      and p.shape == (len(p), 21)
      and edges[0] == 0
      and edges[-1] <= len(p)
      and np.all(edges[1:] >= edges[:-1])
      and np.all(s <= r)
    ):
      raise ValueError("Invalid receipt, target, or arrival order")
    if online:
      if np.any(r > self.step * TICK):
        raise ValueError("Future packet")
    else:
      if np.any(r[1:] < r[:-1]) or not np.array_equal(
        edges[1:],
        np.searchsorted(r, np.arange(self.step, self.step + n) * TICK, side="right"),
      ):
        raise ValueError("Noncausal packing")
    out = np.empty((n, 512), np.float32)
    flags = np.empty((n, 4), np.int32)
    self.lib.observe(
      self.ptr,
      n,
      int(online),
      *(a.ctypes.data for a in (z, s, r, p, edges, out, flags)),
    )
    self.step += 1 if online else n
    return out, flags


def offline(root, z, s, r, poses):
  host = Observer(root)
  try:
    edges = np.r_[0, np.searchsorted(r, np.arange(len(z)) * TICK, side="right")]
    x, flags = host.run(z, s, r, packets(poses), edges)
    flags[:, 0] = np.where(flags[:, 0] < 0, -1, flags[:, 0] + edges[:-1])
    return x, flags
  finally:
    host.close()
