"""Immutable H50 inputs. Training and paired replays have disjoint selectors."""

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from mjlab.asset_zoo.robots.mz2603 import PUBLIC_JOINT_NAMES
from mjlab.tasks.mz2603_distillation.commands import AXES
from mjlab.tasks.mz2603_distillation.dataset import read_npz
from mjlab.tasks.mz2603_distillation.holdout import reject_validation
from mjlab.tasks.mz2603_distillation.unified.pure_mlp.features import TICK, packets
from mjlab.tasks.mz2603_distillation.unified.timed.corpus import read, sha

from .pauses import PausePlan, insert_pauses, pause_plan
from .standard_motion.inputs import load_synthetic

REPO = Path(__file__).resolve().parents[4]
ARTIFACTS = Path.home() / "mjlab_mz2603/artifacts"
TAIL_NS = 300_000_000
ROLL = PUBLIC_JOINT_NAMES.index("Waist3_Joint")


def h50_root():
  return Path(os.getenv("MZ2603_H50_ROOT", ARTIFACTS / "mz2603_pure_mlp_20261212"))


def checked(path, digest):
  if sha(path) != digest:
    raise ValueError(f"Changed frozen resource {path}")
  return Path(path)


def validation_rows(root, *, legacy=False):
  """Default to the locked 68 recordings. The two old cohorts are archival."""
  if not legacy:
    from .validation import prepare

    return prepare()

  plan = read(root / "freeze/protocol.json")
  return [
    dict(
      id=r["id"],
      input=str(Path(plan["base"]) / "reference" / group / f"{r['id']}.npz"),
      input_sha256=r["sha256"],
      ticks=r["ticks"],
      source_sha256=r["source_sha256"],
      cohort=group,
      split="validation",
    )
    for group in ("fixed", "new")
    for r in plan["validation"][group]
  ]


def train_rows(root):
  accepted = {
    r["id"]: r["ticks"]
    for r in read(root / "reports/train_recordings.json")
    if r.get("accepted")
  }
  held = {r["source_sha256"] for r in validation_rows(root, legacy=True)}
  rows = []
  for base, src in [
    (root, "freeze/existing.json"),
    (root / "prepared", "prepared/selection.json"),
  ]:
    for r in read(root / src):
      if r["id"] not in accepted:
        continue
      reject_validation(r)
      if r.get("split", "train") != "train" or r["source_sha256"] in held:
        raise ValueError("Non-training source in H50 Train")
      rows.append(
        dict(
          id=r["id"],
          input=str(base / r["input"]),
          input_sha256=r["input_sha256"],
          split="train",
          source_sha256=r["source_sha256"],
          ticks=accepted.pop(r["id"]),
        )
      )
  if accepted or not rows:
    raise ValueError("Incomplete Train inventory")
  return rows


def initial_state(ep, limits):
  q = np.clip(ep.q0, limits[:, 0], limits[:, 1])
  v = ep.v0.copy()
  v[((q <= limits[:, 0]) & (v < 0)) | ((q >= limits[:, 1]) & (v > 0))] = 0
  q[ROLL] = v[ROLL] = 0
  return q, v


def perturb_start(q, v, rule, rng):
  """Perturb a Train reset without editing targets, anchors or integration later."""
  # A mixture of small and harder recoveries with per-axis speed bounded at reset.
  spread = 0.10 if rng.random() < 0.25 else 0.04
  noise = rng.uniform(-spread, spread, 16)
  noise[:2] *= 0.45
  q[AXES] = np.clip(q[AXES] + noise, rule.lower, rule.upper)
  v[AXES] += rng.uniform(-3 * spread, 3 * spread, 16)
  v[AXES] = np.where(
    ((q[AXES] <= rule.lower) & (v[AXES] < 0))
    | ((q[AXES] >= rule.upper) & (v[AXES] > 0)),
    0,
    v[AXES],
  )


@dataclass
class Recording:
  row: dict
  stamp: np.ndarray
  arrival: np.ndarray
  targets: np.ndarray
  q: np.ndarray
  v: np.ndarray
  reference: np.ndarray
  pauses: PausePlan = ()

  @classmethod
  def load(cls, row, limits, *, pause_seed=None):
    path = checked(row["input"], row["input_sha256"])
    if row.get("split") == "synthetic":
      if pause_seed is not None:
        raise ValueError("Synthetic motions are fixed-replay only")
      ep = load_synthetic(path)
    else:
      ep = read_npz(path)
    stop = max(ep.available_ns[-1], ep.stamp_ns.max() + TAIL_NS)
    ticks = int((stop + TICK - 1) // TICK)
    if ticks != row["ticks"]:
      raise ValueError(f"Length mismatch for {row['id']}: {ticks} != {row['ticks']}")
    q, v = initial_state(ep, limits)
    stamp, arrival, poses = ep.stamp_ns, ep.available_ns, ep.poses
    plan = ()
    if pause_seed is not None:
      plan = pause_plan(row, stamp, arrival, poses, pause_seed)
      stamp, arrival, poses = insert_pauses(stamp, arrival, poses, plan)
      ticks += len(stamp) - len(ep.stamp_ns)
    return cls(
      row,
      np.ascontiguousarray(stamp, np.int64),
      np.ascontiguousarray(arrival, np.int64),
      np.ascontiguousarray(packets(poses), np.float32),
      q,
      v,
      reference_grid(stamp, poses, ticks),
      plan,
    )


def reference_grid(stamp, poses, ticks):
  """Reward-only targets in (t,t+dt]. Gaps, missing hands and tail are masked."""
  # xyz, xyzw, FK interpolation fraction, target velocity, velocity validity.
  ref = np.zeros((ticks, 2, 12), np.float64)
  ref[:, :, 6] = 1.0
  idx = (stamp - 1) // TICK
  p = poses[:, :2]
  norm = np.linalg.norm(p[:, :, 3:], axis=-1)
  valid = np.isfinite(p).all(-1) & (norm > 1.0e-8)
  for h in range(2):
    r = np.flatnonzero(valid[:, h] & (idx >= 0) & (idx < ticks))
    dest = idx[r]
    ref[dest, h, :3] = p[r, h, :3]
    ref[dest, h, 3:7] = p[r, h, 3:] / norm[r, h, None]
    ref[dest, h, 7] = (stamp[r] - dest * TICK) / TICK
    prev = r[(r > 0) & valid[r - 1, h] & (stamp[r] - stamp[r - 1] == TICK)]
    ref[idx[prev], h, 8:11] = (p[prev, h, :3] - p[prev - 1, h, :3]) / (TICK * 1e-9)
    ref[idx[prev], h, 11] = 1
  return ref


class Sampler:
  """Shuffled Train epochs or replay one fixed recording on each lane."""

  def __init__(self, root, limits, seed, fixed=None, *, train_pauses=False, order=None):
    if fixed is not None and train_pauses:
      raise ValueError("Fixed replays cannot use Train pauses")
    self.pause_seed = seed if train_pauses else None
    self.pause_events: dict[int, PausePlan] = {}
    self.limits, self.fixed = limits, fixed
    self.rng = np.random.default_rng(seed)
    self.pool = train_rows(root) if fixed is None else fixed
    self.order = None
    if order is not None:
      if fixed is not None or seed != 42 or train_pauses:
        raise ValueError("Frozen permutations are restricted to the T03 Train pool")
      self.order = iter(np.load(order, allow_pickle=False))
    self.pending = []
    self.active: dict[int, Recording] = {}
    self._fixed_inputs: dict[int, Recording] = {}

  def draw(self, i):
    if self.fixed is None:
      if not self.pending:
        permutation = self.rng.permutation(len(self.pool))
        if self.order is not None:
          locked = next(self.order)
          np.testing.assert_array_equal(locked, permutation)
          permutation = locked
        self.pending = list(permutation)
      row = self.pool[self.pending.pop()]
      if row.get("split") == "synthetic":
        raise ValueError("Synthetic motions cannot enter Train")
    else:
      if i in self.active:
        return self.active[i]
      row = self.pool[i]
      # Paired inference repeats the same immutable row per actor. Share only
      # its source arrays, never its observer, command receipt or physics state.
      if id(row) not in self._fixed_inputs:
        self._fixed_inputs[id(row)] = Recording.load(row, self.limits)
      self.active[i] = self._fixed_inputs[id(row)]
      return self.active[i]
    rec = Recording.load(row, self.limits, pause_seed=self.pause_seed)
    if self.pause_seed is not None:
      self.pause_events[row["id"]] = rec.pauses
    self.active[i] = rec
    return rec
