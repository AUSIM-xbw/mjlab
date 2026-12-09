"""Control-only derivative objectives on audited finite-difference labels."""

import hashlib
import json

import numpy as np
import torch

from ..native import Status
from .dataset import CONTRACT, DATA_CONTRACT, TEACHER_COMMIT
from .losses import control_response, response_loss
from .observation import JOINT_NAMES, N
from .pretraining import Metrics, oracle_ik, oracle_reference

CACHE_CONTRACT = "unified_mpc_response_200hz_v1"
LABEL_KEYS = ("column", "delta", "derivative", "train_mask")


def finite_differences(path, episode):
  with np.load(path, allow_pickle=False) as cache:
    ticks, column, delta, derivative, valid = (
      cache[key] for key in ("tick_index", *LABEL_KEYS)
    )
    length = len(ticks)
    expected = (length, N)
    if (
      ticks.shape != (length,)
      or not np.issubdtype(ticks.dtype, np.integer)
      or column.shape != (length,)
      or not np.issubdtype(column.dtype, np.integer)
      or delta.shape != (length,)
      or derivative.shape != expected
      or valid.shape != expected
      or valid.dtype != np.bool_
      or np.any((ticks < 0) | (ticks >= len(episode)))
      or np.any((column < 0) | (column >= 2 * N))
      or np.unique(ticks * (2 * N) + column).size != length
      or not np.all(np.isfinite(delta) & (delta > 0))
      or not np.isfinite(derivative[valid]).all()
    ):
      raise ValueError(f"Malformed finite differences in {path}")
    if not np.array_equal(episode.arrays["decision_ns"][ticks], cache["decision_ns"]):
      raise ValueError(f"Perturbation clocks differ from the paired Train pack: {path}")
    use = valid.any(axis=1)
    trace = episode.arrays
    if (
      not trace["action_mask"][ticks[use]].all()
      or not trace["reference_valid"][ticks[use]].all()
      or not trace["reference_supervise"][ticks[use]].all()
      or not (trace["status"][ticks[use]] == Status.TRACKING).all()
      or not np.array_equal(
        trace["raw_acceleration"][ticks], cache["recorded_acceleration"]
      )
      or not valid[np.arange(length)[use], column[use] % N].all()
    ):
      raise ValueError(
        f"Cached teaching states differ from admitted tracking frames: {path}"
      )
    for key in (
      "constrained_mask",
      "one_sided_mask",
      "nonsmooth_mask",
      "cold_warm_parity_mask",
    ):
      flag = cache[key]
      if flag.shape != expected or flag.dtype != np.bool_:
        raise ValueError(f"Malformed {key} in {path}")
      excluded = (
        (~flag[use]).any() if key == "cold_warm_parity_mask" else (flag & valid).any()
      )
      if excluded:
        raise ValueError(f"Cached training mask disagrees with {key} in {path}")
    central = (cache["plus_acceleration"] - cache["minus_acceleration"]) / (
      2 * delta[:, None]
    )
    if not np.array_equal(derivative, central, equal_nan=True):
      raise ValueError(f"Cached central perturbation result differs in {path}")
  labels = {
    "column": column[use].astype(np.int64),
    "delta": delta[use].astype(np.float32),
    "derivative": np.where(valid[use], derivative[use], 0).astype(np.float32),
    "train_mask": valid[use],
  }
  if not np.isfinite(labels["derivative"]).all() or not np.all(
    np.isfinite(labels["delta"]) & (labels["delta"] > 0)
  ):
    raise ValueError(f"Unrepresentable float32 finite differences in {path}")
  return ticks[use], np.flatnonzero(use), labels


class CachedResponses:
  """Match cache rows to Train packs, then reserve a complete source recording."""

  def __init__(self, manifest, sources, episodes, offsets, held_source=None):
    content = manifest.read_bytes()
    meta = json.loads(content)
    if (
      meta.get("cache_contract") != CACHE_CONTRACT
      or meta.get("data_contract") != DATA_CONTRACT
      or meta.get("policy_contract") != CONTRACT
      or meta.get("teacher_commit") != TEACHER_COMMIT
      or tuple(meta.get("joint_names", ())) != JOINT_NAMES
      or meta.get("split") != "train"
    ):
      raise ValueError("Expected audited new-Teacher Train responses")
    self.manifest_sha256 = hashlib.sha256(content).hexdigest()
    joined = {row["source_sha256"]: row for row in meta["episodes"]}
    cohort = {episode.source_sha256 for episode in episodes}
    if len(joined) != len(meta["episodes"]) or not cohort <= joined.keys():
      raise ValueError(
        "Cache sources are ambiguous or missing for the requested Train cohort"
      )
    self.reserved_source = max(cohort) if held_source is None else held_source
    if self.reserved_source not in cohort or len(cohort) < 2:
      raise ValueError("Need a held response source and a separate Train source")

    data_rows, cache_rows, episode_rows, labels, self.files = [], [], [], [], []
    self.held_episode = -1
    cache_dir = manifest.resolve().parent
    for i, (source, episode) in enumerate(zip(sources, episodes, strict=True)):
      metadata = joined[episode.source_sha256]
      path = (cache_dir / metadata["path"]).resolve()
      if (
        episode.split != "train"
        or not path.is_relative_to(cache_dir)
        or source["pack_sha256"] != metadata["pack_sha256"]
      ):
        raise ValueError(
          f"Response data or paired Train fingerprint differs for {path}"
        )
      with path.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
      if digest != metadata["sha256"]:
        raise ValueError(f"Response file fingerprint differs for {path}")
      indices, origin, label = finite_differences(path, episode)
      if episode.source_sha256 == self.reserved_source:
        self.held_episode = i
      data_rows.append(indices + offsets[i])
      cache_rows.append(origin)
      episode_rows.append(np.full(len(indices), i, dtype=np.int64))
      labels.append(label)
      self.files.append({"path": str(path), "sha256": digest})

    self.data_rows, self.cache_rows, self.episode_rows = (
      np.concatenate(x) for x in (data_rows, cache_rows, episode_rows)
    )
    self.arrays = {
      key: np.concatenate([part[key] for part in labels]) for key in LABEL_KEYS
    }
    self.held = np.flatnonzero(self.episode_rows == self.held_episode)
    self.tune = np.flatnonzero(self.episode_rows != self.held_episode)
    q_mode = self.arrays["column"] < N
    self.modes = (self.tune[q_mode[self.tune]], self.tune[~q_mode[self.tune]])
    if (
      not min(map(len, (*self.modes, self.held)))
      or not np.any(q_mode[self.held])
      or np.all(q_mode[self.held])
    ):
      raise ValueError(
        "Need measured q and v responses in both fitting and held sources"
      )

  def sample(self, count, rng):
    return rng.permutation(
      np.concatenate(
        [
          rng.choice(mode, min(budget, len(mode)), replace=False)
          for mode, budget in zip(
            self.modes, ((count + 1) // 2, count // 2), strict=True
          )
        ]
      )
    )

  def batch(self, rows, indices, device):
    return rows.batch(self.data_rows[indices], device) | {
      key: torch.from_numpy(data[indices]).to(device)
      for key, data in self.arrays.items()
    }

  def coverage(self, indices):
    valid = self.arrays["train_mask"][indices]
    q_mode = self.arrays["column"][indices] < N
    return {
      "vectors": len(indices),
      "q_channels": int(valid[q_mode].sum()),
      "v_channels": int(valid[~q_mode].sum()),
    }

  def exposure(self, visits):
    return {
      "held_source_sha256": self.reserved_source,
      "fit_eligible": self.coverage(self.tune),
      "held_eligible": self.coverage(self.held),
      "unique_optimized": self.coverage(np.flatnonzero(visits)),
      "actual_sampled": self.coverage(np.repeat(np.arange(len(visits)), visits)),
      "held_optimized_vectors": int(visits[self.held].sum()),
    }


def response_objectives(policy, batch):
  obs, column = batch["observation"], batch["column"]
  ik, angle, _ = oracle_ik(obs, batch)
  q, v, probability = oracle_reference(batch, ik)
  prediction = control_response(
    policy,
    obs,
    ik,
    angle,
    q,
    v,
    probability,
    column,
    batch["delta"],
  )
  axis_scale = torch.cat((policy.q_scale, policy.v_scale))[column]
  output_scale = policy.a_scale[None] / axis_scale[:, None]
  valid = batch["train_mask"]
  return {
    f"response_{name}": response_loss(
      prediction, batch["derivative"], valid & flag[:, None], output_scale
    )
    for name, flag in (("q", column < N), ("v", column >= N))
  }, prediction


def gradient_norm(loss, parameters):
  gradient = torch.autograd.grad(loss, parameters, retain_graph=True)
  return float(torch.stack([g.square().sum() for g in gradient]).sum().sqrt())


def calibrate_response(stage, rows, cache, rng, device, ratio):
  base_idx = rng.choice(rows.eligible, min(512, len(rows.eligible)), replace=False)
  response_idx = cache.sample(512, rng)
  base = rows.batch(base_idx, device)
  perturbations = cache.batch(rows, response_idx, device)
  baseline = gradient_norm(stage.losses(base)["action"], stage.parameters)
  terms, _ = response_objectives(stage.policy, perturbations)
  native = {key: gradient_norm(value, stage.parameters) for key, value in terms.items()}
  if (
    not np.isfinite([baseline, *native.values()]).all()
    or min(baseline, *native.values()) <= 0
  ):
    raise RuntimeError("Cannot calibrate a nonfinite or zero derivative gradient")
  return {key: ratio * baseline / value for key, value in native.items()}, {
    "base_action_gradient_norm": baseline,
    "unweighted_response_gradient_norms": native,
    "target_gradient_ratio_per_mode": ratio,
    "action_row_indices": base_idx.tolist(),
    "response_row_indices": response_idx.tolist(),
  }


@torch.inference_mode()
def evaluate_response(stage, rows, cache, batch_size, device):
  scores, targets = Metrics(), Metrics()
  for start in range(0, len(cache.held), batch_size):
    batch = cache.batch(rows, cache.held[start : start + batch_size], device)
    _, predicted = response_objectives(stage.policy, batch)
    if not bool(torch.isfinite(predicted).all()):
      raise RuntimeError("Nonfinite held response predictions")
    label = batch["derivative"]
    column = batch["column"]
    same = torch.arange(N, device=device) == (column % N)[:, None]
    for name, mode in (("q", column < N), ("v", column >= N)):
      valid = batch["train_mask"] & mode[:, None]
      for group, mask in (
        ("all", valid),
        ("diagonal", valid & same),
        ("cross", valid & ~same),
      ):
        key = f"{name}_{group}"
        scores.add(key, predicted - label, mask)
        targets.add(key, label, mask)
  target = targets.summary()
  return {
    key: value | {"target_rms": target[key]["rmse"]}
    for key, value in scores.summary().items()
  }
