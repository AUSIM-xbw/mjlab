"""Generate paired perturbation labels from the native MPC on Train traces."""

import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from mz2603_collect import ASSET_URDF
from mz2603_root_cause_native import DIAGNOSTIC_LIBRARY
from mz2603_root_cause_training import CONTROLLER, digest

from mjlab.tasks.mz2603_distillation.commands import CONTROL_NS, JOINT_NAMES
from mjlab.tasks.mz2603_distillation.diagnostic_native import NativeMpcProbe
from mjlab.tasks.mz2603_distillation.native import Status
from mjlab.tasks.mz2603_distillation.stage3_losses import (
  ResponseTargets,
  Stage3Objectives,
)

N = len(JOINT_NAMES)
NOMINAL = ("position_start", "velocity_start", "previous_acceleration")
TIME = ("integration_start_ns", "integration_period_ns")
REFERENCES = (
  "reference_count",
  "reference_stamp_ns",
  "reference_position",
  "reference_velocity",
)
LABEL = ("decision_ns", "label_valid", "status", "acceleration")


def trace_tick(episode, index, clock):
  dagger = episode.meta.get("data_source") == "dagger"
  fields = NOMINAL + TIME + REFERENCES + LABEL
  if dagger:
    fields += tuple(f"teacher_{name}" for name in NOMINAL + TIME)
  data = {k: v[0] for k, v in episode.read(index, index + 1, fields).items()}
  if data["decision_ns"] != clock:
    raise ValueError("Perturbation lookup has a different physical decision clock")
  if dagger:
    for key in (*NOMINAL, TIME[0]):
      if not np.array_equal(data[key], data["teacher_" + key]):
        raise ValueError("Perturbation label did not use the executed nominal state")
  data["start_ns"] = data[TIME[0]]
  data["period_ns"] = data["teacher_" + TIME[1] if dagger else TIME[1]]
  return SimpleNamespace(**data)


def solve_pair(probe, tick, column, delta, tolerance):
  axis = column % N
  valid = tick.label_valid & (tick.status == Status.TRACKING)
  valid &= tick.period_ns == CONTROL_NS
  if not valid[axis]:
    return "no_tracking", np.nan, np.zeros(N, bool)
  base = probe.solve(tick)
  match = (
    valid
    & (base["status"] == 0)
    & (abs(base["acceleration"] - tick.acceleration) <= tolerance)
  )
  if not match[axis]:
    return "cold_warm_rejected", np.nan, np.zeros(N, bool)
  # NativeMpcProbe reinitializes one independent solver per axis. Solving
  # only the selected coordinate on each side keeps all other axes fixed.
  shift = np.zeros(N)
  shift[axis] = delta
  key = "q" if column < N else "v"
  start = tick.position_start if key == "q" else tick.velocity_start
  plus, minus = [probe.solve(tick, **{key: start + sign * shift}) for sign in (1, -1)]
  a, p, m = (float(s["acceleration"][axis]) for s in (base, plus, minus))
  if plus["status"][axis] or minus["status"][axis] or not np.isfinite([p, m]).all():
    return "side_failed", np.nan, np.zeros(N, bool)
  derivative = (p - m) / (2 * delta)
  flags = (
    base["active_constraints"]
    | plus["active_constraints"]
    | minus["active_constraints"]
  )
  if flags[axis] or abs((p + m - 2 * a) / delta) > 0.2 + 0.1 * abs(derivative):
    return "nonsmooth", np.nan, np.zeros(N, bool)
  others = match & (plus["status"] == 0) & (minus["status"] == 0)
  # Unchanged axes are paired zero targets. Treat any cold solver
  # nonrepeatability on those axes as missing, rather than labeling noise.
  others &= np.abs(plus["acceleration"] - minus["acceleration"]) < 1e-7
  others[axis] = False
  return "smooth", derivative, others


class TrainResponses:
  def __init__(self, episodes, settings, root, seed):
    self.episodes = {str(ep.directory.resolve()): ep for ep in episodes}
    self.settings = settings
    probe_contract = {
      "label_format": 1,
      "settings": settings,
      "seed": seed,
      "diagnostic_sha256": digest(DIAGNOSTIC_LIBRARY),
      "controller_sha256": digest(CONTROLLER),
      "urdf_sha256": digest(ASSET_URDF),
    }
    self.key = hashlib.sha256(
      json.dumps(probe_contract, sort_keys=True).encode()
    ).hexdigest()
    self.root = root / self.key
    self.root.mkdir(parents=True, exist_ok=True)
    (self.root / "contract.json").write_text(
      json.dumps(probe_contract, indent=2) + "\n"
    )
    self.probe = NativeMpcProbe(DIAGNOSTIC_LIBRARY, CONTROLLER, ASSET_URDF)

  def close(self):
    self.probe.__exit__()

  def prepare(self, batch):
    names = batch["episode_names"]
    if not set(names) <= self.episodes.keys():
      raise ValueError("Control response accepts only stage-approved Train episodes")
    batch_id = f"{batch['group_sha256']}_{batch['tick_offset']}"
    cache = self.root / f"{batch_id}.npz"
    if not cache.exists():
      data = self.label_batch(batch, batch_id)
      temp = cache.with_suffix(f".{os.getpid()}.npz")
      np.savez_compressed(temp, **data)
      try:
        os.link(temp, cache)
      except FileExistsError:
        pass  # A paired experiment already published the labels.
      finally:
        temp.unlink()
    with np.load(cache, allow_pickle=False) as z:
      if not np.array_equal(z["clocks"], batch["decision"][z["lanes"], z["times"]]):
        raise ValueError("Cached response clocks differ from the current batch")
      coverage = {name: int(z[name]) for name in z.files if name.startswith("stage3_")}
      probe_rows = {}
      for t in np.unique(z["times"]):
        mask = z["times"] == t
        probe_rows[int(t)] = ResponseTargets(
          *(
            z[k][mask] for k in ("lanes", "columns", "deltas", "diagonal", "cross_mask")
          )
        )
    return probe_rows, coverage

  def label_batch(self, batch, batch_id):
    settings = self.settings
    rng = np.random.default_rng(
      int(hashlib.sha256((self.key + batch_id).encode()).hexdigest()[:16], 16)
    )
    learning = batch["learning"]
    times = np.flatnonzero(learning.any(axis=0))
    counts = dict.fromkeys(
      ("no_tracking", "cold_warm_rejected", "side_failed", "nonsmooth", "smooth"), 0
    )
    rows = defaultdict(list)
    for bucket in np.array_split(times, settings["times_per_batch"]):
      if not len(bucket):
        continue
      t = int(rng.choice(bucket))
      options = np.flatnonzero(learning[:, t])
      count = min(len(options), settings["lanes_per_time"])
      lanes = rng.choice(options, count, replace=False)
      columns = np.resize(rng.permutation(2 * N), count)
      for lane, column in zip(lanes, columns, strict=True):
        delta = settings["position_delta_rad" if column < N else "velocity_delta_rad_s"]
        episode = self.episodes[batch["episode_names"][lane]]
        clock = batch["decision"][lane, t]
        tick = trace_tick(episode, batch["episode_offsets"][lane] + t, clock)
        status, label, mask = solve_pair(
          self.probe, tick, int(column), delta, settings["cold_warm_tolerance_rad_s2"]
        )
        counts[status] += 1
        if status == "smooth":
          for key, value in (
            ("times", t),
            ("lanes", lane),
            ("clocks", clock),
            ("columns", column),
            ("deltas", delta),
            ("diagonal", label),
            ("cross_mask", mask),
          ):
            rows[key].append(value)
    return {
      **{
        key: np.asarray(rows[key], dtype=np.int64)
        for key in ("times", "lanes", "clocks", "columns")
      },
      "deltas": np.asarray(rows["deltas"], dtype=np.float32),
      "diagonal": np.asarray(rows["diagonal"], dtype=np.float32),
      "cross_mask": np.asarray(rows["cross_mask"], dtype=bool).reshape(-1, N),
      **{f"stage3_response_{key}": value for key, value in counts.items()},
      "stage3_response_q": sum(c < N for c in rows["columns"]),
      "stage3_response_v": sum(c >= N for c in rows["columns"]),
    }


def make_auxiliary(config, names, episodes, study: Path, seed, device):
  responses = (
    TrainResponses(episodes, config["response"], study / "response_labels", seed)
    if "control_q" in names or "control_v" in names
    else None
  )
  if "response_cross_weight_override" in config:
    # Changing the loss weight must preserve sampled perturbations and cached labels.
    config = config | {
      "response": config["response"]
      | {"cross_joint_weight": config["response_cross_weight_override"]}
    }
  return Stage3Objectives(config, names, device, responses=responses)
