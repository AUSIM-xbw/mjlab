"""Replay uniform/weighted whole-window schedules and measure the exposure to frozen Train correction strata."""

import argparse
import json
import time
from collections import Counter, defaultdict
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from mz2603_root_cause_loss_audit import SEVERITY_STATES, severity_states
from mz2603_root_cause_training import (
  STAGE,
  STUDY,
  read,
  sample_correction_windows,
  write,
)
from mz2603_root_cause_training_audit import correction_masks, intervals

from mjlab.tasks.mz2603_distillation import dagger
from mjlab.tasks.mz2603_distillation.detachment import DetachmentRule


def audit(study, group, seed, budget, forecast):
  folder = study / f"seed_{seed}" / group
  catalog = read(study / "catalog.json")
  mix = read(STAGE / "training/round8/mixture.json")
  source = []
  for r in catalog:
    origin = r["origin"]
    stream = "bc" if origin == "bc" else "dagger_latest" if origin == "8" else "dagger"
    meta = {"training_stream": stream}
    if origin != "bc":
      meta["student_start_tick"] = r["start"]
    source.append(
      SimpleNamespace(id=r["id"], directory=Path(r["path"]), ticks=r["end"], meta=meta)
    )
  threshold = {
    k: np.array(v).astype("f4")
    for k, v in read(study / "correction_thresholds.json")["thresholds"].items()
  }
  lookup = read(study / "window_weights.json")["windows"]
  sampler = (
    partial(sample_correction_windows, index=lookup) if group in ("E2", "E3") else None
  )
  diffs = [np.zeros(r["end"] - r["start"] + 1, dtype=np.int32) for r in catalog]
  visits = defaultdict(list)
  all_valid = np.zeros((budget, 16), np.int64)
  all_hard = np.zeros_like(all_valid)
  update_sources = []
  cp = torch.load(
    STAGE / "training/round8/latest.pt", map_location="cpu", weights_only=True
  )
  epoch0 = cp["epoch"] + 1
  del cp
  log = (
    None
    if forecast
    else [
      json.loads(s)
      for s in (folder / "training_metrics.jsonl").read_text().splitlines()
    ]
  )
  step = 0
  streams = Counter()
  naxis = Counter()
  verified = 0
  with patch.object(dagger, "group_chunks", intervals):
    for epoch in range(epoch0, epoch0 + 10):
      rng = np.random.default_rng(seed + epoch)
      for stream, _, b in dagger.mixed_batches(
        source,
        128,
        128,
        "cpu",
        rng,
        dagger_fraction=mix["dagger_update_fraction"],
        latest_fraction=mix["latest_dagger_update_fraction"],
        dagger_batch_size=mix["dagger_batch_size"],
        resample_windows=sampler,
      ):
        if not b["learning"].any():
          continue
        update_sources.append(stream)
        if log is not None:
          a = log[step]
          ticks = int(np.maximum(0, b["end"] - b["begin"]).sum())
          assert (
            a["epoch"],
            a["source"],
            a["group_sha256"],
            a["tick_offset"],
            a["batch_ticks"],
          ) == (epoch, stream, b["group_sha"], b["offset"], ticks)
          naxis[stream] += a["valid_action_axis_labels"]
          verified += 1
        for e, lo, hi in zip(b["group"], b["begin"], b["end"], strict=True):
          if lo < hi:
            start = catalog[e.id]["start"]
            visits[e.id].append((step, lo - start, hi - start))
            diffs[e.id][lo - start] += 1
            diffs[e.id][hi - start] -= 1
        step += 1
        streams[stream] += 1
        if step == budget:
          break
      if step == budget:
        break
  totals = defaultdict(Counter)
  by_origin = defaultdict(Counter)
  rule = DetachmentRule.from_config()
  for r in catalog:
    wt = np.cumsum(diffs[r["id"]][:-1])
    alive = wt > 0
    if not alive.any():
      continue
    with np.load(study / "train_features" / f"{r['id']:04}.npz") as f:
      high, hard = correction_masks(f, threshold)
      valid = f["valid"]
      for mask, accumulator in ((valid, all_valid), (hard, all_hard)):
        prefix = np.zeros((len(mask) + 1, 16), dtype=np.int32)
        np.cumsum(mask, axis=0, dtype=np.int32, out=prefix[1:])
        for index, lo, hi in visits[r["id"]]:
          accumulator[index] += prefix[hi] - prefix[lo]
      near = (f["near"] != 0) & valid
      hold = (f["hold"] != 0) & valid
      inward = (f["ref_inward"] != 0) & valid
      released = (f["release"] != 0) & valid
      origin = r["origin"]
      stream = (
        "bc" if origin == "bc" else "dagger_latest" if origin == "8" else "dagger"
      )
      row = Counter()
      for k, arr in {
        "eligible": np.ones(len(wt), bool),
        "corrective_ticks": hard.any(1),
        "large_teacher_ticks": high.any(1),
        "near_boundary_ticks": near.any(1),
        "valid_axis_labels": valid.sum(1),
        "corrective_axis_labels": hard.sum(1),
        "large_teacher_axis_labels": high.sum(1),
        "boundary_axis_labels": near.sum(1),
        "held_boundary_axis_labels": hold.sum(1),
        "reference_inward_boundary_axis_labels": inward.sum(1),
        "released_axis_labels": released.sum(1),
      }.items():
        row[k + "_unique"] = int((arr * alive).sum())
        row[k + "_exposures"] = int((arr * wt).sum())
      if origin != "bc":
        # The same final action can come from a corrected or nominal physical
        # history. Preserve the complete prefix before applying the row mask.
        for name, state in zip(SEVERITY_STATES, severity_states(r, rule), strict=True):
          observed = state & valid
          ticks = state.any(1)
          labels = observed.sum(1)
          for kind, val in (("ticks", ticks), ("valid_axis_labels", labels)):
            row[f"{name}_{kind}_unique"] = int(np.dot(alive.astype(np.int64), val))
            row[f"{name}_{kind}_exposures"] = int(np.dot(wt, val))
      row["distinct_windows"] = 1
      totals[stream].update(row)
      by_origin[origin].update(row)
  if log is not None:
    assert np.array_equal(
      all_valid.sum(1), [r["valid_action_axis_labels"] for r in log]
    )
    assert len(log) == budget and all(
      naxis[s] == v["valid_axis_labels_exposures"] for s, v in totals.items()
    )
  d_all = totals["dagger"].copy()
  d_all.update(totals["dagger_latest"])
  totals["all_dagger"] = d_all
  objective_fraction = (all_hard / np.maximum(1, all_valid)).sum(1) / np.maximum(
    1, np.count_nonzero(all_valid, axis=1)
  )
  actual_streams = np.asarray(update_sources)
  result = {
    "seed": seed,
    "group": group,
    "updates": step,
    "verified_against_real_optimizer_rows": verified,
    "stream_update_count": dict(streams),
    "corrective_axis_share_of_actual_per_update_objective": {
      name: float(objective_fraction[actual_streams == name].mean()) for name in streams
    }
    | {"all_dagger": float(objective_fraction[actual_streams != "bc"].mean())},
    "by_stream": dict(totals),
    "by_collection_origin": dict(by_origin),
    "dagger_corrective_exposure_fraction": d_all["corrective_ticks_exposures"]
    / d_all["eligible_exposures"],
    "dagger_corrective_axis_fraction": d_all["corrective_axis_labels_exposures"]
    / d_all["valid_axis_labels_exposures"],
  }
  output = (
    study / f"planned_{seed}_{group}.json" if forecast else folder / "sampling.json"
  )
  write(output, result)
  print(
    output,
    result["dagger_corrective_exposure_fraction"],
    result["dagger_corrective_axis_fraction"],
    flush=True,
  )


if __name__ == "__main__":
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--study", type=Path, default=STUDY)
  p.add_argument("--groups", nargs="+", default=["E0", "E1", "E2", "E3"])
  p.add_argument("--seed", type=int, default=26040801)
  p.add_argument("--updates", type=int, default=400)
  p.add_argument("--forecast", action="store_true")
  p.add_argument("--wait", action="store_true")
  a = p.parse_args()
  for g in a.groups:
    if a.wait and not a.forecast:
      while not (a.study / f"seed_{a.seed}" / g / "result.json").exists():
        time.sleep(10)
    audit(a.study, g, a.seed, a.updates, a.forecast)
