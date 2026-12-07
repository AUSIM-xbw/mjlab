"""Reconstruct R8 optimizer exposure and audit only the frozen BC/DAgger Train trajectories."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import numpy as np
import torch
import yaml
from mz2603_root_cause_training import STAGE, STUDY, digest, read, write

from mjlab.tasks.mz2603_distillation import dagger
from mjlab.tasks.mz2603_distillation.commands import (
  AXES,
  JOINT_NAMES,
  PLAYBACK_NS,
)
from mjlab.tasks.mz2603_distillation.detachment import DetachmentRule

OLD = STAGE.parent / "stage1_stage2"


def catalog():
  manifest = read(OLD / "training/frozen_training_split.json")
  paths = [("bc", Path(name)) for name in manifest["train"]]
  for n in range(1, 9):
    folder = OLD / "dagger" if n == 1 else STAGE / f"round{n}"
    for name in read(folder / "quality_files.json")["quality_files"]:
      report = read(Path(name))
      paths.extend(
        (str(n), Path(report["input"]) / ep) for ep in report["usable_episodes"]
      )
  output = []
  for i, (origin, path) in enumerate(paths):
    m = read(path / "meta.json")
    start = m.get("student_start_tick", 0)
    output.append(
      {
        "id": i,
        "origin": origin,
        "path": str(path.resolve()),
        "start": start,
        "end": m["ticks"],
      }
    )
  assert len({r["path"] for r in output}) == len(output)
  return output


def intervals(group, steps, device, *, align_takeovers):
  starts = np.array([e.meta.get("student_start_tick", 0) for e in group])
  stops = np.array([e.ticks for e in group])
  delays = starts.max() - starts if align_takeovers else np.zeros_like(starts)
  group_sha = hashlib.sha256(
    "\0".join(str(e.directory) for e in group).encode()
  ).hexdigest()
  for offset in range(0, int((stops + delays).max()), steps):
    begin = np.maximum(starts, offset - delays)
    end = np.minimum(stops, offset - delays + steps)
    yield {
      "learning": end > begin,
      "group": group,
      "begin": begin,
      "end": end,
      "group_sha": group_sha,
      "offset": offset,
    }


def clip_summary(log, threshold):
  """The norm is shared by all parameters and losses in an optimizer update."""
  grad = np.array([row["grad_norm"] for row in log])
  return {
    "updates": len(grad),
    "threshold": threshold,
    "clipped_updates": int((grad > threshold).sum()),
    "fraction": float((grad > threshold).mean()),
    "norm_mean": float(grad.mean()),
    "norm_p95": float(np.quantile(grad, 0.95)),
  }


def reconstruct(study, *, objective_weights=False, clipping=False):
  rows = catalog()
  if clipping:
    assert rows == read(study / "catalog.json")
  else:
    write(study / "catalog.json", rows)
  diffs = [np.zeros(r["end"] - r["start"] + 1, dtype=np.int32) for r in rows]
  checks: list[dict[str, Any]] = []
  if objective_weights:
    valid_prefix = []
    weight_diff = []
    for row in rows:
      with np.load(study / "train_features" / f"{row['id']:04}.npz") as f:
        valid = f["valid"]
      p = np.zeros((len(valid) + 1, 16), np.int32)
      np.cumsum(valid, axis=0, dtype=np.int32, out=p[1:])
      valid_prefix.append(p)
      weight_diff.append(np.zeros(p.shape, np.float64))
  for n in (1, 2, 3, 5, 6, 7, 8):
    folder = OLD / "training/group_B" if n == 1 else STAGE / f"training/round{n}"
    settings = yaml.safe_load(
      (
        (OLD / "training/group_B.yaml") if n == 1 else folder / "config.yaml"
      ).read_text()
    )["training"]
    mix = read(folder / "mixture.json")
    source = []
    for r in rows:
      name = r["origin"]
      if name != "bc" and int(name) > n:
        continue
      stream = (
        "bc"
        if name == "bc"
        else "dagger_latest"
        if n > 1 and name == str(n)
        else "dagger"
      )
      meta = {"training_stream": stream}
      if name != "bc":
        meta["student_start_tick"] = r["start"]
      source.append(
        SimpleNamespace(
          id=r["id"], directory=Path(r["path"]), ticks=r["end"], meta=meta
        )
      )
    log = [
      json.loads(row)
      for row in (folder / "training_metrics.jsonl").read_text().splitlines()
    ]
    step = 0
    counter = defaultdict(int)
    with patch.object(dagger, "group_chunks", intervals):
      for epoch in range(log[0]["epoch"], log[-1]["epoch"] + 1):
        rng = np.random.default_rng(settings["seed"] + epoch)
        for stream, _, b in dagger.mixed_batches(
          source,
          settings["batch_size"],
          settings["bptt_steps"],
          "cpu",
          rng,
          dagger_fraction=mix["dagger_update_fraction"],
          latest_fraction=mix.get("latest_dagger_update_fraction"),
          dagger_batch_size=mix.get("dagger_batch_size"),
        ):
          if not b["learning"].any():
            continue
          actual = log[step]
          nrows = int(np.maximum(0, b["end"] - b["begin"]).sum())
          assert (
            actual["epoch"],
            actual["source"],
            actual["group_sha256"],
            actual["tick_offset"],
            actual["batch_ticks"],
          ) == (epoch, stream, b["group_sha"], b["offset"], nrows), (
            n,
            step,
            actual["group_sha256"],
            b["group_sha"],
          )
          if objective_weights:
            labels = np.zeros(16, np.int64)
            for ep, begin, end in zip(b["group"], b["begin"], b["end"], strict=True):
              if begin < end:
                start = rows[ep.id]["start"]
                v = valid_prefix[ep.id]
                labels += v[end - start] - v[begin - start]
            assert labels.sum() == actual["valid_action_axis_labels"]
            normal = np.maximum(labels, 1) * max(np.count_nonzero(labels), 1)
            coef = np.where(labels > 0, 1.0 / normal, 0.0)
          is_clipped = actual["grad_norm"] > settings["gradient_clip"]
          for ep, begin, end in zip(b["group"], b["begin"], b["end"], strict=True):
            if begin < end and (not clipping or is_clipped):
              start = rows[ep.id]["start"]
              diffs[ep.id][begin - start] += 1
              diffs[ep.id][end - start] -= 1
              if objective_weights:
                weight_diff[ep.id][begin - start] += coef
                weight_diff[ep.id][end - start] -= coef
          counter[stream] += nrows
          step += 1
          if step == len(log):
            break
    assert step == len(log)
    source_counts = read(folder / "training_exposure.json")
    assert dict(counter) == {s: v["supervised_ticks"] for s, v in source_counts.items()}
    checks.append(
      {
        "round": n,
        "updates": step,
        "actual_per_log_stream_group_offset_and_tick_count_verified": True,
        "exposures": dict(counter),
        "gradient_clip": {
          name: clip_summary(
            [r for r in log if r["source"] == name], settings["gradient_clip"]
          )
          for name in counter
        },
        "ticks_in_clipped_updates": sum(
          r["batch_ticks"] for r in log if r["grad_norm"] > settings["gradient_clip"]
        ),
      }
    )
  counts: dict[str, Any] = {
    str(r["id"]): np.cumsum(diffs[r["id"]][:-1], dtype=np.int16) for r in rows
  }
  sums = defaultdict(lambda: np.zeros(3, dtype=np.int64))
  for r in rows:
    a = counts[str(r["id"])]
    assert a.min() >= 0
    sums[r["origin"]] += [len(a), np.count_nonzero(a), a.sum(dtype=np.int64)]
  if clipping:
    assert sum(v[2] for v in sums.values()) == sum(
      c["ticks_in_clipped_updates"] for c in checks
    )
    np.savez_compressed(study / "lineage_clipped_exposure.npz", **counts)
    write(study / "gradient_history_mixed.json", {"rounds": checks})
    return
  old_truth = read(STAGE / "training/selected_lineage_audit.json")[
    "including_group_b_dagger_fit"
  ]["by_origin"]
  for name, v in sums.items():
    assert v.tolist() == [
      old_truth[name][k]
      for k in (
        "eligible_ticks",
        "unique_supervised_ticks",
        "all_supervised_tick_exposures",
      )
    ]
  if objective_weights:
    coefficient_folder = study / "objective_coefficients"
    coefficient_folder.mkdir(exist_ok=True)
    total = 0.0
    for r, d, v in zip(rows, weight_diff, valid_prefix, strict=True):
      c = np.maximum(0, np.cumsum(d[:-1], axis=0)).astype(np.float32)
      total += float(np.sum(c * np.diff(v, axis=0), dtype=np.float64))
      np.savez_compressed(coefficient_folder / f"{r['id']:04}.npz", weight=c)
    assert abs(total - sum(v["updates"] for v in checks)) < 0.01, (total, checks)
    write(
      study / "objective_weights.json",
      {
        "sum_of_all_valid_action_loss_coefficients": total,
        "actual_optimizer_updates": sum(v["updates"] for v in checks),
        "checked_axis_labels_against_every_optimizer_log": True,
        "meaning": "Each appearance contributes 1/(represented axes × valid labels of that axis in the actual whole BPTT update). Replaying final R8 residuals with these coefficients measures the original objective on those rows, not historical parameter gradients.",
      },
    )
    return
  np.savez_compressed(study / "lineage_exposure.npz", **counts)
  write(
    study / "lineage_check.json",
    {
      "original_selected_lineage_sha256": digest(
        STAGE / "training/selected_lineage_audit.json"
      ),
      "rounds": checks,
      "eligible_unique_exposure_by_origin": {k: v.tolist() for k, v in sums.items()},
    },
  )


def cache_window(row, folder, rule):
  out = folder / f"{row['id']:04}.npz"
  if out.exists():
    return
  path = Path(row["path"])
  parts = defaultdict(list)
  offset = 0
  last_side = None
  for shard in sorted(path.glob("trace_*.npz")):
    with np.load(shard, allow_pickle=False) as data:
      size = len(data["decision_ns"])
      left = max(0, row["start"] - offset)
      right = min(size, row["end"] - offset)
      offset += size
      if left >= right:
        continue
      s = slice(left, right)
      q = data["position_start"][s]
      v = data["velocity_start"][s]
      body = data["body_state"][s]
      actual = body[:, AXES]
      velocity = body[:, 19 + AXES]
      stamp = data["reference_stamp_ns"][s]
      slot = np.arange(stamp.shape[-1]) < data["reference_count"][s, ..., None]
      aligned = slot & (stamp == (data["decision_ns"][s] - PLAYBACK_NS)[:, None, None])
      assert np.all(aligned.sum(-1) <= 1)
      index = aligned.argmax(-1)[..., None]
      rq = np.take_along_axis(data["reference_position"][s], index, axis=-1)[..., 0]
      rv = np.take_along_axis(data["reference_velocity"][s], index, axis=-1)[..., 0]
      match = aligned.any(-1) & np.isfinite(rq) & np.isfinite(rv)
      dq = np.where(match, rq - q, np.nan)
      dv = np.where(match, rv - v, np.nan)
      side = np.where(
        actual >= rule.upper - rule.boundary_band_rad,
        1,
        np.where(actual <= rule.lower + rule.boundary_band_rad, -1, 0),
      ).astype("int8")
      previous = np.concatenate(
        ((side[0] if last_side is None else last_side)[None], side[:-1]), axis=0
      )
      release = np.where(
        (previous != 0) & (side != previous) & (previous * velocity < 0), previous, 0
      )
      last_side = side[-1]
      fields = {
        "a": data["acceleration"][s],
        "valid": data["label_valid"][s],
        "q_gap": actual - q,
        "v_gap": velocity - v,
        "ref_q_gap": dq,
        "ref_v_gap": dv,
        "near": side,
        "hold": np.where(np.abs(velocity) <= 0.05, side, 0),
        "release": release,
        "ref_inward": np.where(match & (side * rv < -0.05), side, 0),
      }
      for k, value in fields.items():
        parts[k].append(
          np.asarray(value, np.float32) if value.dtype.kind == "f" else value
        )
  assert offset == row["end"]
  merged: dict[str, Any] = {k: np.concatenate(v) for k, v in parts.items()}
  assert len(merged["a"]) == row["end"] - row["start"]
  tmp = out.with_suffix(".tmp")
  with tmp.open("wb") as f:
    np.savez(f, **merged)
  tmp.replace(out)


def correction_masks(data, thresholds):
  a = data["a"]
  action = data["valid"] & np.isfinite(a)
  high = action & (np.abs(a) >= np.asarray(thresholds["a"]))
  response = np.zeros(action.shape, dtype=bool)
  for name in ("q_gap", "ref_q_gap", "ref_v_gap"):
    gap = data[name]
    response |= (np.abs(gap) >= thresholds[name]) & (gap * a > 0)
  return high, high & response


def audit_features(study, workers):
  from concurrent.futures import ThreadPoolExecutor

  rows = read(study / "catalog.json")
  folder = study / "train_features"
  folder.mkdir(exist_ok=True)
  rule = DetachmentRule.from_config()
  with ThreadPoolExecutor(workers) as pool:
    for _ in pool.map(lambda row: cache_window(row, folder, rule), rows):
      pass
  keys = ("a", "q_gap", "ref_q_gap", "ref_v_gap")
  pool = defaultdict(list)
  for row in rows:
    shift = row["id"] % 197
    with np.load(folder / f"{row['id']:04}.npz") as f:
      valid = f["valid"][shift::197]
      for key in keys:
        pool[key].append(np.where(valid, np.abs(f[key][shift::197]), np.nan))
  threshold = {k: np.nanquantile(np.concatenate(pool[k]), 0.90, axis=0) for k in keys}
  # Sub-microscopic/no-motion residuals must not identify an episode as corrective.
  for k in keys:
    threshold[k] = np.maximum(threshold[k], 1e-6)
  write(
    study / "correction_thresholds.json",
    {
      "rule": "Per-axis Train P90 absolute Teacher action and a directionally consistent P90 nominal-to-measured position, reference-to-nominal position, or reference-to-nominal velocity discrepancy. Reference node 0 requires exact playback stamp. Quantiles on every 197th eligible Train tick with origin-independent row offset id%197. No Validation or Test.",
      "joints": list(JOINT_NAMES),
      "subsample_counts": [
        int(v) for v in np.isfinite(np.concatenate(pool["a"])).sum(0)
      ],
      "thresholds": {k: v.tolist() for k, v in threshold.items()},
    },
  )
  windows = {}
  scores = defaultdict(list)
  with np.load(study / "lineage_exposure.npz") as exposure:
    for row in rows:
      if row["origin"] == "bc":
        continue
      with np.load(folder / f"{row['id']:04}.npz") as f:
        _, correct = correction_masks(f, threshold)
        ticks = correct.any(-1)
        rates = float(ticks.mean())
        scores[row["origin"]].append(rates)
        echo = exposure[str(row["id"])]
        windows[row["path"]] = {
          "round": row["origin"],
          "id": row["id"],
          "correction_fraction": rates,
          "correction_ticks": int(ticks.sum()),
          "r8_parent_optimized_correction_exposures": int(echo[ticks].sum()),
        }
  cuts = {k: float(np.quantile(v, 0.75)) for k, v in scores.items()}
  for result in windows.values():
    result["weight"] = (
      4
      if result["correction_fraction"] >= cuts[result["round"]]
      and result["correction_ticks"] > 0
      else 1
    )
  write(
    study / "window_weights.json",
    {
      "rule": "Within each collection source and binary duration bucket (the existing aligned sampler length class), draw complete windows with replacement. Preserve bucket counts and original lane index placement before length grouping. Fourfold sampling weight for positive correction density at or above its within-source upper quartile, unit weight otherwise. Keep window count for each source. BC untouched. A correction tick has >=1 axis meeting the frozen Train-only criterion. Uniform seed-paired baseline uses its original loader.",
      "source_quantile_75": cuts,
      "thresholds_sha256": digest(study / "correction_thresholds.json"),
      "windows": windows,
    },
  )


def earlier_bc(study, *, clipping=False):
  """Audit both complete formal BC epochs in the exact checkpoint chosen for Group B."""
  rows = [r for r in read(study / "catalog.json") if r["origin"] == "bc"]
  folder = OLD / "training/stage1a"
  selected = folder / "epoch_0003.pt"
  legacy = STAGE.parent / "policy_validation"
  parent = legacy / "bc_control/latest.pt"
  params = [
    json.loads(s)
    for s in (OLD / "training/run_parameters.jsonl").read_text().splitlines()
  ]
  assert (
    digest(parent)
    == next(x for x in params if x["name"] == "stage1a")["initial_checkpoint_sha256"]
  )
  assert (
    digest(selected)
    == next(x for x in params if x["name"] == "group_B")["initial_checkpoint_sha256"]
  )
  cp = torch.load(selected, map_location="cpu", weights_only=True)
  init = torch.load(parent, map_location="cpu", weights_only=True)
  settings = cp["config"]["training"]
  log = [
    json.loads(s)
    for s in (folder / "training_metrics.jsonl").read_text().splitlines()
    if json.loads(s)["updates"] <= cp["updates"]
  ]
  assert len(log) == cp["updates"] - init["updates"]
  episodes = [
    SimpleNamespace(id=r["id"], directory=Path(r["path"]), ticks=r["end"], meta={})
    for r in rows
  ]
  vprefix = []
  weightdiff = []
  appear = []
  for r in rows:
    with np.load(study / "train_features" / f"{r['id']:04}.npz") as f:
      v = f["valid"]
    prefix = np.zeros((len(v) + 1, 16), dtype=np.int32)
    np.cumsum(v, axis=0, dtype=np.int32, out=prefix[1:])
    vprefix.append(prefix)
    weightdiff.append(np.zeros(prefix.shape, dtype=np.float64))
    appear.append(np.zeros(len(v) + 1, dtype=np.int16))
  step = 0
  for epoch in sorted({r["epoch"] for r in log}):
    rng = np.random.default_rng(settings["seed"] + epoch)
    for group in dagger.episode_groups(episodes, settings["batch_size"], rng):
      for b in intervals(group, settings["bptt_steps"], "cpu", align_takeovers=False):
        a = log[step]
        valid = np.zeros(16, np.int64)
        ticks = 0
        for ep, lo, hi in zip(group, b["begin"], b["end"], strict=True):
          if lo < hi:
            valid += vprefix[ep.id][hi] - vprefix[ep.id][lo]
            ticks += hi - lo
        assert (
          a["epoch"],
          a["source"],
          a["group_sha256"],
          a["tick_offset"],
          a["batch_ticks"],
          a["valid_action_axis_labels"],
        ) == (epoch, "bc", b["group_sha"], b["offset"], ticks, valid.sum())
        coeff = np.where(
          valid > 0, 1.0 / (np.maximum(valid, 1) * max(np.count_nonzero(valid), 1)), 0.0
        )
        for ep, lo, hi in zip(group, b["begin"], b["end"], strict=True):
          if lo < hi:
            weightdiff[ep.id][lo] += coeff
            weightdiff[ep.id][hi] -= coeff
            if not clipping or a["grad_norm"] > settings["gradient_clip"]:
              appear[ep.id][lo] += 1
              appear[ep.id][hi] -= 1
        step += 1
  assert step == len(log)
  if clipping:
    counts: dict[str, Any] = {
      str(r["id"]): np.cumsum(w[:-1], dtype=np.int16)
      for r, w in zip(rows, appear, strict=True)
    }
    assert sum(v.sum() for v in counts.values()) == sum(
      r["batch_ticks"] for r in log if r["grad_norm"] > settings["gradient_clip"]
    )
    np.savez_compressed(study / "earlier_bc_clipped_exposure.npz", **counts)
    pilot = {}
    for name in ("bc", "bc_control"):
      prior = legacy / name
      stream = [
        json.loads(s)
        for s in (prior / "training_metrics.jsonl").read_text().splitlines()
      ]
      threshold = yaml.safe_load((prior / "config.yaml").read_text())["training"][
        "gradient_clip"
      ]
      pilot[name] = clip_summary(stream, threshold)
    assert sum(x["updates"] for x in pilot.values()) == init["updates"]
    write(
      study / "gradient_history_formal_bc.json",
      {
        "formal": clip_summary(log, settings["gradient_clip"]),
        "pilot_outside_formal_dataset": pilot,
      },
    )
    return
  out = study / "earlier_bc_coefficients"
  out.mkdir(exist_ok=True)
  mass = 0
  for r, d, w, v in zip(rows, weightdiff, appear, vprefix, strict=True):
    weights = np.maximum(0, np.cumsum(d[:-1], axis=0)).astype("f4")
    appearances = np.cumsum(w[:-1])
    assert (appearances == 2).all()
    mass += float(np.sum(weights * np.diff(v, axis=0), dtype=np.float64))
    np.savez_compressed(out / f"{r['id']:04}.npz", weight=weights)
  assert abs(mass - step) < 0.01
  frozen = read(OLD / "training/frozen_training_split.json")
  legacy_split = read(legacy / "split.json")
  legacy_names = {
    read(Path(path) / "meta.json")["source"] for path in legacy_split["train"]
  }
  stages = read(legacy / "training_summary.json")["training"]
  overlap = {
    k: len(
      legacy_names & {read(Path(path) / "meta.json")["source"] for path in frozen[k]}
    )
    for k in ("train", "validation", "test")
  }
  assert overlap["validation"] == overlap["test"] == 0
  write(
    study / "earlier_bc_ancestry.json",
    {
      "formal_341_train_ancestor": {
        "checkpoint_sha256": digest(selected),
        "initial_sha256": digest(parent),
        "optimized_updates": step,
        "optimizer_steps": [log[0]["updates"], log[-1]["updates"]],
        "fully_replayed_epochs": sorted({r["epoch"] for r in log}),
        "unique_ticks": sum(r["end"] for r in rows),
        "supervised_tick_exposures": sum(r["batch_ticks"] for r in log),
        "valid_axis_label_exposures": sum(r["valid_action_axis_labels"] for r in log),
        "effective_objective_mass": mass,
        "observations_per_eligible_row": 2,
      },
      "earlier_pilot_outside_formal_corpus": {
        "checkpoint_sha256": digest(parent),
        "pilot_recordings": len(legacy_names),
        "trainable_tick_exposures": sum(
          stages[k]["real_control_ticks"] for k in ("bc", "bc_control")
        ),
        "optimizer_updates": init["updates"],
        "source_mcap_overlap_with_formal_splits": overlap,
        "reason": "The older pilot episodes reside in a separately generated corpus. Same source MCAP does not establish bit-identical physical feedback, teacher labels or traces. Pilot exposures are not counted as visits to the formal 6h BC/8.060h DAgger rows.",
      },
    },
  )


if __name__ == "__main__":
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument(
    "mode", choices=("exposure", "features", "effective", "earlier-bc", "clipping")
  )
  ap.add_argument("--study", type=Path, default=STUDY)
  ap.add_argument("--workers", type=int, default=5)
  a = ap.parse_args()
  a.study.mkdir(exist_ok=True, parents=True)
  if a.mode == "exposure":
    reconstruct(a.study)
  elif a.mode == "features":
    audit_features(a.study, a.workers)
  elif a.mode == "effective":
    reconstruct(a.study, objective_weights=True)

  elif a.mode == "earlier-bc":
    earlier_bc(a.study)
  elif a.mode == "clipping":
    reconstruct(a.study, clipping=True)
    earlier_bc(a.study, clipping=True)
