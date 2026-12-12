"""Freeze full Train stimuli and replay draws for a short DAgger round."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import yaml
from mz2603_collect import digest
from mz2603_collect_corrected_dagger import planned_sources
from mz2603_corrected_e3 import read
from mz2603_prepare_corpus import write_json
from mz2603_prepare_corrected_d6 import check_file, checked_arrays, inherited_bc
from mz2603_prepare_unified_dagger import prepare_one
from mz2603_teacher_acceptance import CONFIG
from mz2603_train_corrected_d6 import (
  ITERATIVE_CONTRACT,
  Study,
  gradient_audit,
  verify_paths,
  weight_fingerprint,
)

from mjlab.tasks.mz2603_distillation.unified.arm_angle import MeasuredArmAngles
from mjlab.tasks.mz2603_distillation.unified.corrected_capture import CAPTURE_CONTRACT
from mjlab.tasks.mz2603_distillation.unified.joint_dagger_data import SequenceStore
from mjlab.tasks.mz2603_distillation.unified.observation import TICKS_NS
from mjlab.tasks.mz2603_distillation.unified.storage import write_replay_rows


def stratified(rows, key, rng):
  pools = defaultdict(list)
  for row in rows:
    pools[key(row)].append(row)
  order = list(pools)
  rng.shuffle(order)
  for values in pools.values():
    rng.shuffle(values)
  return [
    pools[group][idx]
    for idx in range(max(map(len, pools.values()), default=0))
    for group in order
    if idx < len(pools[group])
  ]


def source_stratum(row):
  source = Path(row["source"])
  capture = row.get("capture") or source.stem
  return (
    row.get("device", "TEST-044"),
    capture[:8],
    int(np.searchsorted([25, 50, 90], row["source_duration_ns"] / 1e9)),
  )


def plan_sources(prior, out, seed, avoid, *, fresh=24, fallback=12):
  """Use ample new Train sources and stratify motion before starting physics."""
  all_rows = read(prior / "sources/train_and_fixed_evaluation.json")["episodes"]
  old_draw = prior / "draw/selection.json"
  cached = [row for row in read(old_draw) if "input" in row and row["id"] not in avoid]
  cached_ids = {row["id"] for row in cached}
  pool = [
    row
    for row in all_rows
    if row["split"] == "train"
    and row["id"] not in avoid | cached_ids
    and 12e9 <= row["source_duration_ns"] <= 95e9
  ]
  rng = np.random.default_rng(seed)
  selected = stratified(pool, source_stratum, rng)[:fresh]
  inputs = out / "inputs"
  inputs.mkdir(parents=True, exist_ok=False)
  with ProcessPoolExecutor(max_workers=8) as workers:
    rows = list(workers.map(partial(prepare_one, out=out, inputs=inputs), selected))
  ready = [
    row | {"input": str(out / row["input"])}
    for row in rows
    if "input" in row
    and row["input_audit"]["measured_initial_present"]
    and row["input_audit"]["position_speed_p95_m_s"] is not None
  ]
  cached = [
    row | {"input": str(old_draw.parent / row["input"])}
    for row in cached
    if row["input_audit"]["measured_initial_present"]
    and row["input_audit"]["position_speed_p95_m_s"] is not None
  ]

  def motion(row):
    audit = row["input_audit"]
    return (
      row.get("device", "TEST-044"),
      int(np.searchsorted([0.35, 0.75, 1.2], audit["position_speed_p95_m_s"])),
      audit["waist_orientation_present_ticks"] > 0,
    )

  picked = stratified(ready, motion, rng) + stratified(cached, motion, rng)[:fallback]
  path = out / "TRAIN_INPUTS.json"
  write_json(path, picked)
  planned_sources(prior, path)
  write_json(
    out / "TRAIN_INPUT_AUDIT.json",
    {
      "seed": seed,
      "excluded_previously_collected_ids": sorted(avoid),
      "fresh_preprocessing_results": rows,
      "fresh_eligible_recordings": len(ready),
      "ordered_recordings": [row["id"] for row in picked],
      "physical_input_plan_sha256": digest(path),
    },
  )
  return path


def verified_captures(paths, frozen, parent_path, config):
  parent = read(parent_path)
  manifests = [read(path) for path in paths]
  for index, capture in enumerate(manifests):
    if (
      capture["contract"] != CAPTURE_CONTRACT
      or capture["split"] != "train"
      or capture["pilot"]
      or not capture["train_ready"]
      or capture["teacher"]["frozen"] != frozen["teacher"]
      or capture["mechanism"] != frozen["mechanism"]
      or capture["profiles_sha256"] != frozen["profiles_sha256"]
      or capture["executor"]["sha256"] != parent["executor_sha256"]
      or capture["control_period_ns"] != TICKS_NS
      or capture["physics_step_ns"] != frozen["physics_ns"]
      or (index == 0 and capture["parent"]["sha256"] != parent["parent_sha256"])
      or (index == 0 and capture["parent_selection_sha256"] != digest(parent_path))
      or (index == 0 and capture["capture_config_sha256"] != digest(config))
    ):
      raise ValueError(
        f"Unexpected capture mechanism, ownership or lineage in {paths[index]}"
      )
    check_file(Path(capture["parent"]["path"]), capture["parent"]["sha256"])
  return manifests


def select_recordings(paths, manifests):
  """Carry forward recent state coverage and retain historical corrective visits."""
  rows, seen = [], set()
  for i, (path, capture) in enumerate(zip(paths, manifests, strict=True)):
    pool = [entry for entry in capture["recordings"] if entry["train_retained"]]
    if i:
      pool.sort(
        key=lambda entry: (
          -entry["counts"]["takeovers"],
          -entry["counts"]["compatible_ik_axes"] / max(entry["executed_ticks"], 1),
          entry["source"]["id"],
        )
      )
    ticks = 0
    for entry in pool:
      source = entry["source"]
      hashes = {source["source_sha256"], *(p["sha256"] for p in source["source_parts"])}
      if seen & hashes:
        continue
      raw_prefix = (
        capture["mechanism"]["name"] == "R3-NoIKGate"
        and entry.get("raw_history")
        and entry["verified_prefix_ticks"] > 0
      )
      if (not entry["complete_stimulus"] and not raw_prefix) or source[
        "split"
      ] != "train":
        raise ValueError("Only complete Train captures can enter optimization")
      rows.append(
        entry
        | {
          "capture_index": i,
          "capture_manifest": str(path),
          "collection_policy": capture["parent"],
        }
      )
      seen.update(hashes)
      ticks += entry["counts"]["supervised_ticks"]
      if i and ticks >= 24000:
        break
  return rows


def bc_draw(prior, old_plan, updates, window_offset):
  path = check_file(prior / "training-plan/draws.npz", old_plan["draws_sha256"])
  with np.load(path, allow_pickle=False) as previous:
    windows = previous["bc_windows"][window_offset : window_offset + updates].copy()
    mask = previous["bc_mask"][window_offset : window_offset + updates].copy()
  if len(windows) != updates or np.any(windows[0, :, 1] > 0):
    raise ValueError("BC replay must begin at start-of-recording causal windows")
  indexes = []
  for update, (select, used) in enumerate(zip(windows, mask, strict=True), start=1):
    lane, time = np.where(used)
    indexes.append(
      np.column_stack(
        (np.full(len(lane), update), select[lane, 0], select[lane, 1] + time)
      )
    )
  return windows, mask, np.concatenate(indexes).astype(np.int32)


def sample_dagger(eligible, offsets, entries, shares, count, seed):
  members = np.searchsorted(offsets, eligible, side="right") - 1
  groups = np.array([entry["capture_index"] for entry in entries])[members]
  if sum(shares) <= 0 or shares[0] < 0.5:
    raise ValueError(
      "A majority of the DAgger supervision must come from the current parent"
    )
  active = [
    (i, share, eligible[groups == i])
    for i, share in enumerate(shares)
    if share > 0 and np.any(groups == i)
  ]
  quotas = np.array([x[1] for x in active], dtype=float)
  edges = np.r_[0, np.rint(count * quotas.cumsum() / quotas.sum())].astype(int)
  rng = np.random.default_rng(seed)
  chosen = [
    rng.choice(pool, int(n), replace=False)
    for (_, _, pool), n in zip(active, np.diff(edges), strict=True)
  ]
  return rng.permutation(np.concatenate(chosen))


def prepare(args):
  frozen = read(args.study / "FROZEN_STUDY.json")
  config = yaml.safe_load(args.config.read_bytes())
  settings = config["training"]
  capture_paths = [p.resolve() for p in args.captures]
  manifests = verified_captures(capture_paths, frozen, args.parent, args.config)
  current = manifests[0]
  entries = select_recordings(capture_paths, manifests)
  bc_path, bc, norm, old_plan = inherited_bc(args.prior, current["parent"])
  for name in ("executor", "arm_angles"):
    check_file(Path(current[name]["path"]), current[name]["sha256"])
  if not entries:
    raise ValueError("Incomplete frozen supervision inputs")
  out = args.out.resolve()
  out.mkdir(parents=True, exist_ok=False)
  offsets = np.r_[
    0,
    np.cumsum(
      [
        row["verified_prefix_ticks"]
        if row.get("raw_history")
        else row["executed_ticks"]
        for row in entries
      ]
    ),
  ].astype(np.int64)

  def chunks():
    for i, entry in enumerate(entries):
      root = Path(entry["capture_manifest"]).parent
      yield np.arange(offsets[i], offsets[i + 1]), checked_arrays(root, entry)

  arrays, hashes = write_replay_rows(out / "fixed-observation", offsets, chunks())
  eligible = np.flatnonzero(arrays["eligible"])
  if len(eligible) != sum(row["counts"]["supervised_ticks"] for row in entries):
    raise ValueError("Mapped eligible rows differ from capture supervision")
  windows, mask, bc_index = bc_draw(
    args.prior,
    old_plan,
    settings["updates"],
    config["sampling"].get("bc_window_offset", 0),
  )
  fraction = settings["dagger_fraction"]
  edges = np.r_[
    0, np.rint(mask.sum(axis=(1, 2)).cumsum() * fraction / (1 - fraction))
  ].astype(np.int64)
  shares = config["sampling"]["capture_shares"]
  if len(shares) != len(capture_paths):
    raise ValueError("Specify the share for each distinct capture")
  dagger = sample_dagger(
    eligible, offsets, entries, shares, edges[-1], config["sampling"]["seed"]
  )
  members = np.searchsorted(offsets, dagger, side="right") - 1
  ticks = dagger - offsets[members]
  ids = np.array([row["source"]["id"] for row in entries], dtype=np.int32)
  plan = out / "sample-plan.npz"
  np.savez_compressed(
    plan,
    bc_windows=windows,
    bc_mask=mask,
    bc_index=bc_index,
    dagger_rows=dagger,
    dagger_offsets=edges,
    dagger_recording_id=ids[members],
    dagger_tick=ticks,
    dagger_segment=ticks // config["sampling"]["logical_segment_ticks"],
  )
  mixture = out / "DAGGER_REPLAY_MANIFEST.json"
  write_json(
    mixture,
    {
      "recordings": entries,
      "captures": [
        {
          "path": str(path),
          "sha256": digest(path),
          "parent": capture["parent"],
          "requested_share": share,
        }
        for path, capture, share in zip(capture_paths, manifests, shares, strict=True)
      ],
      "latest_collection_ticks": current["retained"]["supervised_ticks"],
      "reference_and_validity_in_dagger": False,
    },
  )
  planned = {
    "planned_bc_presentation": len(bc_index),
    "planned_bc_unique_recording_ticks": len(np.unique(bc_index[:, 1:], axis=0)),
    "planned_dagger_presentation": len(dagger),
    "planned_dagger_unique_recording_ticks": len(np.unique(dagger)),
    "available_dagger_ticks": len(eligible),
    "supervised_minutes": len(eligible) * TICKS_NS / 60e9,
    "planned_dagger_by_capture": dict(
      Counter(entries[i]["capture_index"] for i in members)
    ),
  }
  write_json(out / "PLANNED_EXPOSURE.json", planned)
  recipe = {
    "study_contract": ITERATIVE_CONTRACT,
    "optimizer_initialization": "fresh_adamw_per_round",
    "settings": settings,
    "capture": str(mixture),
    "capture_sha256": digest(mixture),
    "checkpoint": current["parent"],
    "parent_selection": str(args.parent.resolve()),
    "parent_selection_sha256": digest(args.parent),
    "mechanism": current["mechanism"]["name"],
    "profiles": str(args.profiles.resolve()),
    "profiles_sha256": digest(args.profiles),
    "config": str(args.config.resolve()),
    "config_sha256": digest(args.config),
    "bc_manifest": str(bc_path),
    "bc_manifest_sha256": digest(bc_path),
    "normalization": str(norm),
    "normalization_sha256": bc["normalization_sha256"],
    "bc_array_indexes": sorted(set(map(int, bc_index[:, 1]))),
    "arm_angles": current["arm_angles"],
    "dagger_files": hashes,
    "sample_plan_sha256": digest(plan),
  }
  draft = out / "preflight-recipe.json"
  write_json(draft, recipe)
  study = Study(draft, args.device)
  before = weight_fingerprint(study.policy)
  with MeasuredArmAngles(
    study.angle_path, CONFIG / "analytic_ik_service_node.yaml"
  ) as arm:
    store = SequenceStore(study.records, arm)
    paths = verify_paths(study, store)
    batches = gradient_audit(study, store, 2)
  if before != weight_fingerprint(study.policy):
    raise RuntimeError("Zero-update validation changed the parent")
  preflight = out / "GRADIENT_PREFLIGHT.json"
  write_json(
    preflight,
    {
      "optimizer_updates": 0,
      "parent_parameter_fingerprint_before_and_after": before,
      "parent_sha256": digest(study.checkpoint),
      "paths": paths,
      "batches": batches,
      "ik_limit_weight": settings["ik_limit_weight"],
    },
  )
  write_json(
    out / "recipe.json", recipe | {"gradient_preflight_sha256": digest(preflight)}
  )
  print(planned, flush=True)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  for key in ("prior", "study", "parent", "config", "profiles", "out"):
    parser.add_argument(f"--{key}", type=Path, required=True)
  parser.add_argument("--captures", type=Path, nargs="+", required=True)
  parser.add_argument("--device", default="cuda:0")
  prepare(parser.parse_args())


if __name__ == "__main__":
  main()
