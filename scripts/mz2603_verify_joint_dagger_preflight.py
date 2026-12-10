"""Independently check split isolation, evaluation inputs and realized sampling."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from mz2603_collect import digest
from mz2603_prepare_corpus import write_json

from mjlab.tasks.mz2603_distillation.unified.joint_dagger_data import COLUMNS


def read(path):
  return json.loads(Path(path).read_bytes())


def part_hashes(rows):
  return {part["sha256"] for row in rows for part in row["source_parts"]}


def materialized_inputs(path, members, relocated):
  source = read(path)
  if {row["id"] for row in source} != set(members) or len(source) != len(members):
    raise ValueError("Validation preparation does not preserve all frozen source IDs")
  prepared, unusable = [], []
  for row in source:
    ref = members[row["id"]]
    if row["split"] != "validation" or row["source_sha256"] != ref["source_sha256"]:
      raise ValueError("Validation preparation altered source identities")
    if "input" not in row:
      unusable.append({"id": row["id"], "reason": row["input_failure"]})
      continue
    full = (path.parent / row["input"]).resolve()
    previous = Path("/home/admins/mjlab_unified_20261208")
    if not full.is_file() and full.is_relative_to(previous):
      full = relocated / previous.name / full.relative_to(previous)
    if digest(full) != row["input_sha256"]:
      raise ValueError(f"Validation stimulus checksum differs at {full}")
    prepared.append(
      {
        "id": row["id"],
        "input": str(full),
        "sha256": row["input_sha256"],
        "source_sha256": row["source_sha256"],
      }
    )
  return prepared, unusable


def check_isolation(args):
  old, new = [read(path)["episodes"] for path in (args.old, args.new)]
  old_hashes = part_hashes(old)
  if old_hashes & part_hashes(new):
    raise ValueError("The new raw corpus overlaps an older frozen source")
  for corpus in (old, new):
    groups = {
      split: part_hashes([row for row in corpus if row["split"] == split])
      for split in ("train", "validation", "test")
    }
    if any(
      groups[k1] & groups[k2]
      for k1, k2 in (("train", "validation"), ("train", "test"), ("validation", "test"))
    ):
      raise ValueError("The raw SHA-256 sets intersect across a split")
  source = {row["id"]: row for row in old + new}
  test_or_validation = [row for row in old + new if row["split"] != "train"]
  held_parts = part_hashes(test_or_validation)
  for manifest in args.training:
    trained = read(manifest)
    for row in trained["episodes"]:
      ref = source[row["id"]]
      if (
        ref["split"] != "train"
        or ref["source_sha256"] != row["source_sha256"]
        or held_parts & part_hashes([ref])
      ):
        raise ValueError(f"Non-Train or mismatched supervised source {row['id']}")
  fixed_eval, fixed_bad = materialized_inputs(
    args.fixed_selection,
    {row["id"]: row for row in old if row["split"] == "validation"},
    args.relocated_worktree_store,
  )
  new_eval, new_bad = materialized_inputs(
    args.new_selection,
    {row["id"]: row for row in new if row["split"] == "validation"},
    args.relocated_worktree_store,
  )
  if len(fixed_eval) != 31 or fixed_bad:
    raise ValueError("The original fixed 31 Validation inputs must all be present")
  args.out.mkdir(parents=True, exist_ok=False)
  for name, value in (("fixed_validation", fixed_eval), ("new_validation", new_eval)):
    write_json(args.out / f"{name}.json", value)
  write_json(
    args.out / "isolation.json",
    {
      "old_frozen_sha256": digest(args.old),
      "new_frozen_sha256": digest(args.new),
      "old_and_new_raw_hashes_disjoint": True,
      "train_validation_test_disjoint": True,
      "training_manifests": {
        str(path.resolve()): digest(path) for path in args.training
      },
      "original_fixed_validation_prepared": len(fixed_eval),
      "new_validation_prepared": len(new_eval),
      "new_validation_exclusions": new_bad,
      "sealed_test_records_old": sum(row["split"] == "test" for row in old),
      "sealed_test_records_new": sum(row["split"] == "test" for row in new),
    },
  )


def check_sampling(args):
  plan = read(args.plan)
  draws = args.plan.with_name("draws.npz")
  if digest(draws) != plan["draws_sha256"]:
    raise ValueError("Draw array fingerprint differs")
  bc, dagger = [
    read(plan[f"{source}_manifest"])["episodes"] for source in ("bc", "dagger")
  ]
  records = bc + dagger
  ticks = np.asarray([row["ticks"] for row in records])
  core = plan["lanes"] * 3 // 4
  eligibility = []
  for row in records:
    path = Path(row["eligible"])
    if digest(path) != row["eligible_sha256"]:
      raise ValueError(f"Changed row eligibility for {row['id']}")
    eligibility.append(np.load(path, allow_pickle=False))
  with np.load(draws, allow_pickle=False) as data:
    b1, mixed = data["bc_windows"], data["mixed_windows"]
    b1_on, mixed_on = data["bc_mask"], data["mixed_mask"]
    counts = data["paired_dagger_counts"]
  if not (
    np.array_equal(b1[:, :core], mixed[:, :core])
    and np.array_equal(b1_on[:, :core], mixed_on[:, :core])
    and np.array_equal(b1_on[:, :core].sum((1, 2)), counts * 3)
    and np.array_equal(b1_on[:, core:].sum((1, 2)), counts)
    and np.array_equal(mixed_on[:, core:].sum((1, 2)), counts)
    and int((counts > 0).sum()) == plan["updates"]
    and (b1[..., 0] < len(bc)).all()
    and (mixed[:, core:, 0] >= len(bc)).all()
  ):
    raise ValueError(
      "The schedules are not identical on paired rows and exact exposure"
    )
  for descriptors, mask in ((b1, b1_on), (mixed, mixed_on)):
    ids, start, count = descriptors.transpose(2, 0, 1)
    end = start + count
    reset = start[1:] == 0
    # A new recording may be the same ID on the next epoch of its lane.
    continuation = (ids[1:] == ids[:-1]) & (start[1:] == end[:-1])
    if not (
      (start[0] == 0).all()
      and (end <= ticks[ids]).all()
      and (continuation | (reset & (end[:-1] == ticks[ids[:-1]]))).all()
    ):
      raise ValueError("An optimizer lane jumps within an active trajectory")
    for window, used in zip(descriptors, mask, strict=True):
      for (index, start, count), keep in zip(window, used, strict=True):
        if (
          keep[count:].any()
          or not eligibility[index][start : start + count][keep[:count]].all()
        ):
          raise ValueError("The draw contains padded or masked supervision")
  write_json(
    args.out,
    {
      "plan_sha256": digest(args.plan),
      "draws_sha256": plan["draws_sha256"],
      "all_paired_core_windows_and_masks_identical": True,
      "all_selected_rows_supervised": True,
      "all_context_windows_contiguous": True,
      "optimizer_updates": plan["updates"],
      "mixed_bc_ticks": int(counts.sum()) * 3,
      "mixed_dagger_ticks": int(counts.sum()),
      "b1_bc_ticks": int(counts.sum()) * 4,
      "unique_exposure": plan["unique"],
    },
  )


def verify_episode_inputs(row):
  folder = Path(row["arrays"])
  manifest = folder / "index.json"
  if digest(manifest) != row["array_index_sha256"]:
    raise ValueError(f"Array manifest changed for capture {row['id']}")
  index = read(manifest)
  names = (*COLUMNS, "state_q", "target_origin_ns")
  if row["kind"] == "bc":
    expected = {name + ".npy": index["arrays"][name] for name in names}
  else:
    expected = index
  nbytes = 0
  for name, sha in expected.items():
    path = folder / name
    if path.parent != folder or digest(path) != sha:
      raise ValueError(f"Training bytes changed at {path}")
    nbytes += path.stat().st_size
  return nbytes, len(expected)


def check_inputs(args):
  rows = read(args.manifest)["episodes"]
  checked_bytes, checked_files = 0, 0
  with ThreadPoolExecutor(max_workers=args.workers) as workers:
    for i, (size, files) in enumerate(
      workers.map(verify_episode_inputs, rows), start=1
    ):
      checked_bytes += size
      checked_files += files
      if i % 100 == 0:
        print(f"Verified training array bytes for {i}/{len(rows)} episodes", flush=True)
  write_json(
    args.out,
    {
      "manifest_sha256": digest(args.manifest),
      "episodes": len(rows),
      "files": checked_files,
      "verified_bytes": checked_bytes,
    },
  )


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  commands = parser.add_subparsers(dest="command", required=True)
  raw = commands.add_parser("isolation")
  for name in ("old", "new", "fixed-selection", "new-selection", "out"):
    raw.add_argument(f"--{name}", type=Path, required=True)
  raw.add_argument("--training", type=Path, nargs="+", required=True)
  raw.add_argument(
    "--relocated-worktree-store", type=Path, default=Path(__file__).resolve().parents[2]
  )
  planned = commands.add_parser("sampling")
  for name in ("plan", "out"):
    planned.add_argument(f"--{name}", type=Path, required=True)
  inputs = commands.add_parser("inputs")
  for name in ("manifest", "out"):
    inputs.add_argument(f"--{name}", type=Path, required=True)
  inputs.add_argument("--workers", type=int, default=3)
  args = parser.parse_args()
  {"isolation": check_isolation, "sampling": check_sampling, "inputs": check_inputs}[
    args.command
  ](args)


if __name__ == "__main__":
  main()
