"""Merge disjoint response caches for an exact published Unified Train cohort."""

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
from mz2603_cache_unified_response import read_sources, summarize
from mz2603_collect import ASSET_URDF, digest
from mz2603_teacher_acceptance import CONFIG
from mz2603_unified_acceptance import record

from mjlab.tasks.mz2603_distillation.unified.dataset import (
  CONTRACT,
  DATA_CONTRACT,
  TEACHER_COMMIT,
)
from mjlab.tasks.mz2603_distillation.unified.observation import JOINT_NAMES, N
from mjlab.tasks.mz2603_distillation.unified.response import (
  CACHE_CONTRACT,
  EMPTY_RESPONSE_COUNTS,
  NO_ELIGIBLE_RESPONSE_TICKS,
)


def verified_entry(root, pack_root, source, cached, counts):
  identifier = source["id"]
  expected = {
    "id": identifier,
    "source_sha256": source["source_sha256"],
    "pack_sha256": source["sha256"],
    "pack_path": source["path"],
  }
  if any(cached[key] != value for key, value in expected.items()):
    raise ValueError(f"Train {identifier} cache does not match its published pack")
  pack = (pack_root / source["path"]).resolve()
  waveform = Path(source["waveform"]) / "waveform.npz"
  recorded = not source["audit"]["reference_clocks_reconstructed"]
  clock = "native_abi" if recorded else "recorded_reference_start_and_endpoint"
  if (
    not pack.is_relative_to(pack_root / "train")
    or digest(pack) != expected["pack_sha256"]
    or digest(waveform) != cached["waveform_sha256"]
    or cached["clock_source"] != clock
    or cached["native_clock_sha256"]
    != (digest(waveform.with_name("native_clock.npz")) if recorded else None)
  ):
    raise ValueError(f"Train {identifier} has different pack, waveform, or clock bytes")

  if "path" not in cached:
    if (
      cached.get("response_exclusion") != NO_ELIGIBLE_RESPONSE_TICKS
      or "sha256" in cached
      or cached.get("train_vectors_by_column") != [0] * (2 * N)
      or any(cached.get(key) != 0 for key in EMPTY_RESPONSE_COUNTS)
    ):
      raise ValueError(f"Train {identifier} lacks a valid response exclusion")
    counts["sources_without_eligible_response_ticks"] += 1
    return None

  path = (root / cached["path"]).resolve()
  if (
    cached["path"] != pack.name
    or path.parent != root
    or digest(path) != cached["sha256"]
  ):
    raise ValueError(f"Train {identifier} has different response cache bytes")
  with np.load(path, allow_pickle=False) as arrays:
    summary = summarize(arrays)
  if (
    any(cached[key] != value for key, value in summary.items())
    or not 0 < summary["sampled_ticks"] <= cached["eligible_ticks"]
  ):
    raise ValueError(f"Train {identifier} response cache summary differs")
  counts.update(
    {key: value for key, value in summary.items() if isinstance(value, int)}
  )
  if not summary["train_vectors"]:
    counts["sources_without_valid_response_vectors"] += 1
  return path


def merge(packs, native, caches, out):
  pack_root = packs.resolve().parent
  entries, assets, pack_sha = read_sources(
    packs, native, CONFIG / "controller.yaml", ASSET_URDF
  )
  generator = Path(__file__).with_name("mz2603_cache_unified_response.py")
  contract = {
    "cache_contract": CACHE_CONTRACT,
    "data_contract": DATA_CONTRACT,
    "policy_contract": CONTRACT,
    "teacher_commit": TEACHER_COMMIT,
    "joint_names": list(JOINT_NAMES),
    "split": "train",
    "source_sha256": assets | {generator.name: digest(generator)},
  }
  accepted = {row["id"]: row for row in entries}
  joined, inputs, manifest_parameters = {}, [], None
  counts = Counter()
  for path in caches:
    path = path.resolve()
    document = path.read_bytes()
    shard = json.loads(document)
    if any(shard[key] != value for key, value in contract.items()):
      raise ValueError(f"Response cache assets or contract differ in {path}")
    parameters = dict(shard["parameters"])
    selected = parameters.pop("ids")
    rows = shard["episodes"]
    if selected is not None and set(selected) != {row["id"] for row in rows}:
      raise ValueError(f"Response cache source selection differs in {path}")
    if manifest_parameters is None:
      manifest_parameters = parameters
    if parameters != manifest_parameters:
      raise ValueError(f"Response perturbation settings differ in {path}")
    for cached in rows:
      identifier = cached["id"]
      if identifier in joined or identifier not in accepted:
        raise ValueError(f"Duplicate or unexpected response Train source {identifier}")
      source = accepted[identifier]
      file = verified_entry(path.parent, pack_root, source, cached, counts)
      joined[identifier] = (cached, file)
    inputs.append(
      {"sha256": digest(path), "pack_manifest_sha256": shard["pack_manifest_sha256"]}
    )
  missing = sorted(accepted.keys() - joined.keys())
  if missing or not counts["train_vectors"] or manifest_parameters is None:
    raise ValueError(
      f"Incomplete response coverage or no valid labels. Missing IDs {missing}"
    )

  out.mkdir(parents=True, exist_ok=False)
  episodes = []
  for identifier in accepted:
    cached, source = joined[identifier]
    if source is not None:
      target = out / source.name
      if target.exists():
        raise ValueError(f"Duplicated cache filename {target}")
      shutil.copyfile(source, target)
      if digest(target) != cached["sha256"]:
        raise ValueError(f"Copied response cache changed in {target}")
    episodes.append(cached)
  record(
    out / "manifest.json",
    contract
    | {
      "pack_manifest_sha256": pack_sha,
      "parameters": manifest_parameters | {"ids": None},
      "episodes": episodes,
      "counts": dict(counts),
      "shards": inputs,
    },
    exclusive=True,
  )
  print(json.dumps({"sources": len(episodes), **counts}))


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--packs", required=True, type=Path)
  parser.add_argument("--native", required=True, type=Path)
  parser.add_argument("--cache", required=True, type=Path, nargs="+")
  parser.add_argument("--out", required=True, type=Path)
  args = parser.parse_args()
  if args.out.exists():
    parser.error("Output directory already exists")
  merge(args.packs, args.native, args.cache, args.out)


if __name__ == "__main__":
  main()
