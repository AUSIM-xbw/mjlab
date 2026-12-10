"""Freeze a compact, balanced response bank from the audited BC perturbations."""

import argparse
import json
from pathlib import Path

import numpy as np
from mz2603_collect import digest
from mz2603_prepare_corpus import write_json

from mjlab.tasks.mz2603_distillation.unified.observation import N
from mjlab.tasks.mz2603_distillation.unified.response import CachedResponses
from mjlab.tasks.mz2603_distillation.unified.storage import MappedArrays, MappedEpisode

RESPONSE_CONTEXT = (
  "observation",
  "ik_q",
  "ik_mask",
  "ik_elbow",
  "elbow_mask",
  "admitted",
  "reference_q",
  "reference_v",
  "reference_valid",
  "reference_supervise",
)
AUDIT_CONTEXT = ("decision_ns", "action_mask", "status", "raw_acceleration")


def prepare(args):
  bc = json.loads(args.bc.read_bytes())
  manifest = json.loads(args.response.read_bytes())
  if manifest["pack_manifest_sha256"] != bc["packs_sha256"]:
    raise ValueError("Response cache was generated from a different finalized corpus")
  rows = bc["episodes"]
  episodes = [
    MappedEpisode(
      Path(row["pack"]),
      "train",
      row["source_sha256"],
      row["pack_sha256"],
      row["ticks"],
      MappedArrays(Path(row["arrays"]), (*RESPONSE_CONTEXT, *AUDIT_CONTEXT)),
    )
    for row in rows
  ]
  offsets = np.r_[0, np.cumsum([len(episode) for episode in episodes])]
  response = CachedResponses(args.response, rows, episodes, offsets, args.held)
  rng = np.random.default_rng(args.seed)
  bank_parts = []
  q = response.arrays["column"] < N
  for index, episode in enumerate(episodes):
    matches = np.flatnonzero(response.episode_rows == index)
    if index == response.held_episode:
      selected = matches
    else:
      modes = [matches[q[matches]], matches[~q[matches]]]
      selected = np.concatenate(
        [
          rng.choice(mode, min(len(mode), args.per_axis_family), replace=False)
          for mode in modes
        ]
      )
    if not len(selected):
      continue
    ticks = response.data_rows[selected] - offsets[index]
    bank_parts.append(
      {key: episode.arrays[key][ticks] for key in RESPONSE_CONTEXT}
      | {key: values[selected] for key, values in response.arrays.items()}
      | {
        "source_index": np.full(len(selected), index, dtype=np.int32),
        "tick_index": ticks,
        "original_response_vector": response.cache_rows[selected],
        "held": np.full(len(selected), index == response.held_episode, dtype=bool),
      }
    )
  args.out.mkdir(parents=True, exist_ok=False)
  files = {}
  for key in bank_parts[0]:
    values = np.concatenate([part[key] for part in bank_parts])
    path = args.out / f"{key}.npy"
    np.save(path, values, allow_pickle=False)
    files[path.name] = digest(path)
  counts = {
    "fit": sum(int((~part["held"]).sum()) for part in bank_parts),
    "held": sum(int(part["held"].sum()) for part in bank_parts),
    "recordings": len(bank_parts),
  }
  write_json(
    args.out / "manifest.json",
    {
      "original_manifest": str(args.response.resolve()),
      "original_manifest_sha256": response.manifest_sha256,
      "bc_sha256": digest(args.bc),
      "seed": args.seed,
      "files": files,
      "held_source_sha256": response.reserved_source,
      "counts": counts,
      "coverage": response.source_coverage,
    },
  )
  print(json.dumps(counts))


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  for name in ("bc", "response", "out"):
    parser.add_argument(f"--{name}", type=Path, required=True)
  parser.add_argument("--held")
  parser.add_argument("--per-axis-family", type=int, default=32)
  parser.add_argument("--seed", type=int, default=26031210)
  prepare(parser.parse_args())


if __name__ == "__main__":
  main()
