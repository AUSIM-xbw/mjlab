"""Freeze matched causal windows and exact supervised exposure for B1 and D1–D5."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from mz2603_collect import digest
from mz2603_prepare_corpus import write_json


def stratified_order(records, indexes, rng):
  strata = defaultdict(list)
  for index in indexes:
    strata[tuple(records[index]["stratum"])].append(index)
  queues = [list(rng.permutation(group)) for group in strata.values()]
  order = []
  while any(queues):
    for queue in rng.permutation(len(queues)):
      if queues[queue]:
        order.append(queues[queue].pop())
  return order


class EpisodeStream:
  """A lane only resets when it reaches the end of a real recording."""

  def __init__(self, records, indexes, width, seed):
    if len(indexes) < width:
      raise ValueError("A stream needs at least one distinct source per lane")
    self.records = records
    self.indexes = indexes
    self.rng = np.random.default_rng(seed)
    self.order = iter(())
    self.lanes = np.full(width, -1, dtype=np.int32)
    self.offsets = np.zeros(width, np.int32)

  def windows(self, steps):
    rows = []
    for lane in range(len(self.lanes)):
      index = self.lanes[lane]
      if index < 0 or self.offsets[lane] == self.records[index]["ticks"]:
        index = next(self.order, None)
        if index is None:
          self.order = iter(stratified_order(self.records, self.indexes, self.rng))
          index = next(self.order)
        self.lanes[lane], self.offsets[lane] = index, 0
      start = self.offsets[lane]
      count = min(steps, self.records[index]["ticks"] - start)
      self.offsets[lane] += count
      rows.append((index, start, count))
    return np.asarray(rows, dtype=np.int32)


def eligible(descriptors, masks, steps):
  out = np.zeros((len(descriptors), steps), dtype=bool)
  for lane, (episode, start, count) in enumerate(descriptors):
    out[lane, :count] = masks[episode][start : start + count]
  return out


def choose(mask, count, rng):
  result = np.zeros(mask.shape, dtype=bool)
  chosen = rng.choice(np.flatnonzero(mask), count, replace=False)
  result.flat[chosen] = True
  return result


def write_plan(bc, dagger, out, updates, lanes, seed, *, steps=64, engineering=False):
  if lanes < 4 or lanes % 4 or updates < 1 or steps < 2:
    raise ValueError(
      "Need a positive budget, a multiple of four lanes and causal windows"
    )
  bc_doc, dagger_doc = [json.loads(path.read_bytes()) for path in (bc, dagger)]
  if dagger_doc["engineering"] and not engineering:
    raise ValueError("Engineering captures are ineligible for a formal plan")
  if bc_doc["j0_sha256"] != dagger_doc["j0_sha256"]:
    raise ValueError("BC and DAgger must refer to the same frozen parent")
  records = [*bc_doc["episodes"], *dagger_doc["episodes"]]
  out.mkdir(parents=True, exist_ok=False)
  masks = []
  for record in records:
    path = Path(record["eligible"])
    if digest(path) != record["eligible_sha256"]:
      raise ValueError(f"Supervision mask changed for {record['id']}")
    mask = np.load(path, allow_pickle=False)
    if (
      mask.shape != (record["ticks"],) or int(mask.sum()) != record["supervised_ticks"]
    ):
      raise ValueError(f"Mismatched frozen mask for {record['id']}")
    masks.append(mask)
  bc_indexes = list(range(len(bc_doc["episodes"])))
  d_indexes = list(range(len(bc_indexes), len(records)))
  k = lanes // 4
  shared = EpisodeStream(records, bc_indexes, 3 * k, seed)
  extra = EpisodeStream(records, bc_indexes, k, seed + 1)
  visited = EpisodeStream(records, d_indexes, k, seed + 2)
  rng = np.random.default_rng(seed + 3)
  windows_b1, masks_b1, windows_d, masks_d, amounts = [], [], [], [], []
  used = {group: [np.zeros_like(mask) for mask in masks] for group in ("B1", "D1-D5")}
  total_updates = 0
  while total_updates < updates:
    core, other, dagger_rows = (
      stream.windows(steps) for stream in (shared, extra, visited)
    )
    core_ok, other_ok, dagger_ok = [
      eligible(x, masks, steps) for x in (core, other, dagger_rows)
    ]
    n = min(int(core_ok.sum()) // 3, int(other_ok.sum()), int(dagger_ok.sum()))
    shared_use = choose(core_ok, 3 * n, rng)
    extra_use = choose(other_ok, n, rng)
    dagger_use = choose(dagger_ok, n, rng)
    b1, d = np.concatenate((core, other)), np.concatenate((core, dagger_rows))
    b1_use = np.concatenate((shared_use, extra_use))
    d_use = np.concatenate((shared_use, dagger_use))
    for key, windows, selected in (("B1", b1, b1_use), ("D1-D5", d, d_use)):
      for (record, start, count), take in zip(windows, selected, strict=True):
        used[key][record][start : start + count] |= take[:count]
    windows_b1.append(b1)
    masks_b1.append(b1_use)
    windows_d.append(d)
    masks_d.append(d_use)
    amounts.append(n)
    total_updates += n > 0
    if len(amounts) > 4 * updates + 1_000:
      raise RuntimeError("Too few eligible samples in contiguous batches")
  path = out / "draws.npz"
  np.savez_compressed(
    path,
    bc_windows=windows_b1,
    bc_mask=masks_b1,
    mixed_windows=windows_d,
    mixed_mask=masks_d,
    paired_dagger_counts=np.asarray(amounts, dtype=np.int32),
  )
  total = sum(amounts)
  report = {
    "engineering": engineering,
    "seed": seed,
    "lanes": lanes,
    "bptt_steps": steps,
    "j0_sha256": bc_doc["j0_sha256"],
    "updates": total_updates,
    "context_batches": len(amounts),
    "draws_sha256": digest(path),
    "bc_manifest": str(bc.resolve()),
    "bc_sha256": digest(bc),
    "dagger_manifest": str(dagger.resolve()),
    "dagger_sha256": digest(dagger),
    "common_bc_decisions": total * 3,
    "B1_bc_decisions": total * 4,
    "D1_D5_dagger_decisions": total,
    "unique": {
      group: {
        kind: {
          "recordings": sum(
            int(rows.any())
            for index, rows in enumerate(samples)
            if records[index]["kind"] == kind
          ),
          "decisions": sum(
            int(rows.sum())
            for index, rows in enumerate(samples)
            if records[index]["kind"] == kind
          ),
        }
        for kind in ("bc", "dagger")
      }
      for group, samples in used.items()
    },
  }
  write_json(out / "manifest.json", report)
  return report


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  for name in ("bc", "dagger", "out"):
    parser.add_argument(f"--{name}", type=Path, required=True)
  parser.add_argument("--updates", type=int, required=True)
  parser.add_argument("--lanes", type=int, default=32)
  parser.add_argument("--seed", type=int, default=26031210)
  parser.add_argument("--engineering", action="store_true")
  args = parser.parse_args()
  print(
    json.dumps(
      write_plan(
        args.bc,
        args.dagger,
        args.out,
        args.updates,
        args.lanes,
        args.seed,
        engineering=args.engineering,
      )
    )
  )


if __name__ == "__main__":
  main()
