"""Inventory new original MCAP sessions and freeze isolated DAgger splits."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from mz2603_collect import digest
from mz2603_collect_unified_policy import tree_digest
from mz2603_freeze_unified_full_corpus import inventory_session
from mz2603_prepare_corpus import join_recording, write_json

SEED = 26031210


def session_key(path):
  # The capture ID and device survive a copy to a different date or root.
  return f"{path.parent.name}/{path.parent.parent.name}"


def inventory(args):
  prior = json.loads(args.prior.read_text())
  previous_rows = json.loads(args.prior_inventory.read_text())["recordings"]
  hashes = {part["sha256"] for row in previous_rows for part in row["parts"]}
  sessions = {session_key(Path(row["parts"][0]["path"])) for row in previous_rows}
  root = args.raw.resolve(strict=True)
  groups = defaultdict(list)
  for path in sorted(root.rglob("*.mcap")):
    groups[path.parent].append(path)
  if not groups:
    raise ValueError(f"No recordings under {root}")
  with ThreadPoolExecutor(max_workers=args.workers) as pool:
    contents = list(
      pool.map(lambda parts: inventory_session(parts, root), groups.values())
    )

  out = args.out.resolve()
  out.mkdir(parents=True, exist_ok=False)
  strata = defaultdict(list)
  for index, row in enumerate(contents):
    path = Path(row["parts"][0]["path"])
    device, capture = session_key(path).split("/")
    row.update(device=device, capture=capture, id=100_000 + index)
    keys = {part["sha256"] for part in row["parts"]}
    if keys & hashes or session_key(path) in sessions or len(keys) != len(row["parts"]):
      row["split"] = "duplicate"
    elif not (
      row["target_messages"] >= 2
      and row["state_messages"]
      and row["source_duration_ns"] > 0
    ):
      row["split"] = "missing_inputs"
    else:
      row["split"] = "train"
      strata[device, capture[:8]].append(row)
      hashes |= keys
      sessions.add(session_key(path))

  def order(row):
    return hashlib.sha256(f"{SEED}:{row['device']}:{row['capture']}".encode()).digest()

  pools = [sorted(rows, key=order, reverse=True) for _, rows in sorted(strata.items())]
  for split in ("validation", "test"):
    remaining = args.holdout
    while remaining and any(pools):
      for pool in pools:
        if remaining and pool:
          pool.pop()["split"] = split
          remaining -= 1
    if remaining:
      raise ValueError(f"Insufficient distinct sessions to freeze {split}")

  active = []
  for row in contents:
    if row["split"] not in ("train", "validation", "test"):
      continue
    parts = [Path(part["path"]) for part in row["parts"]]
    source = parts[0]
    source_hash = row["parts"][0]["sha256"]
    if len(parts) > 1:
      source = out / "joined" / f"recording_{row['id']}"
      source.parent.mkdir(exist_ok=True)
      join_recording(parts, source)
      source_hash = tree_digest(source)
    active.append(
      {
        key: row[key]
        for key in ("id", "split", "source_duration_ns", "device", "capture")
      }
      | {
        "source": str(source),
        "source_sha256": source_hash,
        "source_parts": row["parts"],
      }
    )

  raw_inventory = out / "raw_inventory.json"
  write_json(
    raw_inventory,
    {
      "raw_root": str(root),
      "seed": SEED,
      "prior_inventory_sha256": digest(args.prior_inventory),
      "recordings": contents,
    },
  )
  common = {
    "data_contract": prior["data_contract"],
    "policy_contract": prior["policy_contract"],
    "inventory_sha256": digest(raw_inventory),
    "prior_frozen_sha256": digest(args.prior),
  }
  write_json(
    out / "new_frozen.json",
    common
    | {
      "episodes": active,
      "source_membership": dict(Counter(row["split"] for row in active)),
    },
  )
  merged = prior["episodes"] + [row for row in active if row["split"] == "train"]
  write_json(
    out / "train_and_fixed_evaluation.json",
    common
    | {
      "episodes": merged,
      "source_membership": dict(Counter(row["split"] for row in merged)),
    },
  )
  report = {}
  for split in ("all", "train", "validation", "test", "duplicate", "missing_inputs"):
    rows = [row for row in contents if split == "all" or row["split"] == split]
    duration = sum(row["source_duration_ns"] for row in rows)
    target_count = sum(row["target_messages"] for row in rows)
    report[split] = {
      "sessions": len(rows),
      "mcap_files": sum(len(row["parts"]) for row in rows),
      "raw_arrival_hours": duration / 3.6e12,
      "target_messages": target_count,
      "body_state_messages": sum(row["state_messages"] for row in rows),
      "aggregate_target_rate_hz": target_count * 1e9 / duration if duration else None,
      "robot_counts": dict(Counter(row["device"] for row in rows)),
    }
  write_json(out / "summary.json", report)
  print(json.dumps(report, ensure_ascii=False))


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  for flag in ("raw", "prior", "prior-inventory", "out"):
    parser.add_argument(f"--{flag}", required=True, type=Path)
  parser.add_argument("--workers", type=int, default=8)
  parser.add_argument("--holdout", type=int, default=31)
  inventory(parser.parse_args())


if __name__ == "__main__":
  main()
