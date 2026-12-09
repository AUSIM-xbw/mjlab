"""Inventory original MCAP sessions and extend the Unified Train split."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from mz2603_collect import digest
from mz2603_collect_unified_policy import tree_digest
from mz2603_prepare_corpus import TOPICS, join_recording, write_json
from rosbags.rosbag2 import Reader


def inventory_session(parts, root):
  counts = Counter()
  starts, ends, fingerprints = [], [], []
  for part in parts:
    with Reader(part) as reader:
      for connection in reader.connections:
        if connection.topic in TOPICS:
          counts[connection.topic] += connection.msgcount
      starts.append(reader.start_time)
      ends.append(reader.end_time)
    fingerprints.append({"path": str(part), "sha256": digest(part)})
  return {
    "session": str(parts[0].parent.relative_to(root)),
    "parts": fingerprints,
    "arrival_begin_ns": min(starts),
    "arrival_end_ns": max(ends),
    "source_duration_ns": max(ends) - min(starts),
    "target_messages": counts[TOPICS[0]],
    "state_messages": counts[TOPICS[1]],
  }


def prior_exposure(args, historical, sessions):
  by_input = {}
  for row in sessions:
    for name in [*row["sources"], row.get("input"), row.get("trace")]:
      if name:
        by_input[Path(name).resolve()] = row["id"]
  seen = set(historical)
  plans = {}
  for path in args.historical_run_plan:
    plan = json.loads(path.read_text())
    plans[str(path)] = digest(path)
    for batch in plan["batches"]:
      for ident in batch:
        expected = sessions[ident]["sources"]
        if plan["sessions"][ident]["sources"] != expected:
          raise ValueError(f"Different session numbering in {path}: {ident}")
        seen.add(ident)
  observed = {}
  for root in args.historical_trace_root:
    if not root.is_dir():
      raise FileNotFoundError(root)
    matched = set()
    for path in root.rglob("meta.json"):
      source = json.loads(path.read_text()).get("source")
      if isinstance(source, str):
        ident = by_input.get(Path(source).resolve())
        if ident is not None:
          matched.add(ident)
    seen.update(matched)
    observed[str(root)] = sorted(matched)
  seen.update(row["id"] for row in sessions if row["status"] != "pending")
  return seen, plans, observed


def freeze(args):
  old = json.loads(args.frozen.read_text())
  plan = json.loads(args.session_plan.read_text())
  sessions = plan["sessions"]
  historical = {row["id"]: row for row in old["episodes"]}
  if len(historical) != len(old["episodes"]):
    raise ValueError("Duplicate session in the prior Unified split")
  seen, run_plans, traces = prior_exposure(args, historical, sessions)
  source_root = args.raw_root.resolve()
  disk_parts = set(source_root.rglob("*.mcap"))
  plan_parts = {Path(part) for row in sessions for part in row["sources"]}
  extras = disk_parts - plan_parts
  test_only = {
    part for part in extras if part.relative_to(source_root).parts[1] == "env_test"
  }
  if extras != test_only or plan_parts - disk_parts:
    raise ValueError(
      f"Raw corpus and session plan disagree, {len(extras - test_only)} new "
      f"and {len(plan_parts - disk_parts)} missing MCAPs"
    )

  inventory, fingerprints = [], {}
  for row in sessions:
    ident = row["id"]
    if ident != len(inventory):
      raise ValueError(f"Invalid original session order at {ident}")
    parts = [Path(part) for part in row["sources"]]
    if len({part.parent for part in parts}) != 1:
      raise ValueError(f"Session {ident} mixes recording directories")
    result = inventory_session(parts, source_root)
    for key in ("target_messages", "state_messages", "source_duration_ns"):
      prior_key = "duration_ns" if key == "source_duration_ns" else key
      if result[key] != row[prior_key]:
        raise ValueError(f"Session {ident} changed {key} from the original plan")
    for part in result["parts"]:
      previous = fingerprints.setdefault(part["sha256"], ident)
      if previous != ident:
        raise ValueError(f"MCAP content reused across sessions {previous} and {ident}")
    split = row.get("split")
    previous = historical.get(ident)
    if previous is not None and (
      split != previous["split"] or result["parts"] != previous["source_parts"]
    ):
      raise ValueError(f"Historical membership or raw hashes changed at {ident}")
    use = {
      "train": "train",
      "validation": "validation" if previous else "reserved_validation",
      "test": "historical_test" if previous else "reserved_test",
      None: row["status"],
    }[split]
    inventory.append(
      {
        "id": ident,
        "historical_split": split,
        "use": use,
        "documented_prior_use": ident in seen,
        **result,
      }
    )
  external = defaultdict(list)
  for part in sorted(test_only):
    external[part.parent].append(part)
  for parts in external.values():
    inventory.append(
      {
        "id": None,
        "historical_split": None,
        "use": "excluded_env_test",
        "documented_prior_use": None,
        **inventory_session(parts, source_root),
      }
    )

  # Freeze from the already reserved Test population before deriving any labels.
  # Spread the fixed draw across recording dates, based only on source metadata.
  by_date = defaultdict(list)
  for row in inventory:
    if row["use"] == "reserved_test" and not row["documented_prior_use"]:
      by_date[Path(row["session"]).parts[0]].append(row)
  rng = np.random.default_rng(args.seed)
  pools = [list(rng.permutation(rows)) for _, rows in sorted(by_date.items())]
  chosen = 0
  while chosen < args.new_test_count and any(pools):
    for pool in pools:
      if pool and chosen < args.new_test_count:
        pool.pop()["use"] = "test"
        chosen += 1

  out = args.out.resolve()
  out.mkdir(parents=True, exist_ok=False)
  active = []
  for row in inventory:
    split, ident = row["use"], row["id"]
    if split not in ("train", "validation", "test"):
      continue
    parts = [Path(part["path"]) for part in row["parts"]]
    old_source = historical.get(ident)
    source = Path(old_source["source"]) if old_source else parts[0]
    if not old_source and len(parts) > 1:
      source = out / "joined" / f"recording_{ident:05d}"
      source.parent.mkdir(exist_ok=True)
      join_recording(parts, source)
    source_hash = tree_digest(source)
    if old_source and source_hash != old_source["source_sha256"]:
      raise ValueError(f"Historical joined input changed at {ident}")
    active.append(
      {
        "id": ident,
        "split": split,
        "source": str(source),
        "source_sha256": source_hash,
        "source_parts": row["parts"],
        "source_duration_ns": row["source_duration_ns"],
      }
    )

  write_json(
    out / "raw_inventory.json",
    {
      "raw_root": str(source_root),
      "session_plan_sha256": digest(args.session_plan),
      "prior_unified_sha256": digest(args.frozen),
      "historical_run_plans": run_plans,
      "historical_trace_root_matches": traces,
      "new_test_seed": args.seed,
      "recordings": inventory,
    },
  )
  write_json(
    out / "frozen_sources.json",
    {
      "data_contract": old["data_contract"],
      "policy_contract": old["policy_contract"],
      "prior_unified_sha256": digest(args.frozen),
      "inventory_sha256": digest(out / "raw_inventory.json"),
      "source_membership": dict(Counter(row["split"] for row in active)),
      "episodes": active,
    },
  )
  summary = defaultdict(lambda: {"sessions": 0, "duration_ns": 0, "target_messages": 0})
  for row in inventory:
    for name in ("all", row["use"]):
      stats = summary[name]
      stats["sessions"] += 1
      stats["duration_ns"] += row["source_duration_ns"]
      stats["target_messages"] += row["target_messages"]
  write_json(out / "summary.json", dict(summary))
  print(json.dumps(summary), flush=True)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--raw-root", required=True, type=Path)
  parser.add_argument("--session-plan", required=True, type=Path)
  parser.add_argument("--frozen", required=True, type=Path)
  parser.add_argument("--historical-run-plan", action="append", default=[], type=Path)
  parser.add_argument("--historical-trace-root", action="append", default=[], type=Path)
  parser.add_argument("--new-test-count", default=31, type=int)
  parser.add_argument("--seed", default=26031209, type=int)
  parser.add_argument("--out", required=True, type=Path)
  args = parser.parse_args()
  if args.new_test_count < 0:
    parser.error("--new-test-count must be nonnegative")
  freeze(args)


if __name__ == "__main__":
  main()
