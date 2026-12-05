"""Prepare natural production sessions for the existing MZ2603 collector and QC."""

import argparse
import hashlib
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import NotRequired, TypedDict

import numpy as np
from rosbags.highlevel import AnyReader
from rosbags.rosbag2 import Reader, Writer
from rosbags.typesys import Stores, get_typestore

SCRIPTS = Path(__file__).resolve().parent
TOPICS = ("/target_pose", "/body_state")
RATIOS = {"train": 17 / 21, "validation": 2 / 21, "test": 2 / 21}
IK_CONFIG = SCRIPTS.parent / (
  "controller-ik-source/mq02_kinematics/config/MZ2603_V1.1/analytic_ik_service_node.yaml"
)


class Recording(TypedDict):
  id: int
  sources: list[str]
  duration_ns: int
  target_messages: int
  state_messages: int
  status: NotRequired[str]
  split: NotRequired[str | None]
  trace: NotRequired[str]
  input: NotRequired[str]


def write_json(path, payload):
  # Evaluators may read the live manifest while a production batch finishes.
  with NamedTemporaryFile("w", dir=path.parent, delete=False) as output:
    json.dump(payload, output, indent=2, allow_nan=False)
    output.write("\n")
  Path(output.name).replace(path)


def join_recording(parts, directory):
  """Copy original CDR bytes and arrival timestamps, including feedback-only shards."""
  store = get_typestore(Stores.ROS2_HUMBLE)
  with (
    AnyReader(parts, default_typestore=store) as reader,
    Writer(directory, version=9) as writer,
  ):
    connections = [c for c in reader.connections if c.topic in TOPICS]
    output = {
      topic: writer.add_connection(topic, msgtype, typestore=store)
      for topic, msgtype in sorted({(c.topic, c.msgtype) for c in connections})
    }
    for connection, stamp, raw in reader.messages(connections):
      writer.write(output[connection.topic], stamp, raw)


def prepare(args):
  root = args.out.resolve()
  root.mkdir(parents=True)
  (root / "joined").mkdir()
  # The pilot manifest already assigns complete recordings. Keep those assignments.
  pilot = json.loads(args.pilot_split.read_text())
  prior = {}
  for split in RATIOS:
    for name in pilot[split]:
      episode = Path(name)
      if not episode.is_absolute():
        episode = args.pilot_split.parent / episode
      source = Path(json.loads((episode / "meta.json").read_text())["source"])
      prior[source.parent] = (split, str(episode.resolve()))
  quality = json.loads(args.pilot_quality.read_text())
  for row in quality["episodes"]:
    if row["result"] == "invalid":
      meta = Path(quality["input"]) / row["episode"] / "meta.json"
      source = Path(json.loads(meta.read_text())["source"])
      prior[source.parent] = (None, str(meta.parent))

  recordings = {}
  for prod in args.production:
    for path in prod.resolve().rglob("*.mcap"):
      recordings.setdefault(path.parent, []).append(path)

  sessions = []
  for index, (directory, parts) in enumerate(sorted(recordings.items())):
    counts = Counter()
    starts, ends = [], []
    for part in sorted(parts):
      with Reader(part) as reader:
        for connection in reader.connections:
          if connection.topic in TOPICS:
            counts[connection.topic] += connection.msgcount
        starts.append(reader.start_time)
        ends.append(reader.end_time)
    row: Recording = {
      "id": index,
      "sources": [str(path) for path in sorted(parts)],
      "duration_ns": max(ends) - min(starts),
      "target_messages": counts[TOPICS[0]],
      "state_messages": counts[TOPICS[1]],
    }
    if not counts["/target_pose"]:
      row["status"] = "missing_required_topic"
    elif directory in prior:
      split, trace = prior[directory]
      row.update(
        status="reused" if split else "pilot_qc_invalid", split=split, trace=trace
      )
    else:
      source = parts[0]
      if len(parts) > 1:
        source = root / "joined" / f"recording_{index:05d}"
        join_recording(sorted(parts), source)
      row.update(status="pending", input=str(source))
    sessions.append(row)

  durations = {
    s: sum(r["duration_ns"] for r in sessions if r.get("split") == s) for s in RATIOS
  }
  pending = [r for r in sessions if r["status"] == "pending"]
  total = sum(durations.values()) + sum(r["duration_ns"] for r in pending)
  rng = np.random.default_rng(args.seed)
  for index in rng.permutation(len(pending)):
    row = pending[index]
    split = max(RATIOS, key=lambda s: (RATIOS[s] * total - durations[s]) / RATIOS[s])
    row["split"] = split
    durations[split] += row["duration_ns"]

  # Length-bucket only the execution jobs; training membership is already frozen.
  ordered = sorted(pending, key=lambda r: (r["duration_ns"], r["id"]))
  batches = [
    [r["id"] for r in ordered[i : i + args.batch_size]]
    for i in range(0, len(ordered), args.batch_size)
  ]
  write_json(
    root / "plan.json",
    {
      "seed": args.seed,
      "sessions": sessions,
      "batches": batches,
      "duration_ns": durations,
    },
  )
  print(
    json.dumps(
      {
        "sessions": len(sessions),
        "status": dict(Counter(r["status"] for r in sessions)),
        "pending_batches": len(batches),
        "hours": {s: n / 3.6e12 for s, n in durations.items()},
      }
    )
  )


def collect(args):
  plan = json.loads((args.plan / "plan.json").read_text())
  for batch_id in args.batches:
    batch = plan["batches"][batch_id]
    sources = [plan["sessions"][i]["input"] for i in batch]
    directory = args.plan / f"batch_{batch_id:03d}"
    quality = directory / "quality.json"
    if quality.exists():
      continue
    run = subprocess.run(
      [
        sys.executable,
        str(SCRIPTS / "mz2603_collect.py"),
        *sources,
        "--out",
        str(directory),
        "--device",
        args.device,
        "--num-envs",
        str(len(batch)),
        "--shard-ticks",
        str(args.shard_ticks),
      ],
      check=False,
    )
    # The collector returns 1 for rejected sessions and still writes their metadata.
    if len(list(directory.glob("*/meta.json"))) != len(sources):
      run.check_returncode()
      raise RuntimeError(f"Missing episode output in {directory}")
    subprocess.run(
      [
        sys.executable,
        str(SCRIPTS / "mz2603_data_quality.py"),
        str(directory),
        "--out",
        str(quality),
      ],
      check=True,
    )


def draw_order(sessions, split, seed):
  eligible = [r for r in sessions if r.get("split") == split]
  order = np.random.default_rng(seed + list(RATIOS).index(split)).permutation(
    len(eligible)
  )
  return (eligible[i] for i in order)


def select_stage(args):
  """Sample whole sessions within the frozen split and regenerate every label."""
  prior_path = args.plan / "plan.json"
  prior = json.loads(prior_path.read_text())
  root = args.out.resolve()
  root.mkdir(parents=True, exist_ok=True)
  destination = root / "plan.json"
  prior_hash = hashlib.sha256(prior_path.read_bytes()).hexdigest()
  ik_hash = hashlib.sha256(IK_CONFIG.read_bytes()).hexdigest()
  previous = json.loads(destination.read_text()) if args.extend else None
  if previous is None and destination.exists():
    raise FileExistsError(destination)
  if previous and (
    previous["split_plan_sha256"] != prior_hash
    or previous["seed"] != args.seed
    or previous["ik_config_sha256"] != ik_hash
  ):
    raise ValueError("An extension must preserve the split, seed and IK configuration")
  prior_ids = {i for batch in previous["batches"] for i in batch} if previous else set()
  sessions = prior["sessions"]
  selected = {}
  hours = {key: getattr(args, f"{key}_hours") for key in RATIOS}
  for split, budget in hours.items():
    rows = []
    expected_ns = 0
    for row in draw_order(sessions, split, args.seed):
      if expected_ns >= budget * 3.6e12:
        break
      rows.append(row)
      expected_ns += row["target_messages"] * 20_000_000
    selected[split] = rows
  chosen = {row["id"] for group in selected.values() for row in group}
  if not prior_ids <= chosen:
    raise ValueError("An extension must retain all previously selected sessions")
  for row in sessions:
    row.pop("trace", None)
    if row["id"] not in chosen:
      row["status"] = "excluded"
      continue
    row["status"] = "pending"
    if "input" not in row:
      if len(row["sources"]) == 1:
        row["input"] = row["sources"][0]
      else:
        directory = root / "joined" / f"recording_{row['id']:05d}"
        directory.parent.mkdir(exist_ok=True)
        if not directory.exists():
          join_recording([Path(p) for p in row["sources"]], directory)
        row["input"] = str(directory)
  batches = list(previous["batches"]) if previous else []
  # Early held-out batches support fixed validation while the rest is produced.
  for split in ("validation", "test", "train"):
    rows = sorted(
      (r for r in selected[split] if r["id"] not in prior_ids),
      key=lambda row: (row["duration_ns"], row["id"]),
    )
    batches.extend(
      [row["id"] for row in rows[i : i + args.batch_size]]
      for i in range(0, len(rows), args.batch_size)
    )
  write_json(
    destination,
    {
      "seed": args.seed,
      "hours_requested": hours,
      "sessions": sessions,
      "batches": batches,
      "split_plan_sha256": prior_hash,
      "ik_config_sha256": ik_hash,
      "target_completion": "fk_anchor_hold_v1",
    },
  )
  print(json.dumps({key: len(rows) for key, rows in selected.items()}))


def manifest(args):
  plan = json.loads((args.plan / "plan.json").read_text())
  accepted = {s: [] for s in RATIOS}
  groups = {s: [] for s in RATIOS}
  ticks = dict.fromkeys(RATIOS, 0)
  ticks_by_id = {}

  def add(row, path):
    meta = json.loads((path / "meta.json").read_text())
    if "target_completion" in plan and (
      meta.get("target_completion") != plan["target_completion"]
      or meta["provenance"]["ik_config"] != plan["ik_config_sha256"]
    ):
      raise ValueError(f"Teacher contract differs for {path}")
    split = row["split"]
    accepted[split].append(str(path.resolve()))
    groups[split].append(row["id"])
    ticks[split] += meta["ticks"]
    ticks_by_id[row["id"]] = meta["ticks"]

  by_input = {}
  for row in plan["sessions"]:
    if row["status"] == "reused":
      add(row, Path(row["trace"]))
    elif row["status"] == "pending":
      by_input[row["input"]] = row
  for quality in sorted(args.plan.glob("batch_*/quality.json")):
    for name in json.loads(quality.read_text())["usable_episodes"]:
      path = quality.parent / name
      source = json.loads((path / "meta.json").read_text())["source"]
      add(by_input[source], path)
  contract = {
    k: plan[k]
    for k in ("target_completion", "ik_config_sha256", "split_plan_sha256")
    if k in plan
  }
  if args.train_hours is not None:
    budget = round(args.train_hours * 3600 * 200)
    if budget <= 0 or ticks["train"] < budget:
      raise ValueError(
        f"Train has {ticks['train']} accepted ticks for a {budget}-tick budget"
      )
    paths = dict(zip(groups["train"], accepted["train"], strict=True))
    chosen = []
    count = 0
    for recording in draw_order(plan["sessions"], "train", plan["seed"]):
      rid = recording["id"]
      if rid in paths:
        chosen.append(rid)
        count += ticks_by_id[rid]
        if count >= budget:
          break
    accepted["train"] = [paths[rid] for rid in chosen]
    groups["train"], ticks["train"] = chosen, count
    contract["train_budget_hours"] = args.train_hours
  write_json(
    args.out,
    {**accepted, "groups": groups, "ticks": ticks, "seed": plan["seed"], **contract},
  )


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  sub = parser.add_subparsers(required=True)
  prep = sub.add_parser("prepare")
  prep.add_argument(
    "production", type=Path, nargs="+", help="Production-only recording roots"
  )
  prep.add_argument("--pilot-split", type=Path, required=True)
  prep.add_argument("--pilot-quality", type=Path, required=True)
  prep.add_argument("--out", type=Path, required=True)
  prep.add_argument("--batch-size", type=int, default=24)
  prep.add_argument("--seed", type=int, default=2603)
  prep.set_defaults(func=prepare)
  stage = sub.add_parser("stage", help="Generate fresh labels from a frozen split")
  stage.add_argument("--plan", type=Path, required=True)
  stage.add_argument("--out", type=Path, required=True)
  stage.add_argument(
    "--extend",
    action="store_true",
    help="Append more sessions in the original draw order",
  )
  stage.add_argument("--seed", type=int, default=26031205)
  stage.add_argument("--batch-size", type=int, default=16)
  stage.add_argument("--train-hours", type=float, default=6.12)
  stage.add_argument("--validation-hours", type=float, default=0.70)
  stage.add_argument("--test-hours", type=float, default=0.70)
  stage.set_defaults(func=select_stage)
  run = sub.add_parser("collect")
  run.add_argument("--plan", type=Path, required=True)
  run.add_argument("--batches", nargs="+", type=int, required=True)
  run.add_argument("--device", default="cuda:0")
  run.add_argument("--shard-ticks", type=int, default=4096)
  run.set_defaults(func=collect)
  assemble = sub.add_parser("manifest")
  assemble.add_argument("--plan", type=Path, required=True)
  assemble.add_argument("--out", type=Path, required=True)
  assemble.add_argument(
    "--train-hours",
    type=float,
    help="Take whole accepted train sessions in frozen draw order",
  )
  assemble.set_defaults(func=manifest)
  args = parser.parse_args()
  args.func(args)


if __name__ == "__main__":
  main()
