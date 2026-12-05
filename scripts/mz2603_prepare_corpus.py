"""Prepare natural production sessions for the existing MZ2603 collector and QC."""

import argparse
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import NotRequired, TypedDict

import numpy as np
from rosbags.highlevel import AnyReader
from rosbags.rosbag2 import Reader, Writer
from rosbags.typesys import Stores, get_typestore

SCRIPTS = Path(__file__).resolve().parent
TOPICS = ("/target_pose", "/body_state")
RATIOS = {"train": 17 / 21, "validation": 2 / 21, "test": 2 / 21}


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
  path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")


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
    if not all(counts[t] for t in TOPICS):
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
      ],
      check=False,
    )
    # The collector returns 1 for rejected sessions and still writes their metadata.
    if len(list(directory.glob("*/meta.json"))) != len(sources):
      run.check_returncode()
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


def manifest(args):
  plan = json.loads((args.plan / "plan.json").read_text())
  accepted = {s: [] for s in RATIOS}
  groups = {s: [] for s in RATIOS}
  ticks = dict.fromkeys(RATIOS, 0)

  def add(row, path):
    split = row["split"]
    accepted[split].append(str(path.resolve()))
    groups[split].append(row["id"])
    ticks[split] += json.loads((path / "meta.json").read_text())["ticks"]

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
  write_json(
    args.out, {**accepted, "groups": groups, "ticks": ticks, "seed": plan["seed"]}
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
  run = sub.add_parser("collect")
  run.add_argument("--plan", type=Path, required=True)
  run.add_argument("--batches", nargs="+", type=int, required=True)
  run.add_argument("--device", default="cuda:0")
  run.set_defaults(func=collect)
  assemble = sub.add_parser("manifest")
  assemble.add_argument("--plan", type=Path, required=True)
  assemble.add_argument("--out", type=Path, required=True)
  assemble.set_defaults(func=manifest)
  args = parser.parse_args()
  args.func(args)


if __name__ == "__main__":
  main()
