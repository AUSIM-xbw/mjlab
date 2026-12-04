#!/usr/bin/env python3
"""Create a versioned, CDR-preserving offline input archive from a rosbag2 bag.

The archive is intentionally independent from mpc_controller production code.  It
contains only inputs delivered to MpcController and keeps their original CDR bytes
and record order, so it can be replayed by deterministic test runners without
requiring rosbag playback or DDS timing.
"""

import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path


MAGIC = b"MPCINP01"
VERSION = 1
HEADER = struct.Struct("<8sIQI")
RECORD = struct.Struct("<QHI")

DEFAULT_TOPICS = (
    "/mpc_trajectory",
    "/body_state",
    "/LIO/odom_vehicle",
    "/fsm_state",
    "/mpc_gripper_ctrl",
    "/auto/ik_joint_trajectory_cmd",
    "/manual_ik_cmd",
    "/auto/ik_joint_trajectory/cmd",
    "/manual_cmd_vel",
    "/model/cmd_vel_viservo",
    "/auto/cmd_vel_viservo",
    "/planner/emergency_stop",
    "/controller_stop_request",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bag", type=Path, help="rosbag2 directory")
    parser.add_argument("output", type=Path, help="output .bin archive")
    parser.add_argument("--topic", action="append", dest="topics",
                        help="input topic to retain; repeat to override defaults")
    parser.add_argument("--params-file", type=Path,
                        help="optional controller YAML recorded in the manifest")
    return parser.parse_args()


def main():
    args = parse_args()
    try:
        from rosbag2_py import ConverterOptions, SequentialReader, StorageOptions
    except ImportError as exc:
        raise SystemExit("rosbag2_py is required; run inside the ROS2 build container") from exc

    selected_topics = tuple(args.topics or DEFAULT_TOPICS)
    reader = SequentialReader()
    reader.open(StorageOptions(uri=str(args.bag), storage_id="sqlite3"),
                ConverterOptions("cdr", "cdr"))
    metadata = {item.name: item.type for item in reader.get_all_topics_and_types()}
    present_topics = [topic for topic in selected_topics if topic in metadata]
    missing_topics = [topic for topic in selected_topics if topic not in metadata]
    topic_ids = {topic: index + 1 for index, topic in enumerate(present_topics)}

    args.output.parent.mkdir(parents=True, exist_ok=True)
    first_timestamp = None
    records = 0
    with args.output.open("wb") as stream:
        stream.write(HEADER.pack(MAGIC, VERSION, 0, len(present_topics)))
        for topic in present_topics:
            encoded_topic = topic.encode("utf-8")
            encoded_type = metadata[topic].encode("utf-8")
            stream.write(struct.pack("<H", topic_ids[topic]))
            stream.write(struct.pack("<H", len(encoded_topic)))
            stream.write(encoded_topic)
            stream.write(struct.pack("<H", len(encoded_type)))
            stream.write(encoded_type)

        while reader.has_next():
            topic, raw_data, timestamp = reader.read_next()
            if topic not in topic_ids:
                continue
            if first_timestamp is None:
                first_timestamp = timestamp
            payload = bytes(raw_data)
            stream.write(RECORD.pack(timestamp - first_timestamp, topic_ids[topic], len(payload)))
            stream.write(payload)
            records += 1

        if first_timestamp is None:
            raise RuntimeError("no selected input messages were found")
        stream.seek(0)
        stream.write(HEADER.pack(MAGIC, VERSION, first_timestamp, len(present_topics)))

    manifest = {
        "format": "mpc_offline_input_archive",
        "version": VERSION,
        "archive": args.output.name,
        "archive_sha256": sha256_file(args.output),
        "source_bag": str(args.bag),
        "first_timestamp_ns": first_timestamp,
        "records": records,
        "topics": [
            {"id": topic_ids[topic], "name": topic, "type": metadata[topic]}
            for topic in present_topics
        ],
        "missing_selected_topics": missing_topics,
    }
    if args.params_file:
        manifest["params_file"] = str(args.params_file)
        manifest["params_sha256"] = sha256_file(args.params_file)
    manifest_path = args.output.with_suffix(args.output.suffix + ".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"archive": str(args.output), "manifest": str(manifest_path),
                      "records": records, "topics": present_topics}, indent=2))


if __name__ == "__main__":
    main()
