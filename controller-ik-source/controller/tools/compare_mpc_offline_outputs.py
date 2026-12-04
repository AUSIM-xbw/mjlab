#!/usr/bin/env python3
"""Compare two MPCOUT01 archives after typed CDR deserialization."""

import argparse
import json
import math
import struct
from collections import defaultdict
from pathlib import Path


HEADER = struct.Struct("<8sIQI")
RECORD = struct.Struct("<QHI")


def read_archive(path):
    with Path(path).open("rb") as stream:
        magic, version, first_ns, topic_count = HEADER.unpack(stream.read(HEADER.size))
        if magic != b"MPCOUT01" or version != 1:
            raise ValueError(f"unsupported output archive: {path}")
        topics = {}
        for _ in range(topic_count):
            topic_id = struct.unpack("<H", stream.read(2))[0]
            name_len = struct.unpack("<H", stream.read(2))[0]
            name = stream.read(name_len).decode()
            type_len = struct.unpack("<H", stream.read(2))[0]
            type_name = stream.read(type_len).decode()
            topics[topic_id] = (name, type_name)
        records = defaultdict(list)
        while True:
            header = stream.read(RECORD.size)
            if not header:
                break
            if len(header) != RECORD.size:
                raise ValueError("truncated record header")
            offset_ns, topic_id, size = RECORD.unpack(header)
            payload = stream.read(size)
            if len(payload) != size:
                raise ValueError("truncated record payload")
            records[topics[topic_id][0]].append((offset_ns, topics[topic_id][1], payload))
        return records


def normalize(value, path=""):
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            child = f"{path}.{key}" if path else key
            if child.endswith("header.stamp.sec") or child.endswith("header.stamp.nanosec"):
                result[key] = 0
            else:
                result[key] = normalize(item, child)
        return result
    if isinstance(value, list):
        return [normalize(item, f"{path}[]") for item in value]
    if isinstance(value, float) and math.isnan(value):
        return "NaN"
    return value


def normalize_message(type_name, value):
    if type_name == "sensor_msgs/msg/JointState" and isinstance(value, dict):
        names = value.get("name", [])
        order = sorted(range(len(names)), key=names.__getitem__)
        value["name"] = [names[index] for index in order]
        for field in ("position", "velocity", "effort"):
            items = value.get(field, [])
            if len(items) == len(names):
                value[field] = [items[index] for index in order]
    return normalize(value)


def compare_values(left, right, path, errors, semantic):
    if isinstance(left, dict) and isinstance(right, dict):
        if set(left) != set(right):
            semantic.append(f"{path}: keys differ")
            return
        for key in left:
            compare_values(left[key], right[key], f"{path}.{key}", errors, semantic)
        return
    if isinstance(left, list) and isinstance(right, list):
        if len(left) != len(right):
            semantic.append(f"{path}: length {len(left)} != {len(right)}")
            return
        for index, (left_item, right_item) in enumerate(zip(left, right)):
            compare_values(left_item, right_item, f"{path}[*]", errors, semantic)
        return
    if isinstance(left, (int, float)) and not isinstance(left, bool) and \
            isinstance(right, (int, float)) and not isinstance(right, bool):
        if left == "NaN" or right == "NaN":
            if left != right:
                semantic.append(f"{path}: NaN mismatch")
        else:
            errors[path].append(abs(float(left) - float(right)))
        return
    if left != right:
        semantic.append(f"{path}: {left!r} != {right!r}")


def percentile(values, fraction):
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(math.ceil(fraction * len(ordered))) - 1)]


def limit_for(topic, path):
    if topic == "/body_cmd" and path.endswith(".position[*]"):
        return {"p95": 0.001, "p99": 0.005}
    if topic == "/body_cmd" and path.endswith(".velocity[*]"):
        return {"p95": 0.02, "p99": 0.15}
    if topic == "/body_cmd" and path.endswith(".effort[*]"):
        return {"p99": 1e-5}
    return {"p99": 1e-9}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline")
    parser.add_argument("candidate")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()

    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.convert import message_to_ordereddict
    from rosidl_runtime_py.utilities import get_message

    left = read_archive(args.baseline)
    right = read_archive(args.candidate)
    report = {"topics": {}, "failures": []}
    for topic in sorted(set(left) | set(right)):
        left_records = left.get(topic, [])
        right_records = right.get(topic, [])
        topic_report = {
            "baseline_count": len(left_records),
            "candidate_count": len(right_records),
            "first_difference": None,
        }
        if len(left_records) != len(right_records):
            report["failures"].append(
                f"{topic}: count {len(left_records)} != {len(right_records)}")
        numeric_errors = defaultdict(list)
        semantic_errors = []
        for index, (left_record, right_record) in enumerate(zip(left_records, right_records)):
            left_offset, left_type, left_payload = left_record
            right_offset, right_type, right_payload = right_record
            if left_offset != right_offset:
                semantic_errors.append(
                    f"{topic}[{index}]: offset {left_offset} != {right_offset}")
            if left_type != right_type:
                topic_report["first_difference"] = {"index": index, "reason": "type"}
                break
            message_type = get_message(left_type)
            left_value = normalize_message(left_type, message_to_ordereddict(
                deserialize_message(left_payload, message_type)))
            right_value = normalize_message(right_type, message_to_ordereddict(
                deserialize_message(right_payload, message_type)))
            per_record_semantic = []
            compare_values(left_value, right_value, topic, numeric_errors, per_record_semantic)
            if per_record_semantic and topic_report["first_difference"] is None:
                topic_report["first_difference"] = {
                    "index": index,
                    "baseline_offset_ns": left_offset,
                    "candidate_offset_ns": right_offset,
                    "baseline": left_value,
                    "candidate": right_value,
                }
            semantic_errors.extend(per_record_semantic[:10])
        topic_report["numeric_error"] = {}
        for path, values in numeric_errors.items():
            summary = {
                "samples": len(values),
                "p50": percentile(values, 0.50),
                "p95": percentile(values, 0.95),
                "p99": percentile(values, 0.99),
                "max": max(values, default=0.0),
            }
            limits = limit_for(topic, path)
            summary["limits"] = limits
            for metric, limit in limits.items():
                if summary[metric] > limit:
                    report["failures"].append(
                        f"{topic}: {path} {metric} {summary[metric]:.6g} > {limit:.6g}")
            topic_report["numeric_error"][path] = summary
        if semantic_errors:
            report["failures"].append(f"{topic}: semantic differences observed")
            topic_report["semantic_error_examples"] = semantic_errors[:10]
        report["topics"][topic] = topic_report
    output = json.dumps(report, indent=2)
    if args.report:
        args.report.write_text(output + "\n", encoding="utf-8")
    print(output)
    raise SystemExit(1 if report["failures"] else 0)


if __name__ == "__main__":
    main()
