#!/usr/bin/env python3
"""Compare offline /cmd_vel waveforms with an explicit scheduler-frame lag."""

import argparse
import json
import math
from pathlib import Path

from compare_mpc_offline_outputs import read_archive
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message


def percentile(values, fraction):
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, math.ceil(len(ordered) * fraction) - 1)]


def values(path):
    message_type = get_message("geometry_msgs/msg/Twist")
    return [
        (offset, deserialize_message(payload, message_type))
        for offset, _, payload in read_archive(path)["/cmd_vel"]
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--candidate-lag-frames", type=int, default=0)
    parser.add_argument("--p99-limit", type=float, required=True)
    parser.add_argument("--max-limit", type=float, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()

    baseline = values(args.baseline)
    candidate = values(args.candidate)
    errors = {"linear.x": [], "linear.y": [], "angular.z": []}
    pairs = 0
    for index, (_, left) in enumerate(baseline):
        candidate_index = index + args.candidate_lag_frames
        if not 0 <= candidate_index < len(candidate):
            continue
        right = candidate[candidate_index][1]
        errors["linear.x"].append(abs(left.linear.x - right.linear.x))
        errors["linear.y"].append(abs(left.linear.y - right.linear.y))
        errors["angular.z"].append(abs(left.angular.z - right.angular.z))
        pairs += 1

    axes = {
        axis: {"p99": percentile(axis_errors, 0.99), "max": max(axis_errors)}
        for axis, axis_errors in errors.items()
    }
    failures = []
    for axis, result in axes.items():
        if result["p99"] > args.p99_limit:
            failures.append(f"{axis} p99 exceeds limit")
        if result["max"] > args.max_limit:
            failures.append(f"{axis} max exceeds limit")
    report = {
        "baseline_count": len(baseline),
        "candidate_count": len(candidate),
        "compared_pairs": pairs,
        "candidate_lag_frames": args.candidate_lag_frames,
        "limits": {"p99": args.p99_limit, "max": args.max_limit},
        "axes": axes,
        "failures": failures,
    }
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
