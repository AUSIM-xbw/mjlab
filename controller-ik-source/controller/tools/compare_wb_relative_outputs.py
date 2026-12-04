#!/usr/bin/env python3
"""Stage-4 WB-relative comparator with oracle-self-diff-derived tolerances."""

import argparse
import json
import math
import sys
from pathlib import Path

from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_mpc_offline_outputs import read_archive  # noqa: E402


LIMITS = {
    "body_position_p99": 1e-5,
    "body_velocity_p99": 1e-4,
    "cmd_vel_p99": 1e-4,
    # de11145 self-diff occasionally shifts Ref_path by one 0.0333-s sample.
    "ref_path_position_p99": 5e-3,
    "ref_path_orientation_p99": 2e-3,
    "whole_body_path_max": 1e-9,
}


def percentile(values, fraction):
    if not values:
        return 0.0
    values = sorted(values)
    return values[min(len(values) - 1, math.ceil(len(values) * fraction) - 1)]


def summarize(values):
    return {
        "samples": len(values),
        "p95": percentile(values, 0.95),
        "p99": percentile(values, 0.99),
        "max": max(values, default=0.0),
    }


def decoded(records, topic):
    rows = records[topic]
    message_type = get_message(rows[0][1])
    return [(offset, deserialize_message(payload, message_type))
            for offset, _, payload in rows]


def finite_error(left, right):
    if math.isfinite(left) and math.isfinite(right):
        return abs(left - right)
    return 0.0 if math.isnan(left) and math.isnan(right) else math.inf


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline")
    parser.add_argument("candidate")
    parser.add_argument("--report", required=True)
    args = parser.parse_args()

    baseline = read_archive(args.baseline)
    candidate = read_archive(args.candidate)
    failures = []
    metrics = {}
    for topic in ("/body_cmd", "/cmd_vel", "/mpc/Ref_path",
                  "/mpc/whole_body_base_path"):
        if len(baseline[topic]) != len(candidate[topic]):
            failures.append(
                f"{topic}: count {len(baseline[topic])} != {len(candidate[topic])}")

    body_position = []
    body_velocity = []
    for (left_offset, left), (right_offset, right) in zip(
            decoded(baseline, "/body_cmd"), decoded(candidate, "/body_cmd")):
        if left_offset != right_offset:
            failures.append(f"/body_cmd offset mismatch: {left_offset} != {right_offset}")
            break
        if left.name != right.name:
            failures.append("/body_cmd joint order differs")
            break
        body_position.extend(finite_error(a, b) for a, b in zip(left.position, right.position))
        body_velocity.extend(finite_error(a, b) for a, b in zip(left.velocity, right.velocity))
    metrics["body_position"] = summarize(body_position)
    metrics["body_velocity"] = summarize(body_velocity)

    cmd_errors = []
    for (_, left), (_, right) in zip(
            decoded(baseline, "/cmd_vel"), decoded(candidate, "/cmd_vel")):
        cmd_errors.extend((
            abs(left.linear.x - right.linear.x),
            abs(left.linear.y - right.linear.y),
            abs(left.angular.z - right.angular.z),
        ))
    metrics["cmd_vel"] = summarize(cmd_errors)

    for topic, key in (("/mpc/Ref_path", "ref_path"),
                       ("/mpc/whole_body_base_path", "whole_body_path")):
        position_errors = []
        orientation_errors = []
        for (_, left), (_, right) in zip(decoded(baseline, topic), decoded(candidate, topic)):
            if len(left.poses) != len(right.poses):
                failures.append(f"{topic}: pose count differs")
                continue
            for left_pose, right_pose in zip(left.poses, right.poses):
                position_errors.extend((
                    abs(left_pose.pose.position.x - right_pose.pose.position.x),
                    abs(left_pose.pose.position.y - right_pose.pose.position.y),
                ))
                orientation_errors.extend((
                    abs(left_pose.pose.orientation.z - right_pose.pose.orientation.z),
                    abs(left_pose.pose.orientation.w - right_pose.pose.orientation.w),
                ))
        metrics[f"{key}_position"] = summarize(position_errors)
        metrics[f"{key}_orientation"] = summarize(orientation_errors)

    checks = {
        "body_position_p99": metrics["body_position"]["p99"],
        "body_velocity_p99": metrics["body_velocity"]["p99"],
        "cmd_vel_p99": metrics["cmd_vel"]["p99"],
        "ref_path_position_p99": metrics["ref_path_position"]["p99"],
        "ref_path_orientation_p99": metrics["ref_path_orientation"]["p99"],
        "whole_body_path_max": max(
            metrics["whole_body_path_position"]["max"],
            metrics["whole_body_path_orientation"]["max"]),
    }
    for name, value in checks.items():
        if value > LIMITS[name]:
            failures.append(f"{name}: {value:.9g} > {LIMITS[name]:.9g}")

    report = {
        "baseline": str(Path(args.baseline).resolve()),
        "candidate": str(Path(args.candidate).resolve()),
        "limits": LIMITS,
        "checks": checks,
        "metrics": metrics,
        "failures": failures,
        "passed": not failures,
    }
    Path(args.report).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if not failures else 1)


if __name__ == "__main__":
    main()
