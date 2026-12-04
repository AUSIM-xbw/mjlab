#!/usr/bin/env python3
"""Strictly compare /body_cmd joint-name order in two MPCOUT01 archives."""

import argparse
import json
from pathlib import Path

from rclpy.serialization import deserialize_message
from sensor_msgs.msg import JointState

from compare_mpc_offline_outputs import read_archive


def body_orders(path):
    records = read_archive(path).get("/body_cmd", [])
    return [
        list(deserialize_message(payload, JointState).name)
        for _, type_name, payload in records
        if type_name == "sensor_msgs/msg/JointState"
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()

    baseline = body_orders(args.baseline)
    candidate = body_orders(args.candidate)
    failures = []
    first_difference = None
    if len(baseline) != len(candidate):
        failures.append(
            f"/body_cmd count {len(baseline)} != {len(candidate)}")
    for index, (left, right) in enumerate(zip(baseline, candidate)):
        if left != right:
            first_difference = {
                "index": index,
                "baseline": left,
                "candidate": right,
            }
            failures.append(f"/body_cmd joint order differs at record {index}")
            break

    report = {
        "baseline": str(args.baseline),
        "candidate": str(args.candidate),
        "baseline_count": len(baseline),
        "candidate_count": len(candidate),
        "baseline_unique_orders": len({tuple(order) for order in baseline}),
        "candidate_unique_orders": len({tuple(order) for order in candidate}),
        "first_difference": first_difference,
        "failures": failures,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
