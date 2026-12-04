#!/usr/bin/env python3
"""Verify that gripper NaN feedback is isolated from active arm control."""

import argparse
import json
import math
from pathlib import Path

from rclpy.serialization import deserialize_message
from sensor_msgs.msg import JointState

from compare_mpc_offline_outputs import read_archive


def active_samples(path):
    samples = []
    for offset_ns, _, payload in read_archive(path)["/body_cmd"]:
        seconds = offset_ns / 1e9
        if not 1.30 <= seconds <= 2.00:
            continue
        message = deserialize_message(payload, JointState)
        index = {name: value for value, name in enumerate(message.name)}
        samples.append({
            "arm_position": message.position[index["Larm1_Joint"]],
            "arm_velocity": message.velocity[index["Larm1_Joint"]],
            "gripper_position": message.position[index["Lgripper_Joint"]],
            "gripper_velocity": message.velocity[index["Lgripper_Joint"]],
        })
    return samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("oracle")
    parser.add_argument("candidate")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    oracle = active_samples(args.oracle)
    candidate = active_samples(args.candidate)
    failures = []
    if not candidate or len(oracle) != len(candidate):
        failures.append(f"active sample count {len(oracle)} != {len(candidate)}")
    if not all(math.isfinite(item["arm_position"]) and
               math.isfinite(item["arm_velocity"]) for item in candidate):
        failures.append("candidate arm command became non-finite")
    if not all(math.isnan(item["gripper_position"]) and
               math.isnan(item["gripper_velocity"]) for item in candidate):
        failures.append("candidate did not preserve fail-closed gripper NaN")
    arm_errors = [
        max(abs(left["arm_position"] - right["arm_position"]),
            abs(left["arm_velocity"] - right["arm_velocity"]))
        for left, right in zip(oracle, candidate)
    ]
    if max(arm_errors, default=0.0) > 1e-9:
        failures.append("active arm output differs from oracle")
    report = {
        "status": "PASS" if not failures else "FAIL",
        "active_samples": len(candidate),
        "finite_arm_samples": sum(
            math.isfinite(item["arm_position"]) and
            math.isfinite(item["arm_velocity"]) for item in candidate),
        "fail_closed_gripper_nan_samples": sum(
            math.isnan(item["gripper_position"]) and
            math.isnan(item["gripper_velocity"]) for item in candidate),
        "arm_oracle_max_error": max(arm_errors, default=0.0),
        "failures": failures,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
