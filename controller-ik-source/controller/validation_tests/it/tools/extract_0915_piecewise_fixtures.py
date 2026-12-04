#!/usr/bin/env python3
"""Freeze every piecewise /planner/traj_poly message from the 0915 bags.

The output is deliberately a simple CSV so the controller regression test does
not need rosbag2 at test time.  Re-run this script only when the source bags are
intentionally replaced.
"""

import argparse
import csv
import math
from pathlib import Path

import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message


TOPIC = "/planner/traj_poly"


def discover_bags(root: Path):
    return sorted(
        child for child in root.iterdir()
        if child.is_dir() and (child / "metadata.yaml").is_file()
    )


def phase_for_piece(message, piece_index, begin, end):
    eps = 1.0e-6
    if message.has_start_rotation and end <= message.start_rotation_end_time + eps:
        return "R1"
    if message.has_terminal_rotation and begin >= message.terminal_rotation_start_time - eps:
        return "R2"

    coeff = message.piece_coefficients[piece_index * 12:(piece_index + 1) * 12]
    is_hold = all(abs(value) < 1.0e-10 for value in coeff[:5] + coeff[6:11])
    if is_hold and message.has_terminal_rotation and abs(end - message.terminal_rotation_start_time) <= eps:
        return "D2"
    if is_hold and message.has_start_rotation and abs(begin - message.start_rotation_end_time) <= eps:
        return "D1"
    return "M"


def extract_bag(bag: Path, writer):
    storage_id = "sqlite3" if any(bag.glob("*.db3")) else "mcap"
    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(uri=str(bag), storage_id=storage_id),
        rosbag2_py.ConverterOptions("cdr", "cdr"),
    )
    message_type = get_message("morphi_msgs/msg/NavPolyTraj")
    plan_index = 0
    while reader.has_next():
        topic, raw, timestamp_ns = reader.read_next()
        if topic != TOPIC:
            continue
        message = deserialize_message(raw, message_type)
        if message.use_piecewise_minco and len(message.piece_coefficients) != 12 * len(message.piece_durations):
            raise RuntimeError(f"{bag.name} plan {plan_index} has malformed coefficients")

        start_time = message.traj_start_time.sec + message.traj_start_time.nanosec * 1.0e-9
        writer.writerow([
            "trajectory", bag.name, plan_index, timestamp_ns * 1.0e-9, start_time,
            "piecewise" if message.use_piecewise_minco else "legacy",
            message.start_position.x, message.start_position.y, message.start_position.z,
            int(message.has_start_rotation), message.start_rotation_end_time,
            int(message.has_terminal_rotation), message.terminal_rotation_start_time,
            len(message.piece_durations), len(message.t_pts), *message.t_pts,
        ])
        if message.use_piecewise_minco:
            elapsed = 0.0
            for piece_index, duration in enumerate(message.piece_durations):
                end = elapsed + duration
                phase = phase_for_piece(message, piece_index, elapsed, end)
                coeff = message.piece_coefficients[piece_index * 12:(piece_index + 1) * 12]
                if not math.isfinite(duration) or duration <= 0.0 or not all(map(math.isfinite, coeff)):
                    raise RuntimeError(f"{bag.name} plan {plan_index} piece {piece_index} is invalid")
                writer.writerow(["piece", piece_index, phase, duration, *coeff])
                elapsed = end
        else:
            writer.writerow([
                "legacy_boundary",
                message.init_p.x, message.init_p.y, message.init_v.x, message.init_v.y,
                message.init_a.x, message.init_a.y, message.tail_p.x, message.tail_p.y,
                message.tail_v.x, message.tail_v.y, message.tail_a.x, message.tail_a.y,
            ])
            for point in message.innerpoints:
                writer.writerow(["inner", point.x, point.y])
        writer.writerow(["end"])
        plan_index += 1
    return plan_index


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("bag_root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    with args.output.open("w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["format", "controller_0915_piecewise_v1"])
        for bag in discover_bags(args.bag_root):
            total += extract_bag(bag, writer)
    print(f"wrote {total} trajectories to {args.output}")


if __name__ == "__main__":
    main()
