#!/usr/bin/env python3
"""Assert MODEL-X enter/exit/re-entry semantics in an MPCOUT01 archive."""

import argparse
import math
import sys
from pathlib import Path

from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_mpc_offline_outputs import read_archive  # noqa: E402


STEERS = ("LFSteer_Joint", "RFSteer_Joint", "RRSteer_Joint", "LRSteer_Joint")
HUBS = ("LFHub_Joint", "RFHub_Joint", "RRHub_Joint", "LRHub_Joint")


def joint_values(message):
    return {
        name: (message.position[index], message.velocity[index])
        for index, name in enumerate(message.name)
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--length", type=float, default=0.32)
    parser.add_argument("--width", type=float, default=0.25)
    args = parser.parse_args()

    records = read_archive(args.archive)
    body_records = records["/body_cmd"]
    cmd_vel_records = records["/cmd_vel"]
    assert len(body_records) == 1401, len(body_records)
    assert len(cmd_vel_records) == 1401, len(cmd_vel_records)
    assert all(right[0] - left[0] == 5_000_000
               for left, right in zip(body_records, body_records[1:]))

    message_type = get_message(body_records[0][1])
    by_offset = {
        offset: deserialize_message(payload, message_type)
        for offset, _, payload in body_records
    }
    diagonal = math.atan2(args.width, args.length)
    expected = (-diagonal, diagonal, -diagonal, diagonal)

    for offset in (3_550_000_000, 4_200_000_000, 4_250_000_000):
        values = joint_values(by_offset[offset])
        for joint, target in zip(STEERS, expected):
            assert math.isclose(values[joint][0], target, abs_tol=1e-12)
            assert math.isclose(abs(values[joint][1]), 1.2, abs_tol=1e-12)
        for joint in HUBS:
            assert values[joint] == (0.0, 0.0)

    for offset in (3_600_000_000, 3_900_000_000, 4_195_000_000):
        values = joint_values(by_offset[offset])
        for joint in STEERS + HUBS:
            assert values[joint] == (0.0, 0.0)

    twist_type = get_message(cmd_vel_records[0][1])
    for _, _, payload in cmd_vel_records:
        twist = deserialize_message(payload, twist_type)
        assert twist.linear.x == twist.linear.y == 0.0
        assert twist.angular.z == 0.0

    print("PASS: 1401 frames at 200 Hz; MODEL X -> MOTION 4WIS -> MODEL X; hubs/cmd_vel preserved")


if __name__ == "__main__":
    main()
