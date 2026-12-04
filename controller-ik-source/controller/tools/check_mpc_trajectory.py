#!/usr/bin/env python3
"""Validate /mpc_trajectory messages from a ROS2 bag.
Checks: (1) NaN values, (2) position/velocity limit violations.
"""
import sys
import math
import os
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message
from rosbag2_py import SequentialReader, StorageOptions, ConverterOptions, StorageFilter

BAG = "/home/echo/文档/整机一体工程/好轨迹for测试/good_mpc_trajectory_for_testing"

LIMITS = {
    "Waist1_Joint": (-0.001, 0.301, 0.15),
    "Waist2_Joint": (-1.571, 1.571, 0.5),
    "Waist3_Joint": (-2.621, 2.621, 0.5),

    "Larm1_Joint": (-2.361, 2.361, 2.0),
    "Larm2_Joint": (-0.261, 2.011, 2.0),
    "Larm3_Joint": (-2.621, 2.621, 2.0),
    "Larm4_Joint": (-1.751, 1.751, 2.0),
    "Larm5_Joint": (-2.621, 2.621, 2.0),
    "Larm6_Joint": (-0.791, 0.791, 2.0),
    "Larm7_Joint": (-1.571, 1.571, 2.0),
    "Lgripper_Joint": (-1000000000.0, 1000000000.0, 2.0),

    "Rarm1_Joint": (-2.361, 2.361, 2.0),
    "Rarm2_Joint": (-2.011, 0.261, 2.0),
    "Rarm3_Joint": (-2.621, 2.621, 2.0),
    "Rarm4_Joint": (-1.751, 1.751, 2.0),
    "Rarm5_Joint": (-2.621, 2.621, 2.0),
    "Rarm6_Joint": (-0.791, 0.791, 2.0),
    "Rarm7_Joint": (-1.571, 1.571, 2.0),
    "Rgripper_Joint": (-1000000000.0, 1000000000.0, 2.0),

    "Head1_Joint": (-0.5, 0.5, 1.0),
    "Head2_Joint": (-0.5, 0.5, 1.0),
}

def _open_reader(bag_path):
    """Return a SequentialReader for a bag directory or a single .db3/.mcap file."""
    if os.path.isdir(bag_path):
        uri = bag_path
        # detect format from metadata.yaml
        meta = os.path.join(bag_path, "metadata.yaml")
        fmt = "mcap"
        if os.path.exists(meta):
            with open(meta) as f:
                fmt = "mcap" if "mcap" in f.read() else "sqlite3"
    else:
        uri = os.path.dirname(bag_path)
        fmt = "mcap" if bag_path.endswith(".mcap") else "sqlite3"
    reader = SequentialReader()
    reader.open(StorageOptions(uri=uri, storage_id=fmt),
                ConverterOptions("cdr", "cdr"))
    return reader


def check(bag_path):
    reader = _open_reader(bag_path)
    topic_types = {m.name: m.type for m in reader.get_all_topics_and_types()}
    if "/mpc_trajectory" not in topic_types:
        print("ERROR: /mpc_trajectory topic not found in bag")
        return
    reader.set_filter(StorageFilter(topics=["/mpc_trajectory"]))

    MsgT = get_message("trajectory_msgs/msg/JointTrajectory")
    messages = []
    while reader.has_next():
        _, data, ts = reader.read_next()
        messages.append((ts, data))
    print(f"Found {len(messages)} message(s) on /mpc_trajectory\n")

    # verbose if few messages, compact summary if many
    VERBOSE = len(messages) <= 3
    printed_joints = False

    # aggregate stats across all messages
    total_nan_pos = 0
    total_nan_vel = 0
    total_limit_pos = 0
    total_limit_vel = 0
    msgs_with_issue = 0
    # per (joint, kind) -> count of messages flagged, plus example detail
    detail_examples = {}

    def note(key, detail):
        if key not in detail_examples:
            detail_examples[key] = [0, detail]
        detail_examples[key][0] += 1

    for msg_idx, (ts, data) in enumerate(messages):
        m = deserialize_message(bytes(data), MsgT)
        joints = list(m.joint_names)
        n_points = len(m.points)

        if not printed_joints:
            print(f"Joints ({len(joints)}): {joints}\n")
            printed_joints = True

        nan_issues = []
        limit_issues = []

        for pt_idx, pt in enumerate(m.points):
            for j_idx, jname in enumerate(joints):
                pos = pt.positions[j_idx] if j_idx < len(pt.positions) else None
                vel = pt.velocities[j_idx] if j_idx < len(pt.velocities) else None

                # --- NaN check ---
                if pos is not None and math.isnan(pos):
                    nan_issues.append(f"  point[{pt_idx}]  {jname}  position = NaN")
                    total_nan_pos += 1
                    note((jname, "pos=NaN"), f"{jname} position=NaN")
                if vel is not None and math.isnan(vel):
                    nan_issues.append(f"  point[{pt_idx}]  {jname}  velocity = NaN")
                    total_nan_vel += 1
                    note((jname, "vel=NaN"), f"{jname} velocity=NaN")

                # --- Limit check (only joints in LIMITS table) ---
                if jname not in LIMITS:
                    continue
                q_min, q_max, dq_max = LIMITS[jname]
                if pos is not None and not math.isnan(pos):
                    if pos < q_min or pos > q_max:
                        limit_issues.append(
                            f"  point[{pt_idx}]  {jname}  pos={pos:.5f}  "
                            f"(limit [{q_min}, {q_max}])"
                        )
                        total_limit_pos += 1
                        note((jname, "pos_limit"),
                             f"{jname} pos out of [{q_min}, {q_max}] (e.g. {pos:.5f})")
                if vel is not None and not math.isnan(vel):
                    if abs(vel) > dq_max:
                        limit_issues.append(
                            f"  point[{pt_idx}]  {jname}  vel={vel:.5f}  "
                            f"(|vel| > dq_max={dq_max})"
                        )
                        total_limit_vel += 1
                        note((jname, "vel_limit"),
                             f"{jname} |vel| > {dq_max} (e.g. {vel:.5f})")

        if nan_issues or limit_issues:
            msgs_with_issue += 1

        if VERBOSE:
            print(f"{'='*60}")
            print(f"Message {msg_idx}  |  ts={ts}  |  points={n_points}")
            # NaN
            all_pos_nan = all(math.isnan(v) for pt in m.points for v in pt.positions) if m.points else False
            all_vel_nan = all(math.isnan(v) for pt in m.points for v in pt.velocities) if m.points else False
            print("[NaN Check]")
            if not nan_issues:
                print("  ✅ No NaN values found")
            elif all_pos_nan and all_vel_nan:
                print("  ⚠️  ALL positions AND velocities are NaN")
            elif all_pos_nan:
                print("  ⚠️  ALL positions are NaN")
            elif all_vel_nan:
                print("  ⚠️  ALL velocities are NaN")
            else:
                print(f"  ⚠️  {len(nan_issues)} NaN occurrence(s):")
                for line in nan_issues:
                    print(line)
            # Limits
            print("[Limit Check]")
            if not limit_issues:
                print("  ✅ All arm joint pos/vel within limits")
            else:
                print(f"  ⚠️  {len(limit_issues)} violation(s):")
                for line in limit_issues:
                    print(line)

    # --- Aggregate summary ---
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"  Messages checked        : {len(messages)}")
    print(f"  Messages with issue(s)  : {msgs_with_issue}")
    print(f"  NaN positions (total)   : {total_nan_pos}")
    print(f"  NaN velocities (total)  : {total_nan_vel}")
    print(f"  Position limit breaches : {total_limit_pos}")
    print(f"  Velocity limit breaches : {total_limit_vel}")
    if detail_examples:
        print("\n  Breakdown (issue -> #messages affected, example):")
        for (jname, kind), (cnt, detail) in sorted(detail_examples.items()):
            print(f"    [{cnt:>4}x]  {detail}")
    else:
        print("\n  ✅ Clean: no NaN and no limit violations.")
    print(f"{'='*60}")
    print("Done.")

if __name__ == "__main__":
    bag = sys.argv[1] if len(sys.argv) > 1 else BAG
    check(bag)
