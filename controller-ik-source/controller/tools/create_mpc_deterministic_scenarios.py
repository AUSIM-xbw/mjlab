#!/usr/bin/env python3
"""Create deterministic CDR input archives for offline migration gates.

The scenarios deliberately exercise one migration seam at a time.  They are
generated directly from ROS messages, so they do not depend on DDS scheduling
or a rosbag recorder.
"""

import argparse
import hashlib
import json
import math
import struct
from pathlib import Path

from builtin_interfaces.msg import Duration, Time
from geometry_msgs.msg import Twist
from morphi_msgs.msg import FsmState, NavPolyTraj
from nav_msgs.msg import Odometry
from rclpy.serialization import serialize_message
from sensor_msgs.msg import JointState
from std_msgs.msg import Int8
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint


MAGIC = b"MPCINP01"
VERSION = 1
HEADER = struct.Struct("<8sIQI")
RECORD = struct.Struct("<QHI")

BODY_JOINTS = [
    "Waist1_Joint", "Waist2_Joint", "Waist3_Joint",
    "Larm1_Joint", "Larm2_Joint", "Larm3_Joint", "Larm4_Joint",
    "Larm5_Joint", "Larm6_Joint", "Larm7_Joint",
    "Rarm1_Joint", "Rarm2_Joint", "Rarm3_Joint", "Rarm4_Joint",
    "Rarm5_Joint", "Rarm6_Joint", "Rarm7_Joint",
    "Lgripper_Joint", "Rgripper_Joint", "Head1_Joint", "Head2_Joint",
]
CHASSIS_JOINTS = [
    "LFSteer_Joint", "RFSteer_Joint", "RRSteer_Joint", "LRSteer_Joint",
    "LFHub_Joint", "RFHub_Joint", "RRHub_Joint", "LRHub_Joint",
]


def sha256_file(path: Path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_archive(path: Path, topics, records, scenario, params_file=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    first_ns = records[0][0]
    with path.open("wb") as stream:
        stream.write(HEADER.pack(MAGIC, VERSION, first_ns, len(topics)))
        for topic_id, name, type_name in topics:
            name_b = name.encode()
            type_b = type_name.encode()
            stream.write(struct.pack("<H H", topic_id, len(name_b)))
            stream.write(name_b)
            stream.write(struct.pack("<H", len(type_b)))
            stream.write(type_b)
        for timestamp, topic_id, payload in records:
            stream.write(RECORD.pack(timestamp - first_ns, topic_id, len(payload)))
            stream.write(payload)
    manifest = {
        "format": "mpc_offline_input_archive",
        "version": VERSION,
        "archive": path.name,
        "first_timestamp_ns": first_ns,
        "records": len(records),
        "topics": [
            {"id": topic_id, "name": name, "type": type_name}
            for topic_id, name, type_name in topics
        ],
        "generator": "create_mpc_deterministic_scenarios.py",
        "scenario": scenario,
    }
    if params_file is not None:
        params_file = params_file.resolve()
        manifest["params_file"] = str(params_file)
        manifest["params_sha256"] = sha256_file(params_file)
    manifest["archive_sha256"] = sha256_file(path)
    path.with_suffix(path.suffix + ".manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def to_time(seconds):
    whole = math.floor(seconds)
    return Time(sec=int(whole), nanosec=int(round((seconds - whole) * 1e9)))


def to_duration(seconds):
    whole = math.floor(seconds)
    return Duration(sec=int(whole), nanosec=int(round((seconds - whole) * 1e9)))


def feedback_messages(seconds, state_code, state, *, x=0.0, y=0.0, yaw=0.0,
                      nan_grippers=False):
    stamp = to_time(seconds)
    body = JointState()
    body.header.stamp = stamp
    body.name = BODY_JOINTS + CHASSIS_JOINTS
    body.position = [0.0] * len(body.name)
    body.velocity = [0.0] * len(body.name)
    if nan_grippers:
        body.position[body.name.index("Lgripper_Joint")] = math.nan
        body.position[body.name.index("Rgripper_Joint")] = math.nan
    odom = Odometry()
    odom.header.stamp = stamp
    odom.header.frame_id = "map"
    odom.child_frame_id = "base_link"
    odom.pose.pose.position.x = x
    odom.pose.pose.position.y = y
    odom.pose.pose.orientation.z = math.sin(yaw / 2.0)
    odom.pose.pose.orientation.w = math.cos(yaw / 2.0)
    fsm = FsmState()
    fsm.state_code = state_code
    fsm.state = state
    return body, odom, fsm


def make_ddr_trajectory(start_seconds):
    message = NavPolyTraj()
    message.header.stamp = to_time(start_seconds - 0.25)
    message.traj_start_time = to_time(start_seconds)
    message.tail_p.x = 0.25
    message.t_pts = [2.0]
    return message


def make_stop_trajectory(start_seconds):
    trajectory = JointTrajectory()
    trajectory.header.stamp = to_time(start_seconds - 0.25)
    trajectory.joint_names = [
        "base_x_joint", "base_y_joint", "base_yaw_joint", "Larm1_Joint"]
    count = 46
    for index in range(count):
        ratio = index / (count - 1)
        point = JointTrajectoryPoint()
        point.positions = [
            0.12 * ratio, 0.03 * ratio, 0.08 * ratio, 0.2 * ratio]
        point.velocities = [0.08, 0.02, 0.05, 0.13]
        point.accelerations = [0.0] * 4
        point.time_from_start = to_duration(start_seconds + index * 0.0333)
        trajectory.points.append(point)
    return trajectory


def make_wb_trajectory(start_seconds, *, origin_x=0.0, origin_y=0.0,
                       origin_yaw=0.0, include_grippers=False):
    trajectory = JointTrajectory()
    trajectory.header.stamp = to_time(start_seconds - 0.25)
    trajectory.joint_names = [
        "base_x_joint", "base_y_joint", "base_yaw_joint", "Larm1_Joint"]
    if include_grippers:
        trajectory.joint_names += ["Lgripper_Joint", "Rgripper_Joint"]
    for index in range(46):
        ratio = index / 45.0
        point = JointTrajectoryPoint()
        point.positions = [
            origin_x + 0.18 * ratio,
            origin_y - 0.06 * ratio,
            origin_yaw + 0.12 * ratio,
            0.25 * ratio,
        ]
        point.velocities = [0.12, -0.04, 0.08, 0.16]
        if include_grippers:
            point.positions = list(point.positions) + [
                0.02 * ratio, 0.015 * ratio]
            point.velocities = list(point.velocities) + [0.01, 0.01]
        point.accelerations = [0.0] * len(trajectory.joint_names)
        point.time_from_start = to_duration(start_seconds + index * 0.0333)
        trajectory.points.append(point)
    return trajectory


def make_model_x_trajectory(start_seconds):
    """Use a static WB hold so solver phase cannot obscure X-steer output."""
    trajectory = make_wb_trajectory(start_seconds)
    for point in trajectory.points:
        point.positions = [0.0] * len(trajectory.joint_names)
        point.velocities = [0.0] * len(trajectory.joint_names)
    return trajectory


def make_wb_direct_trajectory(start_seconds):
    """Arm-only WB plan carrying the legacy rm_ctrl direct chassis command."""
    trajectory = JointTrajectory()
    trajectory.header.stamp = to_time(start_seconds - 0.25)
    trajectory.joint_names = [
        "rm_ctrn_cmd_vel_x", "rm_ctrn_cmd_vel_y",
        "rm_ctrn_cmd_vel_yaw", "Larm1_Joint"]
    for index in range(46):
        ratio = index / 45.0
        point = JointTrajectoryPoint()
        point.positions = [0.0, 0.0, 0.0, 0.2 * ratio]
        point.velocities = [0.24, -0.06, 0.16, 0.13]
        point.accelerations = [0.0] * 4
        point.time_from_start = to_duration(start_seconds + index * 0.0333)
        trajectory.points.append(point)
    return trajectory


def make_ik_trajectory(seconds, *, include_nan=False, include_grippers=True):
    trajectory = JointTrajectory()
    trajectory.header.stamp = to_time(seconds)
    trajectory.joint_names = ["Larm1_Joint", "Rarm1_Joint"]
    positions = [0.24, -0.18]
    velocities = [0.05, -0.04]
    if include_grippers:
        trajectory.joint_names += ["Lgripper_Joint", "Rgripper_Joint"]
        positions += [0.025, 0.02]
        velocities += [0.0, 0.0]
    if include_nan:
        positions[1] = math.nan
    point = JointTrajectoryPoint()
    point.positions = positions
    point.velocities = velocities
    point.time_from_start = to_duration(0.02)
    trajectory.points.append(point)
    return trajectory


def make_viservo_robustness_trajectory(seconds, waist_velocity):
    trajectory = JointTrajectory()
    trajectory.header.stamp = to_time(seconds)
    trajectory.joint_names = [
        "Waist1_Joint", "Larm1_Joint", "Lgripper_Joint"]
    point = JointTrajectoryPoint()
    point.positions = [0.0, 0.0, 0.025]
    point.velocities = [waist_velocity, 0.6, 0.0]
    point.time_from_start = to_duration(0.02)
    trajectory.points.append(point)
    return trajectory


def make_twist(linear_x, linear_y, angular_z):
    message = Twist()
    message.linear.x = linear_x
    message.linear.y = linear_y
    message.angular.z = angular_z
    return message


def build_scenario(scenario):
    topics = [
        (1, "/body_state", "sensor_msgs/msg/JointState"),
        (2, "/LIO/odom_vehicle", "nav_msgs/msg/Odometry"),
        (3, "/fsm_state", "morphi_msgs/msg/FsmState"),
    ]
    if scenario == "ddr":
        topics.append((4, "/planner/traj_poly", "morphi_msgs/msg/NavPolyTraj"))
        state_code = FsmState.STATE_NAVIGATION
    elif scenario in ("stop", "model_x", "wb_relative", "wb_relative_no_odom",
                      "wb_direct", "gripper_nan"):
        topics.extend([
            (4, "/mpc_trajectory", "trajectory_msgs/msg/JointTrajectory"),
        ])
        if scenario == "stop":
            topics.append((5, "/controller_stop_request", "std_msgs/msg/Int8"))
        state_code = (FsmState.STATE_MODEL if scenario == "model_x"
                      else FsmState.STATE_MOTION)
    elif scenario in ("viservo", "viservo_robustness"):
        topics.extend([
            (4, "/manual_ik_cmd", "trajectory_msgs/msg/JointTrajectory"),
            (5, "/manual_cmd_vel", "geometry_msgs/msg/Twist"),
        ])
        state_code = FsmState.STATE_TELEOP
    elif scenario == "force":
        topics.extend([
            (4, "/auto/ik_joint_trajectory/cmd",
             "trajectory_msgs/msg/JointTrajectory"),
            (5, "/auto/cmd_vel_viservo", "geometry_msgs/msg/Twist"),
        ])
        state_code = FsmState.STATE_TRACK_EXEC
    else:
        raise ValueError(f"unsupported scenario: {scenario}")
    records = []
    for tick in range(601):
        seconds = tick * 0.01
        timestamp = tick * 10_000_000
        current_state_code = state_code
        if scenario in ("viservo", "force") and 360 <= tick < 420:
            current_state_code = FsmState.STATE_NO_CONTROL
        if scenario == "viservo_robustness" and 200 <= tick < 205:
            current_state_code = FsmState.STATE_NO_CONTROL
        if scenario == "model_x" and 360 <= tick < 420:
            # Keep the WB chain valid while disabling only the MODEL X override.
            # This exposes the underlying 4WIS command, then exercises re-entry.
            current_state_code = FsmState.STATE_MOTION
        if scenario == "wb_relative" and tick >= 280:
            x, y, yaw = (1.5, -0.4, 0.7)
        elif scenario in ("wb_relative", "wb_relative_no_odom"):
            x, y, yaw = (1.2, -0.7, 0.4)
        else:
            x, y, yaw = (0.0, 0.0, 0.0)
        body, odom, fsm = feedback_messages(
            seconds, current_state_code, scenario, x=x, y=y, yaw=yaw,
            nan_grippers=scenario in ("gripper_nan", "viservo_robustness"))
        records.append((timestamp, 1, bytes(serialize_message(body))))
        if scenario != "wb_relative_no_odom" or tick >= 111:
            records.append((timestamp, 2, bytes(serialize_message(odom))))
        records.append((timestamp, 3, bytes(serialize_message(fsm))))
        if tick == 100:
            if scenario == "ddr":
                message = make_ddr_trajectory(1.25)
                records.append((timestamp, 4, bytes(serialize_message(message))))
            elif scenario == "stop":
                message = make_stop_trajectory(1.25)
                records.append((timestamp, 4, bytes(serialize_message(message))))
            elif scenario in ("model_x", "wb_relative", "wb_relative_no_odom",
                              "wb_direct", "gripper_nan"):
                message = (make_model_x_trajectory(1.25) if scenario == "model_x"
                           else make_wb_direct_trajectory(1.25) if scenario == "wb_direct"
                           else make_wb_trajectory(
                               1.25,
                               origin_x=x if scenario in ("wb_relative", "wb_relative_no_odom") else 0.0,
                               origin_y=y if scenario in ("wb_relative", "wb_relative_no_odom") else 0.0,
                               origin_yaw=yaw if scenario in ("wb_relative", "wb_relative_no_odom") else 0.0,
                               include_grippers=scenario == "gripper_nan"))
                records.append((timestamp, 4, bytes(serialize_message(message))))
            elif scenario == "viservo_robustness":
                message = make_viservo_robustness_trajectory(seconds, 0.0)
                records.append((timestamp, 4, bytes(serialize_message(message))))
                records.append((timestamp, 5, bytes(serialize_message(
                    make_twist(0.0, 0.0, 0.0)))))
            else:
                message = make_ik_trajectory(
                    seconds, include_nan=scenario == "viservo")
                records.append((timestamp, 4, bytes(serialize_message(message))))
                records.append((timestamp, 5, bytes(serialize_message(
                    make_twist(0.22, -0.04, 0.18)))))
        if scenario == "stop" and tick == 300:
            request = Int8(data=1)
            records.append((timestamp, 5, bytes(serialize_message(request))))
        if scenario == "wb_relative" and tick == 300:
            records.append((timestamp, 4, bytes(serialize_message(
                make_wb_trajectory(3.25, origin_x=x, origin_y=y, origin_yaw=yaw)))))
        if scenario in ("viservo", "force") and tick == 260:
            records.append((timestamp, 5, bytes(serialize_message(
                make_twist(-0.12, 0.03, -0.16)))))
        if scenario in ("viservo", "force") and tick == 440:
            records.append((timestamp, 4, bytes(serialize_message(
                make_ik_trajectory(seconds, include_grippers=True)))))
            records.append((timestamp, 5, bytes(serialize_message(
                make_twist(0.08, 0.02, 0.0)))))
        if scenario == "viservo_robustness" and tick == 110:
            records.append((timestamp, 4, bytes(serialize_message(
                make_viservo_robustness_trajectory(seconds, 0.1)))))
        if scenario == "viservo_robustness" and tick == 205:
            records.append((timestamp, 4, bytes(serialize_message(
                make_viservo_robustness_trajectory(seconds, -0.1)))))
    return topics, records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--scenario", choices=(
        "ddr", "stop", "viservo", "model_x", "wb_relative",
        "wb_relative_no_odom", "wb_direct",
        "gripper_nan", "viservo_robustness", "force"), required=True)
    parser.add_argument("--params-file", type=Path)
    args = parser.parse_args()
    topics, records = build_scenario(args.scenario)
    output = args.output_dir / f"{args.scenario}.mpcbin"
    write_archive(output, topics, records, args.scenario, args.params_file)
    print(json.dumps({
        "archive": str(output),
        "sha256": sha256_file(output),
        "records": len(records),
        "topics": [topic[1] for topic in topics],
    }, indent=2))


if __name__ == "__main__":
    main()
