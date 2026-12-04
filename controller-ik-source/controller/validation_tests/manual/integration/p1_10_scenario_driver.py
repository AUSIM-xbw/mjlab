#!/usr/bin/env python3
"""Deterministic ROS2 input driver for P1-10 full-node differential tests."""

import argparse
import math
import time

import rclpy
from geometry_msgs.msg import Twist
from morphi_msgs.msg import FsmState, NavPolyTraj
from nav_msgs.msg import Odometry
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Int8
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint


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


def set_duration(msg, seconds):
    whole = math.floor(seconds)
    msg.sec = int(whole)
    msg.nanosec = int(round((seconds - whole) * 1e9))
    if msg.nanosec >= 1_000_000_000:
        msg.sec += 1
        msg.nanosec -= 1_000_000_000


class ScenarioDriver(Node):
    def __init__(self, scenario):
        super().__init__("p1_10_scenario_driver")
        self.scenario = scenario
        self.started = time.monotonic()
        self.trajectory_publish_count = 0
        self.stop_sent = False

        self.body_pub = self.create_publisher(JointState, "/body_state", 10)
        self.odom_pub = self.create_publisher(Odometry, "/LIO/odom_vehicle", 10)
        self.fsm_pub = self.create_publisher(FsmState, "/fsm_state", 10)
        self.wb_pub = self.create_publisher(JointTrajectory, "/mpc_trajectory", 10)
        self.ddr_pub = self.create_publisher(NavPolyTraj, "/planner/traj_poly", 10)
        self.viservo_ik_pub = self.create_publisher(
            JointTrajectory, "ik_joint_trajectory_cmd", 10)
        self.viservo_vel_pub = self.create_publisher(Twist, "cmd_vel_viservo", 10)
        self.stop_pub = self.create_publisher(Int8, "/controller_stop_request", 10)

        self.create_timer(0.01, self.publish_feedback)
        self.create_timer(0.05, self.publish_scenario)

    def elapsed(self):
        return time.monotonic() - self.started

    def publish_feedback(self):
        body = JointState()
        body.header.stamp = self.get_clock().now().to_msg()
        body.name = BODY_JOINTS + CHASSIS_JOINTS
        body.position = [0.0] * len(body.name)
        body.velocity = [0.0] * len(body.name)
        self.body_pub.publish(body)

        odom = Odometry()
        odom.header.stamp = body.header.stamp
        odom.header.frame_id = "map"
        odom.child_frame_id = "base_link"
        odom.pose.pose.orientation.w = 1.0
        self.odom_pub.publish(odom)

        fsm = FsmState()
        if self.scenario == "viservo":
            fsm.state_code = FsmState.STATE_TELEOP
        elif self.scenario == "ddr":
            fsm.state_code = FsmState.STATE_NAVIGATION
        else:
            fsm.state_code = FsmState.STATE_MOTION
        fsm.state = self.scenario
        self.fsm_pub.publish(fsm)

    def make_wb_trajectory(self, with_base, invalid=False):
        trajectory = JointTrajectory()
        trajectory.header.stamp = self.get_clock().now().to_msg()
        trajectory.joint_names = (
            ["base_x_joint", "base_y_joint", "base_yaw_joint"] if with_base else []
        ) + ["Larm1_Joint"]
        start = self.get_clock().now().nanoseconds * 1e-9 + 0.25
        count = 46
        for k in range(count):
            ratio = k / (count - 1)
            point = JointTrajectoryPoint()
            if with_base:
                point.positions = [0.12 * ratio, 0.03 * ratio, 0.08 * ratio,
                                   0.2 * ratio]
                point.velocities = [0.08, 0.02, 0.05, 0.13]
            else:
                point.positions = [0.2 * ratio]
                point.velocities = [0.13]
            if invalid:
                point.positions[-1] = float("nan")
            point.accelerations = [0.0] * len(point.positions)
            set_duration(point.time_from_start, start + k * 0.0333)
            trajectory.points.append(point)
        return trajectory

    def make_ddr_trajectory(self):
        msg = NavPolyTraj()
        msg.header.stamp = self.get_clock().now().to_msg()
        start_ns = self.get_clock().now().nanoseconds + 250_000_000
        msg.traj_start_time.sec = int(start_ns // 1_000_000_000)
        msg.traj_start_time.nanosec = int(start_ns % 1_000_000_000)
        msg.init_p.x = 0.0
        msg.init_p.y = 0.0
        msg.init_v.x = 0.0
        msg.init_v.y = 0.0
        msg.init_a.x = 0.0
        msg.init_a.y = 0.0
        msg.tail_p.x = 0.25
        msg.tail_p.y = 0.0
        msg.tail_v.x = 0.0
        msg.tail_v.y = 0.0
        msg.tail_a.x = 0.0
        msg.tail_a.y = 0.0
        msg.t_pts = [2.0]
        msg.start_position.x = 0.0
        msg.start_position.y = 0.0
        msg.start_position.z = 0.0
        return msg

    def publish_viservo(self):
        trajectory = JointTrajectory()
        trajectory.joint_names = ["Larm1_Joint"]
        point = JointTrajectoryPoint()
        point.positions = [0.2]
        point.velocities = [0.0]
        trajectory.points = [point]
        self.viservo_ik_pub.publish(trajectory)

        velocity = Twist()
        velocity.linear.x = 0.1
        velocity.angular.z = 0.05
        self.viservo_vel_pub.publish(velocity)

    def publish_scenario(self):
        elapsed = self.elapsed()
        if elapsed < 1.0:
            return
        if self.scenario == "viservo":
            self.publish_viservo()
            return
        if self.scenario in ("wb_full", "wb_arm", "wb_hold", "stop", "invalid"):
            if self.trajectory_publish_count < 3 and elapsed < 1.5:
                self.wb_pub.publish(self.make_wb_trajectory(
                    with_base=self.scenario in ("wb_full", "wb_hold", "stop"),
                    invalid=self.scenario == "invalid"))
                self.trajectory_publish_count += 1
            if self.scenario == "stop" and elapsed > 3.0 and not self.stop_sent:
                request = Int8()
                request.data = 1
                self.stop_pub.publish(request)
                self.stop_sent = True
            return
        if self.scenario == "ddr" and self.trajectory_publish_count < 3 and elapsed < 1.5:
            self.ddr_pub.publish(self.make_ddr_trajectory())
            self.trajectory_publish_count += 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", required=True, choices=[
        "wb_full", "wb_arm", "wb_hold", "ddr", "viservo", "stop", "invalid"])
    parser.add_argument("--duration", type=float, default=6.0)
    args = parser.parse_args()

    rclpy.init()
    node = ScenarioDriver(args.scenario)
    deadline = time.monotonic() + args.duration
    try:
        while rclpy.ok() and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.05)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
