#!/usr/bin/env python3
"""Check selected normal/auto head settings through production node processes.

Both fixtures share the existing 20-second startup delay. Temporary YAML, a
process-local ROS domain and synthetic 17-joint feedback avoid robot access.
The test asserts input/publication routing, not IK accuracy or physical vision.
"""

import argparse
import math
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import time
import unittest

import rclpy
from geometry_msgs.msg import Pose, PoseArray
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory
import yaml

from reset_to_home_test import NAMES


ARGS = None


def stamp_key(message):
    """Return the exact wire timestamp without rewriting the source time."""
    return message.header.stamp.sec, message.header.stamp.nanosec


class HeadFollowHandIntegrationTest(unittest.TestCase):
    """Exercise main.cpp wiring rather than configuring a wrapper by hand."""

    def setUp(self):
        os.environ["ROS_DOMAIN_ID"] = str(120 + os.getpid() % 80)
        os.environ["ROS_AUTOMATIC_DISCOVERY_RANGE"] = "LOCALHOST"
        os.environ["ROS_LOCALHOST_ONLY"] = "1"
        rclpy.init()
        self.node = rclpy.create_node("head_follow_production_probe")
        self.temp = tempfile.TemporaryDirectory(prefix="ik_head_follow_")
        self.fixtures = []
        self.last_feedback = 0.0

    def tearDown(self):
        for fixture in self.fixtures:
            if fixture["process"].poll() is None:
                fixture["process"].send_signal(signal.SIGINT)
        for fixture in self.fixtures:
            try:
                fixture["process"].wait(timeout=5)
            except subprocess.TimeoutExpired:
                fixture["process"].kill()
                fixture["process"].wait()
            fixture["log"].close()
        self.node.destroy_node()
        rclpy.shutdown()
        self.temp.cleanup()

    def launch(self, model, automatic):
        """Give selected and unselected sections opposite follow switches."""
        index = len(self.fixtures)
        prefix = f"/head_follow_{os.getpid()}/case_{index}"
        directory = Path(self.temp.name) / str(index)
        directory.mkdir()
        config = yaml.safe_load((Path(ARGS.source) / "config" / model /
                                 "analytic_ik_service_node.yaml").read_text())
        selected = "auto_general_config" if automatic else "general_config"
        # The auto production reset arms are zero when its reset action is
        # disabled. Use the legal normal home only as synthetic feedback; bend
        # hotel J4 to avoid a degenerate/reach-clamped seed at full extension.
        home = config["general_config"]
        arms = list(home["reset_home_left_qpos"]) + list(home["reset_home_right_qpos"])
        if model.startswith("MZ2501"):
            arms[3] = arms[10] = -0.85
        for section in ("general_config", "auto_general_config"):
            general = config[section]
            general.update(
                node_name=f"head_follow_fixture_{index}_{section}",
                enable_head_follow_hand=(section == selected),
                enable_head_compensation=False, enable_model_input=False,
                initial_from_body_state=True,
                initial_at_qpos=False, initial_from_rosbag=False,
                waist_control_mode="hold", target_pose_arms_in_arm_base_link=False,
                reset_action_name="", reset_home_left_qpos=arms[:7],
                reset_home_right_qpos=arms[7:], target_pose_resync_timeout_sec=0.3,
                body_state_topic=prefix + "/body", target_pose_topic=prefix + "/pose",
                target_pose_topics=[prefix + "/pose"],
                target_gripper_topic=prefix + "/gripper",
                target_gripper_topics=[prefix + "/gripper"],
                ik_joint_cmd_topic=prefix + "/cmd",
                ik_joint_trajectory_cmd_topic=prefix + "/trajectory",
                ik_result_topic=prefix + "/result")
        config.pop("head_compensation", None)
        # Independent side targets deliberately differ from either midpoint;
        # nonzero base also detects an accidental second addition of the base.
        config["head_control"] = dict(
            pitch_base_position=0.0, yaw_base_position=0.1,
            joint_lower_bound=[-0.3, -0.4], joint_upper_bound=[0.3, 0.6])
        config["head_follow_hand"] = dict(
            center_y_range=[-0.15, 0.15],
            negative_y_yaw_position=-0.22, positive_y_yaw_position=0.48,
            switch_y_hysteresis=0.03, switch_confirm_sec=0.20,
            zone_y_hysteresis=0.03, zone_confirm_sec=0.20,
            # Slew boundaries have deterministic C++ unit coverage; a generous
            # speed keeps this production-routing test independent of jitter.
            yaw_max_velocity=1000.0)
        general = config[selected]
        feedback = list(general["reset_home_waist_qpos"]) + arms
        self.assertEqual(len(feedback), 17, "Head control must not require head feedback")
        (directory / "analytic_ik_service_node.yaml").write_text(
            yaml.safe_dump(config, sort_keys=False), newline="\n")
        fixture = dict(
            commands=[], trajectories={}, feedback=feedback,
            trajectory_offset_ns=(20000000 if config.get("analytic_ik", {}).get("implementation") == "express"
                                  and general.get("robot_model") != "MZ2603_V1.1" else 0),
            body=self.node.create_publisher(JointState, prefix + "/body", 10),
            pose=self.node.create_publisher(PoseArray, prefix + "/pose", 10),
            gripper=self.node.create_publisher(JointState, prefix + "/gripper", 10))
        fixture["command_sub"] = self.node.create_subscription(
            JointState, prefix + "/cmd",
            lambda message: fixture["commands"].append(message), 100)
        fixture["trajectory_sub"] = self.node.create_subscription(
            JointTrajectory, prefix + "/trajectory",
            lambda message: fixture["trajectories"].__setitem__(stamp_key(message), message),
            100)
        fixture["log"] = (directory / "process.log").open("w")
        executable = ARGS.auto_executable if automatic else ARGS.executable
        fixture["process"] = subprocess.Popen(
            [executable, "--cfg-dir", str(directory)],
            stdout=fixture["log"], stderr=subprocess.STDOUT)
        self.fixtures.append(fixture)
        return fixture

    def pump(self, duration):
        """Keep complete feedback fresh while draining both output formats."""
        deadline = time.monotonic() + duration
        while time.monotonic() < deadline:
            now = time.monotonic()
            if now - self.last_feedback >= 0.025:
                for fixture in self.fixtures:
                    fixture["body"].publish(JointState(
                        name=NAMES, position=[float(q) for q in fixture["feedback"]]))
                self.last_feedback = now
            rclpy.spin_once(self.node, timeout_sec=0.005)
            for fixture in self.fixtures:
                self.assertIsNone(fixture["process"].poll(), "Production head node exited")

    def send_pose(self, fixture, side, y):
        """Only one original operator hand is valid; waist contents are unused in hold."""
        poses = [Pose(), Pose(), Pose()]
        for pose in poses:
            pose.position.x = float("nan")
            pose.orientation.w = 1.0
        if side is not None:
            poses[side].position.x = 0.2
            poses[side].position.y = y
            poses[side].position.z = 0.6
        message = PoseArray(poses=poses)
        # 两个输出透传输入时间戳；每帧用独立 stamp 才能按键核对同帧数据。
        # 显式零值和重复 stamp 的透传契约由 wrapper 回归单独验证。
        message.header.stamp = self.node.get_clock().now().to_msg()
        fixture["pose"].publish(message)

    def assert_pair(self, fixture, command, pose_driven=True):
        """The first 19 slots and appended head slots must match on both topics."""
        sec, ns = stamp_key(command)
        expected_stamp = divmod(sec * 1000000000 + ns +
                                (fixture["trajectory_offset_ns"] if pose_driven else 0), 1000000000)
        deadline = time.monotonic() + 2.0
        while expected_stamp not in fixture["trajectories"] and time.monotonic() < deadline:
            self.pump(0.01)
        self.assertIn(expected_stamp, fixture["trajectories"])
        trajectory = fixture["trajectories"][expected_stamp]
        self.assertEqual(list(command.name[-2:]), ["Head1_Joint", "Head2_Joint"])
        self.assertEqual(len(command.name), 21)
        self.assertEqual(list(trajectory.joint_names), list(command.name))
        self.assertEqual(len(trajectory.points), 1)
        point = trajectory.points[0]
        self.assertEqual((point.time_from_start.sec, point.time_from_start.nanosec), expected_stamp)
        for left, right in ((command.position, point.positions),
                            (command.velocity, point.velocities),
                            (command.effort, point.effort)):
            self.assertEqual(len(left), 21)
            self.assertEqual(len(right), 21)
            for actual, expected in zip(left, right):
                if math.isnan(expected):
                    self.assertTrue(math.isnan(actual))
                else:
                    self.assertAlmostEqual(actual, expected, places=7)

    def track(self, side, y, expected):
        """Send genuinely new frames at 20 Hz until both selected nodes converge."""
        baselines = [len(fixture["commands"]) for fixture in self.fixtures]
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            for fixture in self.fixtures:
                self.send_pose(fixture, side, y)
            self.pump(0.05)
            if all(len(fixture["commands"]) > count and
                   len(fixture["commands"][-1].position) == 21 and
                   abs(fixture["commands"][-1].position[20] - expected) < 1e-5
                   for fixture, count in zip(self.fixtures, baselines)):
                break
        for fixture, count in zip(self.fixtures, baselines):
            self.assertGreater(len(fixture["commands"]), count, "Fresh pose produced no command")
            command = fixture["commands"][-1]
            self.assertEqual(len(command.position), 21)
            self.assertAlmostEqual(command.position[19], 0.0, places=5)
            self.assertAlmostEqual(command.position[20], expected, places=5)
            self.assert_pair(fixture, command)

    def assert_zone_holds(self, positions, expected):
        """Boundary chatter and brief larger crossings must not change regions.

        Keep one valid hand throughout so dominant-hand switching cannot mask
        a missing zone hysteresis or confirmation path in production wiring.
        """
        baselines = [len(fixture["commands"]) for fixture in self.fixtures]
        for index in range(16):
            for fixture in self.fixtures:
                self.send_pose(fixture, 0, positions[index % len(positions)])
            self.pump(0.05)
        for fixture, count in zip(self.fixtures, baselines):
            commands = fixture["commands"][count:]
            self.assertGreater(len(commands), 0, "Zone chatter produced no fresh command")
            for command in commands:
                self.assertEqual(len(command.position), 21)
                self.assertAlmostEqual(command.position[20], expected, places=5,
                                       msg="Boundary chatter changed a confirmed yaw region")
                self.assert_pair(fixture, command)

    def test_normal_and_auto_selected_switch_and_event_contract(self):
        """Prove selected flags, original pose interest and event-only head output."""
        self.launch("MZ2603_V1.0", False)
        self.launch("MZ2501_V1.0", True)
        self.pump(21.0)
        for fixture in self.fixtures:
            self.assertGreater(fixture["pose"].get_subscription_count(), 0)
        self.assert_zone_holds([0.14, 0.16, 0.19, 0.14], 0.10)
        self.track(0, 0.20, 0.48)
        self.assert_zone_holds([0.14, 0.16, 0.11, 0.16], 0.48)
        self.track(0, 0.40, 0.48)
        self.track(0, -0.40, -0.22)
        self.track(0, -0.20, -0.22)
        self.track(0, 0.0, 0.10)
        self.track(0, 0.20, 0.48)
        # Losing the hand selects the other hand immediately; its new yaw zone
        # still needs independent continuous confirmation before moving.
        self.track(1, -0.20, -0.22)
        self.track(None, 0.0, -0.22)
        self.pump(0.15)
        counts = [len(fixture["commands"]) for fixture in self.fixtures]
        self.pump(0.35)
        self.assertEqual([len(fixture["commands"]) for fixture in self.fixtures], counts,
                         "No new target must not repeat head/body commands")
        for fixture in self.fixtures:
            fixture["gripper"].publish(JointState(
                name=["Lgripper_Joint", "Rgripper_Joint"], position=[0.27, 0.73]))
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and any(
                len(fixture["commands"]) == count
                for fixture, count in zip(self.fixtures, counts)):
            self.pump(0.01)
        for fixture, count in zip(self.fixtures, counts):
            self.assertEqual(len(fixture["commands"]), count + 1)
            command = fixture["commands"][-1]
            self.assertTrue(all(math.isnan(value) for value in command.position[:17]))
            self.assertTrue(all(math.isnan(value) for value in command.position[19:21]))
            self.assertAlmostEqual(command.position[17], 0.27, places=5)
            self.assertAlmostEqual(command.position[18], 0.73, places=5)
            self.assert_pair(fixture, command, pose_driven=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--executable", required=True)
    parser.add_argument("--auto-executable", required=True)
    ARGS, remaining = parser.parse_known_args()
    unittest.main(argv=[__file__] + remaining)
