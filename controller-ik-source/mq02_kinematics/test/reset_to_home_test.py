#!/usr/bin/env python3
"""Exercise the real reset action with synthetic feedback, without robot access.

Each process uses a private ROS domain and temporary configuration. The feedback
is deliberately independent of published commands so a blocked controller can be
reproduced; echoing commands would hide the original premature-success defect.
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
from rclpy.action import ActionClient
from sensor_msgs.msg import JointState
from geometry_msgs.msg import Pose, PoseArray
from morphi_msgs.action import ResetToHome
import yaml


ARGS = None
NAMES = ([f"Waist{i}_Joint" for i in range(1, 4)]
         + [f"Larm{i}_Joint" for i in range(1, 8)]
         + [f"Rarm{i}_Joint" for i in range(1, 8)])


class ResetIntegrationTest(unittest.TestCase):
    """Run actions against an isolated production node and inspect wire values."""

    @classmethod
    def setUpClass(cls):
        """Load ROS only in a process-local domain; no installed YAML is edited."""
        os.environ["ROS_DOMAIN_ID"] = str(120 + os.getpid() % 80)
        os.environ["ROS_AUTOMATIC_DISCOVERY_RANGE"] = "LOCALHOST"
        rclpy.init()

    @classmethod
    def tearDownClass(cls):
        rclpy.shutdown()

    def setUp(self):
        self.node = rclpy.create_node("reset_integration_probe")
        self.body_pub = self.node.create_publisher(JointState, "/reset_test/body", 10)
        self.pose_pub = self.node.create_publisher(PoseArray, "/reset_test/pose", 10)
        self.gripper_pub = self.node.create_publisher(JointState, "/reset_test/gripper", 10)
        self.commands = []
        self.sub = self.node.create_subscription(
            JointState, "/reset_test/cmd",
            lambda msg: self.commands.append((time.monotonic(), list(msg.position))), 100)
        self.client = ActionClient(self.node, ResetToHome, "/reset_test/action")
        self.temp = tempfile.TemporaryDirectory(prefix="ik_reset_test_")
        self.process = None
        self.process_log = Path(self.temp.name) / "node.log"
        self.feedback = None
        self.last_publish = 0.0

    def tearDown(self):
        if self.process is not None:
            self.process.send_signal(signal.SIGINT)
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.client.destroy()
        self.node.destroy_node()
        self.temp.cleanup()

    def launch(self, model="MZ2501_V1.0", straight_home=False):
        """Start a node using real model geometry and isolated reset homes.

        Hotel's nonzero Waist3 catches publish-boundary sign regressions; the
        logistics fixture instead uses zero waist and a distinct right-arm
        shape for the theta-continuity test. Repository YAML is not modified.
        """
        source = Path(ARGS.source) / ("test/fixtures/hotel" if model.startswith("MZ2603") else "config") / model / "analytic_ik_service_node.yaml"
        config = yaml.safe_load(source.read_text())
        general = config["general_config"]
        general.update(initial_from_body_state=True, initial_at_qpos=False,
                       initial_from_rosbag=False, body_state_topic="/reset_test/body",
                       ik_joint_cmd_topic="/reset_test/cmd",
                       ik_joint_trajectory_cmd_topic="/reset_test/trajectory",
                       ik_result_topic="/reset_test/result",
                       target_pose_topic="/reset_test/pose",
                       target_pose_topics=["/reset_test/pose"],
                       target_gripper_topic="/reset_test/gripper",
                       target_gripper_topics=["/reset_test/gripper"],
                       reset_action_name="/reset_test/action")
        pitch_home = -0.03 if model.startswith("MZ2501") else 0.03
        general["reset_home_waist_qpos"] = [0.16, pitch_home, -0.04]
        if model == "MZ2603_V1.0":
            # 物流回归使用零腰位，使独立 URDF 夹具的右手目标可直接作为 body 系输入。
            general["reset_home_waist_qpos"] = [0.0, 0.0, 0.0]
            # 来自 reset_little_jump_032_09222258 的复位前右臂反馈；其 theta
            # 约 1.94 rad，与节点启动默认的 pi-0.02 seed 相隔超过采样窗口。
            general["reset_home_right_qpos"] = [
                0.49916077, -0.80853748, -1.15262890, 0.61856174,
                1.96555233, -0.33054829, -0.74635696]
        if straight_home:
            general.update(reset_home_left_qpos=[0.0] * 7,
                           reset_home_right_qpos=[0.0] * 7,
                           waist_control_mode="operator_passive",
                           waist1_enabled=True, waist2_enabled=True,
                           waist3_enabled=False)
            # Zero must be legal independently of the user's local YAML edits.
            config["left_arm"]["joint_upper_bound"][3] = 7.0
        self.home = (general["reset_home_waist_qpos"]
                     + general["reset_home_left_qpos"]
                     + general["reset_home_right_qpos"])
        self.start = self.home.copy()
        self.start[6] -= 0.2
        self.start[2] += 0.06
        if straight_home:
            self.start = self.home.copy()
        self.feedback = self.start.copy()
        cfg_path = Path(self.temp.name) / "analytic_ik_service_node.yaml"
        cfg_path.write_text(yaml.safe_dump(config, sort_keys=False))
        with self.process_log.open("w") as output:
            self.process = subprocess.Popen(
                [ARGS.executable, "--cfg-dir", self.temp.name],
                stdout=output, stderr=subprocess.STDOUT)
        deadline = time.monotonic() + 10
        while not self.client.wait_for_server(timeout_sec=0.1):
            self.assert_process_running()
            self.assertLess(time.monotonic(), deadline,
                            "action server unavailable: " + self.process_log.read_text()[-4000:])
        self.pump(20.5)

    def assert_process_running(self):
        exit_code = self.process.poll()
        self.assertIsNone(exit_code,
                          f"IK node exited with {exit_code}: "
                          + self.process_log.read_text()[-4000:])

    def pump(self, duration):
        """Spin both action and command callbacks while publishing independent feedback."""
        deadline = time.monotonic() + duration
        while time.monotonic() < deadline:
            now = time.monotonic()
            if self.feedback is not None and now - self.last_publish >= 0.025:
                message = JointState()
                message.name = NAMES
                message.position = [float(value) for value in self.feedback]
                self.body_pub.publish(message)
                self.last_publish = now
            rclpy.spin_once(self.node, timeout_sec=0.005)
            self.assert_process_running()

    def start_goal(self, timeout=0.9, duration=0.2, phase2=0.0):
        goal = ResetToHome.Goal()
        goal.phase1_duration_sec = duration
        goal.phase2_duration_sec = phase2
        goal.timeout_sec = timeout
        future = self.client.send_goal_async(goal)
        deadline = time.monotonic() + 3
        while not future.done() and time.monotonic() < deadline:
            self.pump(0.01)
        self.assertTrue(future.done(), "goal acceptance timed out")
        handle = future.result()
        self.assertTrue(handle.accepted)
        return handle, handle.get_result_async()

    def result(self, future, timeout=2):
        deadline = time.monotonic() + timeout
        while not future.done() and time.monotonic() < deadline:
            self.pump(0.01)
        self.assertTrue(future.done(), "action result timed out")
        return future.result()

    def check_blocked_feedback_times_out(self):
        """Regression: finishing interpolation must not report physical arrival."""
        command_start = len(self.commands)
        _, future = self.start_goal()
        self.pump(0.4)
        self.assertFalse(future.done(), "reset reported success with 0.2 rad feedback error")
        self.assertAlmostEqual(self.commands[command_start][1][2], self.start[2], delta=0.01,
                               msg="first waist command jumped due to sign compensation")
        result = self.result(future)
        self.assertFalse(result.result.success)
        self.assertEqual(result.status, 6)  # ROS action STATUS_ABORTED.
        self.assertAlmostEqual(result.result.max_joint_error, 0.2, places=5)
        self.assertTrue(math.isnan(result.result.left_pose_error))
        self.assertTrue(math.isnan(result.result.right_pose_error))
        home_commands = [q for _, q in self.commands
                         if all(abs(a - b) < 1e-5 for a, b in zip(q, self.home))]
        self.assertGreater(len(home_commands), 10, "home must be held after interpolation")

    def check_stale_and_invalid_feedback(self):
        """One at-home sample, or invalid later samples, cannot establish arrival."""
        self.feedback = self.start.copy()
        self.pump(0.1)
        _, future = self.start_goal(timeout=0.8)
        self.pump(0.3)
        self.feedback = None
        sample = JointState(name=NAMES, position=[float(x) for x in self.home])
        self.body_pub.publish(sample)
        self.pump(0.2)
        self.assertFalse(future.done(), "one feedback sample counted repeatedly")
        sample.position[6] = float("inf")
        self.body_pub.publish(sample)
        result = self.result(future)
        self.assertFalse(result.result.success)

    def check_success_and_pending_events(self):
        """Verify real feedback convergence and independent pose/gripper event handling."""
        self.feedback = self.start.copy()
        self.pump(0.1)
        _, future = self.start_goal(timeout=1.5, duration=0.15, phase2=0.15)
        self.pump(0.2)
        self.assertFalse(future.done(), "explicit phase durations must be added")
        self.assertGreater(abs(self.commands[-1][1][6] - self.home[6]), 0.02,
                           "phase2 duration was ignored during interpolation")
        self.pump(0.2)
        pose = PoseArray()
        invalid = Pose()
        invalid.position.x = float("nan")
        waist = Pose()
        waist.position.z = 0.22
        waist.orientation.w = 1.0
        pose.poses = [invalid, invalid, waist]
        # Keep sending through the reset hold phase. The independent receiver
        # must discard these targets rather than leave a final pending snapshot.
        for _ in range(5):
            self.pose_pub.publish(pose)
            self.pump(0.02)
        self.gripper_pub.publish(JointState(
            name=["Lgripper_Joint", "Rgripper_Joint"], position=[0.23, 0.37]))
        self.pump(0.08)
        self.feedback = self.home.copy()
        result = self.result(future)
        self.assertTrue(result.result.success, result.result.message)
        self.assertEqual(result.status, 4)  # ROS action STATUS_SUCCEEDED.
        self.assertLess(result.result.max_joint_error, 1e-5)
        self.assertTrue(math.isnan(result.result.left_pose_error))
        end = len(self.commands)
        self.pump(0.15)
        after = self.commands[end:]
        self.assertFalse(any(any(math.isfinite(v) for v in q[:17]) for _, q in after),
                         "pending pose replayed after reset completion")
        self.assertTrue(any(abs(q[17] - 0.23) < 1e-5 and abs(q[18] - 0.37) < 1e-5
                            for _, q in self.commands), "pending gripper event was lost")

    def check_stable_counter_resets(self):
        """Short good runs separated by a bad sample must not accumulate success."""
        self.feedback = self.start.copy()
        self.pump(0.1)
        _, future = self.start_goal(timeout=1.5)
        self.pump(0.3)
        self.feedback = None
        for values in [self.home, self.home, self.start, self.home, self.home]:
            self.body_pub.publish(JointState(name=NAMES, position=[float(x) for x in values]))
            self.pump(0.045)
        self.assertFalse(future.done(), "nonconsecutive at-home samples accumulated")
        self.feedback = self.home.copy()
        self.assertTrue(self.result(future).result.success)

    def check_waist_units(self, model):
        """The same 0.005 offset fails lift meters but passes rotation radians."""
        self.feedback = self.home.copy()
        self.feedback[0] += 0.005
        self.pump(0.1)
        _, future = self.start_goal(timeout=0.65)
        result = self.result(future)
        self.assertEqual(result.result.success, model.startswith("MZ2603"))
        expected = 0.005 if model.startswith("MZ2603") else 0.0
        self.assertAlmostEqual(result.result.max_joint_error, expected, places=5)

    def check_cancel(self):
        """Cancellation is honored during interpolation and while holding home."""
        for delay in [0.05, 0.3]:
            self.feedback = self.start.copy()
            self.pump(0.1)
            handle, future = self.start_goal(timeout=1.0)
            self.pump(delay)
            canceled = handle.cancel_goal_async()
            result = self.result(future)
            self.assertTrue(canceled.done())
            self.assertEqual(result.status, 5)  # ROS action STATUS_CANCELED.
            self.assertFalse(result.result.success)

    def check_default_timing(self):
        """Zero goal overrides must use 2.7s interpolation and 4s total timeout."""
        self.feedback = self.start.copy()
        self.pump(0.1)
        started = time.monotonic()
        _, future = self.start_goal(timeout=0.0, duration=0.0)
        self.pump(2.8)
        self.assertFalse(future.done(), "default reset ended before its hold phase")
        self.assertTrue(all(abs(a - b) < 1e-5
                            for a, b in zip(self.commands[-1][1], self.home)),
                        "default interpolation did not reach home by 2.8 seconds")
        self.assertFalse(self.result(future).result.success)
        self.assertGreaterEqual(time.monotonic() - started, 3.9)
        self.assertLess(time.monotonic() - started, 4.5)

    def stationary_right_pose(self):
        """Return a right target derived from independent MZ2603 URDF-chain FK."""
        invalid = Pose()
        invalid.position.x = float("nan")
        right = Pose()
        # Independent MZ2603 URDF-chain FK of the configured right home q,
        # followed by +0.15 m along Rarm08_link local Z. The production YAML
        # -0.214 m target transform cancels this forward control-point offset.
        right.position.x = 0.5257204118163428
        right.position.y = -0.5532759082232476
        right.position.z = 0.10276172019264687
        right.orientation.x = -0.26919336012320394
        right.orientation.y = 0.6558272680272806
        right.orientation.z = -0.4388770164692563
        right.orientation.w = 0.5520982646164506
        return PoseArray(poses=[invalid, right, invalid])

    def check_initial_theta_feedback(self):
        """First arm target waits for fresh feedback, without blocking grippers."""
        # A waist-only frame must not consume initialization while feedback is fresh.
        invalid = Pose()
        invalid.position.x = float("nan")
        waist = Pose()
        waist.orientation.w = 1.0
        self.pose_pub.publish(PoseArray(poses=[invalid, invalid, waist]))
        self.pump(0.1)
        # Express retains the last complete frame after a bad message. That frame
        # can still be younger than 200 ms, but must not authorize startup seeds.
        self.feedback = self.home.copy()
        self.feedback[6] = float("nan")
        self.pump(0.05)
        before = len(self.commands)
        self.pose_pub.publish(self.stationary_right_pose())
        self.pump(0.05)
        self.assertFalse(any(math.isfinite(v) for _, q in self.commands[before:]
                             for v in q[3:17]),
                         "invalid latest message reused recent complete feedback for startup")
        self.feedback = None
        self.pump(0.3)
        before = len(self.commands)
        self.pose_pub.publish(self.stationary_right_pose())
        self.gripper_pub.publish(JointState(
            name=["Lgripper_Joint", "Rgripper_Joint"], position=[0.31, 0.42]))
        self.pump(0.15)
        commands = [q for _, q in self.commands[before:]]
        self.assertFalse(any(math.isfinite(v) for q in commands for v in q[3:17]),
                         "first arm target used stale feedback/default theta")
        self.assertTrue(any(abs(q[17] - 0.31) < 1e-5 and abs(q[18] - 0.42) < 1e-5
                            for q in commands), "initial seed wait blocked grippers")

        # An invalid fresh message must not authorize initialization either.
        self.feedback = self.home.copy()
        self.feedback[6] = float("nan")
        self.pump(0.1)
        before = len(self.commands)
        self.pose_pub.publish(self.stationary_right_pose())
        self.pump(0.1)
        self.assertFalse(any(math.isfinite(v) for _, q in self.commands[before:]
                             for v in q[3:17]), "invalid feedback initialized theta")

        # Fresh feedback alone must not replay the discarded target.
        self.feedback = self.home.copy()
        before = len(self.commands)
        self.pump(0.15)
        self.assertFalse(any(math.isfinite(v) for _, q in self.commands[before:]
                             for v in q[3:17]), "discarded startup target was replayed")
        before = len(self.commands)
        self.pose_pub.publish(self.stationary_right_pose())
        self.pump(0.15)
        arms = [q for _, q in self.commands[before:] if math.isfinite(q[12])]
        self.assertTrue(arms, "fresh feedback did not unblock first teleoperation")
        self.assertTrue(all(abs(a - b) <= 0.10001
                            for a, b in zip(arms[0][10:17], self.feedback[10:17])),
                        "first command was not anchored to real feedback")

        # Startup freshness gate is one-shot during a continuous target stream;
        # keep gaps below 300 ms while feedback becomes older than 200 ms.
        self.feedback = None
        for _ in range(3):
            self.pose_pub.publish(self.stationary_right_pose())
            self.pump(0.08)
        before = len(self.commands)
        self.pose_pub.publish(self.stationary_right_pose())
        self.pump(0.15)
        self.assertTrue(any(math.isfinite(q[12]) for _, q in self.commands[before:]),
                        "startup seed initialization repeated on a later target")
        self.feedback = self.start.copy()
        self.pump(0.1)

    def check_timeout_theta_continuity(self):
        """A timeout must not solve a stationary TCP in the pre-reset arm branch."""
        self.feedback = self.start.copy()
        self.feedback[10:17] = [-0.09, -0.18, -0.16, 1.67, 1.60, -0.17, 0.13]
        self.pump(0.1)
        _, future = self.start_goal(timeout=0.9, duration=0.2)
        self.pump(0.3)
        # All joints except Larm6 now track reset home. Its 0.026 rad residual
        # forces the same timeout path observed in the bag, while the right TCP
        # already matches the next target.
        self.feedback = self.home.copy()
        self.feedback[8] -= 0.026
        result = self.result(future)
        self.assertFalse(result.result.success)
        self.assertEqual(result.status, 6)

        before = len(self.commands)
        target = self.stationary_right_pose()
        deadline = time.monotonic() + 0.25
        right_commands = []
        # Reset completion can precede reopening the pose gate. Keep sending
        # fresh events within the original deadline until one is acknowledged.
        while time.monotonic() < deadline and not right_commands:
            self.pose_pub.publish(target)
            self.pump(min(0.025, max(0.0, deadline - time.monotonic())))
            right_commands = [q[12] for _, q in self.commands[before:]
                              if math.isfinite(q[12])]
        self.assertTrue(right_commands, "right-arm target produced no IK command")
        self.assertLess(abs(right_commands[0] - self.home[12]), 0.1,
                        "reset timeout kept stale theta seed and changed the right arm branch")
        self.feedback = self.start.copy()
        self.pump(0.1)

    def check_cancel_waits_for_fresh_feedback(self):
        """A canceled reset retains independent gripper events while arm IK waits."""
        self.feedback = self.start.copy()
        self.pump(0.1)
        handle, future = self.start_goal(timeout=1.5, duration=0.7)
        self.feedback = None
        self.pump(0.25)
        canceled = handle.cancel_goal_async()
        result = self.result(future)
        self.assertTrue(canceled.done())
        self.assertEqual(result.status, 5)

        before = len(self.commands)
        self.pose_pub.publish(self.stationary_right_pose())
        self.gripper_pub.publish(JointState(
            name=["Lgripper_Joint", "Rgripper_Joint"], position=[0.31, 0.42]))
        self.pump(0.1)
        blocked_commands = [q for _, q in self.commands[before:]]
        self.assertFalse(any(math.isfinite(q[12]) for q in blocked_commands),
                         "stale feedback allowed arm IK immediately after cancel")
        self.assertTrue(any(abs(q[17] - 0.31) < 1e-5 and abs(q[18] - 0.42) < 1e-5
                            for q in blocked_commands), "independent gripper event was blocked")

        self.feedback = self.home.copy()
        self.pump(0.1)
        before = len(self.commands)
        self.pose_pub.publish(self.stationary_right_pose())
        self.pump(0.2)
        self.assertTrue(any(math.isfinite(q[12]) for _, q in self.commands[before:]),
                        "fresh feedback did not restore normal arm IK")
        self.feedback = self.start.copy()
        self.pump(0.1)

    def run_model(self, model):
        """Reuse one production process per geometry to avoid repeated 20s startup."""
        self.launch(model)
        if model == "MZ2603_V1.0":
            self.check_initial_theta_feedback()
            self.check_timeout_theta_continuity()
            self.check_cancel_waits_for_fresh_feedback()
        self.check_blocked_feedback_times_out()
        self.check_stale_and_invalid_feedback()
        self.check_stable_counter_resets()
        self.check_success_and_pending_events()
        self.check_waist_units(model)
        self.check_cancel()
        self.check_default_timing()

    def test_lift_reset(self):
        self.run_model("MZ2501_V1.0")

    def test_invalid_waist_home_rejected(self):
        """Illegal homes must exit before qpos initialization can publish a command."""
        for model in ("MZ2501_V1.0", "MZ2501_V1.1", "MZ2501_V1.2", "MZ2603_V1.0"):
            for axis, value in ((1, 0.31), (2, 0.3)):
                with self.subTest(model=model, axis=axis):
                    source = Path(ARGS.source) / ("test/fixtures/hotel" if model.startswith("MZ2603") else "config") / model / "analytic_ik_service_node.yaml"
                    config = yaml.safe_load(source.read_text())
                    config["waist_shoulder"]["pitch"].update(lower_bound=-0.4, upper_bound=0.1)
                    yaw_key = "roll" if model.startswith("MZ2603") else "yaw"
                    config["waist_shoulder"][yaw_key].update(lower_bound=-0.8, upper_bound=0.2)
                    home = [0.0 if model.startswith("MZ2603") else 0.16, 0.0, 0.0]
                    home[axis] = value
                    config["general_config"].update(
                        initial_from_body_state=False, initial_at_qpos=True,
                        initial_from_rosbag=False, ik_joint_cmd_topic="/reset_test/cmd",
                        reset_home_waist_qpos=home)
                    cfg_path = Path(self.temp.name) / "analytic_ik_service_node.yaml"
                    cfg_path.write_text(yaml.safe_dump(config, sort_keys=False))
                    result = subprocess.run(
                        [ARGS.executable, "--cfg-dir", self.temp.name],
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5)
                    self.assertEqual(result.returncode, 1, "out-of-range home must reject startup")
                    rclpy.spin_once(self.node, timeout_sec=0.02)
                    self.assertFalse(self.commands, "invalid home must not publish initialization")

    def test_rotation_reset(self):
        self.run_model("MZ2603_V1.0")

    def test_straight_home_recovers_teleoperation(self):
        """The same target must bend both arms before and after a zero-home reset.

        Commands are echoed only during teleoperation to model an ideal plant;
        reset arrival still uses independently supplied feedback. Finite holds
        alone do not pass: both elbows must make observable progress.
        """
        self.launch("MZ2603_V1.0", straight_home=True)
        target = PoseArray()
        # Independent mz2603_v1_0_urdf_chain.yaml link9 FK with only left/right
        # J4 = -/+0.4 rad, all other joints zero. No analytic FK is duplicated.
        values = [
            ([0.186891803711931, 0.220869093790627, -0.282674063590969],
             [0.693011855087448, 0.693013156922702,
              0.140475487725413, 0.140477650850913]),
            ([0.186895265220667, -0.221252364270644, -0.282677661304596],
             [0.693014847763409, -0.693009132214570,
              0.140477517321064, -0.140480712462523]),
        ]
        for position, orientation in values:
            pose = Pose()
            pose.position.x, pose.position.y, pose.position.z = position
            (pose.orientation.x, pose.orientation.y,
             pose.orientation.z, pose.orientation.w) = orientation
            target.poses.append(pose)
        unused_waist = Pose()
        unused_waist.position.x = float("nan")
        target.poses.append(unused_waist)

        phases = ["startup", "after reset", "after timeout", "after cancel"]
        for phase in phases:
            reference = self.feedback.copy()
            arm_commands = 0
            max_step = 0.0
            for _ in range(18):
                before = len(self.commands)
                self.pose_pub.publish(target)
                self.pump(0.07)
                for _, command in self.commands[before:]:
                    if not any(math.isfinite(v) for v in command[3:17]):
                        continue
                    arm_commands += 1
                    for index, value in enumerate(command[:17]):
                        if math.isfinite(value):
                            if index >= 3:
                                max_step = max(max_step, abs(value - reference[index]))
                                self.assertLessEqual(
                                    abs(value - reference[index]), 0.10001,
                                    f"{phase}: arm command bypassed continuity")
                            reference[index] = value
                    self.feedback = reference.copy()
            self.assertGreater(arm_commands, 0,
                               f"{phase}: theta synchronization blocked all IK commands")
            self.assertLess(reference[6], -0.05,
                            f"{phase}: left arm only held its straight pose")
            self.assertGreater(reference[13], 0.05,
                               f"{phase}: right arm only held its straight pose")
            print(f"\nstraight recovery {phase}: commands={arm_commands}, "
                  f"J4=[{reference[6]:.6f}, {reference[13]:.6f}], "
                  f"max_arm_step={max_step:.6f}", flush=True)
            if phase == "startup":
                _, future = self.start_goal(timeout=1.5)
                self.pump(0.3)
                self.feedback = self.home.copy()
                self.assertTrue(self.result(future).result.success)
                self.pump(0.1)
            elif phase == "after reset":
                # The feedback can reach straight before interpolation ends;
                # a shorter deadline must still take the timeout recovery path.
                _, future = self.start_goal(timeout=0.35, duration=0.7)
                self.feedback = self.home.copy()
                result = self.result(future)
                self.assertEqual(result.status, 6)
                self.assertFalse(result.result.success)
                self.pump(0.1)
            elif phase == "after timeout":
                handle, future = self.start_goal(timeout=1.5, duration=0.7)
                self.feedback = self.home.copy()
                self.pump(0.1)
                canceled = handle.cancel_goal_async()
                self.assertEqual(self.result(future).status, 5)
                self.assertTrue(canceled.done())
                self.pump(0.1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--executable", required=True)
    parser.add_argument("--source", required=True)
    ARGS, remaining = parser.parse_known_args()
    unittest.main(argv=[__file__] + remaining)
