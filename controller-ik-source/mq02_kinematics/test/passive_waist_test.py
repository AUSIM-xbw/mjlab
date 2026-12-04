#!/usr/bin/env python3
"""Exercise MZ2603 passive commands in an isolated, local ROS domain.

Targets and command errors use the independent URDF joint-chain fixture. The
synthetic robot tracks each received command instantaneously; this tests node
event handling and geometric compensation, not hardware dynamics or latency.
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

from geometry_msgs.msg import Pose, PoseArray
import numpy as np
import rclpy
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import JointState
import yaml


ARGS = None
NAMES = ([f"Waist{i}_Joint" for i in range(1, 4)]
         + [f"Larm{i}_Joint" for i in range(1, 8)]
         + [f"Rarm{i}_Joint" for i in range(1, 8)])


def pose_message(transform):
    """Convert an independent body-to-link9 transform into a ROS target."""
    pose = Pose()
    pose.position.x, pose.position.y, pose.position.z = transform[:3, 3].tolist()
    quaternion = Rotation.from_matrix(transform[:3, :3]).as_quat().tolist()
    (pose.orientation.x, pose.orientation.y,
     pose.orientation.z, pose.orientation.w) = quaternion
    return pose


def invalid_pose():
    """A NaN target marks an unoperated hand without inventing a valid pose."""
    pose = Pose()
    pose.position.x = float("nan")
    return pose


class PassiveWaistIntegrationTest(unittest.TestCase):
    """Verify wire masks and held-hand geometry against the production node."""

    @classmethod
    def setUpClass(cls):
        os.environ["ROS_DOMAIN_ID"] = str(120 + os.getpid() % 80)
        os.environ["ROS_AUTOMATIC_DISCOVERY_RANGE"] = "LOCALHOST"
        rclpy.init()

    @classmethod
    def tearDownClass(cls):
        rclpy.shutdown()

    def setUp(self):
        self.node = rclpy.create_node("passive_waist_integration_probe")
        self.body_pub = self.node.create_publisher(JointState, "/passive_test/body", 10)
        self.pose_pub = self.node.create_publisher(PoseArray, "/passive_test/pose", 10)
        self.gripper_pub = self.node.create_publisher(JointState, "/passive_test/gripper", 10)
        self.commands = []
        self.sub = self.node.create_subscription(
            JointState, "/passive_test/cmd",
            lambda msg: self.commands.append(dict(zip(msg.name, msg.position))), 100)
        self.temp = tempfile.TemporaryDirectory(prefix="ik_passive_test_")
        self.process = None
        self.log = None
        self.feedback = None
        self.last_publish = 0.0
        fixture = Path(ARGS.source) / "test/fixtures/mz2603_v1_0_urdf_chain.yaml"
        self.joints = yaml.safe_load(fixture.read_text())["joints"]

    def tearDown(self):
        if self.process is not None and self.process.poll() is None:
            self.process.send_signal(signal.SIGINT)
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        if self.log is not None:
            self.log.close()
        self.node.destroy_node()
        self.temp.cleanup()

    def fk(self, positions, side):
        """Compose the independent URDF origin/axis chain through link9.

        The fixture includes the fixed link8-to-link9 joint. MZ2603's current
        target-to-wrist translation is -0.214 m and is not applied to this FK.
        No analytic shoulder or waist simplification is reused as FK truth.
        """
        angles = dict(zip(NAMES, positions))
        transforms = {"base_link": np.eye(4)}
        for joint in self.joints:
            origin = np.eye(4)
            origin[:3, :3] = Rotation.from_euler("xyz", joint["rpy"]).as_matrix()
            origin[:3, 3] = joint["xyz"]
            rotation = np.eye(4)
            rotation[:3, :3] = Rotation.from_rotvec(
                np.asarray(joint["axis"]) * angles.get(joint["name"], 0.0)).as_matrix()
            transforms[joint["child"]] = transforms[joint["parent"]] @ origin @ rotation
        return transforms[f"{side}arm09_link"]

    def launch(self, recovery_comparison=False):
        """Override only test I/O and mode, retaining production geometry/strategy."""
        source = Path(ARGS.source) / "test/fixtures/hotel/MZ2603_V1.0/analytic_ik_service_node.yaml"
        config = yaml.safe_load(source.read_text())
        general = config["general_config"]
        general.update(
            initial_from_body_state=True, initial_at_qpos=False,
            initial_from_rosbag=False, body_state_topic="/passive_test/body",
            ik_joint_cmd_topic="/passive_test/cmd",
            ik_joint_trajectory_cmd_topic="/passive_test/trajectory",
            ik_result_topic="/passive_test/result",
            target_pose_topic="/passive_test/pose", target_pose_topics=["/passive_test/pose"],
            target_gripper_topic="/passive_test/gripper",
            target_gripper_topics=["/passive_test/gripper"], reset_action_name="",
            waist_control_mode="operator_passive", waist1_enabled=True,
            waist2_enabled=True, waist3_enabled=True)
        self.feedback = ([0.20, 0.20, 0.20] + general["reset_home_left_qpos"]
                         + general["reset_home_right_qpos"])
        if recovery_comparison:
            # Keep the wall-clock return confirmation out of the comparison.
            # Recovery remains immediate and uses the normal production budget.
            config["solver_params"]["solver_params"]["waist_ik"][
                "zero_return_confirm_sec"] = 1000.0
            self.feedback[:3] = [0.0, 0.0, 0.0]
        cfg_path = Path(self.temp.name) / "analytic_ik_service_node.yaml"
        cfg_path.write_text(yaml.safe_dump(config, sort_keys=False))
        self.log = (Path(self.temp.name) / "node.log").open("w")
        self.process = subprocess.Popen(
            [ARGS.executable, "--cfg-dir", self.temp.name],
            stdout=self.log, stderr=subprocess.STDOUT)
        # Production startup deliberately waits 20 seconds before processing I/O.
        self.pump(21.0)
        self.assertGreater(self.pose_pub.get_subscription_count(), 0)
        self.commands.clear()

    def pump(self, duration):
        """Publish feedback separately from target events and service subscriptions."""
        deadline = time.monotonic() + duration
        while time.monotonic() < deadline:
            now = time.monotonic()
            if self.feedback is not None and now - self.last_publish >= 0.025:
                self.body_pub.publish(JointState(
                    name=NAMES, position=[float(q) for q in self.feedback]))
                self.last_publish = now
            rclpy.spin_once(self.node, timeout_sec=0.005)
            self.assertIsNone(self.process.poll(), "production IK node exited")

    def target_command(self, left, right, waist=None):
        """Send one event and require exactly one output, even with fresh feedback."""
        before = len(self.commands)
        self.pose_pub.publish(PoseArray(poses=[
            invalid_pose() if left is None else pose_message(left),
            invalid_pose() if right is None else pose_message(right),
            invalid_pose() if waist is None else pose_message(waist)]))
        deadline = time.monotonic() + 3.0
        while len(self.commands) == before and time.monotonic() < deadline:
            self.pump(0.01)
        self.assertGreater(len(self.commands), before, "target produced no command")
        self.pump(0.06)
        self.assertEqual(len(self.commands), before + 1,
                         "one pose event produced repeated commands")
        return [self.commands[-1][name] for name in NAMES]

    def assert_target(self, command, target, side):
        """Check link9 pose error; tolerances cover URDF rounding and solver float."""
        actual = self.fk(command, side)
        self.assertLess(np.linalg.norm(actual[:3, 3] - target[:3, 3]), 0.001,
                        f"{side} link9 position did not stay at its body target")
        angle = Rotation.from_matrix(actual[:3, :3].T @ target[:3, :3]).magnitude()
        self.assertLess(angle, 0.003, f"{side} link9 orientation changed")

    def run_rotation_passive_runtime(self, held_side):
        """Cover dual-hand return, held compensation, stale latch and event masks."""
        self.launch()
        left = self.fk(self.feedback, "L")
        right = self.fk(self.feedback, "R")
        initial_waist = self.feedback[:3]
        misleading_waist = np.eye(4)
        misleading_waist[:3, :3] = Rotation.from_euler(
            "xyz", [-0.35, 0.5, -0.5]).as_matrix()
        # The first two precise frames must hold the center while confirmation
        # accumulates, regardless of a contradictory /target_pose[2] orientation.
        for waist in (None, misleading_waist):
            command = self.target_command(left, right, waist)
            self.assertTrue(all(math.isfinite(q) for q in command))
            np.testing.assert_allclose(command[:3], initial_waist, atol=1e-6, rtol=0)
            self.assert_target(command, left, "L")
            self.assert_target(command, right, "R")
            self.feedback = command
        deadline = time.monotonic() + 3.0
        while (np.linalg.norm(np.asarray(self.feedback[:3]) - initial_waist) <= 0.005
               and time.monotonic() < deadline):
            self.feedback = self.target_command(left, right, misleading_waist)
            self.assert_target(self.feedback, left, "L")
            self.assert_target(self.feedback, right, "R")
        self.assertGreater(np.linalg.norm(np.asarray(self.feedback[:3]) - initial_waist),
                           0.005, "dual-hand passive waist never moved")

        # Release one hand. Its target must latch fresh feedback FK, then
        # compensate a moving waist rather than copying feedback joints.
        self.pump(0.04)
        held_target = self.fk(self.feedback, held_side)
        held_slice = slice(3, 10) if held_side == "L" else slice(10, 17)
        active_slice = slice(10, 17) if held_side == "L" else slice(3, 10)
        active_side = "R" if held_side == "L" else "L"
        active_target = right if held_side == "L" else left
        target_pair = (None, right) if held_side == "L" else (left, None)
        before_hold = self.feedback.copy()
        for _ in range(5):
            command = self.target_command(*target_pair, waist=misleading_waist)
            self.assertTrue(all(math.isfinite(q) for q in command),
                            "fresh held arm was masked instead of compensated")
            self.assert_target(command, held_target, held_side)
            self.assert_target(command, active_target, active_side)
            self.feedback = command
        self.assertGreater(np.linalg.norm(np.asarray(command[:3]) - before_hold[:3]),
                           0.005, "held-arm scenario did not exercise waist motion")
        self.assertGreater(np.linalg.norm(
            np.asarray(command[held_slice]) - before_hold[held_slice]),
                           0.001, "held arm copied feedback without compensation")

        # An explicit all-invalid frame ends the holding session. Moving the
        # simulated feedback before the next single-hand frame must establish a
        # new H instead of dragging the released hand back to the previous H.
        empty = self.target_command(None, None)
        self.assertTrue(all(math.isnan(q) for q in empty[3:]))
        self.feedback[held_slice.start + 4] += 0.03
        self.pump(0.05)
        renewed_target = self.fk(self.feedback, held_side)
        command = self.target_command(*target_pair)
        self.assertTrue(all(math.isfinite(q) for q in command))
        self.assert_target(command, renewed_target, held_side)
        self.feedback = command

        # Re-enable both hands to clear the held target. A subsequent release
        # with feedback older than 200 ms must freeze the waist and mask held.
        left = self.fk(self.feedback, "L")
        right = self.fk(self.feedback, "R")
        self.feedback = self.target_command(left, right)
        frozen = self.feedback[:3]
        self.feedback = None
        self.pump(0.30)
        target_pair = (None, right) if held_side == "L" else (left, None)
        command = self.target_command(*target_pair, waist=misleading_waist)
        np.testing.assert_allclose(command[:3], frozen, atol=1e-6, rtol=0)
        self.assertTrue(all(math.isnan(q) for q in command[held_slice]))
        self.assertTrue(all(math.isfinite(q) for q in command[active_slice]))

        before = len(self.commands)
        self.gripper_pub.publish(JointState(
            name=["Lgripper_Joint", "Rgripper_Joint"], position=[0.23, 0.37]))
        self.pump(0.20)
        self.assertEqual(len(self.commands), before + 1,
                         "independent gripper event lost or duplicated")
        gripper_command = self.commands[-1]
        self.assertTrue(all(math.isnan(gripper_command[name]) for name in NAMES))
        self.assertAlmostEqual(gripper_command["Lgripper_Joint"], 0.23, places=5)
        self.assertAlmostEqual(gripper_command["Rgripper_Joint"], 0.37, places=5)

    def run_anchored_equivalence(self, held_side):
        """Compare the actual single/dual ROS paths from identical FK feedback.

        The operator goal exceeds one command step, so the old strict-held path
        freezes and masks the released arm. Each run feeds back its own outputs;
        matching all frames checks publication histories as well as the first solve.
        """
        trajectories = []
        for single_hand in (False, True):
            self.launch(recovery_comparison=True)
            active_side = "R" if held_side == "L" else "L"
            active_start = 10 if held_side == "L" else 3
            initial = self.feedback.copy()
            goal_joint = initial.copy()
            goal_joint[active_start + 4] += -0.4 if active_side == "R" else 0.4
            # Use precisely the FK used to latch H, so this compares routing and
            # history rather than analytic-vs-URDF geometry approximations.
            helper = Path(ARGS.executable).parent / "passive_arm_continuity_test"
            cfg = Path(self.temp.name) / "analytic_ik_service_node.yaml"
            fk_result = subprocess.run(
                [str(helper), "--body-fk", str(cfg)],
                input=" ".join(str(q) for q in initial), text=True,
                capture_output=True, check=True)
            body_targets = np.fromstring(fk_result.stdout, sep=" ").reshape(2, 4, 4)
            targets = {held_side: body_targets[0 if held_side == "L" else 1],
                       active_side: self.fk(goal_joint, active_side)}
            trajectory = []
            initial_error = np.linalg.norm(
                self.fk(initial, active_side)[:3, 3] - targets[active_side][:3, 3])
            for _ in range(8):
                left = None if single_hand and held_side == "L" else targets["L"]
                right = None if single_hand and held_side == "R" else targets["R"]
                command = self.target_command(left, right)
                self.assertTrue(all(math.isfinite(q) for q in command),
                                "FK-anchored ordinary recovery masked an arm")
                self.assertLessEqual(np.max(np.abs(
                    np.asarray(command[3:]) - self.feedback[3:])), 0.10001)
                self.assert_target(command, targets[held_side], held_side)
                trajectory.append(command)
                self.feedback = command
            final_error = np.linalg.norm(
                self.fk(command, active_side)[:3, 3] - targets[active_side][:3, 3])
            self.assertLess(final_error, max(0.001, initial_error * 0.1),
                            "bounded recovery did not approach the operator goal")
            self.assertGreater(np.linalg.norm(
                np.asarray(command[active_start:active_start + 7]) -
                initial[active_start:active_start + 7]), 0.05)
            trajectories.append(trajectory)
            self.process.send_signal(signal.SIGINT)
            self.process.wait(timeout=5)
            self.log.close()
            self.log = None
            self.process = None
            # Drain old DDS data before a fresh node with the same test topics.
            deadline = time.monotonic() + 0.2
            while time.monotonic() < deadline:
                rclpy.spin_once(self.node, timeout_sec=0.01)
        # Identical body targets must take identical bounded recovery paths.
        np.testing.assert_allclose(trajectories[0], trajectories[1], atol=2e-4, rtol=0)

    def test_rotation_left_anchored_equivalence(self):
        self.run_anchored_equivalence("L")

    def test_rotation_right_anchored_equivalence(self):
        self.run_anchored_equivalence("R")

    def test_rotation_left_held(self):
        self.run_rotation_passive_runtime("L")

    def test_rotation_right_held(self):
        self.run_rotation_passive_runtime("R")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--executable", required=True)
    parser.add_argument("--source", required=True)
    ARGS, remaining = parser.parse_known_args()
    unittest.main(argv=[__file__] + remaining)
