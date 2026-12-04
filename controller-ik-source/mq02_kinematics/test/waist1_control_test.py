#!/usr/bin/env python3
"""Check Waist1 source selection through the production node and ROS messages.

Fixtures start together to share the normal 20-second startup wait. Independent
feedback deliberately does not follow commands, exposing reference/output mixups.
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

import numpy as np
import rclpy
from geometry_msgs.msg import Pose, PoseArray
from sensor_msgs.msg import JointState
import yaml

import passive_waist_test as passive_fixture
from reset_to_home_test import NAMES


ARGS = None

# Reachable control-routing fixture, not an independent geometry oracle:
# V1.0 reset arm joints with both J4=-0.85, waist=[0.18,0,0], evaluated by
# forwardTargetPose/waist FK and converted back with inv(target_pose_link8_T_ee).
# Bending J4 avoids the intentionally reach-clamped reset home target.
REACHABLE_ARMS = (
    ((0.0836822014702, 0.207196453550, 0.0818958882023),
     (0.697557514101, 0.699451096956, 0.102177494597, 0.117223875921)),
    ((0.0836822014702, -0.207196453550, 0.0818958882023),
     (0.699451096956, 0.697557514101, 0.117223875921, 0.102177494597)),
)


class Waist1ControlTest(unittest.TestCase):
    """Use isolated topics and temporary YAML, without a controller or robot."""

    def setUp(self):
        os.environ["ROS_DOMAIN_ID"] = str(120 + os.getpid() % 80)
        os.environ["ROS_AUTOMATIC_DISCOVERY_RANGE"] = "LOCALHOST"
        rclpy.init()
        self.node = rclpy.create_node("waist1_control_probe")
        self.temp = tempfile.TemporaryDirectory(prefix="ik_waist1_test_")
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

    def launch(self, global_mode, waist1_mode, feedback_height=0.18,
               model="MZ2501_V1.0", rotation_enabled=None):
        """Preserve real geometry and assign unique topics to each control mode."""
        index = len(self.fixtures)
        prefix = f"/waist1_test_{os.getpid()}/case_{index}"
        directory = Path(self.temp.name) / str(index)
        directory.mkdir()
        source = Path(ARGS.source) / ("test/fixtures/hotel" if model.startswith("MZ2603") else "config") / model / "analytic_ik_service_node.yaml"
        config = yaml.safe_load(source.read_text())
        general = config["general_config"]
        general.update(
            node_name=f"waist1_fixture_{index}", waist_control_mode=global_mode,
            waist1_mode=waist1_mode, initial_from_body_state=True,
            initial_at_qpos=False, initial_from_rosbag=False,
            body_state_topic=prefix + "/body", ik_joint_cmd_topic=prefix + "/cmd",
            ik_joint_trajectory_cmd_topic=prefix + "/trajectory",
            ik_result_topic=prefix + "/result", target_pose_topic=prefix + "/pose",
            target_pose_topics=[prefix + "/pose"],
            target_gripper_topic=prefix + "/gripper",
            target_gripper_topics=[prefix + "/gripper"],
            reset_action_name=prefix + "/reset")
        if rotation_enabled is not None:
            # Rotation has a yaw gate, not the lift-only Waist1 source mode.
            # A nonzero home distinguishes a genuine gate from forced zero.
            general.pop("waist1_mode", None)
            general.update(waist1_enabled=rotation_enabled,
                           reset_home_waist_qpos=[0.17, 0.0, 0.0],
                           waist2_enabled=True, waist3_enabled=True)
        feedback = (list(general["reset_home_waist_qpos"])
                    + list(general["reset_home_left_qpos"])
                    + list(general["reset_home_right_qpos"]))
        feedback[0] = feedback_height
        (directory / "analytic_ik_service_node.yaml").write_text(
            yaml.safe_dump(config, sort_keys=False))
        fixture = dict(commands=[], feedback=feedback,
                       home=general["reset_home_waist_qpos"][0],
                       body=self.node.create_publisher(JointState, prefix + "/body", 10),
                       pose=self.node.create_publisher(PoseArray, prefix + "/pose", 10))
        if rotation_enabled is not None:
            fixture["chest_alignment"] = np.asarray(
                config["waist_shoulder"]["target_pose_link8_T_ee"], dtype=float)
        fixture["sub"] = self.node.create_subscription(
            JointState, prefix + "/cmd",
            lambda message: fixture["commands"].append(list(message.position)), 100)
        fixture["log"] = (directory / "process.log").open("w")
        fixture["process"] = subprocess.Popen(
            [ARGS.executable, "--cfg-dir", str(directory)],
            stdout=fixture["log"], stderr=subprocess.STDOUT)
        self.fixtures.append(fixture)
        return fixture

    def pump(self, duration):
        """Publish enabled fixture feedback while draining all node commands."""
        deadline = time.monotonic() + duration
        while time.monotonic() < deadline:
            now = time.monotonic()
            if now - self.last_feedback >= 0.025:
                for fixture in self.fixtures:
                    # A disabled publisher lets a single fixture exercise the
                    # real receipt-age gate while other nodes keep fresh state.
                    if not fixture.get("feedback_enabled", True):
                        continue
                    fixture["body"].publish(JointState(
                        name=NAMES, position=[float(x) for x in fixture["feedback"]]))
                self.last_feedback = now
            rclpy.spin_once(self.node, timeout_sec=0.005)
            for fixture in self.fixtures:
                self.assertIsNone(fixture["process"].poll(), "production node exited")

    def command(self, fixture, height, unreachable_left=False, reachable_arms=False,
                arm_mask=None, arm_z_offset=0.0):
        """Send one frame; NaN is the three-Pose protocol's absent-height marker."""
        self.pump(0.05)
        fixture["commands"].clear()
        left, right, waist = Pose(), Pose(), Pose()
        left.position.x = 10.0 if unreachable_left else float("nan")
        left.orientation.w = 1.0
        right.position.x = float("nan")
        if arm_mask is None:
            arm_mask = (reachable_arms, reachable_arms)
        for enabled, pose, (position, quaternion) in zip(
                arm_mask, (left, right), REACHABLE_ARMS):
            if enabled:
                pose.position.x, pose.position.y, pose.position.z = position
                pose.position.z += arm_z_offset
                (pose.orientation.x, pose.orientation.y,
                 pose.orientation.z, pose.orientation.w) = quaternion
        waist.position.z = float(height)
        waist.orientation.w = 1.0
        fixture["pose"].publish(PoseArray(poses=[left, right, waist]))
        deadline = time.monotonic() + 5.0
        while not fixture["commands"] and time.monotonic() < deadline:
            self.pump(0.01)
        self.assertTrue(fixture["commands"], "new target produced no command")
        return fixture["commands"][-1]

    def rotation_command(self, fixture, yaw, arms=None, omit_waist=False):
        """Send a rotation frame; absent orientation must retain the NaN mask."""
        self.pump(0.05)
        fixture["commands"].clear()
        poses = ([passive_fixture.pose_message(target) for target in arms]
                 if arms is not None else [passive_fixture.invalid_pose(),
                                           passive_fixture.invalid_pose()])
        if omit_waist or not math.isfinite(yaw):
            # The wire protocol always has three slots. A missing waist target
            # is an invalid orientation; an absent third slot rejects the frame.
            waist = Pose()
            waist.orientation.x = waist.orientation.y = float("nan")
            waist.orientation.z = waist.orientation.w = float("nan")
        else:
            desired = np.eye(4)
            desired[:2, :2] = [[math.cos(yaw), -math.sin(yaw)],
                               [math.sin(yaw), math.cos(yaw)]]
            # The callback right-multiplies the production chest alignment.
            # Invert it on the input side to request a physical waist yaw.
            waist = passive_fixture.pose_message(
                desired @ np.linalg.inv(fixture["chest_alignment"]))
        # Height is deliberately unrelated: rotation Waist1 reads yaw only.
        waist.position.z = 0.24
        poses.append(waist)
        fixture["pose"].publish(PoseArray(poses=poses))
        deadline = time.monotonic() + 5.0
        while not fixture["commands"] and time.monotonic() < deadline:
            self.pump(0.01)
        self.assertTrue(fixture["commands"], "rotation frame produced no command")
        return fixture["commands"][-1]

    def test_rotation_waist1_gate(self):
        """Check yaw source/masks and a real passive search with the gate off/on.

        All nodes share one startup wait. Passive arm targets reuse the existing
        independent URDF chain, and repeated commands simulate only those two
        fixtures following their published joints. This is routing evidence,
        not a hardware tracking or precision test.
        """
        def launch(mode, enabled, feedback_yaw=0.29):
            return self.launch(mode, None, feedback_yaw,
                               model="MZ2603_V1.0", rotation_enabled=enabled)

        active = launch("operator_active", True)
        disabled = launch("operator_active", False)
        held = [launch("hold", enabled) for enabled in (True, False)]
        passive = launch("operator_passive", True, 0.17)
        passive_disabled = launch("operator_passive", False, 0.17)
        self.pump(21.0)

        for target in (-0.31, 0.26):
            self.assertAlmostEqual(self.rotation_command(active, target)[0], target, places=5)
            self.assertAlmostEqual(self.rotation_command(disabled, target)[0],
                                   disabled["home"], places=5)
        self.assertTrue(math.isnan(self.rotation_command(active, 0.0, omit_waist=True)[0]),
                        "active rotation yaw reused a previous target when waist orientation was absent")
        self.assertTrue(math.isnan(self.rotation_command(active, float("nan"))[0]),
                        "active rotation yaw accepted a nonfinite orientation")
        self.assertAlmostEqual(self.rotation_command(disabled, 0.0, omit_waist=True)[0],
                               disabled["home"], places=5,
                               msg="disabled rotation yaw was not forced through the missing-input mask")
        self.assertAlmostEqual(self.rotation_command(disabled, float("nan"))[0],
                               disabled["home"], places=5)
        for fixture in held + [passive_disabled]:
            for omit in (False, True):
                self.assertAlmostEqual(self.rotation_command(fixture, -0.31, omit_waist=omit)[0],
                                       fixture["home"], places=5)

        # With no arm constraints, passive mode must not consume upstream yaw.
        center = self.rotation_command(passive, -0.31)[0]
        self.assertAlmostEqual(self.rotation_command(passive, 0.26)[0], center, places=5)
        oracle = passive_fixture.PassiveWaistIntegrationTest()
        oracle.joints = yaml.safe_load((Path(ARGS.source) /
            "test/fixtures/mz2603_v1_0_urdf_chain.yaml").read_text())["joints"]
        targets = [oracle.fk(passive["feedback"], side) for side in ("L", "R")]
        initial_yaw = passive["feedback"][0]
        for _ in range(6):
            for fixture in (passive, passive_disabled):
                command = self.rotation_command(fixture, -0.31, arms=targets)
                self.assertTrue(all(math.isfinite(q) for q in command[:17]),
                                "passive gate test fell back to masked arms")
                if fixture is passive_disabled:
                    self.assertAlmostEqual(command[0], fixture["home"], places=5,
                                           msg="disabled yaw moved during actual passive arm solving")
                fixture["feedback"] = command[:17]
        self.assertGreater(abs(passive["feedback"][0] - initial_yaw), 0.005,
                           "enabled yaw never participated in the passive search")

    def test_control_sources_and_held_arm_freeze(self):
        """Cover lift routing, anchored recovery and stale initial-anchor freeze."""
        active = self.launch("operator_active", "active")
        mixed = self.launch("operator_passive", "active")
        held = self.launch("operator_passive", "hold")
        disabled = self.launch("operator_passive", "disabled")
        global_hold = self.launch("hold", "active")
        passive = self.launch("operator_passive", "passive")
        raised_feedback = self.launch("operator_passive", "active", 0.22)
        anchored = self.launch("operator_passive", "active")
        anchored["feedback"][6] = -0.85
        anchored["feedback"][13] = -0.85
        self.pump(21.0)

        for fixture in (active, mixed):
            with self.subTest(kind="active", fixture=self.fixtures.index(fixture)):
                self.assertTrue(math.isnan(self.command(fixture, float("nan"))[0]))
                self.assertAlmostEqual(self.command(fixture, 0.22)[0], 0.22, places=5)
                self.assertTrue(math.isnan(self.command(fixture, float("nan"))[0]),
                                "missing height reused a stale active command")

        for fixture in (held, disabled, global_hold):
            for target in (0.22, float("nan")):
                self.assertAlmostEqual(self.command(fixture, target)[0],
                                       fixture["home"], places=5)

        # No arm target means no passive motion request: upstream height must
        # neither replace the sampling center nor force the lift to move.
        passive_first = self.command(passive, 0.22)[0]
        self.assertTrue(math.isfinite(passive_first))
        self.assertAlmostEqual(self.command(passive, 0.25)[0], passive_first, places=5)

        # Exercise the successful sampling path, not just the no-arm fallback.
        # At the same measured height mixed IK must match ordinary active IK;
        # changing only the lift command must not change its arm reference.
        reference = self.command(active, 0.22, reachable_arms=True)
        mixed_command = self.command(mixed, 0.22, reachable_arms=True)
        changed_command = self.command(mixed, 0.25, reachable_arms=True)
        # The bent-arm goal can require multiple continuity-limited steps.
        # Compare the same published-history step in both nodes, keeping the
        # active oracle's lift request unchanged while the mixed request moves.
        advanced_reference = self.command(active, 0.22, reachable_arms=True)
        for command in (reference, mixed_command, changed_command, advanced_reference):
            self.assertTrue(all(math.isfinite(value) for value in command[3:17]))
        for index in range(3, 17):
            self.assertAlmostEqual(mixed_command[index], reference[index], places=5)
            self.assertAlmostEqual(changed_command[index], advanced_reference[index], places=5)
        self.assertAlmostEqual(mixed_command[0], 0.22, places=5)
        self.assertAlmostEqual(changed_command[0], 0.25, places=5)

        # A changed measured height must affect IK, while the passive pitch axis
        # remains free to recover reachability around that fixed measured lift.
        raised_command = self.command(raised_feedback, 0.22, reachable_arms=True)
        self.assertTrue(all(math.isfinite(value) for value in raised_command[:17]))
        self.assertAlmostEqual(raised_command[0], 0.22, places=5)
        self.assertGreater(abs(raised_command[1]), 1e-3)
        self.assertGreater(max(abs(a - b) for a, b in
                               zip(raised_command[3:17], mixed_command[3:17])), 1e-3)

        # Establish H at measured lift 0.18m. A subsequent 10m operator goal
        # cannot be exact, but an existing H follows ordinary dual-arm recovery:
        # the independent upstream lift must still publish its new 0.25m value.
        latched = self.command(anchored, 0.22, arm_mask=(True, False))
        self.assertTrue(all(math.isfinite(value) for value in latched[3:17]))
        continued = self.command(anchored, 0.25, unreachable_left=True)
        self.assertAlmostEqual(continued[0], 0.25, places=5,
                               msg="existing H incorrectly froze the active lift")
        self.assertTrue(all(math.isfinite(value) for value in continued[10:17]),
                        "ordinary anchored recovery masked the uncontrolled arm")

        # An explicit idle frame clears H. With stale feedback it cannot be
        # rebuilt: freeze all waist slots at the last output, not at measured
        # height 0.18m or the new upstream 0.25m request, and mask the held side.
        before = self.command(anchored, 0.22)
        anchored["feedback_enabled"] = False
        self.pump(0.30)
        frozen = self.command(anchored, 0.25, unreachable_left=True)
        for axis in range(3):
            self.assertAlmostEqual(frozen[axis], before[axis], places=5,
                                   msg="missing fresh H did not freeze last waist output")
        self.assertTrue(all(math.isnan(value) for value in frozen[10:17]),
                        "failed initial anchoring must mask the uncontrolled arm")

    def test_held_target_lifetime_across_idle_lift(self):
        """Release ends the anchor; continuous single-arm control preserves it.

        Compare restarted sessions with fresh nodes at the same measured pose.
        Feedback is independent of commands; both J4 values match REACHABLE_ARMS.
        The 1e-3 rad tolerance allows float IK/seed differences, not robot error.
        """
        cases = []
        for active_arm in range(2):
            restarted = self.launch("operator_passive", "active")
            continuous = self.launch("operator_passive", "active")
            fresh = {height: self.launch("operator_passive", "active", height)
                     for height in (0.18, 0.19)}
            cases.append((active_arm, restarted, continuous, fresh))
        for fixture in self.fixtures:
            fixture["feedback"][6] = -0.85
            fixture["feedback"][13] = -0.85
        self.pump(21.0)

        for active_arm, restarted, continuous, fresh in cases:
            mask = (active_arm == 0, active_arm == 1)
            held_slice = slice(10, 17) if active_arm == 0 else slice(3, 10)
            initial = self.command(restarted, 0.18, arm_mask=mask)
            self.assertTrue(all(math.isfinite(x) for x in initial[3:17]))

            # Repeated up/down changes catch anchors surviving more than one
            # session. The last cycle also covers release without lift movement.
            for cycle, height in enumerate((0.19, 0.18, 0.19, 0.19)):
                with self.subTest(active_arm=active_arm, cycle=cycle):
                    idle = self.command(restarted, height)
                    self.assertTrue(all(math.isnan(x) for x in idle[3:17]))
                    self.assertAlmostEqual(idle[0], height, places=5)
                    restarted["feedback"][0] = height
                    resumed = self.command(restarted, height, arm_mask=mask,
                                           arm_z_offset=height - 0.18)
                    reference = self.command(fresh[height], height, arm_mask=mask,
                                             arm_z_offset=height - 0.18)
                    for command in (resumed, reference):
                        self.assertTrue(all(math.isfinite(x) for x in command[:17]),
                                        "NaN fallback is not a successful re-anchor")
                        self.assertAlmostEqual(command[0], height, places=5)
                    delta = max(abs(a - b) for a, b in
                                zip(resumed[held_slice], reference[held_slice]))
                    print(f"held restart: active={active_arm} cycle={cycle} "
                          f"max_delta_from_fresh={delta:.9f} rad", flush=True)
                    self.assertLess(delta, 1e-3,
                                    "held arm reused an anchor from before idle lift")
                    for actual, expected in zip(resumed[1:17], reference[1:17]):
                        self.assertAlmostEqual(actual, expected, delta=1e-3)

            # No both-invalid frame: the held arm must still compensate for the
            # changed lift instead of re-anchoring to its moving feedback pose.
            self.command(continuous, 0.18, arm_mask=mask)
            continuous["feedback"][0] = 0.19
            compensated = self.command(continuous, 0.19, arm_mask=mask,
                                       arm_z_offset=0.01)
            self.assertTrue(all(math.isfinite(x) for x in compensated[:17]))
            held_delta = max(abs(a - b) for a, b in zip(
                compensated[held_slice], continuous["feedback"][held_slice]))
            self.assertGreater(held_delta, 0.02,
                               "continuous held target was unexpectedly re-anchored")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--executable", required=True)
    parser.add_argument("--source", required=True)
    ARGS, remaining = parser.parse_known_args()
    unittest.main(argv=[__file__] + remaining)
