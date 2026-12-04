#!/usr/bin/env python3
"""Exercise interruption recovery through real ROS callbacks and production IK.

Independent URDF FK supplies reachable targets. Feedback deliberately does not
track IK commands, reproducing robot motion while the target stream is absent.
"""

import argparse
import math
from pathlib import Path
import shutil
import subprocess
import time
import unittest

from geometry_msgs.msg import PoseArray
import numpy as np
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import JointState
import yaml

import passive_waist_test as fixture


ARGS = None


class TargetPoseResyncTest(unittest.TestCase):
    """Isolate topics/domain; never touch a robot or installed configuration."""

    setUpClass = fixture.PassiveWaistIntegrationTest.__dict__["setUpClass"]
    tearDownClass = fixture.PassiveWaistIntegrationTest.__dict__["tearDownClass"]
    setUp = fixture.PassiveWaistIntegrationTest.setUp
    pump = fixture.PassiveWaistIntegrationTest.pump
    target_command = fixture.PassiveWaistIntegrationTest.target_command
    assert_target = fixture.PassiveWaistIntegrationTest.assert_target

    def tearDown(self):
        """Preserve node diagnostics before the shared fixture removes its tempdir."""
        if self.log is not None:
            self.log.flush()
            destination = Path("/tmp") / (
                f"dagger-resync-{self._testMethodName}-{self.process.pid}.log")
            shutil.copyfile(Path(self.temp.name) / "node.log", destination)
        fixture.PassiveWaistIntegrationTest.tearDown(self)

    def launch(self, model="MZ2603_V1.0"):
        """Retain production geometry and select each waist's actual schema."""
        config = yaml.safe_load((Path(ARGS.source) /
            ("test/fixtures/hotel" if model.startswith("MZ2603") else "config") / model / "analytic_ik_service_node.yaml").read_text())
        general = config["general_config"]
        general.update(
            initial_from_body_state=True, initial_at_qpos=False,
            initial_from_rosbag=False, body_state_topic="/passive_test/body",
            ik_joint_cmd_topic="/passive_test/cmd",
            ik_joint_trajectory_cmd_topic="/passive_test/trajectory",
            ik_result_topic="/passive_test/result",
            target_pose_topic="/passive_test/pose",
            target_pose_topics=["/passive_test/pose"],
            target_gripper_topic="/passive_test/gripper",
            target_gripper_topics=["/passive_test/gripper"],
            reset_action_name="", waist_control_mode="operator_passive",
            waist1_enabled=True, waist2_enabled=True, waist3_enabled=True,
            target_pose_resync_timeout_sec=0.3)
        if model.startswith("MZ2501"):
            general.pop("waist1_enabled", None)
            general.update(waist_control_mode="operator_active", waist1_mode="active")
            self.joints = yaml.safe_load((Path(ARGS.source) /
                "test/fixtures/mz2501_v1_2_urdf_chain.yaml").read_text())["joints"]
        self.target_link = 8 if model.startswith("MZ2501") else 9
        self.config = config
        self.feedback = (list(general["reset_home_waist_qpos"])
                         + general["reset_home_left_qpos"]
                         + general["reset_home_right_qpos"])
        if model.startswith("MZ2501"):
            # Bend away from the intentionally reach-clamped reset home; this
            # changes only synthetic feedback, never production geometry/limits.
            self.feedback[6] = self.feedback[13] = -0.85
        (Path(self.temp.name) / "analytic_ik_service_node.yaml").write_text(
            yaml.safe_dump(config, sort_keys=False))
        self.log = (Path(self.temp.name) / "node.log").open("w")
        self.process = subprocess.Popen(
            [ARGS.executable, "--cfg-dir", self.temp.name],
            stdout=self.log, stderr=subprocess.STDOUT)
        self.pump(21.0)
        self.assertGreater(self.pose_pub.get_subscription_count(), 0)
        self.commands.clear()

    def fk(self, positions, side):
        """Compose original URDF joints, including the hotel prismatic lift."""
        angles = dict(zip(fixture.NAMES, positions))
        transforms = {"base_link": np.eye(4)}
        for joint in self.joints:
            origin = np.eye(4)
            origin[:3, :3] = Rotation.from_euler("xyz", joint["rpy"]).as_matrix()
            origin[:3, 3] = joint["xyz"]
            motion = np.eye(4)
            axis = np.asarray(joint["axis"], dtype=float)
            value = angles.get(joint["name"], 0.0)
            if joint.get("type") == "prismatic":
                motion[:3, 3] = axis * value
            else:
                motion[:3, :3] = Rotation.from_rotvec(axis * value).as_matrix()
            transforms[joint["child"]] = transforms[joint["parent"]] @ origin @ motion
        return transforms[f"{side}arm0{self.target_link}_link"]

    def targets(self, positions):
        """Build both body targets from the independent original URDF chain."""
        return [self.fk(positions, side) for side in ("L", "R")]

    def send_pose(self, targets):
        """Send one event with no waist target and no implicit feedback update."""
        self.pose_pub.publish(PoseArray(poses=[
            fixture.pose_message(targets[0]), fixture.pose_message(targets[1]),
            fixture.invalid_pose()]))

    def assert_feedback_reference(self, command, feedback):
        """Require finite first output and continuity relative to actual joints."""
        self.assertTrue(all(math.isfinite(q) for q in command[:17]),
                        "masked output cannot prove successful resynchronization")
        arm_delta = max(abs(a - b) for a, b in zip(command[3:17], feedback[3:17]))
        waist_delta = max(abs(a - b) for a, b in zip(command[:3], feedback[:3]))
        print(f"rotation feedback restart: arm_delta={arm_delta:.9f} rad "
              f"waist_delta={waist_delta:.9f} rad", flush=True)
        self.assertLessEqual(arm_delta, 0.10001,
                            "first resumed arms still reference old IK commands")
        # The search radius is 0.04 rad. A displaced feedback yaw of 0.16
        # distinguishes its rebuilt center from the old zero-yaw command.
        self.assertLessEqual(waist_delta, 0.04001,
                             "passive waist center did not follow actual feedback")

    def test_interruption_feedback_gate_and_event_lifetime(self):
        """Recover changed joints, reject stale/bad feedback, preserve grippers."""
        self.launch()
        initial = self.target_command(*self.targets(self.feedback))
        self.assertTrue(all(math.isfinite(q) for q in initial[:17]),
                        "initial pose must establish a real published reference")
        changed = list(self.feedback)
        changed[0] = 0.16
        changed[6] -= 0.35
        changed[13] += 0.35
        self.feedback = changed
        self.pump(0.4)
        resumed = self.target_command(*self.targets(changed))
        self.assert_feedback_reference(resumed, changed)

        # The 100 ms gate belongs to recovery only. A continuous pose stream
        # must retain its existing reference even when feedback ages past it.
        count = len(self.commands)
        self.feedback = None
        self.pump(0.14)
        self.send_pose(self.targets(changed))
        self.pump(0.07)
        self.assertEqual(len(self.commands), count + 1,
                         "continuous pose with old feedback produced no output")
        continuous = self.commands[-1]
        self.assertTrue(all(math.isfinite(continuous[name]) for name in fixture.NAMES),
                        "100 ms feedback gate incorrectly applied without interruption")
        self.feedback = changed

        # Fresh feedback alone must not produce another command or consume the
        # next target. An interruption with stale feedback keeps recovery pending.
        count = len(self.commands)
        self.pump(0.4)
        self.assertEqual(len(self.commands), count, "feedback caused target replay")
        self.feedback = None
        self.pump(0.14)
        self.send_pose(self.targets(changed))
        self.pump(0.12)
        self.assertEqual(len(self.commands), count + 1,
                         "one rejected pose must preserve its gripper-only event")
        self.assertTrue(all(math.isnan(self.commands[-1][name])
                            for name in fixture.NAMES),
                        "feedback older than 100 ms allowed arm or waist recovery")
        count = len(self.commands)

        # A valid then malformed latest frame cannot borrow the valid frame's
        # fresh timestamp to pass recovery. Keep automatic feedback disabled.
        self.body_pub.publish(JointState(name=fixture.NAMES, position=changed))
        self.pump(0.025)
        self.body_pub.publish(JointState(name=fixture.NAMES[:-1], position=changed[:-1]))
        self.pump(0.025)
        self.send_pose(self.targets(changed))
        self.pump(0.12)
        self.assertEqual(len(self.commands), count + 1,
                         "one malformed-feedback pose generated repeated events")
        self.assertTrue(all(math.isnan(self.commands[-1][name])
                            for name in fixture.NAMES),
                        "latest malformed feedback allowed arm or waist recovery")
        count = len(self.commands)

        self.gripper_pub.publish(JointState(
            name=["Lgripper_Joint", "Rgripper_Joint"], position=[0.27, 0.73]))
        deadline = time.monotonic() + 2.0
        while len(self.commands) == count and time.monotonic() < deadline:
            self.pump(0.01)
        self.assertEqual(len(self.commands), count + 1,
                         "pending recovery suppressed independent gripper event")
        gripper = self.commands[-1]
        self.assertTrue(all(math.isnan(gripper[name]) for name in fixture.NAMES),
                        "gripper event replayed cached robot joints")
        self.assertAlmostEqual(gripper["Lgripper_Joint"], 0.27, places=5)
        self.assertAlmostEqual(gripper["Rgripper_Joint"], 0.73, places=5)

        self.feedback = changed
        self.pump(0.12)
        self.assertEqual(len(self.commands), count + 1,
                         "new feedback retried a previously discarded pose")
        recovered = self.target_command(*self.targets(changed))
        self.assert_feedback_reference(recovered, changed)

        # Establish a held-right anchor, then move that hand while targets are
        # absent. Releasing the same hand again must anchor its new measured FK.
        held = self.target_command(self.targets(changed)[0], None)
        self.assertTrue(all(math.isfinite(q) for q in held[:17]))
        moved = list(changed)
        moved[0] = 0.02
        moved[13] -= 0.25
        self.feedback = moved
        expected_right = self.fk(moved, "R")
        old_right = self.fk(changed, "R")
        self.assertGreater(float(((expected_right[:3, 3] - old_right[:3, 3]) ** 2)
                                 .sum() ** 0.5), 0.01,
                           "held fixture must distinguish the old and new anchors")
        self.pump(0.4)
        held_resumed = self.target_command(self.targets(moved)[0], None)
        self.assert_feedback_reference(held_resumed, moved)
        self.assert_target(held_resumed, expected_right, "R")

    def test_hotel_lift_active_resume_from_feedback(self):
        """Verify hotel arm restart and retain the independent active lift goal."""
        self.launch("MZ2501_V1.2")
        # Undo only the waist input alignment so the valid angular request is
        # zero; the requested lift remains independent of measured feedback.
        waist = np.eye(4)
        waist[2, 3] = 0.21
        waist = waist @ np.linalg.inv(np.asarray(
            self.config["waist_shoulder"]["target_pose_link8_T_ee"], dtype=float))
        initial = self.target_command(*self.targets(self.feedback), waist=waist)
        self.assertTrue(all(math.isfinite(q) for q in initial[:17]),
                        "hotel initial reference must be a real finite command")
        moved = list(self.feedback)
        moved[0] = 0.18
        moved[6] -= 0.35
        moved[13] -= 0.35
        self.feedback = moved
        self.pump(0.4)
        resumed = self.target_command(*self.targets(moved), waist=waist)
        self.assertTrue(all(math.isfinite(q) for q in resumed[:17]),
                        "hotel resumed output must not mask failed arms")
        arm_delta = max(abs(a - b) for a, b in zip(resumed[3:17], moved[3:17]))
        print(f"hotel feedback restart: arm_delta={arm_delta:.9f} rad "
              f"lift_command={resumed[0]:.6f} m feedback={moved[0]:.6f} m",
              flush=True)
        self.assertLessEqual(arm_delta, 0.10001,
                             "hotel arms restarted from cached IK commands")
        self.assertAlmostEqual(resumed[0], 0.21, places=5,
                               msg="resync replaced the active lift target with feedback")
        self.assertAlmostEqual(resumed[1], 0.0, places=5)
        self.assertAlmostEqual(resumed[2], 0.0, places=5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--executable", required=True)
    parser.add_argument("--source", required=True)
    ARGS, remaining = parser.parse_known_args()
    fixture.ARGS = ARGS
    unittest.main(argv=[__file__] + remaining)
