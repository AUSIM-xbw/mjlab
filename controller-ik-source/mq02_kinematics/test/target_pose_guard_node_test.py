#!/usr/bin/env python3
"""Production callback guard, with independent URDF FK and isolated local ROS."""
import argparse
import math
import os
from pathlib import Path
import subprocess
import signal
import unittest

from scipy.spatial.transform import Rotation
import yaml
import target_pose_resync_test as resync

ARGS = None


class TargetPoseGuardNodeTest(resync.TargetPoseResyncTest):
    def launch_guard(self, model, automatic):
        config = yaml.safe_load((Path(ARGS.source) / "config" / model /
                                 "analytic_ik_service_node.yaml").read_text())
        section = "auto_general_config" if automatic else "general_config"
        general = config[section]
        general.update(
            initial_from_body_state=True, initial_at_qpos=False, initial_from_rosbag=False,
            body_state_topic="/passive_test/body", ik_joint_cmd_topic="/passive_test/cmd",
            ik_joint_trajectory_cmd_topic="/passive_test/trajectory", ik_result_topic="/passive_test/result",
            target_pose_topic="/passive_test/pose", target_pose_topics=["/passive_test/pose"],
            target_gripper_topic="/passive_test/gripper", target_gripper_topics=["/passive_test/gripper"],
            reset_action_name="", enable_model_input=False, waist_control_mode="hold")
        self.config = config
        self.feedback = (list(general["reset_home_waist_qpos"]) +
                         general["reset_home_left_qpos"] + general["reset_home_right_qpos"])
        if model.startswith("MZ2501"):
            self.feedback[6] = self.feedback[13] = -0.85
        self.target_link = 8 if model.startswith("MZ2501") else 9
        fixture = "mz2501_v1_2_urdf_chain.yaml" if model.startswith("MZ2501") else "mz2603_v1_0_urdf_chain.yaml"
        self.joints = yaml.safe_load((Path(ARGS.source) / "test/fixtures" / fixture).read_text())["joints"]
        (Path(self.temp.name) / "analytic_ik_service_node.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
        self.log = (Path(self.temp.name) / "node.log").open("w")
        self.process = subprocess.Popen([ARGS.auto_executable if automatic else ARGS.executable,
                                         "--cfg-dir", self.temp.name], stdout=self.log, stderr=subprocess.STDOUT)
        self.pump(21.0)
        self.assertGreater(self.pose_pub.get_subscription_count(), 0)
        self.commands.clear()

    def exercise_guard(self, model, automatic):
        self.launch_guard(model, automatic)
        baseline = self.targets(self.feedback)
        bad = [t.copy() for t in baseline]
        bad[0][0, 3] += 0.095
        self.send_pose(bad)
        self.pump(0.1)
        self.assertEqual(len(self.commands), 0, "first target bypassed measured-FK gate")
        # No implicit retry is assumed: normal protocol must accept a new valid event.
        self.target_command(*baseline)
        count = len(self.commands)
        for _ in range(15):
            self.send_pose(bad)
            self.pump(0.04)
        self.assertEqual(len(self.commands), count, "repeated jump advanced trusted reference")
        rotated = [t.copy() for t in baseline]
        rotated[1][:3, :3] = rotated[1][:3, :3] @ Rotation.from_rotvec([0, 0, math.radians(31)]).as_matrix()
        self.send_pose(rotated)
        self.pump(0.08)
        self.assertEqual(len(self.commands), count, "orientation jump published a command")
        self.target_command(*baseline)
        # Re-enabling an arm must check current feedback rather than its old goal.
        self.target_command(None, baseline[1])
        actual = self.feedback
        self.feedback = None
        self.pump(0.15)
        count = len(self.commands)
        self.send_pose(baseline)
        self.pump(0.06)
        self.assertEqual(len(self.commands), count, "stale feedback admitted resumed hand")
        self.feedback = actual
        self.pump(0.05)
        self.target_command(*baseline)
        # Real stream gap, feedback moved beyond the old raw reference.
        moved = list(actual)
        moved[3] += 0.25
        moved[10] -= 0.25
        self.feedback = moved
        self.pump(0.4)
        self.target_command(*self.targets(moved))
        count = len(self.commands)
        self.pump(0.12)
        self.assertEqual(len(self.commands), count, "idle replayed a target")
        # Logger/stdout are buffered in the child. Read diagnostics only after
        # graceful shutdown has flushed them, not by flushing the parent's fd.
        self.process.send_signal(signal.SIGINT)
        self.process.wait(timeout=5)
        self.log.flush()
        text = (Path(self.temp.name) / "node.log").read_text()
        self.assertIn("TARGET_POSE_REJECT", text)

    def test_express_general_guard(self):
        self.exercise_guard("MZ2603_V1.0", False)

    def test_hotel_auto_guard(self):
        self.exercise_guard("MZ2501_V1.2", True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--executable", required=True)
    parser.add_argument("--auto-executable", required=True)
    parser.add_argument("--source", required=True)
    ARGS = parser.parse_args()
    os.environ["ROS_LOCALHOST_ONLY"] = "1"
    resync.ARGS = ARGS
    resync.fixture.ARGS = ARGS
    suite = unittest.TestSuite(TargetPoseGuardNodeTest(name) for name in
                               ("test_express_general_guard", "test_hotel_auto_guard"))
    raise SystemExit(not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful())
