#!/usr/bin/env python3
"""Structural tests for deterministic offline migration inputs."""

import importlib.util
import math
import tempfile
import unittest
from pathlib import Path

from nav_msgs.msg import Odometry
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory
from morphi_msgs.msg import FsmState


ROOT = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location(
    "scenarios", ROOT / "tools/create_mpc_deterministic_scenarios.py")
SCENARIOS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SCENARIOS)

ALL_SCENARIOS = (
    "ddr", "stop", "viservo", "model_x", "wb_relative", "wb_relative_no_odom",
    "wb_direct", "gripper_nan", "viservo_robustness", "force",
)


class DeterministicScenarioTest(unittest.TestCase):
    def records_for(self, scenario, topic_name):
        topics, records = SCENARIOS.build_scenario(scenario)
        topic_id = next(item[0] for item in topics if item[1] == topic_name)
        return [record for record in records if record[1] == topic_id]

    def test_all_scenarios_are_ordered_and_have_continuous_feedback(self):
        for scenario in ALL_SCENARIOS:
            with self.subTest(scenario=scenario):
                topics, records = SCENARIOS.build_scenario(scenario)
                self.assertEqual(len({item[0] for item in topics}), len(topics))
                timestamps = [item[0] for item in records]
                self.assertEqual(timestamps, sorted(timestamps))
                for name in ("/body_state", "/LIO/odom_vehicle", "/fsm_state"):
                    topic_id = next(item[0] for item in topics if item[1] == name)
                    expected = (490 if scenario == "wb_relative_no_odom" and
                                name == "/LIO/odom_vehicle" else 601)
                    self.assertEqual(sum(record[1] == topic_id for record in records),
                                     expected)

    def test_archive_bytes_are_reproducible(self):
        topics, records = SCENARIOS.build_scenario("viservo")
        with tempfile.TemporaryDirectory() as directory:
            first = Path(directory) / "first.mpcbin"
            second = Path(directory) / "second.mpcbin"
            SCENARIOS.write_archive(first, topics, records, "viservo")
            SCENARIOS.write_archive(second, topics, records, "viservo")
            self.assertEqual(SCENARIOS.sha256_file(first),
                             SCENARIOS.sha256_file(second))

    def test_viservo_covers_nan_filter_timeout_exit_and_reentry(self):
        ik_records = self.records_for("viservo", "/manual_ik_cmd")
        self.assertEqual(len(ik_records), 2)
        first = deserialize_message(ik_records[0][2], JointTrajectory)
        second = deserialize_message(ik_records[1][2], JointTrajectory)
        self.assertTrue(math.isnan(first.points[0].positions[1]))
        self.assertTrue(all(math.isfinite(value)
                            for value in second.points[0].positions))
        velocity_records = self.records_for("viservo", "/manual_cmd_vel")
        self.assertEqual([record[0] for record in velocity_records],
                         [1_000_000_000, 2_600_000_000, 4_400_000_000])

    def test_model_x_uses_wb_input_and_model_state(self):
        topics, _ = SCENARIOS.build_scenario("model_x")
        names = {item[1] for item in topics}
        self.assertIn("/mpc_trajectory", names)
        self.assertNotIn("/model/cmd_vel_viservo", names)
        record = self.records_for("model_x", "/mpc_trajectory")[0]
        trajectory = deserialize_message(record[2], JointTrajectory)
        self.assertTrue(all(value == 0.0 for point in trajectory.points
                            for value in point.positions + point.velocities))
        fsm_records = self.records_for("model_x", "/fsm_state")
        state_codes = [deserialize_message(record[2], FsmState).state_code
                       for record in fsm_records]
        self.assertEqual(state_codes[359], FsmState.STATE_MODEL)
        self.assertEqual(state_codes[360], FsmState.STATE_MOTION)
        self.assertEqual(state_codes[419], FsmState.STATE_MOTION)
        self.assertEqual(state_codes[420], FsmState.STATE_MODEL)

    def test_wb_relative_has_nonzero_origin_in_odom_and_trajectory(self):
        odom_record = self.records_for("wb_relative", "/LIO/odom_vehicle")[0]
        odom = deserialize_message(odom_record[2], Odometry)
        self.assertAlmostEqual(odom.pose.pose.position.x, 1.2)
        self.assertAlmostEqual(odom.pose.pose.position.y, -0.7)
        trajectory_record = self.records_for(
            "wb_relative", "/mpc_trajectory")[0]
        trajectory = deserialize_message(trajectory_record[2], JointTrajectory)
        self.assertEqual(
            list(trajectory.points[0].positions[:3]), [1.2, -0.7, 0.4])
        self.assertEqual(len(self.records_for("wb_relative", "/mpc_trajectory")), 2)

    def test_wb_relative_no_odom_receives_trajectory_before_first_odom(self):
        trajectory_record = self.records_for(
            "wb_relative_no_odom", "/mpc_trajectory")[0]
        odom_record = self.records_for(
            "wb_relative_no_odom", "/LIO/odom_vehicle")[0]
        self.assertLess(trajectory_record[0], odom_record[0])

    def test_wb_direct_uses_rm_ctrl_metadata_without_base_qp_joints(self):
        record = self.records_for("wb_direct", "/mpc_trajectory")[0]
        trajectory = deserialize_message(record[2], JointTrajectory)
        self.assertNotIn("base_x_joint", trajectory.joint_names)
        self.assertEqual(list(trajectory.joint_names[:3]), [
            "rm_ctrn_cmd_vel_x", "rm_ctrn_cmd_vel_y",
            "rm_ctrn_cmd_vel_yaw"])
        self.assertEqual(list(trajectory.points[0].velocities[:3]),
                         [0.24, -0.06, 0.16])

    def test_gripper_nan_is_present_in_feedback(self):
        body_record = self.records_for("gripper_nan", "/body_state")[0]
        body = deserialize_message(body_record[2], JointState)
        for joint in ("Lgripper_Joint", "Rgripper_Joint"):
            self.assertTrue(math.isnan(body.position[body.name.index(joint)]))

    def test_viservo_robustness_covers_ddq_gripper_nan_and_fast_reentry(self):
        body_records = self.records_for("viservo_robustness", "/body_state")
        body = deserialize_message(body_records[0][2], JointState)
        self.assertTrue(math.isnan(
            body.position[body.name.index("Lgripper_Joint")]))
        ik_records = self.records_for("viservo_robustness", "/manual_ik_cmd")
        self.assertEqual([record[0] for record in ik_records],
                         [1_000_000_000, 1_100_000_000, 2_050_000_000])
        velocities = [deserialize_message(record[2], JointTrajectory)
                      .points[0].velocities[0] for record in ik_records]
        self.assertEqual(velocities, [0.0, 0.1, -0.1])
        fsm_records = self.records_for("viservo_robustness", "/fsm_state")
        state_codes = [deserialize_message(record[2], FsmState).state_code
                       for record in fsm_records]
        self.assertEqual(state_codes[199], FsmState.STATE_TELEOP)
        self.assertEqual(state_codes[200], FsmState.STATE_IDLE)
        self.assertEqual(state_codes[204], FsmState.STATE_IDLE)
        self.assertEqual(state_codes[205], FsmState.STATE_TELEOP)

    def test_force_uses_production_auto_topics(self):
        topics, _ = SCENARIOS.build_scenario("force")
        names = {item[1] for item in topics}
        self.assertIn("/auto/ik_joint_trajectory/cmd", names)
        self.assertIn("/auto/cmd_vel_viservo", names)


if __name__ == "__main__":
    unittest.main()
