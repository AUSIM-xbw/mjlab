#!/usr/bin/env python3
"""Regression checks for the shared-timeline YAML audit."""
import importlib.util
import shutil
import tempfile
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location(
    "config_validator", ROOT / "tools/validate_controller_configs.py")
VALIDATOR = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(VALIDATOR)


class ConfigValidatorTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        for name in ("config", "src", "launch"):
            shutil.copytree(ROOT / name, self.root / name)

    def mutate(self, profile, change):
        path = self.root / "config" / profile / "controller.yaml"
        document = yaml.safe_load(path.read_text())
        change(document["/**"]["ros__parameters"])
        path.write_text(yaml.safe_dump(document))

    def failures(self):
        return VALIDATOR.validate(self.root)["failures"]

    def test_current_profiles(self):
        self.assertEqual(self.failures(), [])

    def test_model_gripper_delays_are_independent(self):
        self.mutate("MZ2501_V1.2", lambda p: p["trajectory_mpc"]["model"]["groups"]
                    ["right_gripper"].update(playback_delay_sec=.04))
        self.assertEqual(self.failures(), [])

    def test_invalid_gripper_delay_is_rejected(self):
        for delay in (-.08, 31., float("nan")):
            with self.subTest(delay=delay):
                self.mutate("MZ2501_V1.2", lambda p: p["trajectory_mpc"]["model"]["groups"]
                            ["left_gripper"].update(playback_delay_sec=delay))
                self.assertTrue(any("invalid group delay for left_gripper" in error
                                    for error in self.failures()))

    def test_hotel_v10_parameters_match_v12(self):
        profiles = [yaml.safe_load((self.root / "config" / profile / "controller.yaml").read_text())
                    for profile in ("MZ2501_V1.0", "MZ2501_V1.2")]
        self.assertEqual(profiles[0], profiles[1])

    def test_unknown_parameter_is_rejected(self):
        self.mutate("MZ2603_V1.0", lambda p: p.update(unknown_control_parameter=1))
        self.assertTrue(any("undeclared keys" in error for error in self.failures()))

    def test_invalid_mpc_limit_is_rejected(self):
        self.mutate("MZ2603_V1.0", lambda p: p["trajectory_mpc"]["common"]["joints"]
                    ["Waist2_Joint"].update(max_acceleration=-1))
        self.assertTrue(any("invalid MPC limits" in error for error in self.failures()))

    def test_mz2603_profiles_are_audited(self):
        report = VALIDATOR.validate(self.root)
        for robot in ("MZ2603_V1.0", "MZ2603_V1.1"):
            self.assertIn(robot, report["profiles"])

    def test_mz2603_waist2_requires_mpc_and_inherited_delay(self):
        for robot in ("MZ2603_V1.0", "MZ2603_V1.1"):
            for mode in ("teleop", "model"):
                with self.subTest(robot=robot, mode=mode):
                    self.mutate(robot, lambda p: p["trajectory_mpc"][mode].update(
                        groups={"waist2": {"type": "linear_position"}}))
                    self.assertTrue(any(f"{robot}/{mode}: invalid waist pipeline for Waist2_Joint"
                                        in error for error in self.failures()))
                    self.mutate(robot, lambda p: p["trajectory_mpc"][mode]["groups"]
                                ["waist2"].update(type="acceleration_limited", playback_delay_sec=.01))
                    self.assertTrue(any(f"{robot}/{mode}: Waist2_Joint requires a -1.0 s playback delay"
                                        in error for error in self.failures()))
                    self.mutate(robot, lambda p: p["trajectory_mpc"][mode]["groups"]
                                ["waist2"].update(playback_delay_sec=-1.0))
                    self.assertEqual(self.failures(), [])

    def test_mz2603_waist1_and_waist3_require_mpc_and_inherited_delay(self):
        for robot in ("MZ2603_V1.0", "MZ2603_V1.1"):
            for name in ("waist1", "waist3"):
                with self.subTest(robot=robot, group=name):
                    self.mutate(robot, lambda p: p["trajectory_mpc"]["teleop"].update(
                        groups={name: {"type": "linear_position"}}))
                    self.assertTrue(any("invalid waist pipeline" in error for error in self.failures()))
                    self.mutate(robot, lambda p: p["trajectory_mpc"]["teleop"]["groups"]
                                [name].update(type="acceleration_limited", playback_delay_sec=0.0))
                    self.assertTrue(any("requires a -1.0 s playback delay" in error
                                        for error in self.failures()))
                    self.mutate(robot, lambda p: p["trajectory_mpc"]["teleop"]["groups"]
                                [name].update(playback_delay_sec=-1.0))
                    self.assertEqual(self.failures(), [])

    def test_hotel_waist1_requires_mpc_and_independent_delay(self):
        self.mutate("MZ2501_V1.2", lambda p: p["trajectory_mpc"]["teleop"].update(
                    groups={"waist1": {"type": "linear_position"}}))
        self.assertTrue(any("invalid waist pipeline" in error for error in self.failures()))
        self.mutate("MZ2501_V1.2", lambda p: p["trajectory_mpc"]["teleop"]["groups"]
                    ["waist1"].update(type="acceleration_limited", playback_delay_sec=-1))
        self.assertTrue(any("independent playback delay" in error for error in self.failures()))

    def test_hotel_waist1_delay_can_be_tuned_independently(self):
        self.mutate("MZ2501_V1.2", lambda p: p["trajectory_mpc"]["teleop"].update(
                    groups={"waist1": {"playback_delay_sec": .075}}))
        self.assertEqual(self.failures(), [])

    def test_hotel_waist2_keeps_zero_delay_linear_pipeline(self):
        self.mutate("MZ2501_V1.2", lambda p: p["trajectory_mpc"]["teleop"].update(
                    groups={"waist2": {"type": "acceleration_limited", "playback_delay_sec": .065}}))
        self.assertTrue(any("invalid waist pipeline" in error for error in self.failures()))

    def test_duplicate_yaml_key_is_rejected(self):
        path = self.root / "config/MZ2603_V1.0/controller.yaml"
        path.write_text(path.read_text() + "\n    force_mode: false\n")
        self.assertTrue(any("duplicate YAML key" in error for error in self.failures()))

    def test_model_delay_does_not_constrain_connection_threshold(self):
        self.mutate("MZ2501_V1.2", lambda p: p["trajectory_mpc"]["model"]
                    .update(connect_time_theshold=.02))
        self.assertEqual(self.failures(), [])

    def test_signed_profile_delays(self):
        for delay in (-30., -1., -.08, 0., .001, .04, .095, 30.):
            with self.subTest(delay=delay):
                self.mutate("MZ2501_V1.2", lambda p: p["trajectory_mpc"]["model"]
                            .update(playback_delay_sec=delay))
                self.assertEqual(self.failures(), [])

    def test_invalid_signed_profile_delays(self):
        for delay in (-30.001, 30.001, float("nan"), float("inf"), -float("inf")):
            with self.subTest(delay=delay):
                self.mutate("MZ2501_V1.2", lambda p: p["trajectory_mpc"]["model"]
                            .update(playback_delay_sec=delay))
                self.assertTrue(any("model: invalid shared MPC playback timing" in error
                                    for error in self.failures()))

    def test_both_modes_are_required(self):
        self.mutate("MZ2501_V1.2", lambda p: p["trajectory_mpc"].pop("model"))
        self.assertTrue(any("requires teleop and model" in error for error in self.failures()))

    def test_joint_ownership_must_match(self):
        self.mutate("MZ2501_V1.2", lambda p: p["trajectory_mpc"]["model"].update(
                    active_joint_groups=[g for g in p["trajectory_mpc"]["common"]["active_joint_groups"]
                                         if g != "left_arm"]))
        self.assertTrue(any("must own the same joints" in error for error in self.failures()))

    def test_mode_joint_override_preserves_other_common_limits(self):
        self.mutate("MZ2501_V1.2", lambda p: p["trajectory_mpc"]["model"].update(
                    joints={"Larm1_Joint": {"max_velocity": 2.0}}))
        self.assertEqual(self.failures(), [])

    def test_unknown_common_parameter_is_rejected(self):
        self.mutate("MZ2501_V1.2", lambda p: p["trajectory_mpc"]["common"].update(unknown_mpc_option=1))
        self.assertTrue(any("undeclared keys" in error for error in self.failures()))

    def test_full_profiles_without_common_are_still_supported(self):
        def expand(p):
            profiles = p["trajectory_mpc"]
            common = profiles.pop("common")
            for mode in ("teleop", "model"):
                profiles[mode] = VALIDATOR.merge_profile(common, profiles[mode])
        for robot in VALIDATOR.PROFILES:
            self.mutate(robot, expand)
        self.assertEqual(self.failures(), [])


if __name__ == "__main__":
    unittest.main()
