#!/usr/bin/env python3
"""Validate controller YAML schema, parameter ownership and machine profiles."""

import argparse
import hashlib
import json
import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import yaml


PROFILES = (
    "MZ2501_V0.5", "MZ2501_V1.0", "MZ2501_V1.2", "MZ2603_V1.0", "MZ2603_V1.1")
MZ2603_PROFILES = {"MZ2603_V1.0", "MZ2603_V1.1"}
BODY_JOINTS = {
    "Waist1_Joint", "Waist2_Joint", "Waist3_Joint",
    *(f"Larm{i}_Joint" for i in range(1, 8)),
    "Lgripper_Joint",
    *(f"Rarm{i}_Joint" for i in range(1, 8)),
    "Rgripper_Joint", "Head1_Joint", "Head2_Joint",
}
STEER_JOINTS = {
    "LFSteer_Joint", "RFSteer_Joint", "RRSteer_Joint", "LRSteer_Joint"}
LIMIT_FIELDS = {"q_min", "q_max", "dq_max", "ddq_max"}
DELTA_FIELDS = {"lower", "upper"}
# WB now tracks q/v; this historical YAML key is accepted but has no runtime effect.
IGNORED_LEGACY_PARAMETERS = {"whole_body_mpc.jerk_mpc.acceleration_weight"}


class UniqueKeyLoader(yaml.SafeLoader):
    pass


def unique_mapping(loader, node, deep=False):
    result = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in result:
            raise ValueError(f"duplicate YAML key: {key}")
        result[key] = loader.construct_object(value_node, deep=deep)
    return result


UniqueKeyLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, unique_mapping)


def leaf_paths(value, prefix=""):
    if isinstance(value, dict):
        for key, child in value.items():
            name = f"{prefix}.{key}" if prefix else str(key)
            yield from leaf_paths(child, name)
    else:
        yield prefix


def dynamic_parameter(path):
    parts = path.split(".")
    if parts[:2] == ["whole_body_mpc", "jerk_mpc"] and len(parts) == 3:
        return parts[2] in {
            "position_weight", "terminal_position_weight", "jerk_weight", "max_jerk",
            "velocity_weight", "max_publish_gap_sec", "max_solve_age_sec",
            "reference_extension_sec", "reference_old_plan_grace_sec", "safety_assumed_delay_sec",
            "safety_max_feedback_age_sec", "solve_time_limit_sec"}
    if parts[0] == "trajectory_mpc":
        if len(parts) < 3 or parts[1] not in {"common", "teleop", "model"}:
            return False
        tail = ".".join(parts[2:])
        return tail in {"playback_delay_sec", "connect_time_theshold", "max_points",
                        "reference_trace.path", "reference_trace.max_rows", "reference_trace.stride"} or \
            dynamic_parameter("viservo.force_control." + tail)
    if parts[0] == "batch_trajectory":
        return path in {"batch_trajectory.enabled", "batch_trajectory.connect_time_theshold",
                        "batch_trajectory.max_points", "batch_trajectory.shared_timeline.playback_delay_sec",
                        "batch_trajectory.reference_trace.path",
                        "batch_trajectory.reference_trace.max_rows", "batch_trajectory.reference_trace.stride"}
    if len(parts) == 4 and parts[:2] == ["whole_body_mpc", "joint_limits"]:
        return parts[2] in BODY_JOINTS and parts[3] in LIMIT_FIELDS
    if len(parts) == 5 and parts[:3] == [
            "whole_body_mpc", "trajectory_position_clamp", "delta"]:
        return parts[3] in BODY_JOINTS and parts[4] in DELTA_FIELDS
    if len(parts) == 3 and parts[0] == "steer_joint_limits":
        return parts[1] in STEER_JOINTS and parts[2] in {"min", "max"}
    if path == "urdf_path":
        return True
    if parts[0] == "forcectrl_processor":
        if parts[1:] == ["dynamics_calibration", "enabled"]:
            return True
        if len(parts) == 4 and parts[1:3] == ["dynamics_calibration", "inertial_parameters"]:
            return parts[3] in {f"{side}arm{i}_Joint" for side in ("L", "R") for i in range(1, 8)}
        if len(parts) == 4 and parts[1] == "joints":
            return parts[2] in BODY_JOINTS and parts[3] in {"kp", "kd", "ki", "iq_min", "iq_max", "max_command_acceleration"}
        if len(parts) == 3 and parts[1] == "computed_torque":
            return parts[2] in {"enabled", "max_state_age_sec", "ki", "iq_min", "iq_max"}
        return path in {
            "forcectrl_processor.enabled", "forcectrl_processor.dynamics_mode",
            "forcectrl_processor.context_joints", "forcectrl_processor.use_target_waist_context",
            "forcectrl_processor.waist_feedforward.enabled",
            "forcectrl_processor.waist_feedforward.spring_total_force_n",
            "forcectrl_processor.body_state_timeout_sec",
            "forcectrl_processor.momentum_observer.observer_bandwidth_hz",
            "forcectrl_processor.momentum_observer.reset_dt_sec",
            "forcectrl_processor.residual_compensation.enabled",
            "forcectrl_processor.residual_compensation.compensation_gain",
            "forcectrl_processor.residual_compensation.max_torque_fraction_of_effort_limit",
            "forcectrl_processor.residual_compensation.max_rate_fraction_of_effort_limit_per_sec",
        }
    if parts[:2] == ["viservo", "force_control"]:
        tail = parts[2:]
        if len(tail) == 1:
            return tail[0] in {
                "target_timeout_sec", "body_state_timeout_sec",
                "active_joint_groups"}
        if tail[0] == "timing" and len(tail) == 2:
            return tail[1] in {
                "dt1_sec", "dt2_sec", "input_period_sec", "control_period_sec",
                "prediction_period_sec", "prediction_horizon_sec", "sample_time_mode",
                "stamp_tolerance_sec", "missing_sample_policy", "sample_wait_tolerance_sec",
                "preview_buffer_margin_sec"}
        if tail[0] == "acceleration_mpc" and len(tail) == 2:
            return tail[1] in {
                "position_weight", "velocity_weight", "acceleration_weight",
                "acceleration_change_weight", "max_horizon_steps", "max_iterations",
                "tolerance", "time_limit_sec"}
        if tail[0] == "groups" and len(tail) == 3:
            return tail[1] in {
                "left_arm", "right_arm", "left_gripper", "right_gripper", "waist",
                "waist1", "waist2", "waist3", "head1", "head2"} and \
                tail[2] in {"type", "joints", "playback_delay_sec"}
        if tail[0] == "joints" and len(tail) == 3:
            return tail[1] in BODY_JOINTS and tail[2] in {
                "max_velocity", "max_acceleration", "stopping_distance_enabled",
                "stopping_position_margin"}
    return False


def finite_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def merge_profile(common, mode):
    """Inherit mapping leaves; scalar values and joint arrays are replaced."""
    merged = dict(common)
    for key, value in mode.items():
        merged[key] = merge_profile(merged[key], value) if \
            isinstance(merged.get(key), dict) and isinstance(value, dict) else value
    return merged


def validate(root, mz2603_urdf=None):
    failures = []
    configs = {}
    for profile in PROFILES:
        path = root / "config" / profile / "controller.yaml"
        if not path.is_file():
            failures.append(f"missing profile: {profile}")
            continue
        try:
            document = yaml.load(path.read_text(encoding="utf-8"), Loader=UniqueKeyLoader)
            params = document["/**"]["ros__parameters"]
        except Exception as error:
            failures.append(f"{profile}: YAML parse failed: {error}")
            continue
        configs[profile] = params

    source_paths = [
        root / "src/mpc_parameter_wiring.cpp",
        root / "src/mpc_chain_parameter_loading.cpp",
        root / "src/controller_parameter_loader.cpp",
        root / "src/chassis_parameter_loader.cpp",
        root / "src/wheel_odom.cpp",
        root / "src/mpc.cpp",
    ]
    declaration_text = (root / "src/mpc_parameter_wiring.cpp").read_text(encoding="utf-8")
    declaration_text += (root / "src/wheel_odom.cpp").read_text(encoding="utf-8")
    declared = set(re.findall(
        r'(?:declare_parameter|declare_if_absent)\(\s*"([^"]+)"', declaration_text))
    loader_text = "\n".join(path.read_text(encoding="utf-8") for path in source_paths)

    profile_reports = {}
    for profile, params in configs.items():
        urdf_path = params.get("urdf_path")
        if not isinstance(urdf_path, str) or not urdf_path.strip():
            failures.append(f"{profile}: urdf_path must be a non-empty string")

        leaves = sorted(set(leaf_paths(params)))
        undeclared = [path for path in leaves
                      if path not in IGNORED_LEGACY_PARAMETERS
                      and path not in declared and not dynamic_parameter(path)]
        unconsumed = [path for path in leaves
                      if path not in IGNORED_LEGACY_PARAMETERS
                      and path not in loader_text and not dynamic_parameter(path)]
        if undeclared:
            failures.append(f"{profile}: undeclared keys: {undeclared}")
        if unconsumed:
            failures.append(f"{profile}: unconsumed keys: {unconsumed}")

        limits = params.get("whole_body_mpc", {}).get("joint_limits", {})
        if set(limits) != BODY_JOINTS:
            failures.append(
                f"{profile}: joint set missing={sorted(BODY_JOINTS-set(limits))} "
                f"extra={sorted(set(limits)-BODY_JOINTS)}")
        for joint, values in limits.items():
            if set(values) != LIMIT_FIELDS:
                failures.append(f"{profile}: {joint} limit fields invalid")
                continue
            if not all(finite_number(value) for value in values.values()):
                failures.append(f"{profile}: {joint} has non-finite limit")
            if values["q_min"] >= values["q_max"]:
                failures.append(f"{profile}: {joint} q_min >= q_max")
            if values["dq_max"] < 0.0 or values["ddq_max"] < 0.0:
                failures.append(f"{profile}: {joint} has negative velocity limit")

        callback_clamp = params.get("whole_body_mpc", {}).get(
            "trajectory_position_clamp", {})
        if callback_clamp and callback_clamp.get("use_comm_proxy_limits") not in (True, False):
            failures.append(
                f"{profile}: trajectory_position_clamp.use_comm_proxy_limits "
                "must be boolean when configured")
        delta = callback_clamp.get("delta", {})
        if not set(delta) <= BODY_JOINTS:
            failures.append(
                f"{profile}: delta has unknown joints "
                f"{sorted(set(delta)-BODY_JOINTS)}")
        if callback_clamp.get("use_comm_proxy_limits", False) and not delta:
            failures.append(f"{profile}: enabled trajectory clamp has no delta entries")
        for joint, values in delta.items():
            if set(values) != DELTA_FIELDS:
                failures.append(
                    f"{profile}: {joint} delta fields invalid")
                continue
            if not all(finite_number(value) for value in values.values()):
                failures.append(
                    f"{profile}: {joint} has non-finite delta")

        steer = params.get("steer_joint_limits", {})
        if set(steer) != STEER_JOINTS:
            failures.append(f"{profile}: steering joint set invalid")
        for joint, values in steer.items():
            if set(values) != {"min", "max"} or values["min"] >= values["max"]:
                failures.append(f"{profile}: {joint} steering limit invalid")

        signs = params.get("hub_velocity_direction_signs")
        if not isinstance(signs, list) or len(signs) != 4 or any(
                value not in (-1, 1) for value in signs):
            failures.append(f"{profile}: hub direction signs invalid")
        if params.get("omega_z_direction_sign") not in (-1, 1):
            failures.append(f"{profile}: omega direction sign invalid")
        if params.get("pure_rotation_steer_lock_enabled") is not True:
            failures.append(
                f"{profile}: pure_rotation_steer_lock_enabled must be explicitly true")
        if params.get("odom_topic") != "/LIO/global_vehicle":
            failures.append(f"{profile}: odom_topic must be /LIO/global_vehicle")
        for key in ("osqp_solve_rate_limit", "publish_rate"):
            if not finite_number(params.get(key)) or params[key] <= 0:
                failures.append(f"{profile}: {key} must be positive")

        profile_reports[profile] = {
            "leaf_keys": len(leaves),
            "ignored_legacy_parameters": sorted(set(leaves) & IGNORED_LEGACY_PARAMETERS),
            "joint_limits": len(limits),
            "odom_topic": params.get("odom_topic"),
            "wb_smoothing": params.get("whole_body_mpc", {}).get(
                "direct_cmd_vel_smoothing", {}).get("enabled"),
            "viservo_smoothing": params.get("viservo", {}).get(
                "direct_cmd_vel_smoothing", {}).get("enabled"),
            "model_x": params.get("model_x_steer", {}).get("enabled"),
            "relative_mode": params.get("whole_body_mpc", {}).get(
                "relative_mode", {}).get("enabled"),
            "viservo_backend": "force" if params.get("force_mode", False) else "pd",
            "force_effort": params.get("force_mode", False),
        }

    for robot, params in configs.items():
        variants = params.get("trajectory_mpc")
        if variants is None:
            variants = {"legacy": params.get("viservo", {}).get("force_control", {})}
        elif set(variants) - {"common"} != {"teleop", "model"}:
            failures.append(f"{robot}: trajectory_mpc requires teleop and model")
            continue
        else:
            common = variants.get("common", {})
            if not isinstance(common, dict) or any(
                    not isinstance(variants[mode], dict) for mode in ("teleop", "model")):
                failures.append(f"{robot}: trajectory_mpc common and modes must be mappings")
                continue
            variants = {mode: merge_profile(common, variants[mode]) for mode in ("teleop", "model")}
        if "trajectory_mpc" in params and (params.get("viservo", {}).get("force_control") or
                set(params.get("batch_trajectory", {})) - {"enabled"}):
            failures.append(f"{robot}: mixed legacy and trajectory_mpc tuning")
        owned = []
        for mode, force in variants.items():
            profile = f"{robot}/{mode}"
            groups = force.get("groups", {})
            active = force.get("active_joint_groups", [])
            seen = set()
            for name in active:
                group = groups.get(name, {})
                joints = group.get("joints", [])
                if not joints or not set(joints) <= BODY_JOINTS or seen.intersection(joints):
                    failures.append(f"{profile}: invalid/overlapping force group {name}")
                seen.update(joints)
                kind = group.get("type")
                if kind not in {"acceleration_limited", "passthrough", "linear_position"}:
                    failures.append(f"{profile}: unsupported force group type {kind}")
                delay = group.get("playback_delay_sec", -1.0)
                if delay != -1:
                    if not finite_number(delay) or not 0 <= delay <= 30:
                        failures.append(f"{profile}: invalid group delay for {name}")
                if kind == "acceleration_limited":
                    for joint in joints:
                        limits = force.get("joints", {}).get(joint, {})
                        if any(not finite_number(limits.get(key)) or limits[key] <= 0
                               for key in ("max_velocity", "max_acceleration")):
                            failures.append(f"{profile}: invalid MPC limits for {joint}")
            if robot in MZ2603_PROFILES | {"MZ2501_V1.0", "MZ2501_V1.2"}:
                for number in range(1, 4):
                    name = f"waist{number}"
                    group = groups.get(name, {})
                    joint = f"Waist{number}_Joint"
                    uses_mpc = robot in MZ2603_PROFILES or number == 1
                    expected = "acceleration_limited" if uses_mpc else "linear_position"
                    if name not in active or group.get("type") != expected or group.get("joints") != [joint]:
                        failures.append(f"{profile}: invalid waist pipeline for {joint}")
                    if robot in MZ2603_PROFILES:
                        expected_delay = -1.0
                        if group.get("playback_delay_sec") != expected_delay:
                            failures.append(
                                f"{profile}: {joint} requires a {expected_delay} s playback delay")
                    elif number == 1:
                        if group.get("playback_delay_sec", -1) == -1:
                            failures.append(f"{profile}: {joint} requires an independent playback delay")
                    elif group.get("playback_delay_sec") != 0.0:
                        failures.append(f"{profile}: {joint} must use zero-delay interpolation")
            owned.append(seen)
            if params.get("force_mode") and params.get("batch_trajectory", {}).get("enabled"):
                timing = force.get("timing", {})
                horizon = timing.get("prediction_horizon_sec", 3 * timing.get("input_period_sec", .02))
                period = timing.get("control_period_sec", .02)
                margin = timing.get("preview_buffer_margin_sec", .02)
                delay = force.get("playback_delay_sec", params.get("batch_trajectory", {}).get("shared_timeline", {}).get("playback_delay_sec"))
                threshold = force.get("connect_time_theshold", params.get("batch_trajectory", {}).get("connect_time_theshold", .02))
                if timing.get("sample_time_mode") != "timestamp_buffered":
                    failures.append(f"{profile}: shared trajectory requires timestamp_buffered")
                if not all(finite_number(x) for x in (period, horizon, margin, delay, threshold)) or \
                        period <= 0 or horizon < period or margin < 0 or threshold < 0 or \
                        not -30 <= delay <= 30:
                    failures.append(f"{profile}: invalid shared MPC playback timing")
                if horizon + margin >= force.get("target_timeout_sec", .3):
                    failures.append(f"{profile}: preview coverage must be below target timeout")
        if owned and any(joints != owned[0] for joints in owned[1:]):
            failures.append(f"{robot}: teleop/model must own the same joints")

    expected_flags = {
        "MZ2501_V0.5": (False, False, False, False),
        "MZ2501_V1.0": (True, True, True, False),
        "MZ2501_V1.2": (True, True, True, False),
        "MZ2603_V1.0": (True, True, True, False),
        "MZ2603_V1.1": (True, True, True, False),
    }
    for profile, expected in expected_flags.items():
        report = profile_reports.get(profile)
        if report is None:
            continue
        actual = (report["wb_smoothing"], report["viservo_smoothing"],
                  report["model_x"], report["relative_mode"])
        if actual != expected:
            failures.append(f"{profile}: feature flags {actual} != {expected}")

    expected_force = {
        "MZ2501_V0.5": ("pd", False),
        "MZ2501_V1.0": ("force", True),
        "MZ2501_V1.2": ("force", True),
        "MZ2603_V1.0": ("force", True),
        "MZ2603_V1.1": ("force", True),
    }
    for profile, expected in expected_force.items():
        report = profile_reports.get(profile)
        if report and (report["viservo_backend"], report["force_effort"]) != expected:
            failures.append(
                f"{profile}: force flags "
                f"{(report['viservo_backend'], report['force_effort'])} != {expected}")

    mz2603 = configs.get("MZ2603_V1.0", {})
    launch_text = (root / "launch/mpc_real.launch.py").read_text(encoding="utf-8")
    if 'DeclareLaunchArgument("robot_version", default_value="MZ2603_V1.0"' not in launch_text:
        failures.append("launch default robot_version must be MZ2603_V1.0")
    mz_limits = mz2603.get("whole_body_mpc", {}).get("joint_limits", {})
    expected_mz2603 = {
        "Waist1_Joint": (-0.5, 0.5),
        "Waist2_Joint": (-0.05, 0.88),
        "Waist3_Joint": (-0.54, 0.54),
        "Rarm4_Joint": (-0.101, 2.181),
    }
    for joint, expected in expected_mz2603.items():
        values = mz_limits.get(joint, {})
        actual = tuple(values.get(key) for key in
                       ("q_min", "q_max"))
        if actual != expected:
            failures.append(f"MZ2603_V1.0: {joint} {actual} != {expected}")

    report = {
        "status": "PASS" if not failures else "FAIL",
        "profiles": profile_reports,
        "declared_literal_parameters": len(declared),
        "failures": failures,
    }
    if mz2603_urdf is not None:
        urdf_path = mz2603_urdf.resolve()
        try:
            urdf_root = ET.parse(urdf_path).getroot()
            urdf_joints = {joint.attrib["name"] for joint in urdf_root.findall("joint")}
            force_required = {
                "Waist1_Joint", "Waist2_Joint", "Waist3_Joint",
                *(f"Larm{i}_Joint" for i in range(1, 8)),
                *(f"Rarm{i}_Joint" for i in range(1, 8)),
            }
            missing_force = sorted(force_required - urdf_joints)
            missing_profile = sorted(BODY_JOINTS - urdf_joints)
            if missing_force:
                failures.append(f"MZ2603 URDF missing force joints: {missing_force}")
            report["mz2603_urdf"] = {
                "path": str(urdf_path),
                "sha256": hashlib.sha256(urdf_path.read_bytes()).hexdigest(),
                "robot_name": urdf_root.attrib.get("name"),
                "joint_count": len(urdf_joints),
                "missing_force_required_joints": missing_force,
                "missing_profile_joints": missing_profile,
                "note": "deployment URDF spells head joints Head01/Head02; force owns arms/waist only",
            }
        except Exception as error:
            failures.append(f"MZ2603 URDF validation failed: {error}")
        report["status"] = "PASS" if not failures else "FAIL"
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).parents[1])
    parser.add_argument("--report", type=Path)
    parser.add_argument("--mz2603-urdf", type=Path)
    args = parser.parse_args()
    report = validate(args.root.resolve(), args.mz2603_urdf)
    output = json.dumps(report, indent=2)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(output + "\n", encoding="utf-8")
    print(output)
    raise SystemExit(1 if report["failures"] else 0)


if __name__ == "__main__":
    main()
