#!/usr/bin/env python3
"""Launch each installed controller profile and verify its live parameters."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time


EXPECTED = {
    "MZ2501_V0.5": {"wb": "False", "model": "False", "relative": "False",
                     "backend": "pd", "force": "False"},
    "MZ2501_V1.0": {"wb": "True", "model": "True", "relative": "False",
                     "backend": "pd", "force": "False"},
    "MZ2501_V1.2": {"wb": "True", "model": "True", "relative": "False",
                     "backend": "pd", "force": "False"},
    "MZ2603_V1.0": {"wb": "True", "model": "True", "relative": "False",
                     "backend": "force", "force": "True"},
}


def ros_command(env, *args, timeout=12):
    return subprocess.run(
        ["ros2", *args], env=env, text=True, capture_output=True,
        timeout=timeout, check=False)


def parameter(env, name):
    result = ros_command(env, "param", "get", "/mpc", name)
    if result.returncode != 0:
        raise RuntimeError(f"parameter {name}: {result.stderr.strip()}")
    return result.stdout.strip().split()[-1]


def smoke(profile, domain, mz2603_urdf=None, use_default=False):
    env = os.environ.copy()
    env["ROS_DOMAIN_ID"] = str(domain)
    command = ["ros2", "launch", "mpc_controller", "mpc_real.launch.py",
               "use_sim_time:=true"]
    if not use_default:
        command.append(f"robot_version:={profile}")
    if profile == "MZ2603_V1.0" and mz2603_urdf:
        command.append(f"urdf_path:={mz2603_urdf}")
    process = subprocess.Popen(
        command,
        env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        start_new_session=True)
    log = ""
    try:
        deadline = time.monotonic() + 12.0
        nodes = []
        while time.monotonic() < deadline:
            if process.poll() is not None:
                break
            result = ros_command(env, "node", "list", timeout=4)
            nodes = result.stdout.split()
            if "/mpc" in nodes:
                break
            time.sleep(0.25)
        if "/mpc" not in nodes:
            raise RuntimeError("/mpc did not become discoverable")
        values = {
            "odom": parameter(env, "odom_topic"),
            "wb": parameter(env, "whole_body_mpc.direct_cmd_vel_smoothing.enabled"),
            "model": parameter(env, "model_x_steer.enabled"),
            "relative": parameter(env, "whole_body_mpc.relative_mode.enabled"),
            "backend": parameter(env, "viservo.upper_body_control_mode"),
            "force": parameter(env, "forcectrl_processor.enabled"),
        }
        listed = ros_command(env, "param", "list", "/mpc")
        if listed.returncode != 0:
            raise RuntimeError(f"parameter list: {listed.stderr.strip()}")
        manifest = "\n".join(sorted(listed.stdout.splitlines())).encode()
        return {
            "status": "PASS",
            "parameters": values,
            "parameter_manifest_sha256": hashlib.sha256(manifest).hexdigest(),
            "parameter_count": len(listed.stdout.splitlines()),
        }
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGINT)
        try:
            log = process.communicate(timeout=8)[0]
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            log = process.communicate()[0]
        if process.returncode not in (0, -signal.SIGINT):
            raise RuntimeError(
                f"{profile} launch exited {process.returncode}: {log[-1000:]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--domain-base", type=int, default=170)
    parser.add_argument("--mz2603-urdf", type=Path)
    args = parser.parse_args()
    profiles = {}
    failures = []
    for index, (profile, expected) in enumerate(EXPECTED.items()):
        try:
            result = smoke(profile, args.domain_base + index, args.mz2603_urdf)
            profiles[profile] = result
            values = result["parameters"]
            if values["odom"] != "/LIO/global_vehicle":
                failures.append(f"{profile}: odom={values['odom']}")
            for key, expected_value in expected.items():
                if values[key] != expected_value:
                    failures.append(
                        f"{profile}: {key}={values[key]} != {expected_value}")
        except Exception as error:
            profiles[profile] = {"status": "FAIL", "error": str(error)}
            failures.append(f"{profile}: {error}")
    try:
        default_result = smoke(
            "MZ2603_V1.0", args.domain_base + len(EXPECTED),
            args.mz2603_urdf, use_default=True)
        default_values = default_result["parameters"]
        if default_values["backend"] != "force" or default_values["force"] != "True":
            failures.append(f"default launch selected unexpected profile: {default_values}")
    except Exception as error:
        default_result = {"status": "FAIL", "error": str(error)}
        failures.append(f"default launch: {error}")
    report = {
        "status": "PASS" if not failures else "FAIL",
        "profiles": profiles,
        "default_launch": default_result,
        "failures": failures,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
