#!/usr/bin/env python3
"""Compare independently built main/current MZ2501 V1.2 production nodes.

Only node/topic names are overridden. Both processes receive the same messages,
including feedback, and outputs are compared exactly (NaN masks included).
Run in an unused localhost ROS domain, never the active RViz domain.
"""
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import time

import numpy as np
import rclpy
from geometry_msgs.msg import Pose, PoseArray
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import JointState
from std_msgs.msg import Int32MultiArray
from trajectory_msgs.msg import JointTrajectory
import yaml


NAMES = ([f"Waist{i}_Joint" for i in range(1, 4)]
         + [f"Larm{i}_Joint" for i in range(1, 8)]
         + [f"Rarm{i}_Joint" for i in range(1, 8)])
REPO = Path(__file__).resolve().parents[2]


def canonical(value):
    if isinstance(value, float) and math.isnan(value):
        return "NaN"
    if isinstance(value, (list, tuple)):
        return [canonical(x) for x in value]
    if isinstance(value, dict):
        return {k: canonical(v) for k, v in value.items()}
    return value


def stamp(value):
    return [value.sec, value.nanosec]


def fields(message):
    if isinstance(message, Int32MultiArray):
        return {"data": list(message.data)}
    result = {"stamp": stamp(message.header.stamp), "frame_id": message.header.frame_id}
    if isinstance(message, JointState):
        result.update(names=list(message.name), positions=list(message.position),
                      velocities=list(message.velocity), effort=list(message.effort))
    else:
        result.update(names=list(message.joint_names), points=[{
            "positions": list(p.positions), "velocities": list(p.velocities),
            "accelerations": list(p.accelerations), "effort": list(p.effort),
            "time_from_start": stamp(p.time_from_start)} for p in message.points])
    return canonical(result)


def targets(q):
    joints = yaml.safe_load((REPO / "test/fixtures/mz2501_v1_2_urdf_chain.yaml").read_text())["joints"]
    values = dict(zip(NAMES, q))
    transforms = {"base_link": np.eye(4)}
    for joint in joints:
        origin, motion = np.eye(4), np.eye(4)
        origin[:3, :3] = Rotation.from_euler("xyz", joint["rpy"]).as_matrix()
        origin[:3, 3] = joint["xyz"]
        axis = np.asarray(joint["axis"], dtype=float)
        value = values.get(joint["name"], 0.0)
        if joint.get("type") == "prismatic":
            motion[:3, 3] = axis * value
        else:
            motion[:3, :3] = Rotation.from_rotvec(axis * value).as_matrix()
        transforms[joint["child"]] = transforms[joint["parent"]] @ origin @ motion
    poses = []
    for side in "LR":
        transform = transforms[f"{side}arm08_link"]
        p = Pose()
        p.position.x, p.position.y, p.position.z = transform[:3, 3].tolist()
        p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w = (
            Rotation.from_matrix(transform[:3, :3]).as_quat().tolist())
        poses.append(p)
    waist = Pose()
    waist.position.z = float(q[0])
    waist.orientation.w = 1.0
    return poses + [waist]


def invalid_pose():
    p = Pose()
    p.position.x = float("nan")
    return p


class Replay:
    def __init__(self, args, section):
        self.args, self.section = args, section
        self.node = rclpy.create_node("hotel_parity_" + section)
        self.prefix = f"/hotel_parity_{os.getpid()}/{section}"
        self.children, self.logs, self.subs = [], [], []
        self.received = {v: {k: [] for k in ("cmd", "trajectory", "result")}
                         for v in ("main", "current")}
        self.body = self.node.create_publisher(JointState, self.prefix + "/body", 10)
        self.pose = self.node.create_publisher(PoseArray, self.prefix + "/pose", 10)
        self.gripper = self.node.create_publisher(JointState, self.prefix + "/gripper", 10)
        self.feedback = None
        self.last_feedback = 0.0
        self.records = []

    def pump(self, duration):
        deadline = time.monotonic() + duration
        while time.monotonic() < deadline:
            now = time.monotonic()
            if self.feedback is not None and now - self.last_feedback >= .01:
                self.body.publish(JointState(name=NAMES, position=[float(x) for x in self.feedback]))
                self.last_feedback = now
            rclpy.spin_once(self.node, timeout_sec=.002)
            for child in self.children:
                if child.poll() is not None:
                    raise AssertionError(f"node exited {child.returncode}; see {self.args.work}")

    def launch(self):
        filename = "config/MZ2501_V1.2/analytic_ik_service_node.yaml"
        roots = [yaml.safe_load((base / filename).read_text())
                 for base in (self.args.main_source, REPO)]
        # Selection schema changes are checked separately; numerical and general
        # fields must match before any temporary I/O overrides are applied.
        for key in ("waist_shoulder", "left_arm", "right_arm", "shoulder_offset",
                    "self_collision_check", "solver_params", "links", "head_control", "head_follow_hand"):
            assert roots[0].get(key) == roots[1].get(key), f"config differs: {key}"
        old, new = copy.deepcopy(roots[0][self.section]), roots[1][self.section]
        if old.pop("run_whole_body", False):
            raise AssertionError("reference selects WBC")
        assert old == new, f"production general config differs: {self.section}"
        cfg = roots[0][self.section]
        self.feedback = cfg["reset_home_waist_qpos"] + cfg["reset_home_left_qpos"] + cfg["reset_home_right_qpos"]
        executable = ("auto_" if self.section.startswith("auto") else "") + "analytic_ik_service_node"
        for version, root, build in zip(("main", "current"), roots,
                                        (self.args.main_build, self.args.current_build)):
            general = root[self.section]
            general.update(node_name=f"parity_{version}_{self.section}",
                           body_state_topic=self.prefix + "/body",
                           target_pose_topic=self.prefix + "/pose",
                           target_pose_topics=[self.prefix + "/pose"],
                           target_gripper_topic=self.prefix + "/gripper",
                           target_gripper_topics=[self.prefix + "/gripper"],
                           reset_action_name=self.prefix + f"/{version}/reset")
            for key, kind in (("ik_joint_cmd_topic", "cmd"),
                              ("ik_joint_trajectory_cmd_topic", "trajectory"),
                              ("ik_result_topic", "result")):
                general[key] = self.prefix + f"/{version}/{kind}"
            directory = self.args.work / self.section / version
            directory.mkdir(parents=True, exist_ok=True)
            (directory / "analytic_ik_service_node.yaml").write_text(yaml.safe_dump(root, sort_keys=False))
            for kind, msg_type in (("cmd", JointState), ("trajectory", JointTrajectory),
                                   ("result", Int32MultiArray)):
                self.subs.append(self.node.create_subscription(
                    msg_type, self.prefix + f"/{version}/{kind}",
                    lambda msg, v=version, k=kind: self.received[v][k].append(fields(msg)), 100))
            log = (directory / "node.log").open("w")
            self.logs.append(log)
            # Namespace fixed /model transport too, so auto's secondary source
            # cannot communicate with any other process in this domain.
            remaps = []
            for topic in ("target_pose", "target_gripper", "ik_joint_cmd", "ik_joint_trajectory_cmd", "ik_result"):
                remaps += ["-r", f"/model/{topic}:={self.prefix}/{version}/model/{topic}"]
            self.children.append(subprocess.Popen(
                [str(build / executable), "--cfg-dir", str(directory), "--ros-args", *remaps],
                stdout=log, stderr=subprocess.STDOUT))
        self.pump(21.5)
        assert self.pose.get_subscription_count() == 2, "both nodes must subscribe"
        for queues in self.received.values():
            for values in queues.values():
                values.clear()

    def event(self, label, poses, index):
        message = PoseArray(poses=poses)
        # Include explicit zero, repeated and reversed source timestamps. Pair
        # by event order, never by assuming unique or increasing header stamps.
        ns = [0, 0, 1795675210999999999, 1795675210000000001][index % 4]
        message.header.stamp.sec, message.header.stamp.nanosec = divmod(ns, 10**9)
        before = {v: {k: len(x) for k, x in qs.items()} for v, qs in self.received.items()}
        self.pose.publish(message)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            self.pump(.005)
            if all(len(self.received[v][k]) > before[v][k] for v in before for k in before[v]):
                break
        self.pump(.045)
        actual = {v: {k: x[before[v][k]:] for k, x in qs.items()} for v, qs in self.received.items()}
        record = {"label": label, "input": {"feedback": list(self.feedback),
                  "stamp": stamp(message.header.stamp), "poses": [
                      [p.position.x, p.position.y, p.position.z, p.orientation.x,
                       p.orientation.y, p.orientation.z, p.orientation.w] for p in poses]},
                  "outputs": actual, "exact_match": actual["main"] == actual["current"]}
        self.records.append(canonical(record))
        self.save()
        assert all(len(actual[v][k]) == 1 for v in actual for k in actual[v]), f"{label}: missing/repeated outputs"
        assert record["exact_match"], f"{label}: output differs; see replay.json"

    def save(self):
        path = self.args.work / self.section / "replay.json"
        path.write_text(json.dumps(self.records, indent=2, allow_nan=False) + "\n")

    def run(self):
        self.launch()
        home = targets(self.feedback)
        index = 0
        for frame in range(12):
            poses = copy.deepcopy(home)
            poses[0].position.x += .002 * frame
            poses[1].position.z += .003 * math.sin(frame)
            self.event(f"dual_{frame}", poses, index)
            index += 1
        for label, side in (("left_only", 1), ("right_only", 0), ("no_hands", None)):
            poses = copy.deepcopy(home)
            if side is None:
                poses[:2] = [invalid_pose(), invalid_pose()]
            else:
                poses[side] = invalid_pose()
            self.event(label, poses, index)
            index += 1
        for frame in range(4):
            poses = copy.deepcopy(home)
            poses[0].position.x += .8 if frame < 2 else 0.0
            self.event(f"unreachable_recovery_{frame}", poses, index)
            index += 1
        for frame in range(4):
            poses = copy.deepcopy(home)
            poses[0].position.y -= .22
            poses[1].position.y += .22
            self.event(f"cross_body_{frame}", poses, index)
            index += 1
        # Explicitly separate an idle/interruption boundary from continuous
        # samples; feedback still updates, neither node may replay old poses.
        counts = {v: {k: len(x) for k, x in qs.items()} for v, qs in self.received.items()}
        self.pump(.4)
        assert counts == {v: {k: len(x) for k, x in qs.items()} for v, qs in self.received.items()}, "idle republishes"
        self.feedback[0] += .02
        self.feedback[6] -= .08
        self.feedback[13] -= .08
        self.pump(.04)
        for frame in range(4):
            self.event(f"resync_new_feedback_{frame}", targets(self.feedback), index)
            index += 1
        # Auto's reset home is straight-arm and exercises limited results. Also
        # require a reachable bent-arm sequence, so equality cannot pass solely
        # because both processes publish the same failed/held result.
        self.pump(.4)
        general = yaml.safe_load((REPO / "config/MZ2501_V1.2/analytic_ik_service_node.yaml").read_text())["general_config"]
        self.feedback = (general["reset_home_waist_qpos"] + general["reset_home_left_qpos"]
                         + general["reset_home_right_qpos"])
        self.pump(.04)
        reachable = targets(self.feedback)
        for frame in range(10):
            poses = copy.deepcopy(reachable)
            poses[0].position.x += .001 * frame
            self.event(f"reachable_feedback_tracking_{frame}", poses, index)
            index += 1
            output = self.records[-1]["outputs"]["main"]
            assert output["result"][0]["data"] == [1, 1], "reachable fixture must solve both arms"
            command = output["cmd"][0]["positions"][:17]
            assert all(isinstance(q, (int, float)) and math.isfinite(q) for q in command), "reachable fixture must be finite"
            # Both processes receive the identical simulated actuator state;
            # this also exercises nonconstant feedback and committed history.
            self.feedback = command
            self.pump(.02)
        return {"section": self.section, "events": len(self.records), "exact_match": True,
                "reachable_tracking_events": 10, "idle_no_republish": True}

    def close(self):
        for child in self.children:
            if child.poll() is None:
                child.send_signal(signal.SIGINT)
        for child in self.children:
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
        for log in self.logs:
            log.close()
        self.node.destroy_node()


def main():
    parser = argparse.ArgumentParser(__doc__)
    for key in ("main-source", "main-build", "current-build", "work"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--domain", required=True, type=int)
    args = parser.parse_args()
    os.environ["ROS_DOMAIN_ID"] = str(args.domain)
    os.environ["ROS_LOCALHOST_ONLY"] = "1"
    rclpy.init()
    probe = rclpy.create_node("hotel_parity_domain_probe")
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        rclpy.spin_once(probe, timeout_sec=.05)
    assert probe.get_node_names() == ["hotel_parity_domain_probe"], "domain is already in use"
    probe.destroy_node()
    report = {"model": "MZ2501_V1.2", "comparisons": [], "binary_sha256": {}}
    for version, build in (("main", args.main_build), ("current", args.current_build)):
        for binary in ("analytic_ik_service_node", "auto_analytic_ik_service_node"):
            report["binary_sha256"][f"{version}/{binary}"] = hashlib.sha256((build / binary).read_bytes()).hexdigest()
    try:
        for section in ("general_config", "auto_general_config"):
            replay = Replay(args, section)
            try:
                report["comparisons"].append(replay.run())
            finally:
                replay.close()
    finally:
        rclpy.shutdown()
    report["scope"] = "Synthetic identical ROS events and feedback; production parameters; no hardware or exhaustive proof."
    (args.work / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
