#!/usr/bin/env python3
"""Collect static MZ2603 pitch holds for gas-spring identification.

Without --execute, print the sweep without opening a ROS node. On the board,
--execute uses the same process-manager/TELEOP inputs as waist-target-replay.
"""

import argparse
from collections import Counter, deque
from dataclasses import dataclass
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import queue
import signal
import socket
import sys
import threading
import time
import uuid
import xml.etree.ElementTree as ET


ARMS = tuple(f"{side}arm{i}_Joint" for side in ("L", "R") for i in range(1, 8))
YAW, PITCH, ROLL = (f"Waist{i}_Joint" for i in range(1, 4))
JOINTS = ARMS + (YAW, PITCH, ROLL)
SPRING_FIT_THRESHOLD_RAD = math.radians(0.3)
NEAR_ZERO_TARGETS_DEG = (0.15, 0.22, 0.27, 0.33, 0.40, 0.50, 0.75)
DEFAULT_POINTS = (0.0, *(math.radians(angle) for angle in NEAR_ZERO_TARGETS_DEG),
                  0.025, 0.05, 0.10, 0.18, 0.25, 0.32, 0.40, 0.45, 0.50, 0.55)
INPUT_TOPIC = "/ik_joint_trajectory_cmd"
BODY_TOPIC = "/body_state"
PERIOD = 0.02
NS = 1_000_000_000
GUIDE_ARM_SPEED = 0.20
ARM_ZERO_TOL = 0.04
ROLL_TOL = 0.015
YAW_TOL = 0.04
PITCH_TOL = 0.015
STATIC_VELOCITY = 0.045
STATIC_PITCH_SPAN = 0.005
NEAR_ZERO_PITCH_MAX = 0.025
NEAR_ZERO_PITCH_SPAN = 0.0006
EDGE_PITCH_TOL = 0.003
FEEDBACK_AGE = 0.25


def stamp_ns(msg):
    return msg.header.stamp.sec * NS + msg.header.stamp.nanosec


def controller_parameters(path):
    import yaml

    root = yaml.safe_load(Path(path).read_text())
    for name in ("/mpc_node", "mpc_node", "/**"):
        params = root.get(name, {}).get("ros__parameters")
        if isinstance(params, dict):
            return params
    raise ValueError(f"{path} has no ROS parameters for mpc_node")


def feedback_columns(msg):
    size = len(msg.name)
    if len(set(msg.name)) != size or len(msg.position) != size or len(msg.velocity) != size:
        raise ValueError("malformed joint state")
    indices = {name: idx for idx, name in enumerate(msg.name)}
    missing = set(JOINTS) - indices.keys()
    if missing:
        raise ValueError(f"missing feedback joints: {', '.join(sorted(missing))}")
    positions = {name: float(msg.position[indices[name]]) for name in JOINTS}
    velocities = {name: float(msg.velocity[indices[name]]) for name in JOINTS}
    effort = float(msg.effort[indices[PITCH]]) if indices[PITCH] < len(msg.effort) else math.nan
    if not all(map(math.isfinite, (*positions.values(), *velocities.values(), effort))):
        raise ValueError("invalid position/velocity or Waist2_Joint.effort")
    return positions, velocities, effort


def targets_for(points, cycles):
    for cycle in range(1, cycles + 1):
        first = 0 if cycle == 1 and points[0] != 0.0 else 1
        yield from ((cycle, pitch) for pitch in points[first:])
        yield from ((cycle, pitch) for pitch in reversed(points[:-1]))


def move_duration(start, goal, peak_speed):
    return max(1.0, 1.875 * abs(goal - start) / peak_speed)


def interpolate_positions(start, goal, elapsed, duration):
    u = min(1.0, max(0.0, elapsed / duration))
    blend = u**3 * (10.0 - 15.0 * u + 6.0 * u*u)
    return tuple(a + (b - a) * blend for a, b in zip(start, goal))


def pitch_pose(pitch):
    return (0.0,) * len(ARMS) + (0.0, pitch, 0.0)


def board_environment():
    if os.environ.get("WAIST_SPRING_ROS_READY") or not Path("/robot/script/mz2501_runtime_env.sh").is_file():
        return
    shell = "\n".join((
        "set -e",
        ". /opt/ros/humble/setup.sh",
        ". /robot/script/mz2501_runtime_env.sh",
        ". /robot/script/mz2501_ros_cli.sh",
        "mz2501_ros_cli_env_load >/dev/null",
        "export WAIST_SPRING_ROS_READY=1",
        'exec python3 "$@"',
    ))
    os.execv("/bin/sh", ["sh", "-c", shell, "collect-waist-pitch-spring",
                         str(Path(__file__).resolve()), *sys.argv[1:]])


def save_capture(path, capture):
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(capture, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def snapshot_inputs(args, folder):
    yaml_path = Path(args.controller_yaml)
    params = controller_parameters(yaml_path)
    urdf_path = Path(args.urdf or params["urdf_path"])
    robot = ET.parse(urdf_path).getroot()
    names = {joint.attrib["name"] for joint in robot.findall("joint")}
    required = set(JOINTS)
    for side in ("left", "right"):
        required.update(f"waist_{side}_{suffix}" for suffix in ("spring_upper_joint", "spring_slide_joint",
                         "crank_joint", "rod_swing_x_joint", "rod_base_anchor_joint", "rod_tip_joint"))
    if not required <= names:
        raise ValueError(f"{urdf_path} lacks the required MZ2603 parallel waist geometry or joints")
    limits = params["whole_body_mpc"]["joint_limits"]
    pitch_limit = robot.find(f"joint[@name='{PITCH}']/limit")
    lower = max(limits[PITCH]["q_min"], float(pitch_limit.get("lower")))
    upper = min(limits[PITCH]["q_max"], float(pitch_limit.get("upper")))
    if any(not lower <= pitch <= upper for pitch in args.points):
        raise ValueError(f"pitch targets must be inside the model/config range [{lower}, {upper}]")
    for name in JOINTS:
        if not limits[name]["q_min"] <= 0 <= limits[name]["q_max"]:
            raise ValueError(f"{name} zero is outside the configured limits")
    if not lower <= 0.0 <= upper:
        raise ValueError("pitch zero is outside the model/config range")

    configs = folder / "configs"
    configs.mkdir()
    inputs = {}
    files = ((yaml_path, "mpc_controller.yaml"), (urdf_path, "robot_description.urdf"),
             (Path("/robot/config/robot/comm_proxy_config.yaml"), "comm_proxy_config.yaml"))
    for src, name in files:
        if not src.exists() and name == "comm_proxy_config.yaml":
            continue
        data = src.read_bytes()
        dst = configs / name
        dst.write_bytes(data)
        inputs[name] = {"source": str(src.resolve()), "sha256": hashlib.sha256(data).hexdigest()}
    return inputs, limits


class BagRecorder:
    """Queue serialized ROS messages so SQLite writing is off the send loop."""

    def __init__(self, node, path):
        import rosbag2_py
        from rclpy.qos import QoSProfile, ReliabilityPolicy
        from rosidl_runtime_py.utilities import get_message

        self.node = node
        self.q = queue.Queue(maxsize=8192)
        self.counts = Counter()
        self.error = None
        self.subs = []
        self.writer = rosbag2_py.SequentialWriter()
        self.writer.open(rosbag2_py.StorageOptions(uri=str(path), storage_id="sqlite3"),
                         rosbag2_py.ConverterOptions("", ""))
        topics = {
            BODY_TOPIC: "sensor_msgs/msg/JointState",
            "/body_cmd": "sensor_msgs/msg/JointState",
            INPUT_TOPIC: "trajectory_msgs/msg/JointTrajectory",
            "/fsm_state": "morphi_msgs/msg/FsmState",
            "/master/process/status": "morphi_msgs/msg/ProcessStatusSnapshotMsg",
            "/master/state/system_state": "morphi_msgs/msg/SystemStateMsg",
            "/master/state/system_state_cmd": "morphi_msgs/msg/SystemStateCmd",
            "/remote_ctrl_node/target_cmd": "std_msgs/msg/String",
            "/body_err": "std_msgs/msg/Bool",
        }
        available = dict(node.get_topic_names_and_types())
        for name in ("/parallel/motor_state", "/parallel/motor_cmd", "/motor_info"):
            types = available.get(name, [])
            if len(types) == 1:
                topics[name] = types[0]
        qos = QoSProfile(depth=128, reliability=ReliabilityPolicy.BEST_EFFORT)
        for name, typ in topics.items():
            fields = dict(name=name, type=typ, serialization_format="cdr")
            try:
                metadata = rosbag2_py.TopicMetadata(id=0, **fields)
            except TypeError:
                metadata = rosbag2_py.TopicMetadata(offered_qos_profiles="", **fields)
            self.writer.create_topic(metadata)
            self.subs.append(node.create_subscription(
                get_message(typ), name, self.callback(name), qos, raw=True))
        self.thread = threading.Thread(target=self.write_loop, daemon=True)
        self.thread.start()

    def callback(self, topic):
        def receive(raw):
            try:
                self.q.put_nowait((topic, bytes(raw), time.time_ns()))
            except queue.Full:
                self.error = "rosbag recorder queue overflow"
        return receive

    def write_loop(self):
        try:
            while True:
                item = self.q.get()
                if item is None:
                    break
                self.writer.write(*item)
                self.counts[item[0]] += 1
        except Exception as error:
            self.error = f"rosbag write failed: {error}"
        finally:
            try:
                if hasattr(self.writer, "close"):
                    self.writer.close()
            except Exception as error:
                self.error = f"rosbag close failed: {error}"
            self.writer = None

    def close(self):
        for sub in self.subs:
            self.node.destroy_subscription(sub)
        if self.thread.is_alive():
            try:
                self.q.put(None, timeout=2.0)
            except queue.Full:
                self.error = "rosbag writer queue did not drain"
            self.thread.join(timeout=8.0)
        if self.thread.is_alive():
            self.error = "rosbag writer did not stop"


@dataclass
class Feedback:
    stamp: int
    positions: dict
    velocities: dict


class Trial:
    def __init__(self):
        import rclpy
        from morphi_msgs.msg import FsmState, ProcessStatusSnapshotMsg, SystemStateCmd, SystemStateMsg
        from rclpy.qos import QoSProfile, ReliabilityPolicy
        from rclpy.signals import SignalHandlerOptions
        from sensor_msgs.msg import JointState
        from std_msgs.msg import Bool, String
        from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

        self.rclpy = rclpy
        self.string = String
        self.trajectory = JointTrajectory
        self.point = JointTrajectoryPoint
        self.system_cmd = SystemStateCmd
        self.executing = SystemStateMsg.ROBOT_STATE_EXECUTING
        self.system_idle = SystemStateMsg.ROBOT_STATE_IDLE
        # Matching the replay tool, FSM code 1 means NO_CONTROL across both message revisions.
        self.fsm_idle = getattr(FsmState, "STATE_NO_CONTROL", 1)
        self.fsm_teleop = FsmState.STATE_TELEOP
        rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)
        self.node = rclpy.create_node("waist_pitch_spring_" + uuid.uuid4().hex[:8])
        self.cancelled = False
        self.recorder = None
        self.messages = {}
        self.feedback = None
        self.feedback_at = -math.inf
        self.feedback_stamp = 0
        self.feedback_error = "no joint feedback received"
        self.foreign_target_at = -math.inf
        self.sent = deque(maxlen=100)
        self.release_needed = False
        self.pico_stopped_by_trial = False
        self.last_target = None
        self.next_tick = time.monotonic()
        self.target_pub = self.node.create_publisher(JointTrajectory, INPUT_TOPIC, 10)
        self.manager_pub = self.node.create_publisher(String, "/master/process/command", 10)
        self.intent_pub = self.node.create_publisher(String, "/remote_ctrl_node/target_cmd", 10)
        self.execution_pub = self.node.create_publisher(SystemStateCmd, "/master/state/system_state_cmd", 10)
        qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT)
        for key, typ, topic in (
            ("fsm", FsmState, "/fsm_state"),
            ("system", SystemStateMsg, "/master/state/system_state"),
            ("process", ProcessStatusSnapshotMsg, "/master/process/status"),
            ("body_err", Bool, "/body_err"),
        ):
            self.node.create_subscription(typ, topic, self.receiver(key), qos)
        self.node.create_subscription(JointState, BODY_TOPIC, self.receive_feedback, qos)
        self.node.create_subscription(JointTrajectory, INPUT_TOPIC, self.observe_target, qos)
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, lambda *_: setattr(self, "cancelled", True))

    def receiver(self, key):
        def receive(msg):
            self.messages[key] = msg
        return receive

    def receive_feedback(self, msg):
        stamp = stamp_ns(msg)
        if stamp <= self.feedback_stamp:
            return
        self.feedback_stamp = stamp
        try:
            positions, velocities, _ = feedback_columns(msg)
            self.feedback = Feedback(stamp, positions, velocities)
            self.feedback_at = time.monotonic()
        except ValueError as error:
            self.feedback = None
            self.feedback_error = str(error)

    def observe_target(self, msg):
        if stamp_ns(msg) not in self.sent:
            self.foreign_target_at = time.monotonic()

    def spin(self, duration=0.01, cleanup=False):
        self.rclpy.spin_once(self.node, timeout_sec=duration)
        if self.cancelled and not cleanup:
            raise RuntimeError("interrupted by operator")
        if self.recorder and self.recorder.error and not cleanup:
            raise RuntimeError(self.recorder.error)

    def wait_until(self, predicate, seconds, label):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            self.spin()
            if predicate():
                return
        raise RuntimeError(f"timeout waiting for {label}")

    def pico_stopped(self):
        for process in self.messages["process"].processes:
            if process.process_name == "remote_ctrl_node":
                return not process.expected_running and process.presence == process.ABSENT
        return False

    def check_state(self, active=False):
        fsm = self.messages["fsm"]
        system = self.messages["system"]
        if system.system_state not in (self.system_idle, self.executing):
            raise RuntimeError(f"master state {system.system_state}: {system.fault_reason}")
        if fsm.state_code not in (self.fsm_idle, self.fsm_teleop):
            raise RuntimeError(f"FSM is {fsm.state}")
        if active and (system.system_state != self.executing or fsm.state_code != self.fsm_teleop):
            raise RuntimeError(f"TELEOP was released: master={system.system_state}, FSM={fsm.state}")
        error = self.messages.get("body_err")
        if error is not None and error.data:
            raise RuntimeError("/body_err is active")

    def current_feedback(self):
        if self.feedback is None:
            raise RuntimeError(self.feedback_error)
        stamp_age = self.node.get_clock().now().nanoseconds - self.feedback.stamp
        if time.monotonic() - self.feedback_at > FEEDBACK_AGE or abs(stamp_age) > FEEDBACK_AGE * NS:
            raise RuntimeError("/body_state feedback stopped")
        return self.feedback

    def preflight(self, limits):
        self.wait_until(lambda: {"fsm", "system", "process"} <= self.messages.keys()
                        and self.feedback is not None, 10.0, f"board state and feedback ({self.feedback_error})")
        self.check_state()
        sample = self.current_feedback()
        if max(map(abs, sample.velocities.values())) > STATIC_VELOCITY:
            raise RuntimeError("wait until the arms and waist are still before starting")
        for name, position in sample.positions.items():
            if not limits[name]["q_min"] <= position <= limits[name]["q_max"]:
                raise RuntimeError(f"initial {name} is outside controller limits")
        return sample

    def mpc_connected(self):
        return any(endpoint.node_name == "mpc_node"
                   for endpoint in self.node.get_subscriptions_info_by_topic(INPUT_TOPIC))

    def enter_teleop(self):
        self.check_state()
        if not self.pico_stopped():
            self.wait_until(lambda: self.manager_pub.get_subscription_count() > 0, 5.0, "process manager")
            self.manager_pub.publish(self.string(data=json.dumps(
                {"command": "stop", "process_name": "remote_ctrl_node"})))
            self.wait_until(self.pico_stopped, 15.0, "Pico process stop")
            self.pico_stopped_by_trial = True
        self.wait_until(lambda: self.intent_pub.get_subscription_count() > 0, 5.0, "TELEOP intent receiver")
        self.wait_until(lambda: self.execution_pub.get_subscription_count() > 0, 5.0, "system state manager")
        self.wait_until(lambda: time.monotonic() - self.foreign_target_at >= 0.4, 4.0, "other IK sources to go idle")

        self.release_needed = True
        deadline = time.monotonic() + 8.0
        next_request = 0.0
        while time.monotonic() < deadline:
            self.check_state()
            system_executing = self.messages["system"].system_state == self.executing
            fsm = self.messages["fsm"]
            if system_executing and fsm.state_code == self.fsm_teleop:
                return
            if time.monotonic() >= next_request:
                if system_executing:
                    self.intent_pub.publish(self.string(data="start"))
                else:
                    self.execution_pub.publish(self.system_cmd(
                        source=self.system_cmd.SOURCE_TELEOP, system_state=self.executing))
                next_request = time.monotonic() + 0.5
            self.spin()
        raise RuntimeError("no EXECUTING/TELEOP acknowledgement")

    def publish(self, positions):
        msg = self.trajectory()
        msg.header.stamp = self.node.get_clock().now().to_msg()
        msg.header.frame_id = "base_link"
        stamp = stamp_ns(msg)
        if self.sent and stamp <= self.sent[-1]:
            raise RuntimeError("ROS command clock failed to advance")
        msg.joint_names = list(JOINTS)
        point = self.point()
        point.positions = list(positions)
        point.time_from_start.sec = msg.header.stamp.sec
        point.time_from_start.nanosec = msg.header.stamp.nanosec
        msg.points = [point]
        self.sent.append(stamp)
        self.target_pub.publish(msg)
        self.last_target = positions

    def tick(self, reference, sweep=False):
        while time.monotonic() < self.next_tick:
            self.spin(min(0.005, max(0., self.next_tick - time.monotonic())))
        self.spin(0.0)
        self.check_state(active=True)
        if time.monotonic() - self.foreign_target_at < 0.4:
            raise RuntimeError(f"another producer is sending to {INPUT_TOPIC}")
        sample = self.current_feedback()
        q = sample.positions
        if self.last_target is not None:
            for name, target in zip(JOINTS, self.last_target):
                if abs(q[name] - target) > 0.10:
                    raise RuntimeError(f"{name} is not tracking the commanded pose")
        if sweep:
            if max(abs(q[name]) for name in ARMS) > ARM_ZERO_TOL + 0.02:
                raise RuntimeError("an arm moved away from zero")
            if abs(q[ROLL]) > 2 * ROLL_TOL or abs(q[YAW]) > YAW_TOL:
                raise RuntimeError("yaw or roll drifted during the pitch sweep")
        self.publish(reference(time.monotonic()))
        self.next_tick = max(self.next_tick + PERIOD, time.monotonic() + 0.5 * PERIOD)
        return sample

    def move(self, start, goal, duration, sweep=False):
        begin = time.monotonic()
        while time.monotonic() - begin < duration:
            self.tick(lambda now: interpolate_positions(start, goal, now - begin, duration), sweep)
        self.tick(lambda _: goal, sweep)

    def hold(self, pitch, hold_sec, sample_sec, sweep=True):
        start = time.monotonic()
        settled = deque()
        last_stamp = 0
        sample_ns = round(sample_sec * NS)
        near_zero = abs(pitch) <= NEAR_ZERO_PITCH_MAX
        pitch_tol = EDGE_PITCH_TOL if near_zero or pitch >= 0.50 else PITCH_TOL
        pitch_span = NEAR_ZERO_PITCH_SPAN if near_zero else STATIC_PITCH_SPAN
        while time.monotonic() - start < hold_sec + 8.0:
            sample = self.tick(lambda _: pitch_pose(pitch), sweep)
            if sample.stamp == last_stamp:
                continue
            if last_stamp and sample.stamp - last_stamp > 0.15 * NS:
                settled.clear()
            last_stamp = sample.stamp
            if (abs(sample.positions[PITCH] - pitch) > pitch_tol
                    or abs(sample.positions[ROLL]) > ROLL_TOL
                    or abs(sample.positions[YAW]) > YAW_TOL
                    or any(abs(sample.positions[name]) > ARM_ZERO_TOL for name in ARMS)
                    or max(map(abs, sample.velocities.values())) > STATIC_VELOCITY):
                settled.clear()
                continue
            settled.append((sample.stamp, sample.positions[PITCH]))
            while len(settled) > 1 and sample.stamp - settled[1][0] >= sample_ns:
                settled.popleft()
            if time.monotonic() - start < hold_sec or sample.stamp - settled[0][0] < sample_ns:
                continue
            pitch_values = [value for _, value in settled]
            observed_min, observed_max = min(pitch_values), max(pitch_values)
            if observed_max - observed_min <= pitch_span:
                return {"start_ns": settled[0][0], "end_ns": sample.stamp,
                        "observed_frames": len(settled), "observed_pitch_rad": sum(pitch_values) / len(pitch_values),
                        "observed_pitch_min_rad": observed_min, "observed_pitch_max_rad": observed_max,
                        "pitch_tol_rad": pitch_tol, "pitch_span_rad": pitch_span}
        raise RuntimeError(f"pitch target {pitch:.6f} rad did not settle")

    def guide_to_zero(self, initial, speed, hold_sec, sample_sec):
        start = tuple(initial.positions[name] for name in JOINTS)
        duration = max(3.0, *(move_duration(initial.positions[name], 0.0, GUIDE_ARM_SPEED if name in ARMS else speed)
                              for name in JOINTS))
        print(f"guiding arms and waist to zero over {duration:.2f} s", flush=True)
        warmup = time.monotonic() + 1.0
        while time.monotonic() < warmup:
            self.tick(lambda _: start)
        self.move(start, pitch_pose(0.0), duration)
        return {"duration_sec": duration, "from_rad": initial.positions,
                "zero_hold": self.hold(0.0, hold_sec, sample_sec, sweep=False)}

    def release(self):
        if self.release_needed:
            if not self.intent_pub.get_subscription_count():
                raise RuntimeError("TELEOP stop receiver is disconnected")
            self.intent_pub.publish(self.string(data="stop"))
            until = time.monotonic() + 0.35
            while time.monotonic() < until:
                self.spin(cleanup=True)

    def close(self):
        self.node.destroy_node()
        self.rclpy.shutdown()


def collect(args):
    board_environment()
    folder = Path(args.output or "/data/waist_pitch_spring/" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    folder.mkdir(parents=True, exist_ok=False)
    capture_path = folder / "capture.json"
    capture = {"schema": 1, "status": "running", "host": socket.gethostname(),
               "body_topic": BODY_TOPIC, "points_rad": args.points, "cycles": args.cycles,
               "spring_fit_threshold_rad": SPRING_FIT_THRESHOLD_RAD,
               "peak_speed_rad_s": args.speed, "hold_sec": args.hold_sec, "sample_sec": args.sample_sec,
               "windows": [], "fixed_yaw_rad": 0.0,
               "static_checks": {"pitch_tol_rad": PITCH_TOL, "roll_tol_rad": ROLL_TOL,
                   "yaw_tol_rad": YAW_TOL, "arm_tol_rad": ARM_ZERO_TOL,
                   "velocity_tol_rad_s": STATIC_VELOCITY, "pitch_span_rad": STATIC_PITCH_SPAN}}
    trial = None
    reason = None
    try:
        capture["inputs"], limits = snapshot_inputs(args, folder)
        save_capture(capture_path, capture)
        trial = Trial()
        trial.preflight(limits)
        trial.wait_until(trial.mpc_connected, 8.0, "mpc_node IK subscriber")
        trial.recorder = BagRecorder(trial.node, folder / "bag")
        trial.enter_teleop()
        initial = trial.preflight(limits)
        capture["initial_pitch_rad"] = initial.positions[PITCH]
        capture["guide"] = trial.guide_to_zero(initial, args.speed, args.hold_sec, args.sample_sec)
        current_pitch = 0.0
        save_capture(capture_path, capture)
        for cycle, goal in targets_for(args.points, args.cycles):
            direction = "hold"
            if abs(goal - current_pitch) > 1e-5:
                direction = "up" if goal > current_pitch else "down"
            print(f"cycle {cycle} {direction}: {current_pitch:.6f} -> {goal:.6f} rad", flush=True)
            trial.move(pitch_pose(current_pitch), pitch_pose(goal), move_duration(current_pitch, goal, args.speed), sweep=True)
            window = trial.hold(goal, args.hold_sec, args.sample_sec)
            capture["windows"].append(dict(window, cycle=cycle, direction=direction, pitch_target_rad=goal))
            save_capture(capture_path, capture)
            print(f"  settled at {window['observed_pitch_rad']:.6f} rad, window {len(capture['windows'])}, "
                  f"{window['observed_frames']} feedback frames", flush=True)
            current_pitch = goal
    except Exception as error:
        reason = str(error)
    finally:
        if trial:
            capture["pico_stopped_by_trial"] = trial.pico_stopped_by_trial
            try:
                trial.release()
                capture["teleop_stop_sent"] = trial.release_needed
            except Exception as error:
                reason = f"{reason or 'trial finished'} / TELEOP cleanup: {error}"
            recorder = trial.recorder
            try:
                if recorder:
                    recorder.close()
                    capture["bag_counts"] = dict(recorder.counts)
                    missing = [name for name in (BODY_TOPIC, "/body_cmd", INPUT_TOPIC) if not recorder.counts[name]]
                    if recorder.error or missing:
                        detail = recorder.error or "missing " + ", ".join(missing)
                        raise RuntimeError(detail)
            except Exception as error:
                reason = f"{reason or 'trial finished'} / recorder: {error}"
            finally:
                trial.close()
        capture["status"] = "aborted" if reason else "complete"
        capture["error"] = reason
        save_capture(capture_path, capture)
        print(str(folder.resolve()), flush=True)
    if reason:
        raise RuntimeError(reason)
    return 0


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true", help="acquire TELEOP and move the physical pitch axis")
    parser.add_argument("--points", type=float, nargs="+", default=list(DEFAULT_POINTS),
                        help="increasing pitch angles in rad, default 0 to 0.55 with extra points around 0.3 degrees")
    parser.add_argument("--cycles", type=int, default=2, help="number of up/down sweeps")
    parser.add_argument("--speed", type=float, default=0.05, help="peak pitch speed, rad/s (default 0.05)")
    parser.add_argument("--hold-sec", type=float, default=4.0, help="minimum pause per target")
    parser.add_argument("--sample-sec", type=float, default=1.5, help="settled window duration")
    parser.add_argument("--output", help="new directory, default /data/waist_pitch_spring/<timestamp>")
    parser.add_argument("--controller-yaml", default="/robot/config/robot/mpc_controller.yaml")
    parser.add_argument("--urdf", help="default is urdf_path from the controller YAML")
    args = parser.parse_args()
    if (len(args.points) < 2 or not all(map(math.isfinite, args.points))
            or any(b <= a for a, b in zip(args.points, args.points[1:]))):
        parser.error("--points must have at least two finite, strictly increasing angles")
    if not 0 < args.speed <= 0.10 or args.cycles < 1:
        parser.error("--speed must be in (0, 0.10] rad/s and --cycles must be positive")
    if not (math.isfinite(args.hold_sec) and 0.25 <= args.sample_sec <= args.hold_sec):
        parser.error("require 0.25 <= --sample-sec <= --hold-sec")
    return args


def main():
    args = arguments()
    if not args.execute:
        print(json.dumps({"mode": "dry-run", "peak_speed_rad_s": args.speed, "hold_sec": args.hold_sec,
                          "spring_fit_threshold_rad": SPRING_FIT_THRESHOLD_RAD,
                          "sample_sec": args.sample_sec, "targets": list(targets_for(args.points, args.cycles))},
                         indent=2))
        return 0
    return collect(args)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ImportError, KeyError, OSError, RuntimeError, ValueError) as error:
        print(f"ABORT: {error}", file=sys.stderr, flush=True)
        sys.exit(1)
