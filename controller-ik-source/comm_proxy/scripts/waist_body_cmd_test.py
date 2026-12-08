#!/usr/bin/env python3
"""Publish fixed or sinusoidal roll/pitch commands on /body_cmd.

Angles are in radians and frequency is in Hz.  With parallel-waist mode
enabled, Waist3_Joint and Waist2_Joint are interpreted as structural roll and
pitch respectively. Waist1_Joint (yaw) is always commanded to zero.
"""

import argparse
import math
import time
from typing import List

import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState


BODY_JOINT_NAMES = [
    "Larm1_Joint",
    "Larm2_Joint",
    "Larm3_Joint",
    "Larm4_Joint",
    "Larm5_Joint",
    "Larm6_Joint",
    "Larm7_Joint",
    "Lgripper_Joint",
    "Rarm1_Joint",
    "Rarm2_Joint",
    "Rarm3_Joint",
    "Rarm4_Joint",
    "Rarm5_Joint",
    "Rarm6_Joint",
    "Rarm7_Joint",
    "Rgripper_Joint",
    "LFSteer_Joint",
    "LFHub_Joint",
    "RFSteer_Joint",
    "RFHub_Joint",
    "RRSteer_Joint",
    "RRHub_Joint",
    "LRSteer_Joint",
    "LRHub_Joint",
    "Waist1_Joint",
    "Waist2_Joint",
    "Waist3_Joint",
    "Head1_Joint",
    "Head2_Joint",
]

ROLL_INDEX = BODY_JOINT_NAMES.index("Waist3_Joint")
PITCH_INDEX = BODY_JOINT_NAMES.index("Waist2_Joint")
YAW_INDEX = BODY_JOINT_NAMES.index("Waist1_Joint")


def finite_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed):
        raise argparse.ArgumentTypeError("must be a finite number")
    return parsed


def positive_float(value: str) -> float:
    parsed = finite_float(value)
    if parsed <= 0.0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return parsed


def nonnegative_float(value: str) -> float:
    parsed = finite_float(value)
    if parsed < 0.0:
        raise argparse.ArgumentTypeError("must be zero or greater")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Publish waist roll/pitch position commands to /body_cmd (radians)."
    )
    subparsers = parser.add_subparsers(dest="mode", required=True)

    def add_common_arguments(subparser: argparse.ArgumentParser) -> None:
        subparser.add_argument("--roll", type=finite_float, required=True,
                               help="roll target or sine center, in rad")
        subparser.add_argument("--pitch", type=finite_float, required=True,
                               help="pitch target or sine center, in rad")
        subparser.add_argument("--duration", type=nonnegative_float, required=True,
                               help="publishing duration in seconds; 0 runs until Ctrl+C")
        subparser.add_argument("--rate", type=positive_float, default=50.0,
                               help="publishing rate in Hz (default: 50)")
        subparser.add_argument("--topic", default="/body_cmd",
                               help="command topic (default: /body_cmd)")
        subparser.add_argument("--wait-timeout", type=positive_float, default=5.0,
                               help="seconds to wait for a subscriber (default: 5)")

    fixed = subparsers.add_parser("fixed", help="publish one fixed roll/pitch target")
    add_common_arguments(fixed)

    sine = subparsers.add_parser("sine", help="publish sinusoidal roll/pitch targets")
    add_common_arguments(sine)
    sine.add_argument("--roll-amp", type=finite_float, required=True,
                      help="roll sine amplitude, in rad")
    sine.add_argument("--pitch-amp", type=finite_float, required=True,
                      help="pitch sine amplitude, in rad")
    sine.add_argument("--frequency", type=positive_float, required=True,
                      help="sine frequency in Hz")

    return parser


class WaistBodyCommandPublisher(Node):
    def __init__(self, topic: str) -> None:
        super().__init__("waist_body_cmd_test")
        qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
            reliability=ReliabilityPolicy.RELIABLE,
        )
        self.publisher = self.create_publisher(JointState, topic, qos)

    def publish_command(self, roll: float, pitch: float) -> None:
        # comm_proxy requires a complete commandable-joint frame.  NaN means
        # "hold the previous command" for every joint not under this test.
        positions: List[float] = [math.nan] * len(BODY_JOINT_NAMES)
        velocities: List[float] = [math.nan] * len(BODY_JOINT_NAMES)
        efforts: List[float] = [math.nan] * len(BODY_JOINT_NAMES)

        positions[ROLL_INDEX] = roll
        positions[PITCH_INDEX] = pitch
        positions[YAW_INDEX] = 0.0
        velocities[ROLL_INDEX] = 0.0
        velocities[PITCH_INDEX] = 0.0
        velocities[YAW_INDEX] = 0.0
        efforts[ROLL_INDEX] = 0.0
        efforts[PITCH_INDEX] = 0.0
        efforts[YAW_INDEX] = 0.0

        message = JointState()
        message.header.stamp = self.get_clock().now().to_msg()
        message.name = list(BODY_JOINT_NAMES)
        message.position = positions
        message.velocity = velocities
        message.effort = efforts
        self.publisher.publish(message)


def wait_for_subscriber(node: WaistBodyCommandPublisher, timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    while rclpy.ok() and node.publisher.get_subscription_count() == 0:
        if time.monotonic() >= deadline:
            return False
        rclpy.spin_once(node, timeout_sec=0.05)
    return node.publisher.get_subscription_count() > 0


def run(args: argparse.Namespace) -> int:
    if args.rate < 20.0:
        print(
            "warning: --rate below 20 Hz leaves little margin for the 120 ms "
            "/body_cmd watchdog",
            flush=True,
        )

    rclpy.init(args=[])
    node = WaistBodyCommandPublisher(args.topic)
    try:
        if not wait_for_subscriber(node, args.wait_timeout):
            node.get_logger().error(
                "No subscriber found on %s within %.1f s; no command was sent."
                % (args.topic, args.wait_timeout)
            )
            return 2

        if args.mode == "fixed":
            node.get_logger().info(
                "fixed: roll=%.6f, pitch=%.6f, yaw=0, duration=%.3f s, rate=%.1f Hz"
                % (args.roll, args.pitch, args.duration, args.rate)
            )
        else:
            node.get_logger().info(
                "sine: roll=%.6f%+.6f*sin, pitch=%.6f%+.6f*sin, "
                "yaw=0, frequency=%.4f Hz, duration=%.3f s, rate=%.1f Hz"
                % (
                    args.roll,
                    args.roll_amp,
                    args.pitch,
                    args.pitch_amp,
                    args.frequency,
                    args.duration,
                    args.rate,
                )
            )

        period = 1.0 / args.rate
        start = time.monotonic()
        next_publish = start
        last_log_second = -1

        while rclpy.ok():
            now = time.monotonic()
            elapsed = now - start
            if args.duration > 0.0 and elapsed >= args.duration:
                break

            if args.mode == "fixed":
                roll = args.roll
                pitch = args.pitch
            else:
                sine_value = math.sin(2.0 * math.pi * args.frequency * elapsed)
                roll = args.roll + args.roll_amp * sine_value
                pitch = args.pitch + args.pitch_amp * sine_value

            node.publish_command(roll, pitch)
            rclpy.spin_once(node, timeout_sec=0.0)

            elapsed_second = int(elapsed)
            if elapsed_second != last_log_second:
                node.get_logger().info(
                    "t=%.1f s, roll=%.6f, pitch=%.6f, yaw=0"
                    % (elapsed, roll, pitch)
                )
                last_log_second = elapsed_second

            next_publish += period
            sleep_time = next_publish - time.monotonic()
            if sleep_time > 0.0:
                time.sleep(sleep_time)
            else:
                # Avoid a burst of stale messages if this process is delayed.
                next_publish = time.monotonic()

        node.get_logger().info(
            "Command publishing stopped; comm_proxy should enter timeout stop after 120 ms."
        )
        return 0
    except KeyboardInterrupt:
        node.get_logger().info(
            "Interrupted; command publishing stopped and the comm_proxy watchdog will stop motion."
        )
        return 130
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def main() -> int:
    args = build_parser().parse_args()
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
