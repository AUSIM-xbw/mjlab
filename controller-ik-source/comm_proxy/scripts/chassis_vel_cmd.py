#!/usr/bin/env python3
"""Publish a fixed chassis JointState command at 50 Hz."""

import time

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState


class ChassisVelCmd(Node):
    """Continuously publish a fixed chassis velocity command."""

    def __init__(self) -> None:
        super().__init__("chassis_vel_cmd")

        self.declare_parameter("publish_hz", 50.0)
        self.declare_parameter("hub_velocity", 100.0)
        self.declare_parameter("topic", "/chassis_cmd")

        publish_hz = float(self.get_parameter("publish_hz").value)
        hub_velocity = float(self.get_parameter("hub_velocity").value)
        topic = str(self.get_parameter("topic").value)

        if publish_hz <= 0.0:
            raise ValueError("publish_hz must be > 0")

        self._joint_names = [
            "LFSteer_Joint",
            "LFHub_Joint",
            "RFSteer_Joint",
            "RFHub_Joint",
            "RRSteer_Joint",
            "RRHub_Joint",
            "LRSteer_Joint",
            "LRHub_Joint",
        ]
        self._positions = [0.0] * len(self._joint_names)
        self._run_velocities = [
            0.0,
            hub_velocity,
            0.0,
            hub_velocity,
            0.0,
            hub_velocity,
            0.0,
            hub_velocity,
        ]
        self._stop_velocities = [0.0] * len(self._joint_names)
        self._efforts = [0.0] * len(self._joint_names)

        self._publisher = self.create_publisher(JointState, topic, 10)
        self._timer = self.create_timer(1.0 / publish_hz, self.publish_cmd)

        self.get_logger().info(
            "Publishing /chassis_cmd at %.2f Hz with hub velocity %.2f"
            % (publish_hz, hub_velocity)
        )

    def publish_cmd(self) -> None:
        self._publish(self._run_velocities)

    def publish_stop_cmd(self, repeat: int = 5, interval_sec: float = 0.02) -> None:
        for _ in range(repeat):
            self._publish(self._stop_velocities)
            time.sleep(interval_sec)

    def _publish(self, velocities) -> None:
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = list(self._joint_names)
        msg.position = list(self._positions)
        msg.velocity = list(velocities)
        msg.effort = list(self._efforts)
        self._publisher.publish(msg)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = ChassisVelCmd()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.publish_stop_cmd()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
