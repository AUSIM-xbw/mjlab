"""Run only with mpc in an isolated ROS graph (e.g. Docker --network none).

Publishes synthetic feedback/commands, never use on a robot's live ROS domain.
The caller starts mpc with config/MZ2501_V1.0/controller.yaml.
"""
import json
import math
import time

import rclpy
from rclpy.qos import QoSProfile, ReliabilityPolicy
from morphi_msgs.msg import FsmState
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint


def main():
    rclpy.init()
    node = rclpy.create_node("model_ik_routing_test")
    qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
    body_pub = node.create_publisher(JointState, "/body_state", qos)
    fsm_pub = node.create_publisher(FsmState, "/fsm_state", 10)
    model_pub = node.create_publisher(JointTrajectory, "/model/ik_joint_trajectory_cmd", 10)
    auto_pub = node.create_publisher(JointTrajectory, "/auto/ik_joint_trajectory_cmd", 10)
    joint_pub = node.create_publisher(JointTrajectory, "/mpc_trajectory", 10)
    commands = []
    subscription = node.create_subscription(JointState, "/body_cmd", commands.append, qos)
    body = JointState()
    body.name = (["Waist1_Joint", "Waist2_Joint", "Waist3_Joint"] +
                 [f"{side}arm{i}_Joint" for side in ("L", "R") for i in range(1, 8)] +
                 ["Lgripper_Joint", "Rgripper_Joint"] +
                 [f"{corner}{motor}_Joint" for corner in ("LF", "RF", "RR", "LR")
                  for motor in ("Steer", "Hub")])
    body.position = [0.16, -0.31415927, 0.0] + [0.0] * (len(body.name) - 3)
    body.velocity = [0.0] * len(body.name)
    body.effort = [0.0] * len(body.name)
    state = FsmState.STATE_NO_CONTROL

    def trajectory(value):
        msg = JointTrajectory()
        msg.header.stamp = node.get_clock().now().to_msg()
        msg.joint_names = ["Larm1_Joint", "Lgripper_Joint"]
        point = JointTrajectoryPoint()
        point.positions = [value, 0.7]
        point.velocities = [0.0, 0.0]
        # Existing IK and WB contracts use absolute time in this field.
        point.time_from_start.sec = msg.header.stamp.sec
        point.time_from_start.nanosec = msg.header.stamp.nanosec
        msg.points = [point]
        return msg

    def pump(seconds, sends=()):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            body.header.stamp = node.get_clock().now().to_msg()
            body_pub.publish(body)
            fsm = FsmState()
            fsm.state_code = state
            fsm_pub.publish(fsm)
            for publisher, value in sends:
                publisher.publish(trajectory(value))
            rclpy.spin_once(node, timeout_sec=0.01)
            time.sleep(0.02)

    def settle_check(value, sends, label, tolerance=1e-6):
        pump(0.5, sends)
        commands.clear()
        phase_start_ns = node.get_clock().now().nanoseconds
        pump(0.4, sends)
        observed = [msg.position[msg.name.index("Larm1_Joint")]
                    for msg in commands if "Larm1_Joint" in msg.name and
                    msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec >= phase_start_ns]
        finite = [v for v in observed if math.isfinite(v)]
        assert finite, f"{label}: no finite command"
        if value is None:
            # WB MPC smooths the reference; it is not a direct target passthrough.
            assert 0.0 < min(finite) <= max(finite) < 0.19, (label, min(finite), max(finite))
        else:
            assert max(abs(v - value) for v in finite) < tolerance, (label, min(finite), max(finite))
        return {"case": label, "samples": len(finite), "min": min(finite), "max": max(finite)}

    results = []
    try:
        pump(1.0)
        assert model_pub.get_subscription_count() > 0, "controller model IK subscription missing"
        state = FsmState.STATE_SERVO_ALIGN
        pump(0.3)
        results.append(settle_check(0.1, [(auto_pub, 0.1), (model_pub, 0.6)],
                                    "auto retained; model rejected outside MODEL"))
        state = FsmState.STATE_MODEL
        pump(0.3)
        results.append(settle_check(0.2, [(model_pub, 0.2)], "MODEL EEF ingress"))
        results.append(settle_check(0.2, [(model_pub, 0.2), (auto_pub, 0.6), (joint_pub, 0.5)],
                                    "EEF owner rejects auto and joint"))
        state = FsmState.STATE_NO_CONTROL
        pump(0.4, [(model_pub, 0.6)])
        state = FsmState.STATE_MODEL
        pump(0.3)
        joint_result = settle_check(None, [(joint_pub, 0.05)], "joint path retained after re-entry")
        results.append(joint_result)
        joint_baseline = (joint_result["min"] + joint_result["max"]) / 2
        results.append(settle_check(joint_baseline, [(joint_pub, 0.05), (model_pub, 0.6)],
                                    "joint owner rejects model IK", tolerance=1e-4))
        state = FsmState.STATE_SERVO_ALIGN
        pump(0.4)
        results.append(settle_check(0.12, [(auto_pub, 0.12)], "auto resumes after MODEL exit"))
        print(json.dumps({"passed": True, "results": results}, indent=2))
    finally:
        state = FsmState.STATE_NO_CONTROL
        pump(0.2)
        node.destroy_subscription(subscription)
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
