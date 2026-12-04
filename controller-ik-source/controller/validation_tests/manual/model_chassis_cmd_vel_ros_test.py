"""仅在 docker --network none 等隔离 ROS 图运行，使用私有话题与合成反馈。"""
import argparse
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import time
import uuid

os.environ.setdefault("ROS_DOMAIN_ID", "216")
os.environ["ROS_LOCALHOST_ONLY"] = "1"

import rclpy
from rclpy.qos import qos_profile_sensor_data
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from morphi_msgs.msg import FsmState
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("binary", type=Path)
    parser.add_argument("profile", type=Path)
    parser.add_argument("--urdf", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    prefix = "/model_chassis_test_" + uuid.uuid4().hex[:8]
    rclpy.init()
    node = rclpy.create_node("model_chassis_test")
    publishers = {
        "body": node.create_publisher(JointState, prefix + "/body", qos_profile_sensor_data),
        "odom": node.create_publisher(Odometry, prefix + "/odom", 10),
        "fsm": node.create_publisher(FsmState, prefix + "/fsm", 10),
        "velocity": node.create_publisher(Twist, prefix + "/velocity", 10),
        "ik": node.create_publisher(JointTrajectory, prefix + "/ik", qos_profile_sensor_data),
    }
    twists, bodies = [], []
    subscriptions = [
        node.create_subscription(Twist, prefix + "/out", twists.append, 100),
        node.create_subscription(JointState, prefix + "/body_out", bodies.append, 100),
    ]
    parameters = {
        "body_state_topic": prefix + "/body", "odom_topic": prefix + "/odom",
        "fsm_state_topic": prefix + "/fsm", "body_cmd_topic": prefix + "/body_out",
        "cmd_vel_topic": prefix + "/out", "cmd_vel_stamped_topic": prefix + "/out_stamped",
        "controller_stop_request_topic": prefix + "/stop",
        "model_chassis.cmd_vel_topic": prefix + "/velocity",
        # 使用不同于 YAML 默认值的阈值，验证启动参数覆盖进入实际发布路径。
        "model_chassis.cmd_vel_linear_deadband": 0.0002,
        "model_chassis.cmd_vel_angular_deadband": 0.0003,
        "viservo.model_ik_topic": prefix + "/ik",
        "viservo.manual_ik_topic": prefix + "/manual_ik",
        "viservo.auto_ik_topic": prefix + "/auto_ik",
        "viservo.manual_cmd_vel_topic": prefix + "/manual_velocity",
        "viservo.model_cmd_vel_topic": prefix + "/servo_velocity",
        "viservo.auto_cmd_vel_topic": prefix + "/auto_velocity",
        "wb_traj_topic": prefix + "/joint",
        "urdf_path": str(args.urdf),
        "forcectrl_processor.urdf_path": str(args.urdf),
        "model_x_steer.enabled": "true",
    }
    command = [str(args.binary), "--ros-args", "--params-file", str(args.profile)]
    for key, value in parameters.items():
        command += ["-p", f"{key}:={value}"]
    body = JointState()
    body.name = (["Waist1_Joint", "Waist2_Joint", "Waist3_Joint"]
                 + [f"{side}arm{i}_Joint" for side in ("L", "R") for i in range(1, 8)]
                 + ["Lgripper_Joint", "Rgripper_Joint", "Head1_Joint", "Head2_Joint"]
                 + [f"{corner}{motor}_Joint" for corner in ("LF", "RF", "RR", "LR")
                    for motor in ("Steer", "Hub")])
    body.position = [0.16, 0.0, 0.0] + [0.0] * (len(body.name) - 3)
    body.velocity = [0.0] * len(body.name)
    body.effort = [0.0] * len(body.name)
    state = FsmState.STATE_SERVO_ALIGN
    log = (args.output / "controller.log").open("w")
    process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)

    def pump(seconds, velocity=None, arm=False):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            assert process.poll() is None, "controller exited; inspect controller.log"
            body.header.stamp = node.get_clock().now().to_msg()
            publishers["body"].publish(body)
            odom = Odometry()
            odom.header.stamp = body.header.stamp
            odom.pose.pose.orientation.w = 1.0
            publishers["odom"].publish(odom)
            publishers["fsm"].publish(FsmState(state_code=state))
            if velocity is not None:
                publishers["velocity"].publish(velocity)
            if arm:
                trajectory = JointTrajectory()
                trajectory.header.stamp = body.header.stamp
                trajectory.joint_names = ["Larm1_Joint"]
                trajectory.points = [JointTrajectoryPoint(positions=[0.05], velocities=[0.0])]
                publishers["ik"].publish(trajectory)
            # 两路输出均可达 50Hz；持续消费回调，避免把前一阶段 DDS 积压当成当前输出。
            tick_end = min(deadline, time.monotonic() + 0.025)
            while time.monotonic() < tick_end:
                rclpy.spin_once(node, timeout_sec=0.003)

    def observe(velocity=None, arm=False):
        twists.clear()
        bodies.clear()
        pump(0.18, velocity, arm)
        assert twists and bodies, "no output on private topics"

    def stopped():
        assert all(abs(m.linear.x) + abs(m.linear.y) + abs(m.angular.z) < 1e-9 for m in twists)
        for message in bodies:
            for index, name in enumerate(message.name):
                if "Hub_Joint" in name:
                    assert math.isfinite(message.velocity[index]) and abs(message.velocity[index]) < 1e-9

    results = []
    try:
        deadline = time.monotonic() + 10
        while any(pub.get_subscription_count() == 0 for pub in publishers.values()):
            pump(0.1)
            assert time.monotonic() < deadline, "private input paths not ready"
        forward = Twist()
        forward.linear.x = 0.12
        pump(0.4, forward)
        observe(forward)
        stopped()
        results.append("non-MODEL rejects model velocity")
        state = FsmState.STATE_MODEL
        pump(0.5, forward)
        observe(forward)
        assert all(abs(m.linear.x - 0.12) < 1e-9 for m in twists), [m.linear.x for m in twists]
        for message in bodies:
            for index, name in enumerate(message.name):
                if "Steer_Joint" in name:
                    assert abs(message.position[index]) < 1e-6, "MODEL X-steer overwrote velocity steering"
        assert any(abs(m.velocity[i]) > 1e-6 for m in bodies
                   for i, name in enumerate(m.name) if "Hub_Joint" in name)
        results.append("MODEL forward reaches Twist and wheel motors; X-steer bypassed")
        # MODEL 使用独立死区：小速度停车，混合分量只清零对应轴。
        tiny = Twist()
        tiny.linear.x = 0.00015
        tiny.linear.y = -0.00014
        tiny.angular.z = 0.00025
        pump(0.3, tiny)
        observe(tiny)
        stopped()
        results.append("MODEL deadband stops published Twist and hub motors")
        mixed = Twist()
        mixed.linear.x = 0.12
        mixed.linear.y = -0.00015
        mixed.angular.z = 0.00025
        pump(0.3, mixed)
        observe(mixed)
        assert all(abs(m.linear.x - 0.12) < 1e-9 and
                   m.linear.y == 0.0 and m.angular.z == 0.0 for m in twists)
        assert any(abs(m.velocity[i]) > 1e-6 for m in bodies
                   for i, name in enumerate(m.name) if "Hub_Joint" in name)
        results.append("MODEL deadband filters axes independently and motion resumes")
        pump(0.45)
        observe()
        stopped()
        results.append("silent timeout keeps zero chassis ownership")
        pump(0.3, forward)
        observe(forward)
        assert all(abs(m.linear.x - 0.12) < 1e-9 for m in twists), [m.linear.x for m in twists]
        invalid = Twist()
        invalid.angular.z = float("inf")
        pump(0.15, invalid)
        observe(invalid)
        stopped()
        results.append("fresh command resumes; invalid command stops")
        pump(0.3, forward)
        state = FsmState.STATE_SERVO_ALIGN
        pump(0.3)
        observe(forward)
        stopped()
        state = FsmState.STATE_MODEL
        pump(0.3)
        observe()
        stopped()
        results.append("exit and re-entry cannot revive previous MODEL velocity")
        pump(0.6, forward, arm=True)
        observe(forward, arm=True)
        assert all(abs(m.linear.x - 0.12) < 1e-9 for m in twists), [m.linear.x for m in twists]
        assert any("Larm1_Joint" in m.name and
                   math.isfinite(m.position[m.name.index("Larm1_Joint")]) and
                   abs(m.position[m.name.index("Larm1_Joint")]) > 1e-6 for m in bodies)
        results.append("MODEL EEF upper-body target coexists with chassis velocity")
        report = {"passed": True, "cases": results}
        (args.output / "results.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2))
    finally:
        if process.poll() is None:
            process.send_signal(signal.SIGINT)
            try:
                process.wait(timeout=8)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        log.close()
        # 显式释放两路订阅；保留订阅引用到测试结束，并在销毁节点前清理。
        for subscription in subscriptions:
            node.destroy_subscription(subscription)
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
