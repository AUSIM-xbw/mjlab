#!/usr/bin/env python3

import os
import sqlite3
import threading

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message
from sensor_msgs.msg import JointState


JOINT_NUM = 7


class TrajectoryPlayer(Node):
    """读取 ros2bag 轨迹数据，并通过 /body_cmd 回放指定关节子集。"""

    def __init__(self) -> None:
        super().__init__('trajectory_player_node')

        self.declare_parameters(
            namespace='',
            parameters=[
                ('bag_path', ''),
                ('play_speed', 1.0),
                ('bag_topic', '/joint_state'),
                ('feedback_topic', '/body_state'),
                ('topic_control', '/body_cmd'),
                ('joint_names', ['Rarm1_Joint', 'Rarm2_Joint', 'Rarm3_Joint', 'Rarm4_Joint', 'Rarm5_Joint', 'Rarm6_Joint', 'Rarm7_Joint']),
                ('auto_play', False),
                ('init_target_joint_angles', [0., 0., 0., 0., 0., 0., 0.]),
                ('init_duration', 2.0),
            ]
        )

        self.bag_path = self.get_parameter('bag_path').get_parameter_value().string_value
        self.play_speed = self.get_parameter('play_speed').get_parameter_value().double_value
        self.bag_topic = self.get_parameter('bag_topic').get_parameter_value().string_value
        self.feedback_topic = self.get_parameter('feedback_topic').get_parameter_value().string_value
        self.topic_control = self.get_parameter('topic_control').get_parameter_value().string_value
        self.joint_names = list(self.get_parameter('joint_names').get_parameter_value().string_array_value)
        self.auto_play = self.get_parameter('auto_play').get_parameter_value().bool_value
        self.init_target_joint_angles = np.array(
            self.get_parameter('init_target_joint_angles').get_parameter_value().double_array_value,
            dtype=float,
        )
        self.init_duration = self.get_parameter('init_duration').get_parameter_value().double_value

        if len(self.joint_names) != JOINT_NUM:
            raise ValueError(f'joint_names 长度必须是 {JOINT_NUM}，当前为 {len(self.joint_names)}')
        if self.init_target_joint_angles.shape[0] != JOINT_NUM:
            raise ValueError(f'init_target_joint_angles 长度必须是 {JOINT_NUM}')

        self.current_joint_position = np.zeros(JOINT_NUM)
        self.current_joint_velocity = np.zeros(JOINT_NUM)
        self.current_joint_torque = np.zeros(JOINT_NUM)
        self.init_start_time = None
        self.last_error = np.zeros(JOINT_NUM)
        self.acc_error = np.zeros(JOINT_NUM)
        self.acc_error_limit = 10.0
        self.finish_init = False
        self.is_playing = False

        self.traj_pos = []
        self.traj_vel = []
        self.traj_torque = []

        qos_profile = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10
        )

        self.joint_state_sub = self.create_subscription(
            JointState,
            self.feedback_topic,
            self.joint_state_callback,
            qos_profile
        )

        self.joint_control_pub = self.create_publisher(
            JointState,
            self.topic_control,
            qos_profile
        )

        self.get_logger().info('轨迹播放器节点已启动')
        self.get_logger().info(f'  - bag路径: {self.bag_path if self.bag_path else "未设置"}')
        self.get_logger().info(f'  - 播放速度: {self.play_speed}x')
        self.get_logger().info(f'  - bag轨迹话题: {self.bag_topic}')
        self.get_logger().info(f'  - 实时反馈话题: {self.feedback_topic}')
        self.get_logger().info(f'  - 控制话题: {self.topic_control}')
        self.get_logger().info(f'  - joint_names: {self.joint_names}')
        self.get_logger().info(f'  - 自动播放: {self.auto_play}')

        if self.bag_path:
            self.load_bag(self.bag_path)
            if self.auto_play:
                threading.Thread(target=self.play_trajectory, daemon=True).start()

    def joint_state_callback(self, msg: JointState):
        try:
            if len(msg.name) != len(msg.position):
                self.get_logger().warn(f'JointState name/position 长度不一致: {len(msg.name)} vs {len(msg.position)}')
                return

            name_to_index = {name: idx for idx, name in enumerate(msg.name)}
            if any(name not in name_to_index for name in self.joint_names):
                missing = [name for name in self.joint_names if name not in name_to_index]
                self.get_logger().warn(f'状态消息缺少关节: {missing}')
                return

            indices = [name_to_index[name] for name in self.joint_names]
            self.current_joint_position = np.array([msg.position[idx] for idx in indices], dtype=float)
            self.current_joint_velocity = np.array(
                [msg.velocity[idx] if idx < len(msg.velocity) else 0.0 for idx in indices],
                dtype=float
            )
            self.current_joint_torque = np.array(
                [msg.effort[idx] if idx < len(msg.effort) else 0.0 for idx in indices],
                dtype=float
            )

            if self.init_start_time is None:
                self.init_start_time = self.get_clock().now().nanoseconds / 1e9
        except Exception as exc:
            self.get_logger().error(f'解析关节状态消息出错: {exc}')

    def _extract_bag_vectors(self, msg_type: str, msg) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if msg_type == 'can_comm/msg/ArmState':
            return (
                np.array(msg.position, dtype=float),
                np.array(msg.velocity, dtype=float),
                np.array(msg.torque, dtype=float),
            )

        if msg_type == 'sensor_msgs/msg/JointState':
            if msg.name:
                name_to_index = {name: idx for idx, name in enumerate(msg.name)}
                missing = [name for name in self.joint_names if name not in name_to_index]
                if missing:
                    raise ValueError(f'bag 轨迹缺少关节: {missing}')
                indices = [name_to_index[name] for name in self.joint_names]
            else:
                if len(msg.position) < JOINT_NUM:
                    raise ValueError(f'bag 轨迹 position 长度不足: {len(msg.position)}')
                indices = list(range(JOINT_NUM))

            pos = np.array([msg.position[idx] for idx in indices], dtype=float)
            vel = np.array([msg.velocity[idx] if idx < len(msg.velocity) else 0.0 for idx in indices], dtype=float)
            effort = np.array([msg.effort[idx] if idx < len(msg.effort) else 0.0 for idx in indices], dtype=float)
            return pos, vel, effort

        raise ValueError(f'暂不支持的 bag 消息类型: {msg_type}')

    def load_bag(self, bag_path: str) -> bool:
        if not os.path.exists(bag_path):
            self.get_logger().error(f'Bag 文件不存在: {bag_path}')
            return False

        conn = sqlite3.connect(bag_path)
        cursor = conn.cursor()

        try:
            cursor.execute('SELECT id, type FROM topics WHERE name = ?', (self.bag_topic,))
            topic_result = cursor.fetchone()
            if not topic_result:
                raise ValueError(f'话题 {self.bag_topic} 不存在于 bag 文件中')

            topic_id, msg_type = topic_result
            self.get_logger().info(f'找到 bag 话题: {self.bag_topic} | 消息类型: {msg_type}')

            cursor.execute(
                '''
                SELECT timestamp, data FROM messages
                WHERE topic_id = ?
                ORDER BY timestamp ASC
                ''',
                (topic_id,)
            )

            msg_class = get_message(msg_type)
            for timestamp, data in cursor.fetchall():
                msg = deserialize_message(data, msg_class)
                pos, vel, effort = self._extract_bag_vectors(msg_type, msg)
                self.traj_pos.append((timestamp, pos))
                self.traj_vel.append((timestamp, vel))
                self.traj_torque.append((timestamp, effort))
        finally:
            conn.close()

        self.get_logger().info('成功读取数据')
        self.get_logger().info(f'位置数据条数: {len(self.traj_pos)}')
        self.get_logger().info(f'速度数据条数: {len(self.traj_vel)}')
        self.get_logger().info(f'扭矩数据条数: {len(self.traj_torque)}')
        return True

    def calculate_interpolated_angle(self) -> np.ndarray:
        if self.init_start_time is None:
            return self.init_target_joint_angles

        current_time = self.get_clock().now().nanoseconds / 1e9
        elapsed_time = current_time - self.init_start_time
        current_angle = self.current_joint_position

        if elapsed_time >= self.init_duration:
            return self.init_target_joint_angles

        ratio = elapsed_time / self.init_duration
        smooth_ratio = 0.5 * (1 - np.cos(np.pi * ratio))
        return current_angle + smooth_ratio * (self.init_target_joint_angles - current_angle)

    def _publish_joint_command(self, position: np.ndarray, velocity: np.ndarray, effort: np.ndarray) -> None:
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = list(self.joint_names)
        msg.position = list(position)
        msg.velocity = list(velocity)
        msg.effort = list(effort)
        self.joint_control_pub.publish(msg)

    def play_trajectory(self) -> None:
        if not self.traj_pos:
            self.get_logger().warn('没有加载轨迹数据，请先加载 bag 文件')
            return

        if not self.finish_init:
            self.get_logger().info('执行初始运动到目标位置...')
            while True:
                target_pos = self.calculate_interpolated_angle()
                current_pos = self.current_joint_position
                error_pos = np.clip(target_pos - current_pos, -0.3, 0.3)
                derror = error_pos - self.last_error
                self.last_error = error_pos
                self.acc_error += error_pos
                self.acc_error = np.clip(self.acc_error, -self.acc_error_limit, self.acc_error_limit)

                self._publish_joint_command(target_pos, derror, self.acc_error)

                current_time = self.get_clock().now().nanoseconds / 1e9
                if current_time - self.init_start_time >= self.init_duration:
                    break

                threading.Event().wait(0.02)

            self.get_logger().info('初始运动完成，开始播放轨迹')
            self.finish_init = True

        self.last_error = np.zeros(JOINT_NUM)
        self.acc_error = np.zeros(JOINT_NUM)

        self.is_playing = True
        self.get_logger().info(f'开始播放轨迹，速度倍率: {self.play_speed}x')

        start_time = self.traj_pos[0][0]
        end_time = self.traj_pos[-1][0]
        total_duration = (end_time - start_time) / 1e9 / self.play_speed
        self.get_logger().info(f'预计播放时长: {total_duration:.2f}秒')

        time_sleep = total_duration / len(self.traj_pos)
        self.get_logger().info(f'[Debug] 轨迹发送间隔: {time_sleep:.4f}秒')

        for i in range(len(self.traj_pos)):
            if not self.is_playing:
                self.get_logger().info('轨迹播放已暂停')
                return

            target_pos = self.traj_pos[i][1]
            current_pos = self.current_joint_position
            error_pos = np.clip(target_pos - current_pos, -0.3, 0.3)
            derror = error_pos - self.last_error
            self.last_error = error_pos
            self.acc_error += error_pos
            self.acc_error = np.clip(self.acc_error, -self.acc_error_limit, self.acc_error_limit)

            velocity = derror + self.traj_vel[i][1]
            self._publish_joint_command(target_pos, velocity, self.acc_error)

            self.get_logger().info(f'发布控制指令 - 位置: {[round(float(x), 3) for x in target_pos]}')
            self.get_logger().info(f'发布控制指令 - 速度: {[round(float(x), 3) for x in velocity]}')
            self.get_logger().info(f'发布控制指令 - 力矩: {[round(float(x), 3) for x in self.acc_error]}\n')

            threading.Event().wait(time_sleep / self.play_speed)

            if time_sleep > 0.0 and i % max(1, int(1 / time_sleep)) == 0:
                self.get_logger().info(f'播放进度: {i / len(self.traj_pos) * 100:.2f}%')

        self.get_logger().info('轨迹播放完成')
        self.is_playing = False

    def stop_playback(self):
        self.is_playing = False
        self.get_logger().info('轨迹播放已停止')


def main(args=None) -> None:
    rclpy.init(args=args)
    player = TrajectoryPlayer()

    try:
        rclpy.spin(player)
    except KeyboardInterrupt:
        player.get_logger().info('收到退出信号，正在停止...')
    finally:
        player.stop_playback()
        player.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
