#!/usr/bin/env python3
"""
7自由度机械臂关节位姿控制节点
ROS2节点功能：
1. 订阅 JointState 状态话题获取当前关节状态
2. 发布 JointState 控制命令
3. 支持设置目标关节角，实现平滑运动控制
4. 固定50Hz频率发送控制指令
"""

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import JointState
import numpy as np
from typing import List, Optional

# 机械臂配置参数
JOINT_NUM = 7  # 关节数量，单个机械臂
CONTROL_FREQ = 50.0  # 控制频率(Hz)
DEFAULT_KP = [10.] * JOINT_NUM
DEFAULT_KD = [1.] * JOINT_NUM
DEFAULT_SPEED = 0.0  # 默认关节运动速度(rad/s)
DEFAULT_TORQUE = 0.0 # 默认扭矩
ENABLE_CONTROL = True   # 使能控制标志
CLIP_LOW = [-1.] * JOINT_NUM
CLIP_HIGH = [1.] * JOINT_NUM
DEAD_ZONE = [1.] * JOINT_NUM
ACC_MUL = [0.] * JOINT_NUM

class ArmJointController(Node):
    def __init__(self):
        super().__init__(
            'arm_joint_controller',
            automatically_declare_parameters_from_overrides=True
        )
        self.get_logger().info(f"Node 名称: {self.get_name()}")

        # 初始化状态变量
        self.current_joint_position = np.zeros(JOINT_NUM)
        self.current_joint_velocity = np.zeros(JOINT_NUM)
        self.current_joint_torque = np.zeros(JOINT_NUM)
        self.target_joint_angles: List[float] = [0.0] * JOINT_NUM  # 目标关节角度
        self.motion_start_time: Optional[float] = None  # 运动开始时间
        self.motion_duration: float = 2.0  # 运动持续时间(秒)
        self.last_error = np.zeros(JOINT_NUM)
        self.acc_error = np.zeros(JOINT_NUM)

        # 加载参数
        self.load_parameters()

        # QoS配置（适配实时控制需求）
        qos_profile = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10
        )
        # 订阅关节状态话题
        self.joint_state_sub = self.create_subscription(
            JointState,
            self.topic_state,
            self.joint_state_callback,
            qos_profile
        )
        # 创建控制指令发布者
        self.motor_cmd_pub = self.create_publisher(
            JointState,
            self.topic_cmd,
            qos_profile
        )
        # 创建控制定时器（50Hz）
        self.control_timer = self.create_timer(
            1.0 / CONTROL_FREQ,
            self.control_callback
        )

        self.get_logger().info("7自由度机械臂关节控制器已启动")
        self.get_logger().info(f"目标关节角: {self.target_joint_angles}")
        self.get_logger().info(f"运动持续时间: {self.motion_duration}秒")
        # 启用键盘监听线程（按 'q' 停止机械臂）
        # threading.Thread(target=self.keyboard_thread, daemon=True).start()
        # self.get_logger().info("键盘监听线程已启动（按 'q' 停止机械臂）")

    def load_parameters(self):
        """加载ROS2参数"""
        # 获取目标关节角参数
        target_angles = self.get_parameter('target_joint_angles').get_parameter_value().double_array_value
        if len(target_angles) == JOINT_NUM:
            self.target_joint_angles = target_angles
        else:
            self.get_logger().warn(f"目标关节角参数长度错误，使用默认值: {self.target_joint_angles}")

        # 获取运动持续时间
        duration = self.get_parameter('motion_duration').get_parameter_value().double_value
        if duration > 0.1:
            self.motion_duration = duration
        else:
            self.get_logger().warn(f"运动持续时间参数无效，使用默认值: {self.motion_duration}")

        self.kp = list(self.get_parameter_or('kp', DEFAULT_KP).value)
        self.kd = list(self.get_parameter_or('kd', DEFAULT_KD).value)
        self.speed = float(self.get_parameter_or('speed', DEFAULT_SPEED).value)
        self.torque = float(self.get_parameter_or('torque', DEFAULT_TORQUE).value)
        self.clip_low = list(self.get_parameter_or('clip_low', CLIP_LOW).value)
        self.clip_high = list(self.get_parameter_or('clip_high', CLIP_HIGH).value)
        self.dead_zone = list(self.get_parameter_or('dead_zone', DEAD_ZONE).value)
        self.acc_mul = list(self.get_parameter_or('acc_mul', ACC_MUL).value)
        self.topic_state = str(self.get_parameter_or('topic_state', '/body_state').value)
        self.topic_cmd = str(self.get_parameter_or('topic_cmd', '/body_cmd').value)
        self.joint_names = list(self.get_parameter_or('joint_names', []).value)
        if len(self.joint_names) != JOINT_NUM:
            self.joint_names = [f'joint_{i + 1}' for i in range(JOINT_NUM)]
            self.get_logger().warn(f"joint_names 参数长度错误，使用默认占位名: {self.joint_names}")

    def joint_state_callback(self, msg: JointState):
        """关节状态回调函数"""
        try:
            if len(msg.name) != len(msg.position):
                self.get_logger().warn(f"JointState name/position 长度不一致: {len(msg.name)} vs {len(msg.position)}")
                return

            name_to_index = {name: idx for idx, name in enumerate(msg.name)}
            if any(name not in name_to_index for name in self.joint_names):
                missing = [name for name in self.joint_names if name not in name_to_index]
                self.get_logger().warn(f"状态消息缺少关节: {missing}")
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
            # 仅在首次获取状态时记录运动开始时间
            if self.motion_start_time is None:
                self.motion_start_time = self.get_clock().now().nanoseconds / 1e9

        except Exception as e:
            self.get_logger().error(f"解析关节状态消息出错: {str(e)}")

    def calculate_interpolated_angle(self) -> float:
        """计算插值后的目标关节角（平滑运动）"""
        if self.motion_start_time is None:
            # 尚未获取到关节状态，返回当前目标值
            return self.target_joint_angles

        # 获取当前时间
        current_time = self.get_clock().now().nanoseconds / 1e9
        elapsed_time = current_time - self.motion_start_time

        # 获取当前关节角度（如果未获取到则使用目标值）
        current_angle = self.current_joint_position

        # 插值计算
        if elapsed_time >= self.motion_duration:
            # 运动完成，返回目标角度
            return self.target_joint_angles
        else:
            # 线性插值（可替换为S型曲线插值）
            ratio = elapsed_time / self.motion_duration
            # 使用余弦插值实现平滑启停
            smooth_ratio = 0.5 * (1 - np.cos(np.pi * ratio))
            interpolated_angle = current_angle + smooth_ratio * (self.target_joint_angles - current_angle)
            return interpolated_angle

    def control_callback(self):
        """控制指令发布回调函数（50Hz）"""
        if self.motion_start_time is None:
            # 尚未接收到关节状态，不发送控制指令
            return
        try:
            # 计算插值后的目标角度
            target_angle = self.calculate_interpolated_angle()
            # 创建消息
            cmd_msg = JointState()
            cmd_msg.header.stamp = self.get_clock().now().to_msg()
            cmd_msg.name = list(self.joint_names)
            cmd_msg.position = list(target_angle)

            error = np.array(target_angle) - np.array(self.current_joint_position)
            error = np.clip(error, -0.3, 0.3)
            derror = error - self.last_error
            self.last_error = error
            for i in range(7):
                if abs(error[i]) >= self.dead_zone[i]:
                    self.acc_error[i] += error[i] * self.acc_mul[i]
            self.acc_error = np.clip(self.acc_error, self.clip_low, self.clip_high)
            cmd_msg.velocity = list(derror)
            cmd_msg.effort = list(self.acc_error)

            # 日志输出运动进度
            current_time = self.get_clock().now().nanoseconds / 1e9
            elapsed_time = current_time - self.motion_start_time
            progress = min(100.0, (elapsed_time / self.motion_duration) * 100)
            if progress % 10 == 0:  # 每10%输出一次日志
                self.get_logger().debug(f"运动进度: {progress:.1f}%")
            # 超过一段时间自动掉下来
            # if elapsed_time - self.motion_duration >= 5.0:
            #     cmd_msg.enable = [False] * JOINT_NUM
            # 发布控制指令
            self.motor_cmd_pub.publish(cmd_msg)

        except Exception as e:
            self.get_logger().error(f"生成控制指令出错: {str(e)}")

def main(args=None):
    """主函数"""
    rclpy.init(args=args)

    # 创建控制器节点
    arm_controller = ArmJointController()

    try:
        # 自旋节点
        rclpy.spin(arm_controller)
    except KeyboardInterrupt:
        arm_controller.get_logger().info("接收到退出信号，正在停止控制器...")
    except Exception as e:
        arm_controller.get_logger().error(f"节点运行出错: {str(e)}")
    finally:
        # 关闭节点
        arm_controller.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
