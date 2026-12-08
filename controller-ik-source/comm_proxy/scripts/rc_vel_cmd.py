#!/usr/bin/env python3
"""
UART遥控节点 - 接收SBUS遥控器信号并发布速度指令

从UART接收SBUS格式的遥控器信号，解析后发布ROS2速度指令
通道映射：
    - 通道0（第一个数字）: omega（角速度）
    - 通道2（第三个数字）: vx（X方向速度）
    - 通道3（第四个数字）: vy（Y方向速度）

输入范围: [1097, 1879] (PWM值)
映射到: [-Vmax_X, Vmax_X], [-Vmax_Y, Vmax_Y] 或 [-OmegaMax, OmegaMax]
死区: 在中心值±死区范围内，输出速度为0（X、Y、OMEGA分别独立设置）

Author: Code Review Expert
"""

import serial
import time
import rclpy
import os
from rclpy.node import Node
from can_comm.msg import BaseVelCmd

# ---------- 速度参数配置（可修改） ----------
VMAX_X = 0.50      # X方向最大速度 (m/s)
VMAX_Y = 0.50      # Y方向最大速度 (m/s)
OMEGA_MAX = 1.50   # 最大角速度 (rad/s)

# ---------- 死区配置（可修改） ----------
DEADZONE_X = 0    # X方向死区范围（SBUS值，中心值±此值）
DEADZONE_Y = 0    # Y方向死区范围（SBUS值，中心值±此值）
DEADZONE_OMEGA = 0  # OMEGA方向死区范围（SBUS值，中心值±此值）

# SBUS输入范围
SBUS_MIN = 1097
SBUS_MAX = 1879
SBUS_MID = (SBUS_MIN + SBUS_MAX) / 2.0  # 1488

# 遥控器超时配置（可修改）
RC_TIMEOUT_SEC = 0.2  # 200ms 未收到数据则视为超时，速度归零

# SBUS滤波比例（可修改）
SBUS_FILTER_RATIO = 0.1  # 滤波比例，0.0表示不滤波，1.0表示完全使用当前值


class UartVelCmd(Node):
    """UART遥控节点 - 接收SBUS信号并发布速度指令"""

    def __init__(self):
        super().__init__('uart_vel_cmd')

        # 创建发布者
        self.publisher = self.create_publisher(BaseVelCmd, 'base_vel_cmd', 10)

        # 初始化UART串口
        self.ser = serial.Serial(
            port='/dev/ttyS0',       # 串口设备
            baudrate=100000,         # SBUS 标准波特率
            bytesize=serial.EIGHTBITS,
            parity=serial.PARITY_EVEN,
            stopbits=serial.STOPBITS_TWO,
            timeout=0.05             # 超时 50ms
        )

        # 数据缓冲区
        self.buffer = bytearray()

        # 当前速度状态
        self.vx = 0.0
        self.vy = 0.0
        self.omega = 0.0

        # 最后收到有效遥控器数据的时间
        self.last_rc_time = time.time()

        # SBUS数据记录文件（用于调试）
        self.sbus_log_file = os.path.expanduser('~/sbus_debug.log')
        self.sbus_log_enabled = True  # 设置为False可禁用日志记录

        # 上一次的SBUS值（用于跳变滤波）
        self.last_omega_sbus = None
        self.last_vx_sbus = None
        self.last_vy_sbus = None

        # 删除旧的日志文件（如果存在），开始新的记录
        if self.sbus_log_enabled and os.path.exists(self.sbus_log_file):
            try:
                os.remove(self.sbus_log_file)
                self.get_logger().info(f'已删除旧日志文件: {self.sbus_log_file}')
            except Exception as e:
                self.get_logger().warn(f'无法删除旧日志文件: {e}')

        # 发布频率 (Hz)
        self.timer = self.create_timer(0.02, self.publish_cmd)  # 50Hz

        self.get_logger().info('UART遥控节点已启动')
        self.get_logger().info(f'串口: /dev/ttyS0, 波特率: 100000')
        self.get_logger().info(f'Vmax_X: {VMAX_X} m/s, Vmax_Y: {VMAX_Y} m/s, OmegaMax: {OMEGA_MAX} rad/s')
        self.get_logger().info(f'死区 - X: ±{DEADZONE_X}, Y: ±{DEADZONE_Y}, Omega: ±{DEADZONE_OMEGA}')

    def parse_sbus(self, frame):
        """
        解析 25 字节 SBUS 帧，返回 16 个通道的值（1000~2000）
        """
        if len(frame) != 25 or frame[0] != 0x0F:
            return None

        data = frame[1:23]
        ch = [0]*16

        ch[0]  = ((data[0]    | data[1]<<8) & 0x07FF)
        ch[1]  = ((data[1]>>3 | data[2]<<5) & 0x07FF)
        ch[2]  = ((data[2]>>6 | data[3]<<2 | data[4]<<10) & 0x07FF)
        ch[3]  = ((data[4]>>1 | data[5]<<7) & 0x07FF)
        ch[4]  = ((data[5]>>4 | data[6]<<4) & 0x07FF)
        ch[5]  = ((data[6]>>7 | data[7]<<1 | data[8]<<9) & 0x07FF)
        ch[6]  = ((data[8]>>2 | data[9]<<6) & 0x07FF)
        ch[7]  = ((data[9]>>5 | data[10]<<3) & 0x07FF)
        ch[8]  = ((data[11]    | data[12]<<8) & 0x07FF)
        ch[9]  = ((data[12]>>3 | data[13]<<5) & 0x07FF)
        ch[10] = ((data[13]>>6 | data[14]<<2 | data[15]<<10) & 0x07FF)
        ch[11] = ((data[15]>>1 | data[16]<<7) & 0x07FF)
        ch[12] = ((data[16]>>4 | data[17]<<4) & 0x07FF)
        ch[13] = ((data[17]>>7 | data[18]<<1 | data[19]<<9) & 0x07FF)
        ch[14] = ((data[19]>>2 | data[20]<<6) & 0x07FF)
        ch[15] = ((data[20]>>5 | data[21]<<3) & 0x07FF)

        # 转换为标准 PWM 范围 1000~2000
        ch_pwm = [1000 + int(c * 1000 / 2047) for c in ch]
        return ch_pwm

    def map_sbus_to_velocity(self, sbus_value, max_vel, deadzone=0):
        """
        将SBUS值映射到速度范围，线性映射，支持死区
        输入:
            sbus_value (1097~1879): SBUS输入值
            max_vel: 最大速度值
            deadzone: 死区范围（SBUS值，中心值±此值）
        输出: 速度值 (-max_vel ~ max_vel)，死区内返回0
        """
        # 限制输入范围
        sbus_value = max(SBUS_MIN, min(SBUS_MAX, sbus_value))

        # 检查是否在死区内
        if deadzone > 0:
            if abs(sbus_value - SBUS_MID) <= deadzone:
                return 0.0

        # 计算有效范围（去除死区后的范围）
        # 死区范围：[SBUS_MID - deadzone, SBUS_MID + deadzone]
        # 负方向有效范围：[SBUS_MIN, SBUS_MID - deadzone]
        # 正方向有效范围：[SBUS_MID + deadzone, SBUS_MAX]
        neg_range_start = SBUS_MIN
        neg_range_end = SBUS_MID - deadzone
        pos_range_start = SBUS_MID + deadzone
        pos_range_end = SBUS_MAX

        neg_range_size = neg_range_end - neg_range_start  # 负方向有效范围大小
        pos_range_size = pos_range_end - pos_range_start  # 正方向有效范围大小

        # 线性映射
        if sbus_value < SBUS_MID - deadzone:
            # 负方向：线性映射到 [-max_vel, 0]
            # 相对位置：0（最小值）-> 1（最大值），映射到 -max_vel -> 0
            rel_pos = (sbus_value - neg_range_start) / neg_range_size
            vel = -max_vel * (1.0 - rel_pos)
        else:  # sbus_value > SBUS_MID + deadzone
            # 正方向：线性映射到 [0, max_vel]
            # 相对位置：0（最小值）-> 1（最大值），映射到 0 -> max_vel
            rel_pos = (sbus_value - pos_range_start) / pos_range_size
            vel = max_vel * rel_pos

        return vel

    def filter_sbus_jump(self, current_value, last_value):
        """
        过滤SBUS值的跳变（尖刺）
        如果变化超过阈值，则使用上一次的值
        返回: 滤波后的SBUS值
        """
        if last_value is None:
            # 第一次接收数据，直接返回
            return current_value

        return current_value * SBUS_FILTER_RATIO + last_value * (1.0 - SBUS_FILTER_RATIO)

    def process_sbus_channels(self, channels):
        """
        处理SBUS通道数据，更新速度指令
        channels: 16个通道的PWM值列表
        """
        if len(channels) < 4:
            return

        # 更新最后收到数据的时间
        self.last_rc_time = time.time()

        # 通道0 -> omega（角速度）
        omega_sbus_raw = channels[0]
        omega_sbus = self.filter_sbus_jump(omega_sbus_raw, self.last_omega_sbus)
        self.last_omega_sbus = omega_sbus
        # 通道2 -> vx（X方向速度）
        vx_sbus_raw = channels[2]
        vx_sbus = self.filter_sbus_jump(vx_sbus_raw, self.last_vx_sbus)
        self.last_vx_sbus = vx_sbus
        # 通道3 -> vy（Y方向速度）
        vy_sbus_raw = channels[3]
        vy_sbus = self.filter_sbus_jump(vy_sbus_raw, self.last_vy_sbus)
        self.last_vy_sbus = vy_sbus
        # 通道9 -> 急停（打下就发送0速度指令）
        stop_sig = channels[9]
        if stop_sig > 1500:  # 打下是1883
            self.omega = 0.0
            self.vx = 0.0
            self.vy = 0.0
        else:  # 打上是1101
            self.omega = -1 * self.map_sbus_to_velocity(omega_sbus, OMEGA_MAX, DEADZONE_OMEGA)
            self.vx = self.map_sbus_to_velocity(vx_sbus, VMAX_X, DEADZONE_X)
            self.vy = -1 * self.map_sbus_to_velocity(vy_sbus, VMAX_Y, DEADZONE_Y)

        # 保存SBUS值到文件（用于调试）
        if self.sbus_log_enabled:
            try:
                with open(self.sbus_log_file, 'a') as f:
                    timestamp = time.time()
                    # 保存原始值和滤波后的值，便于对比分析
                    # 注意：omega_sbus, vx_sbus, vy_sbus 是滤波后的值（可能是浮点数），需要转换为整数
                    f.write(f"{timestamp:.6f},{int(omega_sbus_raw)},{int(vx_sbus_raw)},{int(vy_sbus_raw)},{int(omega_sbus)},{int(vx_sbus)},{int(vy_sbus)}\n")
                    f.flush()  # 立即刷新缓冲区，确保数据写入磁盘
            except Exception as e:
                self.get_logger().warn(f'无法写入SBUS日志文件: {e}')

        # 可选：打印调试信息
        # self.get_logger().info(f'Channels: {channels[:4]}, Vel: [{self.vx:.3f}, {self.vy:.3f}, {self.omega:.3f}]')

    def read_uart_loop(self):
        """读取UART数据的主循环"""
        try:
            while rclpy.ok():
                # 处理ROS回调
                rclpy.spin_once(self, timeout_sec=0.01)

                # 读取UART数据
                bytes_read = self.ser.read(25)  # 一次最多读取25字节
                if not bytes_read:
                    continue

                self.buffer += bytes_read

                # 滑动窗口解析 SBUS 帧
                while len(self.buffer) >= 25:
                    frame = self.buffer[:25]
                    self.buffer = self.buffer[1:]  # 滑动一字节

                    channels = self.parse_sbus(frame)
                    if channels:
                        self.process_sbus_channels(channels)

                time.sleep(0.002)  # 防止 CPU 占用过高

        except KeyboardInterrupt:
            self.get_logger().info('接收到中断信号，正在退出...')
        except Exception as e:
            self.get_logger().error(f'UART读取异常: {e}')
        finally:
            self.cleanup()

    def publish_cmd(self):
        """发布速度指令"""
        # 检查遥控器超时：如果超过指定时间未收到数据，速度归零
        current_time = time.time()
        time_since_last_rc = current_time - self.last_rc_time

        if time_since_last_rc > RC_TIMEOUT_SEC:
            # 超时，将所有速度设为0
            self.vx = 0.0
            self.vy = 0.0
            self.omega = 0.0

        msg = BaseVelCmd()

        # 设置 header 时间戳
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "rc_vel_cmd"

        msg.velocity = [self.vx, self.vy]
        msg.omega = self.omega

        self.publisher.publish(msg)

    def cleanup(self):
        """清理资源"""
        if self.ser and self.ser.is_open:
            # 发送零速度指令
            self.vx = 0.0
            self.vy = 0.0
            self.omega = 0.0
            self.publish_cmd()

            self.ser.close()
            self.get_logger().info('串口已关闭，已发送零速度指令')


def main(args=None):
    rclpy.init(args=args)

    node = UartVelCmd()

    try:
        node.read_uart_loop()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
