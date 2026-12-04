#!/usr/bin/env python3
"""
夹爪开合测试脚本 - 修正版

生成密集轨迹，每个点间隔 dt=33.3ms
三种信号类型：
1. 阶跃信号：立即切换
2. 斜坡信号（100ms）：3个点完成
3. 斜坡信号（200ms）：6个点完成

每种信号各执行两次开合动作（闭合→张开→闭合）
每组动作之间间隔 500ms
0 = 闭合，1 = 张开
"""

import rclpy
from rclpy.node import Node
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from builtin_interfaces.msg import Duration
import numpy as np


class GripperTester(Node):
    def __init__(self):
        super().__init__('gripper_tester')
        self.publisher = self.create_publisher(
            JointTrajectory,
            '/mpc_trajectory',
            10
        )
        self.dt = 0.0333  # 33.3ms
        self.get_logger().info('夹爪测试节点已启动')
        self.get_logger().info(f'时间步长: {self.dt*1000:.1f}ms')

    def create_dense_trajectory(self, time_position_pairs):
        """
        根据关键点生成密集轨迹

        Args:
            time_position_pairs: [(time_s, position), ...] 关键点列表

        Returns:
            完整的轨迹点列表
        """
        points = []

        # 计算总时长和点数
        total_time = time_position_pairs[-1][0]
        num_points = int(total_time / self.dt) + 1

        # 生成密集时间序列
        times = [i * self.dt for i in range(num_points)]

        # 插值计算每个时间点的位置
        key_times = [t for t, p in time_position_pairs]
        key_positions = [p for t, p in time_position_pairs]

        for t in times:
            # 找到当前时间所在的区间
            if t <= key_times[0]:
                pos = key_positions[0]
            elif t >= key_times[-1]:
                pos = key_positions[-1]
            else:
                # 线性插值
                for i in range(len(key_times) - 1):
                    if key_times[i] <= t <= key_times[i+1]:
                        t1, p1 = key_times[i], key_positions[i]
                        t2, p2 = key_times[i+1], key_positions[i+1]
                        if t2 > t1:
                            pos = p1 + (p2 - p1) * (t - t1) / (t2 - t1)
                        else:
                            pos = p1
                        break

            # 创建点
            point = JointTrajectoryPoint()
            point.positions = [pos, pos]
            point.velocities = [0.0, 0.0]

            sec = int(t)
            nanosec = int((t - sec) * 1e9)
            point.time_from_start = Duration(sec=sec, nanosec=nanosec)

            points.append(point)

        return points

    def create_full_trajectory(self):
        """创建完整测试轨迹"""
        key_points = []  # [(time_s, position), ...]
        current_time = 0.0
        eps = self.dt / 2  # 使用半个dt作为跳变间隔，确保在一个采样点内完成

        self.get_logger().info('\n' + '=' * 60)
        self.get_logger().info('构建轨迹关键点')
        self.get_logger().info('=' * 60)

        # ========== 测试 1: 阶跃信号 (2次) ==========
        self.get_logger().info('\n【测试 1】阶跃信号（真正的阶跃）')

        # 第1次：闭合 → 张开 → 闭合
        key_points.append((current_time, 0.0))
        self.get_logger().info(f'  关键点 {len(key_points)}: t={current_time:.3f}s, 闭合(0)')

        # 保持闭合，在跳变前
        current_time += 0.5
        key_points.append((current_time - eps, 0.0))  # 跳变前保持
        key_points.append((current_time, 1.0))          # 瞬间跳变
        self.get_logger().info(f'  关键点 {len(key_points)}: t={current_time:.3f}s, 张开(1) [阶跃]')

        # 保持张开，在跳变前
        current_time += 0.5
        key_points.append((current_time - eps, 1.0))  # 跳变前保持
        key_points.append((current_time, 0.0))          # 瞬间跳变
        self.get_logger().info(f'  关键点 {len(key_points)}: t={current_time:.3f}s, 闭合(0) [阶跃]')

        current_time += 0.5

        # 第2次
        key_points.append((current_time - eps, 0.0))
        key_points.append((current_time, 0.0))
        self.get_logger().info(f'  关键点 {len(key_points)}: t={current_time:.3f}s, 闭合(0)')

        current_time += 0.5
        key_points.append((current_time - eps, 0.0))
        key_points.append((current_time, 1.0))
        self.get_logger().info(f'  关键点 {len(key_points)}: t={current_time:.3f}s, 张开(1) [阶跃]')

        current_time += 0.5
        key_points.append((current_time - eps, 1.0))
        key_points.append((current_time, 0.0))
        self.get_logger().info(f'  关键点 {len(key_points)}: t={current_time:.3f}s, 闭合(0) [阶跃]')

        current_time += 0.5

        # ========== 测试 2: 斜坡 100ms (3个点) ==========
        self.get_logger().info('\n【测试 2】斜坡 100ms')

        # 第1次
        key_points.append((current_time - eps, 0.0))
        key_points.append((current_time, 0.0))
        self.get_logger().info(f'  关键点 {len(key_points)}: t={current_time:.3f}s, 闭合(0)')

        current_time += self.dt
        key_points.append((current_time, 0.5))

        current_time += self.dt
        key_points.append((current_time, 1.0))
        self.get_logger().info(f'  关键点 {len(key_points)}: t={current_time:.3f}s, 张开(1) [斜坡~{2*self.dt*1000:.0f}ms]')

        current_time += 0.5
        key_points.append((current_time - eps, 1.0))  # 保持张开
        key_points.append((current_time, 1.0))

        current_time += self.dt
        key_points.append((current_time, 0.5))

        current_time += self.dt
        key_points.append((current_time, 0.0))
        self.get_logger().info(f'  关键点 {len(key_points)}: t={current_time:.3f}s, 闭合(0) [斜坡~{2*self.dt*1000:.0f}ms]')

        current_time += 0.5

        # 第2次
        key_points.append((current_time - eps, 0.0))
        key_points.append((current_time, 0.0))
        self.get_logger().info(f'  关键点 {len(key_points)}: t={current_time:.3f}s, 闭合(0)')

        current_time += self.dt
        key_points.append((current_time, 0.5))

        current_time += self.dt
        key_points.append((current_time, 1.0))
        self.get_logger().info(f'  关键点 {len(key_points)}: t={current_time:.3f}s, 张开(1)')

        current_time += 0.5
        key_points.append((current_time - eps, 1.0))
        key_points.append((current_time, 1.0))

        current_time += self.dt
        key_points.append((current_time, 0.5))

        current_time += self.dt
        key_points.append((current_time, 0.0))
        self.get_logger().info(f'  关键点 {len(key_points)}: t={current_time:.3f}s, 闭合(0)')

        current_time += 0.5

        # ========== 测试 3: 斜坡 200ms (6个点) ==========
        self.get_logger().info('\n【测试 3】斜坡 200ms')

        # 第1次
        key_points.append((current_time - eps, 0.0))
        key_points.append((current_time, 0.0))
        self.get_logger().info(f'  关键点 {len(key_points)}: t={current_time:.3f}s, 闭合(0)')

        for i in range(1, 6):
            current_time += self.dt
            key_points.append((current_time, i * 0.2))
        self.get_logger().info(f'  关键点 {len(key_points)}: t={current_time:.3f}s, 张开(1) [斜坡~{5*self.dt*1000:.0f}ms]')

        current_time += 0.5
        key_points.append((current_time - eps, 1.0))
        key_points.append((current_time, 1.0))

        for i in range(4, -1, -1):
            current_time += self.dt
            key_points.append((current_time, i * 0.2))
        self.get_logger().info(f'  关键点 {len(key_points)}: t={current_time:.3f}s, 闭合(0) [斜坡~{5*self.dt*1000:.0f}ms]')

        current_time += 0.5

        # 第2次
        key_points.append((current_time - eps, 0.0))
        key_points.append((current_time, 0.0))
        self.get_logger().info(f'  关键点 {len(key_points)}: t={current_time:.3f}s, 闭合(0)')

        for i in range(1, 6):
            current_time += self.dt
            key_points.append((current_time, i * 0.2))
        self.get_logger().info(f'  关键点 {len(key_points)}: t={current_time:.3f}s, 张开(1)')

        current_time += 0.5
        key_points.append((current_time - eps, 1.0))
        key_points.append((current_time, 1.0))

        for i in range(4, -1, -1):
            current_time += self.dt
            key_points.append((current_time, i * 0.2))
        self.get_logger().info(f'  关键点 {len(key_points)}: t={current_time:.3f}s, 闭合(0)')

        # 生成密集轨迹
        self.get_logger().info('\n生成密集轨迹（每 33.3ms 一个点）...')
        points = self.create_dense_trajectory(key_points)

        # 创建轨迹消息
        traj = JointTrajectory()
        traj.header.stamp = self.get_clock().now().to_msg()
        traj.joint_names = ['Lgripper_Joint', 'Rgripper_Joint']
        traj.points = points

        total_time = current_time
        expected_points = int(total_time / self.dt) + 1

        self.get_logger().info('\n' + '=' * 60)
        self.get_logger().info(f'轨迹构建完成')
        self.get_logger().info(f'  总关键点数: {len(key_points)}')
        self.get_logger().info(f'  插值后总点数: {len(points)} (预期: {expected_points})')
        self.get_logger().info(f'  总时长: {total_time:.2f}s')
        self.get_logger().info(f'  时间步长: {self.dt*1000:.1f}ms')
        self.get_logger().info(f'  阶跃间隔: {eps*1000:.1f}ms (dt/2)')
        self.get_logger().info('=' * 60)

        return traj

    def run_test(self):
        """运行测试"""
        self.get_logger().info('\n' + '=' * 60)
        self.get_logger().info('夹爪开合测试')
        self.get_logger().info('=' * 60)

        traj = self.create_full_trajectory()

        self.get_logger().info('\n发布轨迹到 /mpc_trajectory...')
        self.publisher.publish(traj)
        self.get_logger().info('✅ 轨迹已发布！')

        total_time = traj.points[-1].time_from_start.sec + traj.points[-1].time_from_start.nanosec * 1e-9
        self.get_logger().info(f'\n请等待 {total_time:.1f} 秒观察夹爪动作')
        self.get_logger().info('=' * 60)


def main(args=None):
    rclpy.init(args=args)
    node = GripperTester()

    try:
        node.run_test()
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info('测试被用户中断')
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
