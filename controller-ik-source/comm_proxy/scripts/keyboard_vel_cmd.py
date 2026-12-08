#!/usr/bin/env python3
"""
键盘遥控节点 - 切换式触发控制

控制方式:
    W - 切换前进 (再按取消，按S也取消)
    S - 切换后退 (再按取消，按W也取消)
    A - 切换左移 (再按取消，按D也取消)
    D - 切换右移 (再按取消，按A也取消)
    Q - 切换逆时针旋转 (再按取消，按E也取消)
    E - 切换顺时针旋转 (再按取消，按Q也取消)

    空格 - 清空所有指令 (紧急停止)
    Ctrl+C - 退出

Author: Code Review Expert
"""

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray
import sys
import termios
import tty
import select

from can_comm.msg import BaseVelCmd


class KeyboardTeleop(Node):
    """键盘遥控节点 - 切换式触发"""

    # 速度参数
    LINEAR_VEL = 0.1   # 线速度 m/s
    ANGULAR_VEL = 0.1  # 角速度 rad/s

    def __init__(self):
        super().__init__('keyboard_teleop')

        # 创建发布者
        self.publisher = self.create_publisher(BaseVelCmd, 'base_vel_cmd', 10)


        # 当前速度状态
        self.vx = 0.0
        self.vy = 0.0
        self.omega = 0.0

        # 发布频率 (Hz)
        self.timer = self.create_timer(0.02, self.publish_cmd)  # 50Hz

        # 终端设置
        self.old_settings = None
        self.running = True

        self.get_logger().info('键盘遥控节点已启动')
        self.print_instructions()
        self.print_status()

    def print_instructions(self):
        """打印使用说明"""
        instructions = """
╔═══════════════════════════════════════════════════╗
║           键盘遥控 - 切换式触发                   ║
╠═══════════════════════════════════════════════════╣
║  W/S - 前进/后退 (互斥，再按取消)                 ║
║  A/D - 左移/右移 (互斥，再按取消)                 ║
║  Q/E - 逆时针/顺时针 (互斥，再按取消)             ║
║                                                   ║
║  空格 - 紧急停止 (清空所有指令)                   ║
║  Ctrl+C - 退出                                    ║
╠═══════════════════════════════════════════════════╣
║  线速度: {:.2f} m/s  |  角速度: {:.2f} rad/s      ║
╚═══════════════════════════════════════════════════╝
        """.format(self.LINEAR_VEL, self.ANGULAR_VEL)
        print(instructions)

    def print_status(self):
        """打印当前状态"""
        # 方向指示
        vx_str = "前进" if self.vx > 0 else ("后退" if self.vx < 0 else "---")
        vy_str = "左移" if self.vy > 0 else ("右移" if self.vy < 0 else "---")
        omega_str = "逆时针" if self.omega > 0 else ("顺时针" if self.omega < 0 else "---")

        status = f"\r[状态] X: {vx_str:^4} | Y: {vy_str:^4} | 旋转: {omega_str:^4} | 指令: [{self.vx:+.2f}, {self.vy:+.2f}, {self.omega:+.2f}]    "
        sys.stdout.write(status)
        sys.stdout.flush()

    def handle_key(self, key):
        """处理按键输入"""
        changed = False

        if key == ' ':
            # 空格 - 清空所有
            self.vx = 0.0
            self.vy = 0.0
            self.omega = 0.0
            changed = True

        elif key == 'w':
            # W - 前进切换
            if self.vx > 0:
                self.vx = 0.0  # 已经前进，取消
            else:
                self.vx = self.LINEAR_VEL  # 切换到前进
            changed = True

        elif key == 's':
            # S - 后退切换
            if self.vx < 0:
                self.vx = 0.0  # 已经后退，取消
            else:
                self.vx = -self.LINEAR_VEL  # 切换到后退
            changed = True

        elif key == 'a':
            # A - 左移切换
            if self.vy > 0:
                self.vy = 0.0  # 已经左移，取消
            else:
                self.vy = self.LINEAR_VEL  # 切换到左移
            changed = True

        elif key == 'd':
            # D - 右移切换
            if self.vy < 0:
                self.vy = 0.0  # 已经右移，取消
            else:
                self.vy = -self.LINEAR_VEL  # 切换到右移
            changed = True

        elif key == 'q':
            # Q - 逆时针切换
            if self.omega > 0:
                self.omega = 0.0  # 已经逆时针，取消
            else:
                self.omega = self.ANGULAR_VEL  # 切换到逆时针
            changed = True

        elif key == 'e':
            # E - 顺时针切换
            if self.omega < 0:
                self.omega = 0.0  # 已经顺时针，取消
            else:
                self.omega = -self.ANGULAR_VEL  # 切换到顺时针
            changed = True

        if changed:
            self.print_status()

    def publish_cmd(self):
        """发布速度指令"""
        msg = BaseVelCmd()
        msg.velocity = [self.vx, self.vy]
        msg.omega = self.omega

        self.publisher.publish(msg)

    def setup_terminal(self):
        """设置终端为原始模式"""
        self.old_settings = termios.tcgetattr(sys.stdin)
        tty.setcbreak(sys.stdin.fileno())

    def restore_terminal(self):
        """恢复终端设置"""
        if self.old_settings:
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, self.old_settings)

    def get_key(self):
        """非阻塞获取按键"""
        if select.select([sys.stdin], [], [], 0.01)[0]:
            return sys.stdin.read(1).lower()
        return None

    def run(self):
        """主循环"""
        try:
            self.setup_terminal()

            while self.running and rclpy.ok():
                # 处理ROS回调
                rclpy.spin_once(self, timeout_sec=0.01)

                # 检测按键
                key = self.get_key()
                if key:
                    if key == '\x03':  # Ctrl+C
                        break
                    self.handle_key(key)

        except Exception as e:
            self.get_logger().error(f'异常: {e}')
        finally:
            self.restore_terminal()
            self.stop()

    def stop(self):
        """停止并发送零指令"""
        self.vx = 0.0
        self.vy = 0.0
        self.omega = 0.0
        self.publish_cmd()
        print("\n\n[INFO] 已退出，发送零速度指令")


def main(args=None):
    rclpy.init(args=args)

    teleop = KeyboardTeleop()

    try:
        teleop.run()
    except KeyboardInterrupt:
        pass
    finally:
        teleop.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
