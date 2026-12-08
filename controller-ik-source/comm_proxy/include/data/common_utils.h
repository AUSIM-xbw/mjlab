#pragma once

#include <cmath>

class CommonUtils
{
public:
    // 检查是否有键盘输入
    static bool hasInput();

    // 设置当前线程的 CPU 亲和性
    // cpu_id: 要绑定的 CPU 核心编号（0, 1, 2, ...）
    // 返回: true 表示设置成功，false 表示失败
    static bool setCPUAffinity(int cpu_id);

    // 角度转弧度
    static inline float degToRad(float degrees) {
        return degrees * M_PI / 180.0f;
    }

    // 弧度转角度
    static inline float radToDeg(float radians) {
        return radians * 180.0f / M_PI;
    }
    // 角度转弧度
    static inline float radpsToRpm(float radps) {
        return radps / (2 * M_PI) *60;
    }

    // Check if a motor is a gripper by motor_index
    static inline bool isGripperMotor(int motor_index) {
        return motor_index == 7;  // Both grippers are at index 7 in their groups
    }

    static inline float rosToSpiGripperPos(
        float ros_pos,
        float ros_closed,
        float ros_open,
        float spi_closed,
        float spi_open) {
        const float ros_range = ros_open - ros_closed;
        const float normalized = ros_range == 0.0f ? 0.0f : (ros_pos - ros_closed) / ros_range;
        return spi_closed + (spi_open - spi_closed) * normalized;
    }

    static inline float spiToRosGripperPos(
        float spi_pos,
        float ros_closed,
        float ros_open,
        float spi_closed,
        float spi_open) {
        const float spi_range = spi_open - spi_closed;
        const float normalized = spi_range == 0.0f ? 0.0f : (spi_pos - spi_closed) / spi_range;
        return ros_closed + (ros_open - ros_closed) * normalized;
    }

    static inline float rosToSpiGripperVel(
        float ros_vel,
        float ros_closed,
        float ros_open,
        float spi_closed,
        float spi_open) {
        const float ros_range = ros_open - ros_closed;
        return ros_range == 0.0f ? 0.0f : ros_vel * (spi_open - spi_closed) / ros_range;
    }

    static inline float spiToRosGripperVel(
        float spi_vel,
        float ros_closed,
        float ros_open,
        float spi_closed,
        float spi_open) {
        const float spi_range = spi_open - spi_closed;
        return spi_range == 0.0f ? 0.0f : spi_vel * (ros_open - ros_closed) / spi_range;
    }
};
