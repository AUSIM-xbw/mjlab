#ifndef MPC_MODEL_CHASSIS_COMMAND_H_
#define MPC_MODEL_CHASSIS_COMMAND_H_

#include <cmath>
#include <cstdint>
#include <optional>

#include "geometry_msgs/msg/twist.hpp"

// 调用方用 FSM 锁保护本对象；时间为接收端 steady clock 纳秒。
// 首条有效速度认领本轮底盘，超时后仍输出零速，避免回落到旧轨迹速度。
class ModelChassisCommand {
public:
    bool store(const geometry_msgs::msg::Twist& input, int64_t received_ns) {
        if (received_ns < 0 || !std::isfinite(input.linear.x) ||
            !std::isfinite(input.linear.y) || !std::isfinite(input.angular.z)) {
            stop();
            return false;
        }
        geometry_msgs::msg::Twist command;
        command.linear.x = input.linear.x;
        command.linear.y = input.linear.y;
        command.angular.z = input.angular.z;
        command_ = command;
        received_ns_ = received_ns;
        return true;
    }

    std::optional<geometry_msgs::msg::Twist> sample(
        int64_t now_ns, int64_t timeout_ns) const {
        if (!command_) return std::nullopt;
        if (timeout_ns <= 0 || now_ns < received_ns_ ||
            now_ns - received_ns_ >= timeout_ns) {
            return geometry_msgs::msg::Twist{};
        }
        return command_;
    }

    void stop() {
        if (command_) command_ = geometry_msgs::msg::Twist{};
    }

    void clear() { command_.reset(); }

private:
    std::optional<geometry_msgs::msg::Twist> command_;
    int64_t received_ns_ = 0;
};

#endif  // MPC_MODEL_CHASSIS_COMMAND_H_
