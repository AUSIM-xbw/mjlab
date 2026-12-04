#include "direct_cmd_vel_smoother.h"

#include <algorithm>
#include <cmath>

DirectCmdVelSmoother::DirectCmdVelSmoother(
    const DirectCmdVelSmootherConfig& config) : config_(config) {}

geometry_msgs::msg::Twist DirectCmdVelSmoother::update(
    const geometry_msgs::msg::Twist& target, double now_sec) {
    if (!config_.enabled) return target;

    if (!has_history_) {
        last_command_ = geometry_msgs::msg::Twist();
        last_time_sec_ = now_sec;
        has_history_ = true;
    }

    double dt = now_sec - last_time_sec_;
    if (!(dt > 0.0) || !std::isfinite(dt)) dt = 0.0;
    if (config_.dt_cap_sec > 0.0) dt = std::min(dt, config_.dt_cap_sec);
    const double alpha = config_.tau_sec > 0.0
        ? dt / (config_.tau_sec + dt) : 1.0;

    geometry_msgs::msg::Twist output = target;
    auto smooth_axis = [&](double previous, double desired, double max_rate) {
        const double low_pass = previous + alpha * (desired - previous);
        const double max_delta = std::max(0.0, max_rate) * dt;
        return previous + std::clamp(low_pass - previous, -max_delta, max_delta);
    };
    output.linear.x = smooth_axis(
        last_command_.linear.x, target.linear.x, config_.max_accel_x);
    output.linear.y = smooth_axis(
        last_command_.linear.y, target.linear.y, config_.max_accel_y);
    output.angular.z = smooth_axis(
        last_command_.angular.z, target.angular.z, config_.max_domega);

    last_command_ = output;
    last_time_sec_ = now_sec;
    return output;
}

void DirectCmdVelSmoother::applyDeadband(
    geometry_msgs::msg::Twist& command,
    double linear_deadband,
    double angular_deadband) {
    if (std::abs(command.linear.x) < std::max(0.0, linear_deadband)) {
        command.linear.x = 0.0;
    }
    if (std::abs(command.linear.y) < std::max(0.0, linear_deadband)) {
        command.linear.y = 0.0;
    }
    if (std::abs(command.angular.z) < std::max(0.0, angular_deadband)) {
        command.angular.z = 0.0;
    }
}

void DirectCmdVelSmoother::reset() {
    last_command_ = geometry_msgs::msg::Twist();
    last_time_sec_ = 0.0;
    has_history_ = false;
}
