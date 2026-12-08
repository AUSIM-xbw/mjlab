#include "data/velocity_position_servo.h"

#include <algorithm>
#include <cmath>
#include <limits>

float computeVelocityPositionServoCommand(
    float target_position,
    float target_velocity,
    float current_position,
    float current_velocity,
    float kp,
    float kd,
    float velocity_limit,
    float position_deadband,
    bool target_stable)
{
    if (!std::isfinite(target_position) ||
        !std::isfinite(current_position) ||
        !std::isfinite(current_velocity)) {
        return 0.0f;
    }

    const float finite_target_velocity =
        std::isfinite(target_velocity) ? target_velocity : 0.0f;
    const float position_error = target_position - current_position;
    if (target_stable &&
        std::abs(finite_target_velocity) <= std::numeric_limits<float>::epsilon() &&
        std::abs(position_error) <= position_deadband) {
        return 0.0f;
    }

    float command_velocity = finite_target_velocity +
        kp * position_error +
        kd * (finite_target_velocity - current_velocity);
    if (!std::isfinite(command_velocity)) {
        return 0.0f;
    }

    if (std::isfinite(velocity_limit) && velocity_limit > 0.0f) {
        command_velocity = std::clamp(
            command_velocity,
            -velocity_limit,
            velocity_limit);
    }
    return command_velocity;
}
