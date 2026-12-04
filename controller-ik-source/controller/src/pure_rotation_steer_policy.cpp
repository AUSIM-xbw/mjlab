#include "pure_rotation_steer_policy.h"

#include <algorithm>
#include <cmath>

namespace mpc_controller {

PureRotationSteerPolicy::PureRotationSteerPolicy(
    const bool enabled, const int confirmation_frames)
    : enabled_(enabled),
      confirmation_frames_(std::max(1, confirmation_frames)) {}

void PureRotationSteerPolicy::setEnabled(const bool enabled) {
    if (enabled_ != enabled) reset();
    enabled_ = enabled;
}

void PureRotationSteerPolicy::reset() {
    consecutive_frames_ = 0;
}

std::optional<CanonicalPureRotationCommand> PureRotationSteerPolicy::update(
    const double vx,
    const double vy,
    const double omega,
    const double chassis_length,
    const double chassis_width,
    const double wheel_radius,
    const std::array<int, 4>& hub_direction_signs) {
    constexpr double kVelocityDeadband = 1e-6;
    const double filtered_vx = std::abs(vx) < kVelocityDeadband ? 0.0 : vx;
    const double filtered_vy = std::abs(vy) < kVelocityDeadband ? 0.0 : vy;
    const double filtered_omega =
        std::abs(omega) < kVelocityDeadband ? 0.0 : omega;
    const bool is_pure_rotation =
        filtered_vx == 0.0 && filtered_vy == 0.0 && filtered_omega != 0.0;
    if (!enabled_ || !is_pure_rotation ||
        !std::isfinite(chassis_length) || chassis_length <= 0.0 ||
        !std::isfinite(chassis_width) || chassis_width <= 0.0 ||
        !std::isfinite(wheel_radius) || wheel_radius <= 0.0 ||
        !std::isfinite(omega)) {
        reset();
        return std::nullopt;
    }

    consecutive_frames_ = std::min(
        consecutive_frames_ + 1, confirmation_frames_ + 1);
    if (consecutive_frames_ < confirmation_frames_) return std::nullopt;

    CanonicalPureRotationCommand command;
    command.lock_entry = consecutive_frames_ == confirmation_frames_;
    const double angle = std::atan2(chassis_length, chassis_width);
    command.steer_targets = {angle, -angle, angle, -angle};

    const double half_length = chassis_length * 0.5;
    const double half_width = chassis_width * 0.5;
    const std::array<std::array<double, 2>, 4> wheel_positions{{
        { half_length,  half_width},
        { half_length, -half_width},
        {-half_length, -half_width},
        {-half_length,  half_width}}};
    for (size_t wheel = 0; wheel < wheel_positions.size(); ++wheel) {
        const double wheel_vx = -filtered_omega * wheel_positions[wheel][1];
        const double wheel_vy = filtered_omega * wheel_positions[wheel][0];
        const double wheel_heading = -command.steer_targets[wheel];
        const double signed_wheel_speed =
            wheel_vx * std::cos(wheel_heading) +
            wheel_vy * std::sin(wheel_heading);
        command.hub_velocities[wheel] =
            signed_wheel_speed / wheel_radius *
            static_cast<double>(hub_direction_signs[wheel]);
    }
    return command;
}

}  // namespace mpc_controller
