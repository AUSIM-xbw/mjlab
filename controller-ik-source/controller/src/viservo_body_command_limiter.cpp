#include "viservo_body_command_limiter.h"

#include <algorithm>
#include <cmath>

ViservoBodyCommandLimiter::ViservoBodyCommandLimiter(
    ViservoBodyCommandLimiterConfig config)
    : config_(std::move(config)) {}

bool ViservoBodyCommandLimiter::usesAccelerationLimit(const std::string& joint_name) {
    return joint_name == "Waist1_Joint";
}

double ViservoBodyCommandLimiter::validDt(double now_sec) const {
    double dt = now_sec - last_command_time_sec_;
    if (!(dt > 0.0) || !std::isfinite(dt)) dt = config_.fallback_dt_sec;
    if (!(dt > 0.0) || !std::isfinite(dt)) dt = 0.01;
    return dt;
}

void ViservoBodyCommandLimiter::resetForJointOrder(
    const std::vector<std::string>& names) {
    joint_order_ = names;
    last_command_positions_.assign(names.size(), 0.0);
    last_position_errors_.assign(names.size(), 0.0);
    last_command_velocities_.assign(names.size(), 0.0);
    last_command_time_sec_ = 0.0;
    has_velocity_history_ = false;
}

void ViservoBodyCommandLimiter::reset() {
    joint_order_.clear();
    last_command_positions_.clear();
    last_position_errors_.clear();
    last_command_velocities_.clear();
    last_command_time_sec_ = 0.0;
    has_velocity_history_ = false;
}

ViservoBodyCommandLimiterResult ViservoBodyCommandLimiter::apply(
    sensor_msgs::msg::JointState& command,
    const std::unordered_map<std::string, double>& measured_positions,
    double now_sec) {
    ViservoBodyCommandLimiterResult result;
    if (command.position.size() != command.name.size()) {
        result.ok = false;
        return result;
    }
    if (command.velocity.size() != command.name.size()) {
        command.velocity.resize(command.name.size(), 0.0);
    }

    std::vector<size_t> nonfinite_indices;
    for (size_t i = 0; i < command.name.size(); ++i) {
        const auto measured = measured_positions.find(command.name[i]);
        if (measured != measured_positions.end() && !std::isfinite(measured->second)) {
            nonfinite_indices.push_back(i);
            result.dropped_nonfinite_feedback.push_back(command.name[i]);
        }
    }
    for (auto it = nonfinite_indices.rbegin(); it != nonfinite_indices.rend(); ++it) {
        command.name.erase(command.name.begin() + *it);
        command.position.erase(command.position.begin() + *it);
        command.velocity.erase(command.velocity.begin() + *it);
    }

    if (command.name != joint_order_) resetForJointOrder(command.name);
    const double dt = validDt(now_sec);

    for (size_t i = 0; i < command.name.size(); ++i) {
        const double q_ref = command.position[i];
        const double dq_ref = command.velocity[i];
        double q_meas = q_ref;
        const auto measured = measured_positions.find(command.name[i]);
        if (measured != measured_positions.end()) {
            q_meas = measured->second;
        } else if (last_command_positions_.size() == command.name.size()) {
            q_meas = last_command_positions_[i];
        }

        const double error = q_ref - q_meas;
        const double error_delta = error - last_position_errors_[i];
        double dq_command = dq_ref + config_.position_feedback_kp * error +
                            config_.position_feedback_kd * error_delta;
        last_position_errors_[i] = error;

        const auto limit = config_.joint_limits.find(command.name[i]);
        if (limit == config_.joint_limits.end()) {
            result.ok = false;
            result.missing_limit_joint = command.name[i];
            return result;
        }

        const auto& bounds = limit->second;
        dq_command = std::clamp(dq_command, -bounds.dq_max, bounds.dq_max);
        if (usesAccelerationLimit(command.name[i]) && has_velocity_history_) {
            const double max_delta = std::max(0.0, bounds.ddq_max) * dt;
            dq_command = std::clamp(
                dq_command, last_command_velocities_[i] - max_delta,
                last_command_velocities_[i] + max_delta);
        }

        command.velocity[i] = dq_command;
        double future_position = q_meas + dq_command * dt;
        if (future_position < bounds.q_min || future_position > bounds.q_max) {
            dq_command = std::clamp(dq_ref, -bounds.dq_max, bounds.dq_max);
            if (usesAccelerationLimit(command.name[i]) && has_velocity_history_) {
                const double max_delta = std::max(0.0, bounds.ddq_max) * dt;
                dq_command = std::clamp(
                    dq_command, last_command_velocities_[i] - max_delta,
                    last_command_velocities_[i] + max_delta);
            }
            command.velocity[i] = dq_command;
            future_position = q_meas + dq_command * dt;
            if (future_position < bounds.q_min || future_position > bounds.q_max) {
                const bool waist2_tolerance = command.name[i] == "Waist2_Joint";
                const double before = q_meas < bounds.q_min
                                          ? bounds.q_min - q_meas
                                          : (q_meas > bounds.q_max ? q_meas - bounds.q_max : 0.0);
                const double after = future_position < bounds.q_min
                                         ? bounds.q_min - future_position
                                         : (future_position > bounds.q_max
                                                ? future_position - bounds.q_max
                                                : 0.0);
                const bool moves_toward_range =
                    ((q_meas < bounds.q_min && future_position > q_meas) ||
                     (q_meas > bounds.q_max && future_position < q_meas)) &&
                    after < before;
                if (!(waist2_tolerance && moves_toward_range)) {
                    command.velocity[i] = 0.0;
                    command.position[i] = std::clamp(q_ref, bounds.q_min, bounds.q_max);
                    result.position_risk_joints.push_back(command.name[i]);
                }
            }
        }

        last_command_positions_[i] = q_ref;
        last_command_velocities_[i] = command.velocity[i];
    }

    last_command_time_sec_ = now_sec;
    has_velocity_history_ = true;
    return result;
}
