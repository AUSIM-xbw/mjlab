#include "model_x_steer_controller.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <unordered_map>

void ModelXSteerController::configure(const ModelXSteerConfig& config) {
    config_ = config;
    reset();
}

void ModelXSteerController::reset() {
    last_error_.fill(0.0);
    last_target_.fill(std::numeric_limits<double>::quiet_NaN());
    was_active_ = false;
}

std::array<double, 4> ModelXSteerController::targets() const {
    const double diagonal = std::abs(config_.chassis_length) > 1e-9
        ? std::atan2(config_.chassis_width, config_.chassis_length)
        : M_PI / 4.0;
    return {-diagonal, diagonal, -diagonal, diagonal};
}

bool ModelXSteerController::apply(sensor_msgs::msg::JointState& body_cmd,
                                  const FeedbackSnapshot& feedback,
                                  bool model_active) {
    if (!config_.enabled || !model_active) {
        reset();
        return false;
    }

    body_cmd.position.resize(body_cmd.name.size(), 0.0);
    body_cmd.velocity.resize(body_cmd.name.size(), 0.0);

    std::unordered_map<std::string, size_t> body_index;
    body_index.reserve(body_cmd.name.size() + kSteerJointNames.size() + kHubJointNames.size());
    for (size_t index = 0; index < body_cmd.name.size(); ++index) {
        body_index[body_cmd.name[index]] = index;
    }

    auto ensure_joint = [&](const std::string& name) {
        const auto existing = body_index.find(name);
        if (existing != body_index.end()) return existing->second;
        body_cmd.name.push_back(name);
        body_cmd.position.push_back(0.0);
        body_cmd.velocity.push_back(0.0);
        if (!body_cmd.effort.empty()) body_cmd.effort.push_back(0.0);
        const size_t index = body_cmd.name.size() - 1;
        body_index.emplace(name, index);
        return index;
    };

    const auto desired_angles = targets();
    for (size_t wheel = 0; wheel < kSteerJointNames.size(); ++wheel) {
        const size_t steer_index = ensure_joint(kSteerJointNames[wheel]);
        (void)ensure_joint(kHubJointNames[wheel]);
        const double desired = desired_angles[wheel];

        double measured = desired;
        const auto feedback_it = feedback.body_state_pos.find(kSteerJointNames[wheel]);
        if (feedback_it != feedback.body_state_pos.end() && std::isfinite(feedback_it->second)) {
            measured = feedback_it->second;
        } else if (std::isfinite(body_cmd.position[steer_index])) {
            measured = body_cmd.position[steer_index];
        }

        const double error = normalizeAngle(desired - measured);
        const double error_delta = was_active_ ? error - last_error_[wheel] : 0.0;
        const double target_delta = was_active_ && std::isfinite(last_target_[wheel])
            ? normalizeAngle(desired - last_target_[wheel]) : 0.0;
        double velocity = config_.kp * error + config_.kd * error_delta;
        if (std::abs(target_delta) <= config_.target_delta_threshold &&
            std::abs(error) <= config_.error_deadband) {
            velocity = 0.0;
        }
        velocity = std::clamp(velocity, -config_.max_velocity_rad_s,
                              config_.max_velocity_rad_s);

        body_cmd.position[steer_index] = desired;
        body_cmd.velocity[steer_index] = velocity;
        last_error_[wheel] = error;
        last_target_[wheel] = desired;
    }
    was_active_ = true;
    return true;
}
