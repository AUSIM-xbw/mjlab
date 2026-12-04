#pragma once

#include <array>
#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <unordered_map>
#include "sensor_msgs/msg/joint_state.hpp"

// Map an upstream [0, 1] gripper target into the caller-validated output range.
// Non-finite inputs pass through so the publisher can apply its existing fallback.
inline double mapNormalizedGripperPosition(double position, double output_min,
                                           double output_max) {
    if (!std::isfinite(position)) return position;
    return output_min + (output_max - output_min) * std::clamp(position, 0.0, 1.0);
}

struct GripperCommandValues {
  double velocity{90.0};
  double effort{1.0};
};

struct GripperMitCommandParams {
  double max_velocity{9.42477796076938};  // normalized opening / second
  double output_min{0.05};
  double output_max{0.95};
};

// Only the shared trajectory's feedback copy uses upstream coordinates. The
// inbox and MIT velocity calculation retain the original actuator feedback.
inline void normalizeMappedGripperFeedback(
    sensor_msgs::msg::JointState& feedback, double output_min, double output_max) {
  const double span = output_max - output_min;  // validated by the parameter loader
  for (std::size_t i = 0; i < feedback.name.size(); ++i) {
    if (feedback.name[i] != "Lgripper_Joint" && feedback.name[i] != "Rgripper_Joint") continue;
    if (i < feedback.position.size() && std::isfinite(feedback.position[i]))
      feedback.position[i] = (feedback.position[i] - output_min) / span;
    if (i < feedback.velocity.size() && std::isfinite(feedback.velocity[i]))
      feedback.velocity[i] /= span;
  }
}

// Apply after position-only trajectory sampling, exactly once per publication.
// MIT velocity is signed opening rate, never the fixed PVT speed magnitude.
inline void applyMappedGripperCommands(
    sensor_msgs::msg::JointState& command,
    const GripperMitCommandParams& params,
    bool has_feedback,
    const std::unordered_map<std::string, double>& positions) {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  command.position.resize(command.name.size(), nan);
  command.velocity.resize(command.name.size(), nan);
  command.effort.resize(command.name.size(), nan);
  for (std::size_t i = 0; i < command.name.size(); ++i) {
    const auto& name = command.name[i];
    if (name != "Lgripper_Joint" && name != "Rgripper_Joint") continue;
    const auto measured = positions.find(name);
    // NaN q/dq means this owner disabled the joint. Do not regenerate an active
    // MIT command from an old/partial target or from missing position feedback.
    if (!std::isfinite(command.position[i]) || !std::isfinite(command.velocity[i]) ||
        !has_feedback || measured == positions.end() || !std::isfinite(measured->second)) {
      command.position[i] = command.velocity[i] = command.effort[i] = nan;
      continue;
    }
    command.position[i] = mapNormalizedGripperPosition(
        command.position[i], params.output_min, params.output_max);
    const double current = measured->second;
    command.velocity[i] = params.max_velocity * std::clamp(
        command.position[i] - current, -1.0, 1.0);
    command.effort[i] = 0.0;
  }
}

// Position uses normalized gripper opening, bounded to the physical [0, 1]
// range just as in the legacy mapping. Only the legacy/PVT profile uses these
// fixed speed/effort values. YAML actuator speed settings must never
// be fed back to the position-only trajectory executor as splice velocities.
inline void applyConfiguredGripperCommands(
    sensor_msgs::msg::JointState& command,
    const std::array<GripperCommandValues, 2>& values) {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  command.velocity.resize(command.name.size(), nan);
  command.effort.resize(command.name.size(), nan);
  for (std::size_t i = 0; i < command.name.size(); ++i) {
    const int side = command.name[i] == "Lgripper_Joint" ? 0 :
                     command.name[i] == "Rgripper_Joint" ? 1 : -1;
    if (side < 0) continue;
    if (i >= command.position.size() || !std::isfinite(command.position[i]) ||
        !std::isfinite(command.velocity[i])) {
      command.velocity[i] = command.effort[i] = nan;
      continue;
    }
    command.position[i] = std::clamp(command.position[i], 0.0, 1.0);
    command.velocity[i] = values[side].velocity;
    command.effort[i] = values[side].effort;
  }
}
