#ifndef MPC_CHASSIS_PARAMETER_LOADER_H
#define MPC_CHASSIS_PARAMETER_LOADER_H

#include <array>
#include <utility>
#include <vector>
#include <rclcpp/rclcpp.hpp>

struct ChassisParameterSnapshot {
  double length = 0.35, width = 0.33, wheel_radius = 0.075;
  double vx_limit = 0.5, vy_limit = 0.5, omega_z_limit = 1.5;
  double omega_z_direction_sign = 1.0;
  std::array<int, 4> hub_velocity_direction_signs{{1, -1, -1, 1}};
  double steer_vel_ctrl_kp = 6.0, steer_vel_ctrl_kd = 0.5;
  double steer_max_velocity_rad_s = 6.283;
  double steer_static_hold_error_deadband = 0.001;
  double steer_static_hold_target_delta_threshold = 0.000001;
  std::array<std::pair<double, double>, 4> steer_limits{{
      {-2.3, 2.3}, {-2.3, 2.3}, {-2.3, 2.3}, {-2.3, 2.3}}};
};

// Read the shared top-level 4WIS contract once. Callers copy the snapshot into
// their chain-specific parameter structures, preserving the historical keys.
ChassisParameterSnapshot loadChassisParameterSnapshot(const rclcpp::Node& node);

#endif
