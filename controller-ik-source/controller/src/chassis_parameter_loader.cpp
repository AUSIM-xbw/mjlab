#include "chassis_parameter_loader.h"

ChassisParameterSnapshot loadChassisParameterSnapshot(const rclcpp::Node& node) {
  ChassisParameterSnapshot p;
  node.get_parameter("chassis_length", p.length);
  node.get_parameter("chassis_width", p.width);
  node.get_parameter("wheel_radius", p.wheel_radius);
  node.get_parameter("vx_limit", p.vx_limit);
  node.get_parameter("vy_limit", p.vy_limit);
  node.get_parameter("omega_z_limit", p.omega_z_limit);
  int sign = 1;
  node.get_parameter("omega_z_direction_sign", sign);
  p.omega_z_direction_sign = static_cast<double>(sign);
  std::vector<int64_t> signs;
  node.get_parameter("hub_velocity_direction_signs", signs);
  for (size_t i = 0; i < 4 && i < signs.size(); ++i)
    p.hub_velocity_direction_signs[i] = static_cast<int>(signs[i]);
  node.get_parameter("steer_vel_ctrl_kp", p.steer_vel_ctrl_kp);
  node.get_parameter("steer_vel_ctrl_kd", p.steer_vel_ctrl_kd);
  node.get_parameter("steer_max_velocity_rad_s", p.steer_max_velocity_rad_s);
  node.get_parameter("steer_static_hold_error_deadband", p.steer_static_hold_error_deadband);
  node.get_parameter("steer_static_hold_target_delta_threshold", p.steer_static_hold_target_delta_threshold);
  const char* names[] = {"LFSteer_Joint", "RFSteer_Joint", "RRSteer_Joint", "LRSteer_Joint"};
  for (size_t i = 0; i < 4; ++i) {
    node.get_parameter(std::string("steer_joint_limits.") + names[i] + ".min", p.steer_limits[i].first);
    node.get_parameter(std::string("steer_joint_limits.") + names[i] + ".max", p.steer_limits[i].second);
  }
  return p;
}
