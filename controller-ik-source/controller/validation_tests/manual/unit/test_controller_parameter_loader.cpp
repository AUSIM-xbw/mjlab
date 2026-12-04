#include <gtest/gtest.h>
#include <vector>
#include <rclcpp/rclcpp.hpp>
#include "controller_parameter_loader.h"
#include "chassis_parameter_loader.h"

TEST(ControllerParameterLoader, ReadsTopicAndQosSnapshot) {
  int argc = 0;
  char **argv = nullptr;
  rclcpp::init(argc, argv);
  auto node = std::make_shared<rclcpp::Node>("parameter_loader_test");
  node->declare_parameter("emergency_stop_topic", "/custom/stop");
  node->declare_parameter("cmd_vel_topic", "custom_cmd");
  node->declare_parameter("viservo.manual_ik_topic", "manual_custom");
  node->declare_parameter("viservo.auto_ik_topic", "auto_custom");
  node->declare_parameter("viservo.model_ik_topic", "model_ik_custom");
  node->declare_parameter("viservo.manual_cmd_vel_topic", "manual_vel");
  node->declare_parameter("viservo.model_cmd_vel_topic", "model_vel");
  node->declare_parameter("model_chassis.cmd_vel_topic", "/custom/model_velocity");
  node->declare_parameter("viservo.auto_cmd_vel_topic", "auto_vel");
  node->declare_parameter("wheel_odom.wheel_odom_topic", "/wheel_custom");
  node->declare_parameter("wheel_odom.wheel_velocity_topic", "/wheel_vel_custom");
  node->declare_parameter("wheel_odom.wheel_odom_path_topic", "/wheel_path_custom");
  node->declare_parameter("body_state_qos_reliable", true);
  node->declare_parameter("auto_ik_qos_reliable", false);
  ControllerParameterLoader loader(*node);
  const auto topics = loader.loadTopics();
  const auto qos = loader.loadQos();
  EXPECT_EQ(topics.emergency_stop, "/custom/stop");
  EXPECT_EQ(topics.cmd_vel, "custom_cmd");
  EXPECT_EQ(topics.manual_ik, "manual_custom");
  EXPECT_EQ(topics.model_ik, "model_ik_custom");
  EXPECT_EQ(topics.model_chassis_cmd_vel, "/custom/model_velocity");
  EXPECT_EQ(topics.wheel_odom_path, "/wheel_path_custom");
  EXPECT_TRUE(qos.body_state_reliable);
  EXPECT_FALSE(qos.auto_ik_reliable);
  rclcpp::shutdown();
}

TEST(ControllerParameterLoader, ReadsGripperDefaultsAndOverrides) {
  int argc = 0;
  char **argv = nullptr;
  rclcpp::init(argc, argv);
  auto node = std::make_shared<rclcpp::Node>("parameter_loader_gripper_test");
  node->declare_parameter("whole_body_mpc.gripper_mapping.enabled", true);
  node->declare_parameter("whole_body_mpc.gripper_mapping.input_min", 0.1);
  node->declare_parameter("whole_body_mpc.gripper_mapping.input_max", 0.9);
  node->declare_parameter("whole_body_mpc.gripper_mapping.output_min", -2.0);
  node->declare_parameter("whole_body_mpc.gripper_mapping.output_max", 2.0);
  node->declare_parameter("whole_body_mpc.gripper_command.velocity", 80.0);
  node->declare_parameter("whole_body_mpc.gripper_command.effort", 0.8);
  node->declare_parameter("whole_body_mpc.gripper_profile", "mapping_only");
  node->declare_parameter("whole_body_mpc.gripper_command.max_velocity", 6.0);
  node->declare_parameter("whole_body_mpc.gripper_command.position_mapping.output_min", 0.05);
  node->declare_parameter("whole_body_mpc.gripper_command.position_mapping.output_max", 0.95);
  const auto values = ControllerParameterLoader(*node).loadGripper();
  EXPECT_TRUE(values.mapping_enabled);
  EXPECT_DOUBLE_EQ(values.input_min, 0.1);
  EXPECT_DOUBLE_EQ(values.input_max, 0.9);
  EXPECT_DOUBLE_EQ(values.output_min, -2.0);
  EXPECT_DOUBLE_EQ(values.output_max, 2.0);
  EXPECT_DOUBLE_EQ(values.command_velocity, 80.0);
  EXPECT_DOUBLE_EQ(values.command_effort, 0.8);
  EXPECT_EQ(values.profile, "mapping_only");
  EXPECT_DOUBLE_EQ(values.command_max_velocity, 6.0);
  EXPECT_DOUBLE_EQ(values.position_output_min, 0.05);
  EXPECT_DOUBLE_EQ(values.position_output_max, 0.95);
  rclcpp::shutdown();
}

TEST(ControllerParameterLoader, ReadsSharedChassisSnapshot) {
  int argc = 0;
  char **argv = nullptr;
  rclcpp::init(argc, argv);
  auto node = std::make_shared<rclcpp::Node>("parameter_loader_chassis_test");
  node->declare_parameter("chassis_length", 0.42);
  node->declare_parameter("chassis_width", 0.31);
  node->declare_parameter("wheel_radius", 0.08);
  node->declare_parameter("vx_limit", 1.1);
  node->declare_parameter("vy_limit", 1.2);
  node->declare_parameter("omega_z_limit", 1.3);
  node->declare_parameter("omega_z_direction_sign", -1);
  node->declare_parameter("hub_velocity_direction_signs", std::vector<int64_t>{-1, 1, 1, -1});
  node->declare_parameter("steer_vel_ctrl_kp", 7.0);
  node->declare_parameter("steer_vel_ctrl_kd", 0.7);
  node->declare_parameter("steer_max_velocity_rad_s", 5.5);
  node->declare_parameter("steer_static_hold_error_deadband", 0.002);
  node->declare_parameter("steer_static_hold_target_delta_threshold", 0.003);
  for (const auto &name : {"LFSteer_Joint", "RFSteer_Joint", "RRSteer_Joint", "LRSteer_Joint"}) {
    node->declare_parameter(std::string("steer_joint_limits.") + name + ".min", -1.0);
    node->declare_parameter(std::string("steer_joint_limits.") + name + ".max", 1.0);
  }
  const auto chassis = loadChassisParameterSnapshot(*node);
  EXPECT_DOUBLE_EQ(chassis.length, 0.42);
  EXPECT_DOUBLE_EQ(chassis.width, 0.31);
  EXPECT_DOUBLE_EQ(chassis.omega_z_direction_sign, -1.0);
  EXPECT_EQ(chassis.hub_velocity_direction_signs[1], 1);
  EXPECT_DOUBLE_EQ(chassis.steer_limits[2].second, 1.0);
  rclcpp::shutdown();
}
