#include "mpc_runtime_contract_fixture.hpp"

namespace runtime_contract {
TEST_F(MpcRuntimeContract, NativeProfileLoadsStrictJointLimitsAndMpcWeights) {
  const auto ddr = controller_->loadDdrParams();
  const auto wb = controller_->loadWbParams();
  const auto viservo = controller_->loadViservoParams();
  EXPECT_GT(ddr.T, 0);
  EXPECT_GT(ddr.dt, 0.0);
  EXPECT_EQ(ddr.Q.size(), 4u);
  EXPECT_NEAR(ddr.max_cv, ddr.max_accel * ddr.dt, kTolerance);
  EXPECT_TRUE(wb.wb_limits_ready);
  EXPECT_EQ(wb.body_joint_limit_map.size(), kRequiredBodyJoints.size());
  ASSERT_EQ(wb.callback_comm_proxy_position_limit_map.count("Head1_Joint"), 1u);
  EXPECT_EQ(wb.callback_comm_proxy_position_limit_map.at("Head1_Joint"),
            std::make_pair(-0.9, 0.9));
  ASSERT_EQ(wb.callback_comm_proxy_position_limit_map.count("Head2_Joint"), 1u);
  EXPECT_EQ(wb.callback_comm_proxy_position_limit_map.at("Head2_Joint"),
            std::make_pair(-1.471, 1.471));
  EXPECT_EQ(wb.callback_comm_proxy_position_limit_map.count("Lgripper_Joint"), 0u);
  EXPECT_EQ(viservo.body_joint_limit_map.size(), kRequiredBodyJoints.size());
  EXPECT_EQ(viservo.upper_body_control_mode, UpperBodyControlMode::kForce);
  EXPECT_EQ(wb.hub_velocity_direction_signs, ddr.hub_velocity_direction_signs);
}

TEST_F(MpcRuntimeContract, WbFallbacksClampInvalidOptionalInputs) {
  controller_->set_parameters({rclcpp::Parameter("whole_body_mpc.wb_dt", -1.0),
      rclcpp::Parameter("whole_body_mpc.gripper.enable_staged_weights", true),
      rclcpp::Parameter("whole_body_mpc.wb_max_iter", -1),
      rclcpp::Parameter("whole_body_mpc.wb_max_mpc_time", -1.0),
      rclcpp::Parameter("whole_body_mpc.wb_du_threshold", -1.0),
      rclcpp::Parameter("whole_body_mpc.gripper_lookahead_steps", -1),
      rclcpp::Parameter("whole_body_mpc.cmd_vel_linear_deadband", -1.0),
      rclcpp::Parameter("whole_body_mpc.cmd_vel_angular_deadband", -1.0),
      rclcpp::Parameter("whole_body_mpc.direct_cmd_vel_smoothing.tau_sec", -1.0),
      rclcpp::Parameter("whole_body_mpc.gripper.stage_boundaries", std::vector<int64_t>{0})});
  const auto wb = controller_->loadWbParams();
  EXPECT_DOUBLE_EQ(wb.wb_dt, controller_->get_parameter("dt").as_double());
  EXPECT_EQ(wb.wb_max_iter, controller_->get_parameter("max_iter").as_int());
  EXPECT_DOUBLE_EQ(wb.wb_max_mpc_time,
                   controller_->get_parameter("max_mpc_time").as_double());
  EXPECT_EQ(wb.wb_gripper_lookahead_steps, 0);
  EXPECT_DOUBLE_EQ(wb.cmd_vel_linear_deadband, 0.0);
  EXPECT_DOUBLE_EQ(wb.cmd_vel_angular_deadband, 0.0);
  EXPECT_DOUBLE_EQ(wb.direct_cmd_vel_smoothing.tau_sec, 0.0);
  EXPECT_EQ(wb.wb_gripper_stage_boundaries, (std::vector<int>{10, 20}));
}

TEST_F(MpcRuntimeContract, MissingLimitsDisableWbAndExcludeViservoJoint) {
  const std::string parameter = "whole_body_mpc.joint_limits." +
      kRequiredBodyJoints.front() + ".q_min";
  ASSERT_TRUE(controller_->set_parameter(
      rclcpp::Parameter(parameter, std::numeric_limits<double>::quiet_NaN())).successful);
  EXPECT_FALSE(controller_->loadWbParams().wb_limits_ready);
  EXPECT_EQ(controller_->loadViservoParams().body_joint_limit_map.count(
      kRequiredBodyJoints.front()), 0u);
  ASSERT_TRUE(controller_->set_parameter(
      rclcpp::Parameter("whole_body_mpc.wb_predict_steps", 0)).successful);
  const auto wb = controller_->loadWbParams();
  EXPECT_FALSE(wb.wb_limits_ready);
  EXPECT_EQ(wb.wb_T, 1);
}

TEST_F(MpcRuntimeContract, ForceModeIsStartupOnlyAndDtFallbackIsExplicit) {
  controller_->set_parameters({
      rclcpp::Parameter("whole_body_mpc.wb_dt", -1.0),
      rclcpp::Parameter("dt", -1.0),
      rclcpp::Parameter("viservo.cmd_vel_linear_deadband", -1.0),
      rclcpp::Parameter("viservo.cmd_vel_angular_deadband", -1.0)});
  constexpr double kFallbackDt = 0.01;
  const auto force = controller_->loadViservoParams();
  EXPECT_EQ(force.upper_body_control_mode, UpperBodyControlMode::kForce);
  EXPECT_DOUBLE_EQ(force.wb_dt, kFallbackDt);
  EXPECT_DOUBLE_EQ(force.cmd_vel_linear_deadband, 0.0);
  EXPECT_DOUBLE_EQ(force.cmd_vel_angular_deadband, 0.0);
  EXPECT_FALSE(controller_->set_parameter(rclcpp::Parameter("force_mode", false)).successful);
  EXPECT_EQ(controller_->loadViservoParams().upper_body_control_mode, UpperBodyControlMode::kForce);
}

TEST_F(MpcRuntimeContract, InvalidLegacyGripperRangeDisablesMapping) {
  controller_->set_parameters({
      rclcpp::Parameter("whole_body_mpc.gripper_profile", "legacy"),
      rclcpp::Parameter("whole_body_mpc.gripper_mapping.enabled", true),
      rclcpp::Parameter("whole_body_mpc.gripper_mapping.input_min", 0.5),
      rclcpp::Parameter("whole_body_mpc.gripper_mapping.input_max", 0.5)});
  controller_->loadGripperCommandParams();
  EXPECT_FALSE(controller_->gripper_mapping_enabled_);
  EXPECT_DOUBLE_EQ(controller_->gripper_command_velocity_.load(),
                  controller_->gripper_command_default_velocity_);
  EXPECT_DOUBLE_EQ(controller_->gripper_command_effort_.load(),
                  controller_->gripper_command_default_effort_);
}

TEST_F(MpcRuntimeContract, SharedGripperInputPreservesConfiguredCommandDefaults) {
  const double velocity = controller_->gripper_command_velocity_.load();
  const double effort = controller_->gripper_command_effort_.load();
  auto trajectory = ArmTrajectory();
  trajectory.points.front().velocities.back() = 123.0;
  trajectory.points.front().effort.back() = 456.0;
  controller_->updateGripperCommandFromTrajectory(trajectory, "contract");
  EXPECT_DOUBLE_EQ(controller_->gripper_command_velocity_.load(),
                   velocity);
  EXPECT_DOUBLE_EQ(controller_->gripper_command_effort_.load(),
                   effort);
}
}  // namespace runtime_contract
