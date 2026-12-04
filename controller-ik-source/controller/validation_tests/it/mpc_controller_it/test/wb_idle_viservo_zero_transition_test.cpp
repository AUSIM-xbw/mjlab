#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include <rcl/time.h>
#include <rclcpp/rclcpp.hpp>

#include "ddr_chain.h"
#include "force_control/forcectrl_processor.hpp"
#include "morphi_msgs/msg/fsm_state.hpp"
#include "viservo_chain.h"

namespace
{
constexpr std::array<const char*, 4> kTestSteerNames = {
  "LFSteer_Joint", "RFSteer_Joint", "RRSteer_Joint", "LRSteer_Joint"};
constexpr std::array<const char*, 4> kTestHubNames = {
  "LFHub_Joint", "RFHub_Joint", "RRHub_Joint", "LRHub_Joint"};

void setClock(const rclcpp::Clock::SharedPtr& clock, double seconds)
{
  const auto nanoseconds = static_cast<rcl_time_point_value_t>(
    std::llround(seconds * 1.0e9));
  ASSERT_EQ(
    rcl_set_ros_time_override(clock->get_clock_handle(), nanoseconds),
    RCL_RET_OK);
}

double jointValue(
  const sensor_msgs::msg::JointState& command,
  const std::vector<double>& values,
  const std::string& joint_name)
{
  const auto it = std::find(command.name.begin(), command.name.end(), joint_name);
  if (it == command.name.end()) {
    throw std::runtime_error("missing joint " + joint_name);
  }
  const size_t index = static_cast<size_t>(std::distance(command.name.begin(), it));
  if (index >= values.size()) {
    throw std::runtime_error("missing value for joint " + joint_name);
  }
  return values[index];
}

DdrParams makeDdrParams()
{
  DdrParams params;
  params.dt = 0.05;
  params.T = 16;
  params.delay_num = 1;
  params.du_th = 0.01;
  params.max_iter = 3;
  params.Q = {200.0, 200.0, 0.0, 10.0};
  params.R = {40.0, 0.5};
  params.Rd = {40.0, 0.05};
  params.max_omega = 1.5;
  params.max_domega = 2.0;
  params.max_speed = 0.5;
  params.min_speed = -0.5;
  params.max_accel = 1.0;
  params.max_comega = params.max_domega * params.dt;
  params.max_cv = params.max_accel * params.dt;
  params.chassis_length = 0.320;
  params.chassis_width = 0.250;
  params.wheel_radius = 0.075;
  params.vx_limit = 0.5;
  params.vy_limit = 0.5;
  params.omega_z_limit = 1.5;
  params.omega_z_direction_sign = 1.0;
  params.hub_velocity_direction_signs = {-1, 1, 1, -1};
  params.steer_vel_ctrl_kp = 6.0;
  params.steer_vel_ctrl_kd = 0.5;
  params.steer_max_velocity_rad_s = 6.283;
  params.steer_limits = {{{-2.3, 2.3}, {-2.3, 2.3}, {-2.3, 2.3}, {-2.3, 2.3}}};
  return params;
}

ViservoParams makeViservoParams()
{
  ViservoParams params;
  params.chassis_cmd_timeout_sec = 0.3;
  params.direct_cmd_vel_smoothing.enabled = true;
  params.direct_cmd_vel_smoothing.tau_sec = 0.5;
  params.direct_cmd_vel_smoothing.dt_cap_sec = 0.05;
  params.direct_cmd_vel_smoothing.max_accel_x = 0.5;
  params.direct_cmd_vel_smoothing.max_accel_y = 0.5;
  params.direct_cmd_vel_smoothing.max_domega = 0.5;
  params.chassis_length = 0.320;
  params.chassis_width = 0.250;
  params.wheel_radius = 0.075;
  params.vx_limit = 0.5;
  params.vy_limit = 0.5;
  params.omega_z_limit = 1.5;
  params.omega_z_direction_sign = 1;
  params.hub_velocity_direction_signs = {-1, 1, 1, -1};
  params.steer_vel_ctrl_kp = 6.0;
  params.steer_vel_ctrl_kd = 0.5;
  params.steer_max_velocity_rad_s = 6.283;
  params.steer_limits = {{{-2.3, 2.3}, {-2.3, 2.3}, {-2.3, 2.3}, {-2.3, 2.3}}};
  return params;
}

FeedbackSnapshot makeSteerFeedback(const std::array<double, 4>& steer_positions)
{
  FeedbackSnapshot feedback;
  feedback.has_body_state = true;
  for (size_t i = 0; i < steer_positions.size(); ++i) {
    feedback.body_state_pos[kTestSteerNames[i]] = steer_positions[i];
  }
  return feedback;
}
}  // namespace

TEST(WbIdleViservoZeroTransition, IdleAndZeroViservoHoldMeasuredSteer)
{
  int argc = 0;
  char** argv = nullptr;
  rclcpp::init(argc, argv);
  auto node = std::make_shared<rclcpp::Node>("wb_idle_viservo_zero_transition_test");
  auto clock = std::make_shared<rclcpp::Clock>(RCL_ROS_TIME);
  ASSERT_EQ(rcl_enable_ros_time_override(clock->get_clock_handle()), RCL_RET_OK);
  setClock(clock, 1.0);

  WorkChainStateMachine state_machine(
    WorkChainState::VISERVO_ACTIVE, UpperHoldState::HOLD_OFF);
  ViservoPubHandles viservo_publishers;
  VIservo_chain viservo(
    makeViservoParams(), viservo_publishers, clock, node->get_logger(),
    state_machine, []() {});

  ViservoInput teleop_input;
  teleop_input.has_body_state = true;
  teleop_input.fsm_state_code = morphi_msgs::msg::FsmState::STATE_TELEOP;
  const std::array<double, 4> straight_feedback = {0.0, 0.0, 0.0, 0.0};
  FeedbackSnapshot feedback = makeSteerFeedback(straight_feedback);
  teleop_input.body_state_pos_map = &feedback.body_state_pos;

  // Establish a distinguishable VIservo cache: lateral motion selects -pi/2
  // for every steer joint.  The first smoothed publish initializes at zero;
  // the second has a non-zero lateral command and therefore updates the cache.
  geometry_msgs::msg::Twist lateral_command;
  lateral_command.linear.y = 0.2;
  viservo.ingestCmdVel(lateral_command);
  viservo.activateIfReady(teleop_input);
  viservo.tick(teleop_input);
  sensor_msgs::msg::JointState command;
  geometry_msgs::msg::Twist command_velocity;
  force_control::BodyCmdAux body_cmd_aux;
  viservo.readControlInto(command, command_velocity, feedback, body_cmd_aux);
  setClock(clock, 1.02);
  viservo.readControlInto(command, command_velocity, feedback, body_cmd_aux);
  for (const char* steer_name : kTestSteerNames) {
    ASSERT_NEAR(jointValue(command, command.position, steer_name), -M_PI_2, 1e-9);
  }

  // Verify that a deliberate zero command bypasses the non-zero smoothing
  // tail immediately and adopts the live steer feedback with zero velocity.
  const std::array<double, 4> stop_feedback = {0.20, -0.20, 0.30, -0.30};
  feedback = makeSteerFeedback(stop_feedback);
  teleop_input.body_state_pos_map = &feedback.body_state_pos;
  setClock(clock, 1.021);
  geometry_msgs::msg::Twist immediate_stop;
  viservo.ingestCmdVel(immediate_stop);
  viservo.activateIfReady(teleop_input);
  viservo.tick(teleop_input);
  viservo.readControlInto(command, command_velocity, feedback, body_cmd_aux);
  EXPECT_DOUBLE_EQ(command_velocity.linear.x, 0.0);
  EXPECT_DOUBLE_EQ(command_velocity.linear.y, 0.0);
  EXPECT_DOUBLE_EQ(command_velocity.angular.z, 0.0);
  for (size_t i = 0; i < kTestSteerNames.size(); ++i) {
    EXPECT_NEAR(
      jointValue(command, command.position, kTestSteerNames[i]),
      stop_feedback[i], 1e-12);
    EXPECT_DOUBLE_EQ(
      jointValue(command, command.velocity, kTestSteerNames[i]), 0.0);
  }

  // Re-establish a non-zero lateral-motion cache so the later
  // WB->IDLE->VIservo check proves that zero takeover cannot restore it.
  // The shortest equivalent branch may be either +/-pi/2 after history was
  // synchronized to stop_feedback above.
  feedback = makeSteerFeedback(straight_feedback);
  teleop_input.body_state_pos_map = &feedback.body_state_pos;
  setClock(clock, 1.04);
  viservo.ingestCmdVel(lateral_command);
  viservo.activateIfReady(teleop_input);
  viservo.tick(teleop_input);
  viservo.readControlInto(command, command_velocity, feedback, body_cmd_aux);
  setClock(clock, 1.06);
  viservo.readControlInto(command, command_velocity, feedback, body_cmd_aux);
  std::array<double, 4> pre_wb_cached_steer{};
  for (size_t i = 0; i < kTestSteerNames.size(); ++i) {
    pre_wb_cached_steer[i] =
      jointValue(command, command.position, kTestSteerNames[i]);
    ASSERT_NEAR(std::abs(pre_wb_cached_steer[i]), M_PI_2, 1e-9);
  }

  // Simulate WB/MODEL owning the chassis and physically placing the steers in
  // the X pose.  The real WB->IDLE transition clears VIservo plans but does not
  // clear its publish-thread steer target history.
  state_machine.withLock([](auto& state) { state.activateWb(); });
  viservo.clearPlan();
  state_machine.withLock([](auto& state) { state.finishToIdle(true); });
  const double x_angle = std::atan2(0.250, 0.320);
  const std::array<double, 4> x_feedback = {
    -x_angle, x_angle, -x_angle, x_angle};
  for (size_t i = 0; i < kTestSteerNames.size(); ++i) {
    ASSERT_GT(std::abs(pre_wb_cached_steer[i] - x_feedback[i]), 0.5);
  }
  feedback = makeSteerFeedback(x_feedback);
  teleop_input.body_state_pos_map = &feedback.body_state_pos;

  std::atomic<int> deadzone_scale_x10{10};
  DdrPubHandles ddr_publishers;
  DdrChain ddr(
    makeDdrParams(), ddr_publishers, clock, node->get_logger(), state_machine,
    deadzone_scale_x10, []() {});
  sensor_msgs::msg::JointState idle_command;
  geometry_msgs::msg::Twist idle_velocity;
  ddr.idleChassisHold(idle_command, idle_velocity, feedback);

  EXPECT_DOUBLE_EQ(idle_velocity.linear.x, 0.0);
  EXPECT_DOUBLE_EQ(idle_velocity.linear.y, 0.0);
  EXPECT_DOUBLE_EQ(idle_velocity.angular.z, 0.0);
  for (size_t i = 0; i < kTestSteerNames.size(); ++i) {
    EXPECT_NEAR(
      jointValue(idle_command, idle_command.position, kTestSteerNames[i]),
      x_feedback[i], 1e-12);
    EXPECT_DOUBLE_EQ(
      jointValue(idle_command, idle_command.velocity, kTestSteerNames[i]), 0.0);
    EXPECT_DOUBLE_EQ(
      jointValue(idle_command, idle_command.velocity, kTestHubNames[i]), 0.0);
  }

  // A fresh all-zero TELEOP command activates VIservo.  Hub motion remains
  // zero and the static steering branch keeps the current X-pose feedback
  // instead of restoring the old VIservo cache (-pi/2).
  setClock(clock, 2.0);
  geometry_msgs::msg::Twist zero_command;
  ASSERT_TRUE(viservo.validateCmdVel(zero_command, zero_command));
  viservo.ingestCmdVel(zero_command);
  viservo.activateIfReady(teleop_input);
  ASSERT_EQ(state_machine.snapshot().chain, WorkChainState::VISERVO_ACTIVE);
  viservo.tick(teleop_input);

  sensor_msgs::msg::JointState viservo_command;
  geometry_msgs::msg::Twist viservo_velocity;
  viservo.readControlInto(
    viservo_command, viservo_velocity, feedback, body_cmd_aux);
  EXPECT_DOUBLE_EQ(viservo_velocity.linear.x, 0.0);
  EXPECT_DOUBLE_EQ(viservo_velocity.linear.y, 0.0);
  EXPECT_DOUBLE_EQ(viservo_velocity.angular.z, 0.0);
  for (size_t i = 0; i < kTestSteerNames.size(); ++i) {
    EXPECT_NEAR(
      jointValue(viservo_command, viservo_command.position, kTestSteerNames[i]),
      x_feedback[i], 1e-12);
    EXPECT_DOUBLE_EQ(
      jointValue(viservo_command, viservo_command.velocity, kTestSteerNames[i]), 0.0);
  }
  for (const char* hub_name : kTestHubNames) {
    EXPECT_DOUBLE_EQ(jointValue(viservo_command, viservo_command.velocity, hub_name), 0.0);
  }

  rclcpp::shutdown();
}
