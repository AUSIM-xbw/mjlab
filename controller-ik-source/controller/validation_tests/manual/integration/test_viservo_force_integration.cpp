#include "viservo_chain.h"

#include <gtest/gtest.h>
#include <morphi_msgs/msg/fsm_state.hpp>
#include <rclcpp/rclcpp.hpp>

#include <algorithm>
#include <memory>
#include <unordered_map>

namespace {

force_control::TrajectoryConfig trajectoryConfig() {
  force_control::TrajectoryConfig config;
  config.control_frequency_hz = 50.0;
  config.target_timeout_sec = 0.3;
  config.body_state_timeout_sec = 0.5;
  force_control::GroupConfig group;
  group.name = "left_gripper";
  group.type = force_control::GroupType::kPassthrough;
  group.joints = {"Lgripper_Joint"};
  group.target_timeout_sec = config.target_timeout_sec;
  config.active_groups = {group};
  return config;
}

class ViservoForceIntegrationTest : public ::testing::Test {
 protected:
  static void SetUpTestSuite() {
    if (!rclcpp::ok()) {
      int argc = 0;
      rclcpp::init(argc, nullptr);
    }
  }
  static void TearDownTestSuite() {
    if (rclcpp::ok()) rclcpp::shutdown();
  }
};

TEST_F(ViservoForceIntegrationTest, OwnsRawJointAndTracksAfterMeasuredReseed) {
  ViservoParams params;
  params.upper_body_control_mode = UpperBodyControlMode::kForce;
  params.trajectory_owned_joints = {"Lgripper_Joint"};
  auto clock = std::make_shared<rclcpp::Clock>(RCL_SYSTEM_TIME);
  WorkChainStateMachine state_machine;
  auto trajectory = std::make_unique<TrajectoryProcessor>(
      trajectoryConfig(), clock, rclcpp::get_logger("viservo_force_it"));
  VIservo_chain chain(
      params, {}, clock, rclcpp::get_logger("viservo_force_it"),
      state_machine, [] {}, std::move(trajectory));

  sensor_msgs::msg::JointState measured;
  measured.name = {"Lgripper_Joint"};
  measured.position = {0.1};
  chain.ingestTrajectoryRawBodyState(measured);

  std::unordered_map<std::string, double> measured_map{{"Lgripper_Joint", 0.1}};
  ViservoInput input;
  input.has_body_state = true;
  input.body_state_pos_map = &measured_map;
  input.fsm_state_code = morphi_msgs::msg::FsmState::STATE_TELEOP;
  chain.activateIfReady(input);
  chain.tick(input);

  sensor_msgs::msg::JointState command;
  geometry_msgs::msg::Twist cmd_vel;
  force_control::BodyCmdAux aux;
  FeedbackSnapshot feedback;
  feedback.has_body_state = true;
  feedback.body_state_pos = measured_map;
  chain.readControlInto(command, cmd_vel, feedback, aux);
  auto first = std::find(command.name.begin(), command.name.end(), "Lgripper_Joint");
  ASSERT_NE(first, command.name.end());
  EXPECT_DOUBLE_EQ(command.position[std::distance(command.name.begin(), first)], 0.1);

  trajectory_msgs::msg::JointTrajectory raw;
  raw.joint_names = {"Lgripper_Joint"};
  trajectory_msgs::msg::JointTrajectoryPoint point;
  point.positions = {0.8};
  raw.points = {point};
  chain.ingestTrajectoryRawIk(raw);
  trajectory_msgs::msg::JointTrajectory legacy = raw;
  EXPECT_FALSE(chain.stripTrajectoryOwnedJoints(legacy));

  chain.readControlInto(command, cmd_vel, feedback, aux);
  const auto tracked = std::find(
      command.name.begin(), command.name.end(), "Lgripper_Joint");
  ASSERT_NE(tracked, command.name.end());
  const auto index = static_cast<std::size_t>(
      std::distance(command.name.begin(), tracked));
  EXPECT_DOUBLE_EQ(command.position[index], 0.8);
  ASSERT_EQ(aux.acceleration.name, std::vector<std::string>({"Lgripper_Joint"}));
  ASSERT_EQ(aux.acceleration.acceleration.size(), 1U);
  EXPECT_DOUBLE_EQ(aux.acceleration.acceleration[0], 0.0);
  EXPECT_TRUE(aux.tracking_reference_required);
  ASSERT_TRUE(aux.tracking_reference.has_value());
  EXPECT_EQ(aux.tracking_reference->name, aux.acceleration.name);
  EXPECT_EQ(aux.tracking_reference->position, std::vector<double>({0.8}));
  EXPECT_GT(aux.tracking_reference->end_ns, aux.tracking_reference->begin_ns);
}

TEST_F(ViservoForceIntegrationTest, ModelIkUsesConfiguredForceBackendAndNotPd) {
  ViservoParams params;
  params.upper_body_control_mode = UpperBodyControlMode::kForce;
  params.trajectory_owned_joints = {"Lgripper_Joint"};
  params.body_joint_limit_map["Lgripper_Joint"] = {-2.0, 2.0, 1.0, 2.0};
  auto clock = std::make_shared<rclcpp::Clock>(RCL_SYSTEM_TIME);
  WorkChainStateMachine state_machine;
  auto trajectory = std::make_unique<TrajectoryProcessor>(
      trajectoryConfig(), clock, rclcpp::get_logger("model_force_it"));
  VIservo_chain chain(params, {}, clock, rclcpp::get_logger("model_force_it"),
      state_machine, [] {}, std::move(trajectory));
  std::unordered_map<std::string, double> measured_map{{"Lgripper_Joint", 0.1}};
  ViservoInput input;
  input.has_body_state = true;
  input.body_state_pos_map = &measured_map;
  input.fsm_state_code = morphi_msgs::msg::FsmState::STATE_MODEL;
  input.model_ik_selected = true;
  trajectory_msgs::msg::JointTrajectory raw, validated;
  raw.joint_names = {"Lgripper_Joint"};
  raw.points.resize(1);
  raw.points[0].positions = {0.8};
  ASSERT_TRUE(chain.validateIkJointTrajectory(raw, validated));
  chain.ingestIkJointPosition(validated);
  chain.activateIfReady(input);
  chain.tick(input);
  ASSERT_EQ(state_machine.snapshot().chain, WorkChainState::VISERVO_ACTIVE);
  chain.applyTrajectoryLifecycleRequests();
  sensor_msgs::msg::JointState measured;
  measured.name = raw.joint_names;
  measured.position = {0.1};
  chain.ingestTrajectoryRawBodyState(measured);
  chain.ingestTrajectoryRawIk(raw);
  sensor_msgs::msg::JointState command;
  geometry_msgs::msg::Twist velocity;
  force_control::BodyCmdAux aux;
  FeedbackSnapshot feedback;
  feedback.has_body_state = true;
  feedback.body_state_pos = measured_map;
  chain.readControlInto(command, velocity, feedback, aux);
  // The original backend seeds its first tick from feedback; continuous model
  // commands begin tracking after that lifecycle boundary, just like auto IK.
  chain.ingestTrajectoryRawIk(raw);
  chain.readControlInto(command, velocity, feedback, aux);
  ASSERT_EQ(std::count(command.name.begin(), command.name.end(), "Lgripper_Joint"), 1);
  const auto index = std::distance(command.name.begin(),
      std::find(command.name.begin(), command.name.end(), "Lgripper_Joint"));
  EXPECT_DOUBLE_EQ(command.position[index], 0.8);
  EXPECT_EQ(aux.acceleration.name, raw.joint_names);
}

}  // namespace
