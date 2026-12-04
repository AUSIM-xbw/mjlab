#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "ddr_chain.h"

class DdrChainTestPeer {
public:
  static void solveChassis(
      DdrChain& chain,
      const geometry_msgs::msg::Twist& cmd_vel,
      sensor_msgs::msg::JointState& body_cmd,
      const FeedbackSnapshot& feedback)
  {
    chain.fillBodyCmdChassisFromVW(cmd_vel, body_cmd, feedback);
  }
};

namespace
{
constexpr std::array<const char*, 4> kSteerNames = {
  "LFSteer_Joint", "RFSteer_Joint", "RRSteer_Joint", "LRSteer_Joint"};
constexpr std::array<const char*, 4> kHubNames = {
  "LFHub_Joint", "RFHub_Joint", "RRHub_Joint", "LRHub_Joint"};

struct RecordedRotationSample {
  double time_sec = 0.0;
  std::array<double, 4> feedback{};
  std::array<double, 4> target{};
  std::array<double, 4> steer_velocity{};
};

RecordedRotationSample loadRecordedSample()
{
  std::ifstream input(CONTROLLER_0917_ROTATION_FIXTURE);
  if (!input.is_open()) {
    throw std::runtime_error(
      std::string("cannot open fixture: ") + CONTROLLER_0917_ROTATION_FIXTURE);
  }

  std::string line;
  while (std::getline(input, line)) {
    if (line.empty() || line.front() == '#') {
      continue;
    }
    std::stringstream stream(line);
    std::vector<double> values;
    std::string field;
    while (std::getline(stream, field, ',')) {
      values.push_back(std::stod(field));
    }
    if (values.size() != 13) {
      throw std::runtime_error("0917 rotation fixture must have 13 columns");
    }

    RecordedRotationSample sample;
    sample.time_sec = values[0];
    for (size_t i = 0; i < 4; ++i) {
      sample.feedback[i] = values[1 + i];
      sample.target[i] = values[5 + i];
      sample.steer_velocity[i] = values[9 + i];
    }
    return sample;
  }
  throw std::runtime_error("0917 rotation fixture has no data row");
}

DdrParams makeParams()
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

FeedbackSnapshot makeFeedback(const std::array<double, 4>& positions)
{
  FeedbackSnapshot feedback;
  feedback.has_body_state = true;
  for (size_t i = 0; i < positions.size(); ++i) {
    feedback.body_state_pos[kSteerNames[i]] = positions[i];
  }
  return feedback;
}

std::array<double, 4> jointValues(
    const sensor_msgs::msg::JointState& command,
    const std::vector<double>& values,
    const std::array<const char*, 4>& joint_names = kSteerNames)
{
  std::array<double, 4> result{};
  for (size_t wheel = 0; wheel < joint_names.size(); ++wheel) {
    const auto it = std::find(command.name.begin(), command.name.end(), joint_names[wheel]);
    if (it == command.name.end()) {
      throw std::runtime_error(std::string("missing joint ") + joint_names[wheel]);
    }
    result[wheel] = values[static_cast<size_t>(std::distance(command.name.begin(), it))];
  }
  return result;
}
}  // namespace

TEST(Recorded0917AbnormalRotation, PureRotationMustUseCanonicalSteerPositions)
{
  const RecordedRotationSample recorded = loadRecordedSample();
  ASSERT_NEAR(recorded.time_sec, 20.407, 1e-6);

  int argc = 0;
  char** argv = nullptr;
  rclcpp::init(argc, argv);
  auto node = std::make_shared<rclcpp::Node>("recorded_0917_abnormal_rotation_test");
  auto clock = std::make_shared<rclcpp::Clock>(RCL_ROS_TIME);
  WorkChainState state = WorkChainState::IDLE;
  std::mutex state_mutex;
  std::atomic<int> deadzone_scale_x10{10};
  DdrPubHandles publishers;
  DdrChain chain(
    makeParams(), publishers, clock, node->get_logger(), state, state_mutex,
    deadzone_scale_x10, []() {});

  const FeedbackSnapshot feedback = makeFeedback(recorded.feedback);
  sensor_msgs::msg::JointState command;

  // This preceding command is the shortest deterministic way to establish the
  // branch history seen immediately before the recorded failure.  The public
  // output in the bag was still canonical because the goal-deadzone IK can
  // overwrite the chain IK with its independently maintained steer history.
  geometry_msgs::msg::Twist preceding_motion;
  preceding_motion.linear.x = -0.3;
  preceding_motion.angular.z = -1.5;
  DdrChainTestPeer::solveChassis(chain, preceding_motion, command, feedback);

  geometry_msgs::msg::Twist pure_rotation;
  pure_rotation.linear.x = 0.0;
  pure_rotation.linear.y = 0.0;
  pure_rotation.angular.z = -1.5;
  // The first four consecutive frames retain the former IK behavior.
  for (int frame = 1; frame <= 4; ++frame) {
    DdrChainTestPeer::solveChassis(chain, pure_rotation, command, feedback);
  }
  const auto pre_lock_positions = jointValues(command, command.position);
  const auto pre_lock_velocities = jointValues(command, command.velocity);
  for (size_t i = 0; i < 4; ++i) {
    EXPECT_NEAR(pre_lock_positions[i], recorded.target[i], 1e-3)
      << "wheel=" << kSteerNames[i];
  }
  EXPECT_NEAR(pre_lock_velocities[0], recorded.steer_velocity[0], 1e-3);
  EXPECT_NEAR(pre_lock_velocities[3], recorded.steer_velocity[3], 1e-3);
  // RF/RR are already at the target.  This two-frame reconstruction retains
  // a small derivative term from the synthetic history-establishing frame;
  // the long-running bag sample had settled that term to zero.
  EXPECT_LT(std::abs(pre_lock_velocities[1]), 0.25);
  EXPECT_LT(std::abs(pre_lock_velocities[2]), 0.25);

  // A non-pure-rotation frame breaks continuity and resets the five-frame
  // confirmation.  Four subsequent pure-rotation frames must still be below
  // the lock threshold.
  DdrChainTestPeer::solveChassis(chain, preceding_motion, command, feedback);
  for (int frame = 1; frame <= 4; ++frame) {
    DdrChainTestPeer::solveChassis(chain, pure_rotation, command, feedback);
  }
  const auto post_reset_positions = jointValues(command, command.position);
  for (size_t i = 0; i < 4; ++i) {
    EXPECT_NEAR(post_reset_positions[i], recorded.target[i], 1e-3)
      << "non-pure frame did not reset the consecutive-frame count for "
      << kSteerNames[i];
  }

  // The fifth consecutive frame must lock to the one accepted physical
  // configuration, regardless of the previous IK branch history.
  DdrChainTestPeer::solveChassis(chain, pure_rotation, command, feedback);
  const auto actual_positions = jointValues(command, command.position);
  const auto locked_steer_velocities = jointValues(command, command.velocity);
  const auto negative_rotation_hub_velocities =
    jointValues(command, command.velocity, kHubNames);

  // Product invariant after confirmation: pure rotation must use this one
  // physical steer configuration.
  const double angle = std::atan2(0.320, 0.250);
  const std::array<double, 4> canonical = {angle, -angle, angle, -angle};
  for (size_t i = 0; i < 4; ++i) {
    EXPECT_NEAR(actual_positions[i], canonical[i], 1e-3)
      << "pure rotation selected a pi-equivalent branch for " << kSteerNames[i];
    EXPECT_LT(std::abs(locked_steer_velocities[i]), 0.003)
      << "already-aligned steer received a derivative kick for " << kSteerNames[i];
  }

  const double wheel_center_radius = std::hypot(0.320 * 0.5, 0.250 * 0.5);
  const double expected_negative_hub_velocity =
    pure_rotation.angular.z * wheel_center_radius / 0.075;
  for (size_t i = 0; i < 4; ++i) {
    EXPECT_NEAR(
      negative_rotation_hub_velocities[i], expected_negative_hub_velocity, 1e-9)
      << "wrong negative-rotation hub coupling for " << kHubNames[i];
  }

  // Direction reversal changes only the hub signs.  It remains continuous
  // pure rotation, so the accepted steer configuration stays locked.
  geometry_msgs::msg::Twist positive_rotation = pure_rotation;
  positive_rotation.angular.z = -pure_rotation.angular.z;
  for (int frame = 1; frame <= 5; ++frame) {
    DdrChainTestPeer::solveChassis(chain, positive_rotation, command, feedback);
  }
  const auto positive_positions = jointValues(command, command.position);
  const auto positive_rotation_hub_velocities =
    jointValues(command, command.velocity, kHubNames);
  for (size_t i = 0; i < 4; ++i) {
    EXPECT_NEAR(positive_positions[i], canonical[i], 1e-3);
    EXPECT_NEAR(
      positive_rotation_hub_velocities[i], -expected_negative_hub_velocity, 1e-9)
      << "hub did not reverse with angular.z for " << kHubNames[i];
  }

  rclcpp::shutdown();
}
