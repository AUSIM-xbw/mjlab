#include "force_control/acceleration_command.hpp"
#include "force_control/shared_trajectory.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace {
using namespace force_control;
using Source = SharedTrajectory::Source;
using Status = SharedTrajectory::AccelerationStatus;
constexpr TimeNs kMs = 1000000;
constexpr TimeNs kEpoch = 1792800000000000000LL;

TrajectoryConfig config(const std::vector<std::string>& joints) {
  TrajectoryConfig cfg;
  cfg.sample_time_mode = "timestamp_buffered";
  cfg.control_period_sec = .005;
  cfg.prediction_period_sec = .02;
  cfg.prediction_horizon_sec = .06;
  cfg.preview_buffer_margin_sec = 0;
  cfg.acceleration_mpc.time_limit_sec = .1;
  cfg.acceleration_mpc.max_iterations = 5000;
  GroupConfig group;
  group.name = "upper_body";
  group.joints = joints;
  group.target_timeout_sec = .15;
  group.joint_configs.resize(joints.size());
  for (auto& joint : group.joint_configs) joint.limits = {6, 60};
  cfg.active_groups.push_back(std::move(group));
  return cfg;
}

sensor_msgs::msg::JointState feedback(const std::vector<std::string>& names) {
  sensor_msgs::msg::JointState state;
  state.name = names;
  state.position.assign(names.size(), .05);
  state.velocity.assign(names.size(), 0.);
  state.effort.assign(names.size(), 0.);
  return state;
}

TEST(AccelerationCommand, ReplaysTeacherWithTheSameIntegrationAndTorque) {
  ForcectrlConfig forces;
  forces.enabled = true;
  forces.dynamics_mode = kTargetFeedforwardMode;
  forces.urdf_path = FORCE_COUPLED_URDF;
  forces.context_joints = {"Waist1_Joint", "Waist2_Joint", "Waist3_Joint"};
  forces.waist_feedforward_enabled = true;
  auto names = forces.context_joints;
  for (const char side : {'L', 'R'}) {
    for (int axis = 1; axis <= 7; ++axis) {
      const auto name = std::string(1, side) + "arm" + std::to_string(axis) + "_Joint";
      names.push_back(name);
    }
  }

  TimeNs steady = 1000 * kMs;
  auto wall = kEpoch;
  const auto now = [&] { return steady; };
  const auto trajectory = config(names);
  SharedTrajectory teacher(trajectory, .085);
  ForcectrlProcessor teacher_force(forces, now);
  AccelerationCommand student(trajectory, forces);
  auto measured = feedback(names);
  student.reset(measured);
  teacher.setSource(Source::Ik, steady, wall);
  std::string error;
  int tracking_ticks = 0;
  bool observed_non_nominal_step = false;
  double peak_effort = 0;

  for (int tick = 0; tick < 80; ++tick) {
    const auto period = (tick == 40 ? 7 : 5) * kMs;
    if (tick > 0) {
      steady += period;
      wall += period;
    }
    measured.header.stamp = rclcpp::Time(wall);
    teacher.observe(measured, steady);
    teacher_force.observeBodyState(measured);
    if (tick > 0 && tick % 4 == 0) {
      trajectory_msgs::msg::JointTrajectory reference;
      reference.header.stamp = measured.header.stamp;
      reference.joint_names = names;
      reference.points.resize(1);
      reference.points.front().positions.assign(names.size(), .05 + .0002 * tick);
      ASSERT_TRUE(teacher.submit(reference, Source::Ik, steady, error)) << error;
    }

    const auto output = teacher.process(wall, steady);
    const auto samples = teacher.accelerationSamples();
    ASSERT_EQ(samples.size(), names.size());
    ASSERT_EQ(output.command.name, names);
    if (samples.front().status == Status::Tracking) {
      ++tracking_ticks;
      observed_non_nominal_step |= samples.front().integration_period_ns != 5 * kMs;
    }
    auto expected = output.command;
    ASSERT_TRUE(teacher_force.process(expected, {{output.acceleration.name, output.acceleration.value},
                                                  true, output.reference}));
    const auto integrated_period = samples.front().integration_period_ns;
    const auto actual = student.step({output.acceleration.name, output.acceleration.value},
                                     integrated_period > 0 ? integrated_period : period);
    ASSERT_EQ(actual.name, expected.name);
    for (std::size_t i = 0; i < names.size(); ++i) {
      SCOPED_TRACE(names[i] + " tick " + std::to_string(tick));
      EXPECT_EQ(samples[i].feedback_stamp, measured.header.stamp);
      EXPECT_DOUBLE_EQ(samples[i].acceleration, output.acceleration.value[i]);
      EXPECT_NEAR(actual.position[i], expected.position[i], 1e-11);
      EXPECT_NEAR(actual.velocity[i], expected.velocity[i], 1e-11);
      EXPECT_NEAR(actual.effort[i], expected.effort[i], 1e-8);
      peak_effort = std::max(peak_effort, std::abs(actual.effort[i]));
    }
  }
  EXPECT_GT(tracking_ticks, 20);
  EXPECT_TRUE(observed_non_nominal_step);
  EXPECT_GT(peak_effort, 1e-3);
}

TEST(AccelerationCommand, PolicyInputUsesNamesLimitsAndExpiresIntoBraking) {
  SharedTrajectory trajectory(config({"j1", "j2"}), .085);
  auto measured = feedback({"j1", "j2"});
  TimeNs wall = kEpoch;
  TimeNs steady = 1000 * kMs;
  trajectory.setSource(Source::Policy, steady, wall, wall);
  trajectory.observe(measured, steady);
  const auto initial = trajectory.process(wall, steady);
  ASSERT_EQ(initial.command.position, measured.position);

  std::string error;
  const TrajectoryProcessor::Output::Acceleration action{{"j2", "j1"}, {-4, 70}};
  EXPECT_FALSE(trajectory.submitAcceleration({{"j1"}, {1}}, wall, wall, steady, error));
  const auto nan = std::numeric_limits<double>::quiet_NaN();
  EXPECT_FALSE(trajectory.submitAcceleration({{"j1", "j2"}, {1, nan}}, wall, wall, steady, error));
  ASSERT_TRUE(trajectory.submitAcceleration(action, wall, wall, steady, error)) << error;
  EXPECT_FALSE(trajectory.submitAcceleration(action, wall, wall, steady, error));

  wall += 7 * kMs;
  steady += 7 * kMs;
  const auto first = trajectory.process(wall, steady);
  EXPECT_EQ(first.acceleration.value, (std::vector<double>{60., -4.}));
  EXPECT_NEAR(first.command.position[0], .05 + .5 * 60 * .007 * .007, 1e-12);
  EXPECT_NEAR(first.command.velocity[0], 60 * .007, 1e-12);
  EXPECT_EQ(trajectory.accelerationSamples()[0].integration_period_ns, 7 * kMs);

  for (int i = 0; i < 29; ++i) {
    wall += 5 * kMs;
    steady += 5 * kMs;
    trajectory.observe(measured, steady);
    trajectory.process(wall, steady);
  }
  const auto samples = trajectory.accelerationSamples();
  EXPECT_EQ(samples[0].status, Status::Braking);
  EXPECT_LT(samples[0].acceleration, 0);
  EXPECT_FALSE(trajectory.submitAcceleration(action, kEpoch + kMs, wall, steady, error));
}

TEST(AccelerationCommand, MissingAccelerationDoesNotAdvanceIntegration) {
  const auto measured = feedback({"j1", "j2"});
  AccelerationCommand command(config(measured.name), {});
  const JointAccelerationFrame action{measured.name, {4.0, -2.0}};
  EXPECT_THROW((void)command.step(action, 5 * kMs), std::logic_error);
  command.reset(measured);
  const auto first = command.step(action, 5 * kMs);
  EXPECT_THROW((void)command.step({measured.name, {}}, 5 * kMs), std::invalid_argument);
  const auto nan = std::numeric_limits<double>::quiet_NaN();
  EXPECT_THROW((void)command.step({measured.name, {1.0, nan}}, 5 * kMs),
               std::invalid_argument);
  EXPECT_THROW((void)command.step(action, 0), std::invalid_argument);
  EXPECT_THROW(command.reset(feedback({"j1"})), std::invalid_argument);

  const auto next = command.step(action, 5 * kMs);
  EXPECT_NEAR(next.position[0], first.position[0] + first.velocity[0] * .005 +
              .5 * action.acceleration[0] * .005 * .005, 1e-12);
  EXPECT_NEAR(next.velocity[0], first.velocity[0] + action.acceleration[0] * .005, 1e-12);
}

TEST(AccelerationCommand, KeepsStateForTwentySecondsBetweenExplicitResets) {
  AccelerationCommand command(config({"j1", "j2"}), {});
  auto initial = feedback({"j2", "head", "j1"});
  initial.position = {-.3, .1, .7};
  initial.velocity = {.5, .2, -.5};
  command.reset(initial);

  const JointAccelerationFrame action{{"j2", "j1"}, {-.02, .01}};
  sensor_msgs::msg::JointState actual;
  for (int tick = 0; tick < 4000; ++tick) actual = command.step(action, 5 * kMs);
  EXPECT_EQ(actual.name, (std::vector<std::string>{"j1", "j2"}));
  EXPECT_NEAR(actual.position[0], .7 + .5 * .01 * 20 * 20, 1e-10);
  EXPECT_NEAR(actual.position[1], -.3 - .5 * .02 * 20 * 20, 1e-10);
  EXPECT_NEAR(actual.velocity[0], .01 * 20, 1e-12);
  EXPECT_NEAR(actual.velocity[1], -.02 * 20, 1e-12);

  command.reset(initial);
  const auto restarted = command.step({{"j2", "j1"}, {0., 70.}}, 5 * kMs);
  EXPECT_NEAR(restarted.position[0], .7 + .5 * 60 * .005 * .005, 1e-12);
  EXPECT_NEAR(restarted.velocity[0], 60 * .005, 1e-12);
  EXPECT_DOUBLE_EQ(restarted.position[1], -.3);
  EXPECT_DOUBLE_EQ(restarted.velocity[1], 0.);
}
}  // namespace
