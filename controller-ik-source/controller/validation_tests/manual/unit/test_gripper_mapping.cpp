#include <gtest/gtest.h>
#include "gripper_command.h"
#include "force_control/joint_feedback_cache.hpp"
#include <cmath>

namespace {
class GripperMapping : public ::testing::Test {
 protected:
  sensor_msgs::msg::JointState publish(double left_goal = 0,
                                      bool available = true,
                                      double left_velocity = 0) {
    sensor_msgs::msg::JointState cmd;
    cmd.name = {"Lgripper_Joint", "Rgripper_Joint", "Larm1_Joint"};
    cmd.position = {left_goal, 1, .25};
    cmd.velocity = {left_velocity, 0, .3};
    cmd.effort = {7, -7, 7};
    applyMappedGripperCommands(cmd, params, available, positions);
    return cmd;
  }

  GripperMitCommandParams params{4, .05, .95};
  std::unordered_map<std::string, double> positions{
      {"Lgripper_Joint", .6}, {"Rgripper_Joint", .4}};
};
}  // namespace

TEST_F(GripperMapping, ClosingAndOpeningKeepFullMappedTargetsAcrossRepeatedUpdates) {
  for (int i = 0; i < 1000; ++i) {
    const auto out = publish();
    EXPECT_DOUBLE_EQ(out.position[0], .05);
    EXPECT_NEAR(out.velocity[0], -2.2, 1e-12);
    EXPECT_DOUBLE_EQ(out.effort[0], 0);
    EXPECT_DOUBLE_EQ(out.position[1], .95);
    EXPECT_NEAR(out.velocity[1], 2.2, 1e-12);
    EXPECT_DOUBLE_EQ(out.effort[1], 0);
    EXPECT_DOUBLE_EQ(out.position[2], .25);
    EXPECT_DOUBLE_EQ(out.velocity[2], .3);
    EXPECT_DOUBLE_EQ(out.effort[2], 7);
  }
}

TEST_F(GripperMapping, TargetDependsOnlyOnMappingWhileVelocityTracksPositionError) {
  EXPECT_DOUBLE_EQ(publish(-1).position[0], .05);
  EXPECT_DOUBLE_EQ(publish(2).position[0], .95);
  EXPECT_NEAR(publish(.5).position[0], .5, 1e-12);
  positions["Lgripper_Joint"] = .05;
  EXPECT_DOUBLE_EQ(publish().velocity[0], 0);
  positions["Lgripper_Joint"] = 2;
  const auto closing = publish();
  EXPECT_DOUBLE_EQ(closing.position[0], .05);
  EXPECT_DOUBLE_EQ(closing.velocity[0], -params.max_velocity);
  positions["Lgripper_Joint"] = -2;
  const auto opening = publish(1);
  EXPECT_DOUBLE_EQ(opening.position[0], .95);
  EXPECT_DOUBLE_EQ(opening.velocity[0], params.max_velocity);
}

TEST_F(GripperMapping, FeedbackEffortNeverChangesMappedTargetsOrVelocity) {
  force_control::JointFeedbackCache cache;
  sensor_msgs::msg::JointState feedback;
  feedback.name = {"Lgripper_Joint", "Rgripper_Joint"};
  feedback.position = {.6, .4};
  feedback.velocity = {0, 0};
  for (double effort : {100.0, 0.0, -100.0, double(NAN), double(INFINITY)}) {
    feedback.effort = {effort, -effort};
    ASSERT_TRUE(cache.observe(feedback, 1));
    const auto observed = cache.snapshot(1);
    for (size_t i = 0; i < observed.name.size(); ++i)
      positions[observed.name[i]] = observed.position[i];
    const auto out = publish();
    EXPECT_DOUBLE_EQ(out.position[0], .05);
    EXPECT_DOUBLE_EQ(out.position[1], .95);
    EXPECT_NEAR(out.velocity[0], -2.2, 1e-12);
    EXPECT_NEAR(out.velocity[1], 2.2, 1e-12);
    EXPECT_DOUBLE_EQ(out.effort[0], 0);
    EXPECT_DOUBLE_EQ(out.effort[1], 0);
  }
}

TEST_F(GripperMapping, DisabledReferenceOrUnavailableFeedbackStaysNan) {
  for (const auto& out : {publish(NAN), publish(INFINITY), publish(0, false),
                          publish(0, true, NAN)}) {
    EXPECT_TRUE(std::isnan(out.position[0]));
    EXPECT_TRUE(std::isnan(out.velocity[0]));
    EXPECT_TRUE(std::isnan(out.effort[0]));
  }
  positions.erase("Lgripper_Joint");
  auto out = publish();
  EXPECT_TRUE(std::isnan(out.position[0]));
  EXPECT_TRUE(std::isnan(out.velocity[0]));
  EXPECT_TRUE(std::isnan(out.effort[0]));
  EXPECT_DOUBLE_EQ(out.position[1], .95);
  positions["Lgripper_Joint"] = NAN;
  out = publish();
  EXPECT_TRUE(std::isnan(out.position[0]));
  EXPECT_TRUE(std::isnan(out.velocity[0]));
  EXPECT_TRUE(std::isnan(out.effort[0]));
}

TEST_F(GripperMapping, PartialCommandDoesNotActivateMissingReference) {
  sensor_msgs::msg::JointState command;
  command.name = {"Lgripper_Joint", "Rgripper_Joint"};
  command.position = {0};
  command.velocity = {0};
  applyMappedGripperCommands(command, params, true, positions);
  EXPECT_DOUBLE_EQ(command.position[0], .05);
  EXPECT_TRUE(std::isnan(command.position[1]));
  EXPECT_TRUE(std::isnan(command.velocity[1]));
  EXPECT_TRUE(std::isnan(command.effort[1]));
}

TEST_F(GripperMapping, TrajectoryFeedbackUsesInverseMappingWithoutChangingEffort) {
  sensor_msgs::msg::JointState feedback;
  feedback.name = {"Lgripper_Joint", "Rgripper_Joint", "Larm1_Joint"};
  feedback.position = {.05, .95, .25};
  feedback.velocity = {-.9, .45, .3};
  feedback.effort = {100, -100, 7};
  normalizeMappedGripperFeedback(feedback, params.output_min, params.output_max);
  EXPECT_DOUBLE_EQ(feedback.position[0], 0);
  EXPECT_DOUBLE_EQ(feedback.position[1], 1);
  EXPECT_NEAR(feedback.velocity[0], -1, 1e-12);
  EXPECT_NEAR(feedback.velocity[1], .5, 1e-12);
  EXPECT_DOUBLE_EQ(feedback.position[2], .25);
  EXPECT_DOUBLE_EQ(feedback.velocity[2], .3);
  EXPECT_EQ(feedback.effort, (std::vector<double>{100, -100, 7}));
}
