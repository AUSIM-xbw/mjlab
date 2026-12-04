#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <unordered_map>
#include <vector>

#include "gripper_command.h"

namespace {
constexpr double kNan = std::numeric_limits<double>::quiet_NaN();

TEST(GripperMapping, ClampsAndMapsNormalizedRange) {
  EXPECT_DOUBLE_EQ(mapNormalizedGripperPosition(-1.0, 0.1, 0.9), 0.1);
  EXPECT_DOUBLE_EQ(mapNormalizedGripperPosition(0.0, 0.1, 0.9), 0.1);
  EXPECT_DOUBLE_EQ(mapNormalizedGripperPosition(0.5, 0.1, 0.9), 0.5);
  EXPECT_DOUBLE_EQ(mapNormalizedGripperPosition(1.0, 0.1, 0.9), 0.9);
  EXPECT_DOUBLE_EQ(mapNormalizedGripperPosition(2.0, 0.1, 0.9), 0.9);
}

TEST(GripperMapping, PreservesNonfiniteTargetsForPublisherFallback) {
  EXPECT_TRUE(std::isnan(mapNormalizedGripperPosition(kNan, 0.1, 0.9)));
  for (double value : {std::numeric_limits<double>::infinity(),
                       -std::numeric_limits<double>::infinity()}) {
    EXPECT_EQ(mapNormalizedGripperPosition(value, 0.1, 0.9), value);
  }
}

TEST(GripperFeedback, NormalizesOnlyGrippersAndKeepsEffort) {
  sensor_msgs::msg::JointState feedback;
  feedback.name = {"Lgripper_Joint", "arm_joint", "Rgripper_Joint"};
  feedback.position = {0.1, 0.3, 0.9};
  feedback.velocity = {0.4, 2.0, -0.4};
  feedback.effort = {1.0, 2.0, 3.0};
  normalizeMappedGripperFeedback(feedback, 0.1, 0.9);
  EXPECT_EQ(feedback.position, (std::vector<double>{0.0, 0.3, 1.0}));
  EXPECT_EQ(feedback.velocity, (std::vector<double>{0.5, 2.0, -0.5}));
  EXPECT_EQ(feedback.effort, (std::vector<double>{1.0, 2.0, 3.0}));
}

TEST(GripperFeedback, AcceptsPartialArraysAndPreservesNan) {
  sensor_msgs::msg::JointState feedback;
  feedback.name = {"Lgripper_Joint", "Rgripper_Joint"};
  feedback.position = {kNan};
  normalizeMappedGripperFeedback(feedback, 0.1, 0.9);
  ASSERT_EQ(feedback.position.size(), 1u);
  EXPECT_TRUE(std::isnan(feedback.position[0]));
  EXPECT_TRUE(feedback.velocity.empty());
}

class MappedCommandTest : public ::testing::Test {
 protected:
  void SetUp() override {
    command.name = {"Lgripper_Joint", "arm_joint"};
    command.position = {0.0, 0.4};
    command.velocity = {0.0, 0.2};
    command.effort = {1.0, 3.0};
  }

  void apply(bool feedback = true) {
    applyMappedGripperCommands(command, params, feedback, positions);
  }

  sensor_msgs::msg::JointState command;
  GripperMitCommandParams params{2.0, 0.1, 0.9};
  std::unordered_map<std::string, double> positions{{"Lgripper_Joint", 0.8}};
};

TEST_F(MappedCommandTest, MapsClosingTargetAndSignedVelocity) {
  apply();
  EXPECT_DOUBLE_EQ(command.position[0], 0.1);
  EXPECT_DOUBLE_EQ(command.velocity[0], -1.4);
  EXPECT_DOUBLE_EQ(command.effort[0], 0.0);
  EXPECT_DOUBLE_EQ(command.position[1], 0.4);
  EXPECT_DOUBLE_EQ(command.velocity[1], 0.2);
  EXPECT_DOUBLE_EQ(command.effort[1], 3.0);
}

TEST_F(MappedCommandTest, FeedbackEffortDoesNotAlterMainMappingLogic) {
  command.effort[0] = 100.0;
  apply();
  EXPECT_DOUBLE_EQ(command.position[0], 0.1);
  EXPECT_DOUBLE_EQ(command.velocity[0], -1.4);
  EXPECT_DOUBLE_EQ(command.effort[0], 0.0);
}

TEST_F(MappedCommandTest, MissingFeedbackDisablesOutput) {
  apply(false);
  EXPECT_TRUE(std::isnan(command.position[0]));
  EXPECT_TRUE(std::isnan(command.velocity[0]));
  EXPECT_TRUE(std::isnan(command.effort[0]));
}

TEST_F(MappedCommandTest, MissingJointPositionDisablesOutput) {
  positions.clear();
  apply();
  EXPECT_TRUE(std::isnan(command.position[0]));
  EXPECT_TRUE(std::isnan(command.velocity[0]));
  EXPECT_TRUE(std::isnan(command.effort[0]));
}

TEST_F(MappedCommandTest, DisabledVelocityCannotBeReactivated) {
  command.velocity[0] = kNan;
  apply();
  EXPECT_TRUE(std::isnan(command.position[0]));
  EXPECT_TRUE(std::isnan(command.velocity[0]));
  EXPECT_TRUE(std::isnan(command.effort[0]));
}

TEST_F(MappedCommandTest, PartialTargetCannotBeReactivated) {
  command.position.clear();
  apply();
  ASSERT_EQ(command.position.size(), command.name.size());
  EXPECT_TRUE(std::isnan(command.position[0]));
  EXPECT_TRUE(std::isnan(command.velocity[0]));
}

TEST(GripperLegacyCommand, AppliesPerSideValuesAndPreservesOtherJoints) {
  sensor_msgs::msg::JointState command;
  command.name = {"Rgripper_Joint", "arm_joint", "Lgripper_Joint"};
  command.position = {1.5, 0.3, -0.5};
  command.velocity = {0.0, 0.4, 0.0};
  command.effort = {0.0, 5.0, 0.0};
  applyConfiguredGripperCommands(command, {{{10.0, 1.0}, {20.0, 2.0}}});
  EXPECT_EQ(command.position, (std::vector<double>{1.0, 0.3, 0.0}));
  EXPECT_EQ(command.velocity, (std::vector<double>{20.0, 0.4, 10.0}));
  EXPECT_EQ(command.effort, (std::vector<double>{2.0, 5.0, 1.0}));
}

TEST(GripperLegacyCommand, MissingVelocityKeepsJointDisabled) {
  sensor_msgs::msg::JointState command;
  command.name = {"Lgripper_Joint", "Rgripper_Joint"};
  command.position = {0.5};
  applyConfiguredGripperCommands(command, {{{10.0, 1.0}, {20.0, 2.0}}});
  ASSERT_EQ(command.velocity.size(), 2u);
  ASSERT_EQ(command.effort.size(), 2u);
  for (int i = 0; i < 2; ++i) {
    EXPECT_TRUE(std::isnan(command.velocity[i]));
    EXPECT_TRUE(std::isnan(command.effort[i]));
  }
}
}  // namespace
