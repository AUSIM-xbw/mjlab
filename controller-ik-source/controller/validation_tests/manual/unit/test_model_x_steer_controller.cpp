#include <algorithm>
#include <cmath>
#include <limits>

#include <gtest/gtest.h>

#include "model_x_steer_controller.h"

namespace {

size_t indexOf(const sensor_msgs::msg::JointState& command, const std::string& name) {
    return static_cast<size_t>(std::distance(
        command.name.begin(), std::find(command.name.begin(), command.name.end(), name)));
}

ModelXSteerController configuredController() {
    ModelXSteerController controller;
    ModelXSteerConfig config;
    config.enabled = true;
    config.chassis_length = 0.32;
    config.chassis_width = 0.25;
    controller.configure(config);
    return controller;
}

TEST(ModelXSteerController, AppliesExpectedGeometryAndSigns) {
    auto controller = configuredController();
    sensor_msgs::msg::JointState command;
    FeedbackSnapshot feedback;

    ASSERT_TRUE(controller.apply(command, feedback, true));
    const double angle = std::atan2(0.25, 0.32);
    EXPECT_NEAR(command.position[indexOf(command, "LFSteer_Joint")], -angle, 1e-12);
    EXPECT_NEAR(command.position[indexOf(command, "RFSteer_Joint")], angle, 1e-12);
    EXPECT_NEAR(command.position[indexOf(command, "RRSteer_Joint")], -angle, 1e-12);
    EXPECT_NEAR(command.position[indexOf(command, "LRSteer_Joint")], angle, 1e-12);
}

TEST(ModelXSteerController, UsesFeedbackThenCommandThenDesiredFallback) {
    auto controller = configuredController();
    sensor_msgs::msg::JointState command;
    command.name = {"LFSteer_Joint", "RFSteer_Joint", "RRSteer_Joint"};
    command.position = {0.25, -0.25, std::numeric_limits<double>::quiet_NaN()};
    command.velocity.resize(3);
    FeedbackSnapshot feedback;
    feedback.body_state_pos["LFSteer_Joint"] = 0.0;
    feedback.body_state_pos["RFSteer_Joint"] =
        std::numeric_limits<double>::quiet_NaN();

    ASSERT_TRUE(controller.apply(command, feedback, true));
    const double angle = std::atan2(0.25, 0.32);
    EXPECT_NEAR(command.velocity[indexOf(command, "LFSteer_Joint")], -1.2, 1e-12);
    EXPECT_NEAR(command.velocity[indexOf(command, "RFSteer_Joint")], 1.2, 1e-12);
    EXPECT_DOUBLE_EQ(command.velocity[indexOf(command, "RRSteer_Joint")], 0.0);
    EXPECT_NEAR(command.position[indexOf(command, "LRSteer_Joint")], angle, 1e-12);
}

TEST(ModelXSteerController, AppliesDerivativeOnlyOnContinuousFramesAndClamps) {
    auto controller = configuredController();
    sensor_msgs::msg::JointState command;
    FeedbackSnapshot feedback;
    for (const auto& name : kSteerJointNames) feedback.body_state_pos[name] = -0.5;

    ASSERT_TRUE(controller.apply(command, feedback, true));
    const size_t rf = indexOf(command, "RFSteer_Joint");
    const double first = command.velocity[rf];
    feedback.body_state_pos["RFSteer_Joint"] = 0.5;
    ASSERT_TRUE(controller.apply(command, feedback, true));
    const double angle = std::atan2(0.25, 0.32);
    const double error = normalizeAngle(angle - 0.5);
    const double previous_error = normalizeAngle(angle + 0.5);
    EXPECT_NEAR(command.velocity[rf], 2.0 * error + 0.12 * (error - previous_error), 1e-12);
    EXPECT_LE(std::abs(first), 1.2);
}

TEST(ModelXSteerController, DeadbandsAtTargetAndResetsHistoryAcrossExit) {
    auto controller = configuredController();
    sensor_msgs::msg::JointState command;
    FeedbackSnapshot feedback;
    const auto targets = controller.targets();
    for (size_t i = 0; i < kSteerJointNames.size(); ++i) {
        feedback.body_state_pos[kSteerJointNames[i]] = targets[i];
    }
    ASSERT_TRUE(controller.apply(command, feedback, true));
    for (double velocity : command.velocity) EXPECT_DOUBLE_EQ(velocity, 0.0);

    const auto before = command;
    EXPECT_FALSE(controller.apply(command, feedback, false));
    EXPECT_EQ(command.name, before.name);
    feedback.body_state_pos["LFSteer_Joint"] = 0.0;
    ASSERT_TRUE(controller.apply(command, feedback, true));
    EXPECT_NEAR(command.velocity[indexOf(command, "LFSteer_Joint")],
                std::max(-1.2, 2.0 * targets[0]), 1e-12);
}

TEST(ModelXSteerController, AddsMissingJointsAndPreservesExistingHubValues) {
    auto controller = configuredController();
    sensor_msgs::msg::JointState command;
    command.name = {"LFHub_Joint"};
    command.position = {4.2};
    command.velocity = {5.3};
    command.effort = {6.4};
    FeedbackSnapshot feedback;

    ASSERT_TRUE(controller.apply(command, feedback, true));
    ASSERT_EQ(command.name.size(), 8u);
    EXPECT_DOUBLE_EQ(command.position[indexOf(command, "LFHub_Joint")], 4.2);
    EXPECT_DOUBLE_EQ(command.velocity[indexOf(command, "LFHub_Joint")], 5.3);
    EXPECT_DOUBLE_EQ(command.effort[indexOf(command, "LFHub_Joint")], 6.4);
    EXPECT_DOUBLE_EQ(command.position[indexOf(command, "RFHub_Joint")], 0.0);
    EXPECT_DOUBLE_EQ(command.velocity[indexOf(command, "RFHub_Joint")], 0.0);
    EXPECT_DOUBLE_EQ(command.effort[indexOf(command, "RFHub_Joint")], 0.0);
}

TEST(ModelXSteerController, DisabledModeIsStrictPassThrough) {
    ModelXSteerController controller;
    ModelXSteerConfig config;
    config.enabled = false;
    controller.configure(config);
    sensor_msgs::msg::JointState command;
    command.name = {"LFHub_Joint"};
    command.position = {1.0};
    const auto before = command;

    EXPECT_FALSE(controller.apply(command, FeedbackSnapshot{}, true));
    EXPECT_EQ(command.name, before.name);
    EXPECT_EQ(command.position, before.position);
}

TEST(ModelXSteerController, ZeroLengthUsesPiOverFour) {
    ModelXSteerController controller;
    ModelXSteerConfig config;
    config.enabled = true;
    config.chassis_length = 0.0;
    config.chassis_width = 99.0;
    controller.configure(config);
    EXPECT_NEAR(controller.targets()[0], -M_PI / 4.0, 1e-12);
}

}  // namespace
