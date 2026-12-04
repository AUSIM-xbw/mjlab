#include <atomic>
#include <cmath>
#include <limits>

#include <gtest/gtest.h>

#include "controller_command_pipeline.h"

namespace {

ControllerCommandPipeline makePipeline(std::atomic<double>& velocity,
                                       std::atomic<double>& effort) {
    ControllerCommandPipeline pipeline;
    pipeline.configure(0.02, true, 0.0, 1.0, -3.0, 3.0, &velocity, &effort);
    return pipeline;
}

TEST(ControllerCommandPipeline, AppliesUpperDeadzoneWithoutTouchingChassisOrGripper) {
    std::atomic<double> velocity{90.0};
    std::atomic<double> effort{1.0};
    auto pipeline = makePipeline(velocity, effort);
    sensor_msgs::msg::JointState command;
    command.name = {"Larm1_Joint", "LFSteer_Joint", "Lgripper_Joint", "Rarm1_Joint"};
    command.velocity = {0.01, 0.01, 0.01,
                        std::numeric_limits<double>::quiet_NaN()};

    pipeline.applyUpperBodyVelocityDeadzone(command);

    EXPECT_DOUBLE_EQ(command.velocity[0], 0.0);
    EXPECT_DOUBLE_EQ(command.velocity[1], 0.01);
    EXPECT_DOUBLE_EQ(command.velocity[2], 0.01);
    EXPECT_TRUE(std::isnan(command.velocity[3]));
}

TEST(ControllerCommandPipeline, MapsOnlyFiniteGripperValues) {
    std::atomic<double> velocity{90.0};
    std::atomic<double> effort{1.0};
    auto pipeline = makePipeline(velocity, effort);
    sensor_msgs::msg::JointState command;
    command.name = {"Lgripper_Joint", "Larm1_Joint"};
    command.position = {0.25, 1.0};
    command.velocity = {0.5, 0.5};

    pipeline.applyGripperPositionMapping(command);

    EXPECT_DOUBLE_EQ(command.position[0], -1.5);
    EXPECT_DOUBLE_EQ(command.velocity[0], 3.0);
    EXPECT_DOUBLE_EQ(command.position[1], 1.0);
    EXPECT_DOUBLE_EQ(command.velocity[1], 0.5);
}

TEST(ControllerCommandPipeline, FixesGripperVelocityAndEffortAndNormalizesEffortSize) {
    std::atomic<double> velocity{42.0};
    std::atomic<double> effort{2.5};
    auto pipeline = makePipeline(velocity, effort);
    sensor_msgs::msg::JointState command;
    command.name = {"Larm1_Joint", "Rgripper_Joint"};
    command.velocity = {0.25, 0.5};

    pipeline.fixGripperVelocityAndEffort(command);

    ASSERT_EQ(command.effort.size(), 2u);
    EXPECT_DOUBLE_EQ(command.velocity[0], 0.25);
    EXPECT_DOUBLE_EQ(command.effort[0], 0.0);
    EXPECT_DOUBLE_EQ(command.velocity[1], 42.0);
    EXPECT_DOUBLE_EQ(command.effort[1], 2.5);
}

TEST(ControllerCommandPipeline, RemovesUnknownJointsAndKeepsKnownArraysAligned) {
    std::atomic<double> velocity{90.0};
    std::atomic<double> effort{1.0};
    auto pipeline = makePipeline(velocity, effort);
    sensor_msgs::msg::JointState command;
    command.name = {"unknown", "Larm1_Joint", "LFHub_Joint"};
    command.position = {1.0, 2.0, 3.0};
    command.velocity = {4.0, 5.0, 6.0};
    command.effort = {7.0, 8.0, 9.0};

    pipeline.filterUnknownJoints(command);

    ASSERT_EQ(command.name.size(), 2u);
    EXPECT_EQ(command.name[0], "Larm1_Joint");
    EXPECT_EQ(command.name[1], "LFHub_Joint");
    EXPECT_EQ(command.position, (std::vector<double>{2.0, 3.0}));
    EXPECT_EQ(command.velocity, (std::vector<double>{5.0, 6.0}));
    EXPECT_EQ(command.effort, (std::vector<double>{8.0, 9.0}));
}

TEST(ControllerCommandPipeline, UrdfWhitelistRemovesAbsentJointsAndPreservesFeedbackFaults) {
    ControllerCommandPipeline pipeline;
    const std::unordered_set<std::string> urdf_joints{
        "Larm1_Joint", "Lgripper_Joint", "passive_joint"};
    sensor_msgs::msg::JointState command;
    command.header.frame_id = "preserve";
    command.name = {"LFSteer_Joint", "Larm1_Joint", "LFHub_Joint",
                    "Lgripper_Joint", "passive_joint"};
    command.position = {1, NAN, NAN, .3, 4};
    command.velocity = {2, NAN, NAN, 90, 5};
    command.effort = {3, NAN, NAN, .015, 6};

    pipeline.filterUnknownJoints(command, &urdf_joints);

    EXPECT_EQ(command.header.frame_id, "preserve");
    EXPECT_EQ(command.name, (std::vector<std::string>{"Larm1_Joint", "Lgripper_Joint"}));
    for (const auto* values : {&command.position, &command.velocity, &command.effort}) {
        ASSERT_EQ(values->size(), command.name.size());
        EXPECT_TRUE(std::isnan(values->front()));
    }
    EXPECT_DOUBLE_EQ(command.position[1], .3);
    EXPECT_DOUBLE_EQ(command.velocity[1], 90);
    EXPECT_DOUBLE_EQ(command.effort[1], .015);
}

TEST(ControllerCommandPipeline, UrdfWhitelistFiltersCompleteHardStopFrameWithoutRepairingNan) {
    ControllerCommandPipeline pipeline;
    const std::unordered_set<std::string> urdf_joints(kRequiredBodyJoints.begin(), kRequiredBodyJoints.end());
    sensor_msgs::msg::JointState command;
    command.name = kBodyCmdPublishJointOrder;
    command.position.assign(command.name.size(), NAN);
    command.velocity = command.effort = command.position;

    pipeline.filterUnknownJoints(command, &urdf_joints);

    std::vector<std::string> expected;
    for (const auto& name : kBodyCmdPublishJointOrder)
        if (urdf_joints.count(name)) expected.push_back(name);
    EXPECT_EQ(command.name, expected);
    for (const auto* values : {&command.position, &command.velocity, &command.effort}) {
        EXPECT_EQ(values->size(), expected.size());
        for (double value : *values) EXPECT_TRUE(std::isnan(value));
    }
}

TEST(ControllerCommandPipeline, EmptyUrdfWhitelistDoesNotFallBackToAllJoints) {
    ControllerCommandPipeline pipeline;
    const std::unordered_set<std::string> urdf_joints;
    sensor_msgs::msg::JointState command;
    command.name = {"Larm1_Joint"};
    command.position = command.velocity = command.effort = {.1};

    pipeline.filterUnknownJoints(command, &urdf_joints);

    EXPECT_TRUE(command.name.empty());
    EXPECT_TRUE(command.position.empty());
    EXPECT_TRUE(command.velocity.empty());
    EXPECT_TRUE(command.effort.empty());
}

TEST(ControllerCommandPipeline, SortsForPublishAndPreservesUnknownTail) {
    std::atomic<double> velocity{90.0};
    std::atomic<double> effort{1.0};
    auto pipeline = makePipeline(velocity, effort);
    sensor_msgs::msg::JointState command;
    command.header.frame_id = "base_link";
    command.name = {
        "Rarm1_Joint", "Larm1_Joint", "Larm1_Joint", "vendor_joint"};
    command.position = {1.0, 2.0, 3.0, 4.0};
    command.velocity = {5.0};

    pipeline.sortForPublish(command);

    EXPECT_EQ(command.header.frame_id, "base_link");
    EXPECT_EQ(command.name, (std::vector<std::string>{
        "Larm1_Joint", "Rarm1_Joint", "vendor_joint"}));
    EXPECT_EQ(command.position, (std::vector<double>{2.0, 1.0, 4.0}));
    ASSERT_EQ(command.velocity.size(), 3u);
    EXPECT_TRUE(std::isnan(command.velocity[0]));
    EXPECT_DOUBLE_EQ(command.velocity[1], 5.0);
    EXPECT_TRUE(std::isnan(command.velocity[2]));
    ASSERT_EQ(command.effort.size(), 3u);
    EXPECT_TRUE(std::isnan(command.effort[0]));
    EXPECT_TRUE(std::isnan(command.effort[1]));
    EXPECT_TRUE(std::isnan(command.effort[2]));
}

TEST(ControllerCommandPipeline, SortForPublishUsesFullCanonicalOrder) {
    std::atomic<double> velocity{90.0};
    std::atomic<double> effort{1.0};
    auto pipeline = makePipeline(velocity, effort);
    sensor_msgs::msg::JointState command;
    command.name = {
        "Head2_Joint", "LRHub_Joint", "Waist1_Joint", "LFSteer_Joint",
        "Rgripper_Joint", "Larm7_Joint"};
    command.position = {0, 1, 2, 3, 4, 5};
    command.velocity = command.position;
    command.effort = command.position;

    pipeline.sortForPublish(command);

    EXPECT_EQ(command.name, (std::vector<std::string>{
        "Larm7_Joint", "Rgripper_Joint", "LFSteer_Joint", "LRHub_Joint",
        "Waist1_Joint", "Head2_Joint"}));
    EXPECT_EQ(command.position, (std::vector<double>{5, 4, 3, 1, 2, 0}));
}

TEST(ControllerCommandPipeline, SortForPublishLeavesEmptyMessageUntouched) {
    std::atomic<double> velocity{90.0};
    std::atomic<double> effort{1.0};
    auto pipeline = makePipeline(velocity, effort);
    sensor_msgs::msg::JointState command;
    command.header.frame_id = "unchanged";

    pipeline.sortForPublish(command);

    EXPECT_TRUE(command.name.empty());
    EXPECT_EQ(command.header.frame_id, "unchanged");
}

}  // namespace
