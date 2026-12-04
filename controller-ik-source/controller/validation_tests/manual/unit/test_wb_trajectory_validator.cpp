#include <cmath>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include <rclcpp/rclcpp.hpp>

#include "wb_trajectory_validator.h"

namespace {

WbParams makeParams() {
    WbParams params;
    params.wb_dt = 0.1;
    params.wb_T = 3;
    params.body_joint_limit_map["Larm1_Joint"] =
        JointLimitConfig{-2.0, 2.0, 3.0, 10.0};
    params.body_joint_limit_map["Larm2_Joint"] =
        JointLimitConfig{-1.0, 1.0, 2.0, 5.0};
    return params;
}

trajectory_msgs::msg::JointTrajectoryPoint makePoint(
    std::vector<double> positions,
    std::vector<double> velocities,
    std::vector<double> accelerations,
    double time_sec) {
    trajectory_msgs::msg::JointTrajectoryPoint point;
    point.positions = std::move(positions);
    point.velocities = std::move(velocities);
    point.accelerations = std::move(accelerations);
    point.time_from_start.sec = static_cast<int32_t>(time_sec);
    point.time_from_start.nanosec = static_cast<uint32_t>(
        (time_sec - static_cast<double>(point.time_from_start.sec)) * 1e9);
    return point;
}

class WbTrajectoryValidatorTest : public ::testing::Test {
protected:
    void SetUp() override {
        params_ = makeParams();
        clock_ = std::make_shared<rclcpp::Clock>(RCL_SYSTEM_TIME);
    }

    std::unique_ptr<WbTrajectoryValidator> makeValidator() {
        return std::make_unique<WbTrajectoryValidator>(
            params_, clock_, rclcpp::get_logger("test_wb_trajectory_validator"));
    }

    WbParams params_;
    rclcpp::Clock::SharedPtr clock_;
};

TEST_F(WbTrajectoryValidatorTest, ExtractsRmVelocityBeforeImmediateTrim) {
    params_.wb_immediate_control_enabled = true;
    params_.wb_traj_lookahead_points = 1;
    auto validator = makeValidator();
    auto trajectory = std::make_shared<trajectory_msgs::msg::JointTrajectory>();
    trajectory->joint_names = {
        "rm_ctrn_cmd_vel_x", "rm_ctrn_cmd_vel_y", "rm_ctrn_cmd_vel_yaw",
        "Larm1_Joint"};
    trajectory->points.push_back(makePoint(
        {0.0, 0.0, 0.0, 0.0}, {0.4, -0.2, 0.1, 0.0}, {}, 10.0));
    trajectory->points.push_back(makePoint(
        {0.0, 0.0, 0.0, 0.1}, {9.0, 9.0, 9.0, 0.0}, {}, 10.1));
    trajectory->points.push_back(makePoint(
        {0.0, 0.0, 0.0, 0.2}, {8.0, 8.0, 8.0, 0.0}, {}, 10.2));

    std::shared_ptr<geometry_msgs::msg::Twist> rm_velocity;
    validator->preprocess(trajectory, rm_velocity);

    ASSERT_NE(rm_velocity, nullptr);
    EXPECT_DOUBLE_EQ(rm_velocity->linear.x, 0.4);
    EXPECT_DOUBLE_EQ(rm_velocity->linear.y, -0.2);
    EXPECT_DOUBLE_EQ(rm_velocity->angular.z, 0.1);
    ASSERT_EQ(trajectory->points.size(), 2u);
    EXPECT_EQ(trajectory->points.front().time_from_start.sec, 10);
    EXPECT_EQ(trajectory->points.front().time_from_start.nanosec, 0u);
    EXPECT_DOUBLE_EQ(trajectory->points.front().positions.back(), 0.1);
}

TEST_F(WbTrajectoryValidatorTest, ExpandsSinglePointToPredictionHorizon) {
    auto validator = makeValidator();
    auto trajectory = std::make_shared<trajectory_msgs::msg::JointTrajectory>();
    trajectory->joint_names = {"Larm1_Joint"};
    trajectory->points.push_back(makePoint({0.5}, {0.2}, {0.0}, 5.0));

    std::shared_ptr<geometry_msgs::msg::Twist> rm_velocity;
    validator->preprocess(trajectory, rm_velocity);

    EXPECT_EQ(rm_velocity, nullptr);
    ASSERT_EQ(trajectory->points.size(), 3u);
    EXPECT_EQ(trajectory->points[0].time_from_start.sec, 5);
    EXPECT_EQ(trajectory->points[0].time_from_start.nanosec, 0u);
    EXPECT_EQ(trajectory->points[1].time_from_start.sec, 5);
    EXPECT_NEAR(
        static_cast<double>(trajectory->points[1].time_from_start.nanosec),
        100000000.0, 1.0);
    EXPECT_EQ(trajectory->points[2].time_from_start.sec, 5);
    EXPECT_NEAR(
        static_cast<double>(trajectory->points[2].time_from_start.nanosec),
        200000000.0, 1.0);
    EXPECT_DOUBLE_EQ(trajectory->points[2].positions.front(), 0.5);
}

TEST_F(WbTrajectoryValidatorTest, NormalizesCanonicalOrderAndClampsLimits) {
    auto validator = makeValidator();
    auto trajectory = std::make_shared<trajectory_msgs::msg::JointTrajectory>();
    trajectory->joint_names = {
        "Larm2_Joint", "base_x_joint", "Larm1_Joint", "unknown"};
    trajectory->points.push_back(makePoint(
        {4.0, 1.0, -4.0, 8.0}, {4.0, 0.0, -4.0, 0.0},
        {8.0, 0.0, -12.0, 0.0}, clock_->now().seconds()));

    WbTrajectoryValidationResult result;
    ASSERT_TRUE(validator->normalize(trajectory, nullptr, result));

    EXPECT_EQ(result.runtime.traj.joint_names,
              (std::vector<std::string>{"Larm1_Joint", "Larm2_Joint"}));
    ASSERT_EQ(result.runtime.traj.points.size(), 1u);
    const auto& point = result.runtime.traj.points.front();
    EXPECT_EQ(point.positions, (std::vector<double>{-2.0, 1.0}));
    EXPECT_EQ(point.velocities, (std::vector<double>{-3.0, 2.0}));
    EXPECT_EQ(point.accelerations, (std::vector<double>{-10.0, 5.0}));
    EXPECT_EQ(result.runtime.body_joint_names,
              (std::vector<std::string>{"Larm1_Joint", "Larm2_Joint"}));
    EXPECT_FALSE(result.path_has_base);
    EXPECT_TRUE(result.whole_body_base_path.poses.empty());
}

TEST_F(WbTrajectoryValidatorTest, InputClampPreservesNanMetadataAndNonPositionFields) {
    params_.callback_use_comm_proxy_position_limits=true;
    params_.callback_comm_proxy_position_limit_map["Larm1_Joint"]={-1,1};
    trajectory_msgs::msg::JointTrajectory input;
    input.header.stamp.sec=1793260800;
    input.joint_names={"Larm1_Joint","Head2_Joint","base_x_joint","rm_ctrn_cmd_vel_x"};
    const double nan=std::numeric_limits<double>::quiet_NaN();
    input.points.push_back(makePoint({2,nan,99,42},{3,4,5,6},{7,8,9,10},1793260801));
    input.points.push_back(makePoint({-2,nan,98,41},{3,4,5,6},{7,8,9,10},1793260802));
    input.points[0].effort={11,12,13,14};
    const auto original=input;
    ASSERT_TRUE(makeValidator()->clampInputPositions(input));
    EXPECT_EQ(input.header,original.header);
    EXPECT_EQ(input.joint_names,original.joint_names);
    for(size_t i=0;i<input.points.size();++i) {
        EXPECT_DOUBLE_EQ(input.points[i].positions[0],i==0?1:-1);
        EXPECT_TRUE(std::isnan(input.points[i].positions[1]));
        EXPECT_DOUBLE_EQ(input.points[i].positions[2],original.points[i].positions[2]);
        EXPECT_DOUBLE_EQ(input.points[i].positions[3],original.points[i].positions[3]);
        EXPECT_EQ(input.points[i].time_from_start,original.points[i].time_from_start);
        EXPECT_EQ(input.points[i].velocities,original.points[i].velocities);
        EXPECT_EQ(input.points[i].accelerations,original.points[i].accelerations);
        EXPECT_EQ(input.points[i].effort,original.points[i].effort);
    }
}

TEST_F(WbTrajectoryValidatorTest, InputClampRejectsInvalidPacketWithoutPartialMutation) {
    params_.callback_use_comm_proxy_position_limits=true;
    params_.callback_comm_proxy_position_limit_map["Larm1_Joint"]={-1,1};
    trajectory_msgs::msg::JointTrajectory input;
    input.joint_names={"Larm1_Joint"};
    input.points.push_back(makePoint({2},{},{},100));
    input.points.push_back(makePoint({std::numeric_limits<double>::infinity()},{},{},101));
    auto validator=makeValidator();
    EXPECT_FALSE(validator->clampInputPositions(input));
    EXPECT_DOUBLE_EQ(input.points[0].positions[0],2);
    input.points.back().positions.clear();
    EXPECT_FALSE(validator->clampInputPositions(input));
    input.points.back().positions={0};
    params_.callback_comm_proxy_position_limit_map.clear();
    EXPECT_TRUE(validator->clampInputPositions(input));
    EXPECT_DOUBLE_EQ(input.points[0].positions[0],2);
    params_.callback_comm_proxy_position_limit_map["Larm1_Joint"]={1,-1};
    EXPECT_FALSE(validator->clampInputPositions(input));
    params_.callback_use_comm_proxy_position_limits=false;
    EXPECT_TRUE(validator->clampInputPositions(input));
    EXPECT_DOUBLE_EQ(input.points[0].positions[0],2);
}

TEST_F(WbTrajectoryValidatorTest, UsesCommProxyPositionLimitsOnlyWhenEnabled) {
    params_.callback_comm_proxy_position_limit_map["Larm1_Joint"] = {-1.0, 1.0};
    auto trajectory = std::make_shared<trajectory_msgs::msg::JointTrajectory>();
    trajectory->joint_names = {"Larm1_Joint"};
    trajectory->points.push_back(makePoint(
        {1.5}, {2.5}, {8.0}, clock_->now().seconds()));
    trajectory->points.push_back(makePoint(
        {-1.5}, {-2.5}, {-8.0}, clock_->now().seconds() + 0.1));

    WbTrajectoryValidationResult result;
    auto validator = makeValidator();
    ASSERT_TRUE(validator->normalize(trajectory, nullptr, result));
    EXPECT_DOUBLE_EQ(result.runtime.traj.points.front().positions.front(), 1.5);
    EXPECT_DOUBLE_EQ(result.runtime.traj.points.back().positions.front(), -1.5);
    EXPECT_DOUBLE_EQ(result.runtime.traj.points.front().velocities.front(), 2.5);
    EXPECT_DOUBLE_EQ(result.runtime.traj.points.front().accelerations.front(), 8.0);

    params_.callback_use_comm_proxy_position_limits = true;
    validator = makeValidator();
    ASSERT_TRUE(validator->normalize(trajectory, nullptr, result));
    EXPECT_DOUBLE_EQ(result.runtime.traj.points.front().positions.front(), 1.0);
    EXPECT_DOUBLE_EQ(result.runtime.traj.points.back().positions.front(), -1.0);
    // The new table is position-only; existing MPC velocity/acceleration limits remain in use.
    EXPECT_DOUBLE_EQ(result.runtime.traj.points.front().velocities.front(), 2.5);
    EXPECT_DOUBLE_EQ(result.runtime.traj.points.front().accelerations.front(), 8.0);
}

TEST_F(WbTrajectoryValidatorTest, AcceptsExactCommProxyPositionBoundaries) {
    params_.callback_use_comm_proxy_position_limits = true;
    params_.callback_comm_proxy_position_limit_map["Larm1_Joint"] = {-1.0, 1.0};
    auto trajectory = std::make_shared<trajectory_msgs::msg::JointTrajectory>();
    trajectory->joint_names = {"Larm1_Joint"};
    trajectory->points.push_back(makePoint(
        {-1.0}, {}, {}, clock_->now().seconds()));
    trajectory->points.push_back(makePoint(
        {1.0}, {}, {}, clock_->now().seconds() + 0.1));

    WbTrajectoryValidationResult result;
    ASSERT_TRUE(makeValidator()->normalize(trajectory, nullptr, result));
    EXPECT_DOUBLE_EQ(result.runtime.traj.points.front().positions.front(), -1.0);
    EXPECT_DOUBLE_EQ(result.runtime.traj.points.back().positions.front(), 1.0);
}

TEST_F(WbTrajectoryValidatorTest, MissingOptionalCommProxyLimitFallsBackToMpc) {
    params_.callback_use_comm_proxy_position_limits = true;
    auto trajectory = std::make_shared<trajectory_msgs::msg::JointTrajectory>();
    trajectory->joint_names = {"Larm1_Joint"};
    trajectory->points.push_back(makePoint(
        {0.0}, {}, {}, clock_->now().seconds()));

    WbTrajectoryValidationResult result;
    ASSERT_TRUE(makeValidator()->normalize(trajectory, nullptr, result));
    EXPECT_DOUBLE_EQ(result.runtime.traj.points.front().positions.front(), 0.0);
}

TEST(PositionLimitDeltaTest, ReconstructsInwardAndOutwardRanges) {
    const auto inward = applyPositionLimitDeltas(-2.0, 3.0, 0.1, 0.2);
    ASSERT_TRUE(inward.has_value());
    EXPECT_EQ(*inward, std::make_pair(-1.9, 2.8));

    const auto outward = applyPositionLimitDeltas(-1.0, 1.0, -0.5, -0.25);
    ASSERT_TRUE(outward.has_value());
    EXPECT_EQ(*outward, std::make_pair(-1.5, 1.25));
}

TEST(PositionLimitDeltaTest, RejectsNonfiniteAndInvertedRanges) {
    EXPECT_FALSE(applyPositionLimitDeltas(
        -1.0, 1.0, std::numeric_limits<double>::quiet_NaN(), 0.0));
    EXPECT_FALSE(applyPositionLimitDeltas(-1.0, 1.0, 1.1, 1.1));
}

TEST(PositionLimitIntersectionTest, KeepsTighterAndClampsWiderRanges) {
    const auto tighter = intersectPositionLimits(-1.0, 1.0, -2.0, 2.0);
    ASSERT_TRUE(tighter.has_value());
    EXPECT_EQ(*tighter, std::make_pair(-1.0, 1.0));

    const auto wider = intersectPositionLimits(-3.0, 3.0, -2.0, 2.0);
    ASSERT_TRUE(wider.has_value());
    EXPECT_EQ(*wider, std::make_pair(-2.0, 2.0));

    const auto partially_wider = intersectPositionLimits(-3.0, 1.0, -2.0, 2.0);
    ASSERT_TRUE(partially_wider.has_value());
    EXPECT_EQ(*partially_wider, std::make_pair(-2.0, 1.0));
}

TEST(PositionLimitIntersectionTest, RejectsInvalidAndDisjointRanges) {
    EXPECT_FALSE(intersectPositionLimits(2.0, 3.0, -1.0, 1.0).has_value());
    EXPECT_FALSE(intersectPositionLimits(1.0, -1.0, -2.0, 2.0).has_value());
    EXPECT_FALSE(intersectPositionLimits(
        std::numeric_limits<double>::quiet_NaN(), 1.0, -2.0, 2.0).has_value());
}

TEST_F(WbTrajectoryValidatorTest, BuildsBasePathForCompleteBaseSet) {
    auto validator = makeValidator();
    auto trajectory = std::make_shared<trajectory_msgs::msg::JointTrajectory>();
    trajectory->joint_names = {
        "base_yaw_joint", "Larm1_Joint", "base_x_joint", "base_y_joint"};
    trajectory->points.push_back(makePoint(
        {0.3, 0.1, 1.2, -0.4}, {0.0, 0.0, 0.0, 0.0}, {},
        clock_->now().seconds()));

    WbTrajectoryValidationResult result;
    ASSERT_TRUE(validator->normalize(trajectory, nullptr, result));

    EXPECT_TRUE(result.path_has_base);
    EXPECT_EQ(result.runtime.traj.joint_names,
              (std::vector<std::string>{
                  "base_x_joint", "base_y_joint", "base_yaw_joint", "Larm1_Joint"}));
    ASSERT_EQ(result.whole_body_base_path.poses.size(), 1u);
    const auto& pose = result.whole_body_base_path.poses.front().pose;
    EXPECT_DOUBLE_EQ(pose.position.x, 1.2);
    EXPECT_DOUBLE_EQ(pose.position.y, -0.4);
    EXPECT_NEAR(pose.orientation.z, std::sin(0.15), 1e-12);
    EXPECT_NEAR(pose.orientation.w, std::cos(0.15), 1e-12);
}

TEST_F(WbTrajectoryValidatorTest, ConvertsRelativeBasePathBackToMap) {
    WbRelativeFrame relative_frame(true);
    MPCState origin;
    origin.x = 1.0;
    origin.y = 2.0;
    origin.theta = M_PI / 2.0;
    ASSERT_TRUE(relative_frame.recordOrigin(origin));
    WbTrajectoryValidator validator(
        params_, clock_, rclcpp::get_logger("test_wb_trajectory_validator"),
        &relative_frame);
    auto trajectory = std::make_shared<trajectory_msgs::msg::JointTrajectory>();
    trajectory->joint_names = {
        "base_x_joint", "base_y_joint", "base_yaw_joint", "Larm1_Joint"};
    trajectory->points.push_back(makePoint(
        {2.0, 0.5, 0.2, 0.1}, {0.0, 0.0, 0.0, 0.0}, {},
        clock_->now().seconds()));

    WbTrajectoryValidationResult result;
    ASSERT_TRUE(validator.normalize(trajectory, nullptr, result));
    ASSERT_EQ(result.whole_body_base_path.poses.size(), 1u);
    const auto& pose = result.whole_body_base_path.poses.front().pose;
    EXPECT_NEAR(pose.position.x, 0.5, 1e-12);
    EXPECT_NEAR(pose.position.y, 4.0, 1e-12);
    EXPECT_NEAR(pose.orientation.z, std::sin((M_PI / 2.0 + 0.2) / 2.0), 1e-12);
    EXPECT_NEAR(pose.orientation.w, std::cos((M_PI / 2.0 + 0.2) / 2.0), 1e-12);
}

TEST_F(WbTrajectoryValidatorTest, RejectsDimensionMismatchAndAllInvalidJoints) {
    auto validator = makeValidator();
    auto mismatch = std::make_shared<trajectory_msgs::msg::JointTrajectory>();
    mismatch->joint_names = {"Larm1_Joint", "Larm2_Joint"};
    mismatch->points.push_back(makePoint({0.0}, {}, {}, clock_->now().seconds()));
    WbTrajectoryValidationResult result;
    EXPECT_FALSE(validator->normalize(mismatch, nullptr, result));

    auto invalid = std::make_shared<trajectory_msgs::msg::JointTrajectory>();
    invalid->joint_names = {"Larm1_Joint", "unknown"};
    invalid->points.push_back(makePoint(
        {std::numeric_limits<double>::quiet_NaN(), 0.0}, {}, {},
        clock_->now().seconds()));
    EXPECT_FALSE(validator->normalize(invalid, nullptr, result));
}

TEST_F(WbTrajectoryValidatorTest, FiltersAndClampsIkOverride) {
    auto validator = makeValidator();
    trajectory_msgs::msg::JointTrajectory input;
    input.joint_names = {"Larm1_Joint", "unknown", "Larm2_Joint"};
    input.points.push_back(makePoint(
        {3.0, 0.5, std::numeric_limits<double>::quiet_NaN()},
        {0.7, 0.8, 0.9}, {}, 0.1));

    trajectory_msgs::msg::JointTrajectory output;
    ASSERT_TRUE(validator->validateIk(input, output));
    EXPECT_EQ(output.joint_names, (std::vector<std::string>{"Larm1_Joint"}));
    ASSERT_EQ(output.points.size(), 1u);
    EXPECT_EQ(output.points.front().positions, (std::vector<double>{2.0}));
    EXPECT_EQ(output.points.front().velocities, (std::vector<double>{0.7}));
}

}  // namespace
