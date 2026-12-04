#include <algorithm>
#include <chrono>
#include <cmath>
#include <memory>
#include <limits>
#include <thread>

#include <gtest/gtest.h>
#include <rclcpp/rclcpp.hpp>

#include "wb_chain.h"
#include "wb_command_publisher.h"

namespace {

WbParams makeParams() {
    WbParams params;
    params.wb_dt = 0.01;
    params.body_velocity_feedback_kp = 2.0;
    params.body_velocity_feedback_kd = 0.1;
    params.vx_limit = 1.0;
    params.vy_limit = 1.0;
    params.omega_z_limit = 2.0;
    params.body_joint_limit_map["Larm1_Joint"] = JointLimitConfig{-2.0, 2.0, 3.0, 10.0};
    params.body_joint_limit_map["Larm2_Joint"] = JointLimitConfig{-2.0, 2.0, 3.0, 10.0};
    params.body_joint_limit_map["Waist1_Joint"] = JointLimitConfig{-2.0, 2.0, 3.0, 10.0};
    params.body_joint_limit_map["Lgripper_Joint"] = JointLimitConfig{-2.0, 2.0, 3.0, 10.0};
    return params;
}

WbControlPlan makePlan(bool with_chassis) {
    WbControlPlan plan;
    plan.num_steps = 1;
    plan.delay_num = 0;
    plan.step_dt = 0.01;
    plan.solve_time = 0.0;
    plan.active_joints = {"Larm1_Joint"};
    plan.qp_joint_order = with_chassis
        ? std::vector<std::string>{"base_x_joint", "base_y_joint", "base_yaw_joint", "Larm1_Joint"}
        : std::vector<std::string>{"Larm1_Joint"};
    plan.u_seq = Eigen::MatrixXd::Zero(plan.qp_joint_order.size(), 1);
    plan.x_seq = Eigen::MatrixXd::Zero(plan.qp_joint_order.size(), 1);
    if (with_chassis) {
        plan.u_seq(0, 0) = 0.2;
        plan.u_seq(3, 0) = 0.1;
        plan.x_seq(3, 0) = 0.5;
    } else {
        plan.u_seq(0, 0) = 0.1;
        plan.x_seq(0, 0) = 0.5;
    }
    return plan;
}

WbControlPlan makeDirectPlan(double vx, double vy, double wz) {
    auto plan = makePlan(false);
    plan.rm_ctrl_cmd_vel = std::make_shared<geometry_msgs::msg::Twist>();
    plan.rm_ctrl_cmd_vel->linear.x = vx;
    plan.rm_ctrl_cmd_vel->linear.y = vy;
    plan.rm_ctrl_cmd_vel->angular.z = wz;
    return plan;
}

TEST(WbCommandPublisher, BuildsFiniteArmAndFourWisCommand) {
    const auto params = makeParams();
    WbCommandPublisher publisher(
        params, std::make_shared<rclcpp::Clock>(RCL_SYSTEM_TIME),
        rclcpp::get_logger("test_wb_command_publisher"));
    FeedbackSnapshot feedback;
    feedback.base_yaw = 0.0;
    feedback.body_state_pos["Larm1_Joint"] = 0.0;

    sensor_msgs::msg::JointState body_cmd;
    geometry_msgs::msg::Twist cmd_vel;
    publisher.applyLimitAndFill(body_cmd, cmd_vel, makePlan(true), 0, feedback, false);

    EXPECT_EQ(body_cmd.name.size(), body_cmd.position.size());
    EXPECT_EQ(body_cmd.name.size(), body_cmd.velocity.size());
    EXPECT_NE(std::find(body_cmd.name.begin(), body_cmd.name.end(), "Larm1_Joint"), body_cmd.name.end());
    for (const double value : body_cmd.position) EXPECT_TRUE(std::isfinite(value));
    for (const double value : body_cmd.velocity) EXPECT_TRUE(std::isfinite(value));
    EXPECT_NEAR(cmd_vel.linear.x, 0.2, 1e-12);
}

TEST(WbCommandPublisher, HoldPlanDoesNotAddChassisCommands) {
    const auto params = makeParams();
    WbCommandPublisher publisher(
        params, std::make_shared<rclcpp::Clock>(RCL_SYSTEM_TIME),
        rclcpp::get_logger("test_wb_command_publisher"));
    FeedbackSnapshot feedback;
    feedback.body_state_pos["Larm1_Joint"] = 0.0;

    sensor_msgs::msg::JointState body_cmd;
    geometry_msgs::msg::Twist cmd_vel;
    publisher.applyLimitAndFill(body_cmd, cmd_vel, makePlan(false), 0, feedback, true);

    EXPECT_EQ(body_cmd.name, std::vector<std::string>{"Larm1_Joint"});
    EXPECT_TRUE(std::abs(cmd_vel.linear.x) < 1e-12);
    EXPECT_TRUE(std::abs(cmd_vel.linear.y) < 1e-12);
    EXPECT_TRUE(std::abs(cmd_vel.angular.z) < 1e-12);
}

TEST(WbCommandPublisher, DisabledSmoothingPreservesDirectCommand) {
    const auto params = makeParams();
    WbCommandPublisher publisher(
        params, std::make_shared<rclcpp::Clock>(RCL_SYSTEM_TIME),
        rclcpp::get_logger("test_wb_command_publisher"));
    FeedbackSnapshot feedback;
    feedback.body_state_pos["Larm1_Joint"] = 0.0;
    sensor_msgs::msg::JointState body_cmd;
    geometry_msgs::msg::Twist cmd_vel;

    publisher.applyLimitAndFill(
        body_cmd, cmd_vel, makeDirectPlan(0.4, -0.3, 0.2), 0, feedback, false);

    EXPECT_DOUBLE_EQ(cmd_vel.linear.x, 0.4);
    EXPECT_DOUBLE_EQ(cmd_vel.linear.y, -0.3);
    EXPECT_DOUBLE_EQ(cmd_vel.angular.z, 0.2);
}

TEST(WbCommandPublisher, EnabledSmoothingOnlyAffectsDirectBranch) {
    auto params = makeParams();
    params.direct_cmd_vel_smoothing.enabled = true;
    WbCommandPublisher publisher(
        params, std::make_shared<rclcpp::Clock>(RCL_SYSTEM_TIME),
        rclcpp::get_logger("test_wb_command_publisher"));
    FeedbackSnapshot feedback;
    feedback.body_state_pos["Larm1_Joint"] = 0.0;
    sensor_msgs::msg::JointState body_cmd;
    geometry_msgs::msg::Twist cmd_vel;

    publisher.applyLimitAndFill(
        body_cmd, cmd_vel, makeDirectPlan(0.4, 0.0, 0.0), 0, feedback, false);
    EXPECT_DOUBLE_EQ(cmd_vel.linear.x, 0.0);

    body_cmd = sensor_msgs::msg::JointState();
    cmd_vel = geometry_msgs::msg::Twist();
    publisher.applyLimitAndFill(body_cmd, cmd_vel, makePlan(true), 0, feedback, false);
    EXPECT_NEAR(cmd_vel.linear.x, 0.2, 1e-12);
}

TEST(WbCommandPublisher, ResetRequestRestartsDirectSmoothingFromZero) {
    auto params = makeParams();
    params.direct_cmd_vel_smoothing.enabled = true;
    params.direct_cmd_vel_smoothing.tau_sec = 0.0;
    params.direct_cmd_vel_smoothing.max_accel_x = 10.0;
    WbCommandPublisher publisher(
        params, std::make_shared<rclcpp::Clock>(RCL_SYSTEM_TIME),
        rclcpp::get_logger("test_wb_command_publisher"));
    FeedbackSnapshot feedback;
    feedback.body_state_pos["Larm1_Joint"] = 0.0;
    sensor_msgs::msg::JointState body_cmd;
    geometry_msgs::msg::Twist cmd_vel;
    const auto plan = makeDirectPlan(0.4, 0.0, 0.0);

    publisher.applyLimitAndFill(body_cmd, cmd_vel, plan, 0, feedback, false);
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    publisher.applyLimitAndFill(body_cmd, cmd_vel, plan, 0, feedback, false);
    ASSERT_GT(cmd_vel.linear.x, 0.0);

    publisher.requestDirectCmdVelReset();
    publisher.applyLimitAndFill(body_cmd, cmd_vel, plan, 0, feedback, false);
    EXPECT_DOUBLE_EQ(cmd_vel.linear.x, 0.0);
}

TEST(WbCommandPublisher, PreservesPdErrorHistoryAcrossPublishTicks) {
    const auto params = makeParams();
    WbCommandPublisher publisher(
        params, std::make_shared<rclcpp::Clock>(RCL_SYSTEM_TIME),
        rclcpp::get_logger("test_wb_command_publisher"));
    FeedbackSnapshot feedback;
    feedback.body_state_pos["Larm1_Joint"] = 0.0;
    auto plan = makePlan(false);
    plan.u_seq(0, 0) = 0.1;
    plan.x_seq(0, 0) = 0.5;

    sensor_msgs::msg::JointState first_cmd;
    geometry_msgs::msg::Twist first_vel;
    publisher.applyLimitAndFill(first_cmd, first_vel, plan, 0, feedback, true);
    ASSERT_EQ(first_cmd.velocity.size(), 1u);
    EXPECT_NEAR(first_cmd.velocity[0], 1.15, 1e-12);

    sensor_msgs::msg::JointState second_cmd;
    geometry_msgs::msg::Twist second_vel;
    publisher.applyLimitAndFill(second_cmd, second_vel, plan, 0, feedback, true);
    ASSERT_EQ(second_cmd.velocity.size(), 1u);
    EXPECT_NEAR(second_cmd.velocity[0], 1.1, 1e-12);
}

TEST(WbCommandPublisher, UsesConfiguredGripperLookahead) {
    auto params = makeParams();
    params.wb_gripper_lookahead_steps = 1;
    WbCommandPublisher publisher(
        params, std::make_shared<rclcpp::Clock>(RCL_SYSTEM_TIME),
        rclcpp::get_logger("test_wb_command_publisher"));
    FeedbackSnapshot feedback;
    feedback.body_state_pos["Lgripper_Joint"] = 0.0;
    WbControlPlan plan;
    plan.num_steps = 2;
    plan.active_joints = {"Lgripper_Joint"};
    plan.qp_joint_order = {"Lgripper_Joint"};
    plan.x_seq = Eigen::MatrixXd::Zero(1, 2);
    plan.u_seq = Eigen::MatrixXd::Zero(1, 2);
    plan.x_seq(0, 0) = 0.1;
    plan.x_seq(0, 1) = 0.8;
    plan.u_seq(0, 1) = 0.2;

    sensor_msgs::msg::JointState body_cmd;
    geometry_msgs::msg::Twist cmd_vel;
    publisher.applyLimitAndFill(body_cmd, cmd_vel, plan, 0, feedback, true);

    ASSERT_EQ(body_cmd.position.size(), 1u);
    EXPECT_NEAR(body_cmd.position[0], 0.8, 1e-12);
}

TEST(WbCommandPublisher, RotatesWorldVelocityIntoBaseFrame) {
    const auto params = makeParams();
    WbCommandPublisher publisher(
        params, std::make_shared<rclcpp::Clock>(RCL_SYSTEM_TIME),
        rclcpp::get_logger("test_wb_command_publisher"));
    FeedbackSnapshot feedback;
    feedback.base_yaw = std::acos(-1.0) / 2.0;
    feedback.body_state_pos["Larm1_Joint"] = 0.0;
    auto plan = makePlan(true);

    sensor_msgs::msg::JointState body_cmd;
    geometry_msgs::msg::Twist cmd_vel;
    publisher.applyLimitAndFill(body_cmd, cmd_vel, plan, 0, feedback, false);

    EXPECT_NEAR(cmd_vel.linear.x, 0.0, 1e-12);
    EXPECT_NEAR(cmd_vel.linear.y, -0.2, 1e-12);
}

TEST(WbCommandPublisher, RelativeModeUsesYawRelativeToCapturedOrigin) {
    const auto params = makeParams();
    WbRelativeFrame relative_frame(true);
    MPCState origin;
    origin.theta = std::acos(-1.0) / 2.0;
    ASSERT_TRUE(relative_frame.recordOrigin(origin));
    WbCommandPublisher publisher(
        params, std::make_shared<rclcpp::Clock>(RCL_SYSTEM_TIME),
        rclcpp::get_logger("test_wb_command_publisher"), &relative_frame);
    FeedbackSnapshot feedback;
    feedback.base_yaw = std::acos(-1.0) / 2.0;
    feedback.body_state_pos["Larm1_Joint"] = 0.0;
    auto plan = makePlan(true);

    sensor_msgs::msg::JointState body_cmd;
    geometry_msgs::msg::Twist cmd_vel;
    publisher.applyLimitAndFill(body_cmd, cmd_vel, plan, 0, feedback, false);

    EXPECT_NEAR(cmd_vel.linear.x, 0.2, 1e-12);
    EXPECT_NEAR(cmd_vel.linear.y, 0.0, 1e-12);
}

TEST(WbCommandPublisher, DropsJointWithNonFiniteFeedback) {
    const auto params = makeParams();
    WbCommandPublisher publisher(
        params, std::make_shared<rclcpp::Clock>(RCL_SYSTEM_TIME),
        rclcpp::get_logger("test_wb_command_publisher"));
    FeedbackSnapshot feedback;
    feedback.body_state_pos["Larm1_Joint"] = std::numeric_limits<double>::quiet_NaN();
    feedback.body_state_pos["Larm2_Joint"] = 0.0;
    WbControlPlan plan;
    plan.num_steps = 1;
    plan.active_joints = {"Larm1_Joint", "Larm2_Joint"};
    plan.qp_joint_order = plan.active_joints;
    plan.x_seq = Eigen::MatrixXd::Constant(2, 1, 0.2);
    plan.u_seq = Eigen::MatrixXd::Zero(2, 1);

    sensor_msgs::msg::JointState body_cmd;
    geometry_msgs::msg::Twist cmd_vel;
    publisher.applyLimitAndFill(body_cmd, cmd_vel, plan, 0, feedback, true);

    EXPECT_EQ(body_cmd.name, std::vector<std::string>{"Larm2_Joint"});
}

TEST(WbCommandPublisher, AllowsWaistCommandThatMovesBackTowardLimit) {
    const auto params = makeParams();
    WbCommandPublisher publisher(
        params, std::make_shared<rclcpp::Clock>(RCL_SYSTEM_TIME),
        rclcpp::get_logger("test_wb_command_publisher"));
    FeedbackSnapshot feedback;
    feedback.body_state_pos["Waist1_Joint"] = 2.2;
    WbControlPlan plan;
    plan.num_steps = 1;
    plan.active_joints = {"Waist1_Joint"};
    plan.qp_joint_order = plan.active_joints;
    plan.x_seq = Eigen::MatrixXd::Constant(1, 1, 1.9);
    plan.u_seq = Eigen::MatrixXd::Constant(1, 1, -0.5);

    sensor_msgs::msg::JointState body_cmd;
    geometry_msgs::msg::Twist cmd_vel;
    publisher.applyLimitAndFill(body_cmd, cmd_vel, plan, 0, feedback, true);

    ASSERT_EQ(body_cmd.velocity.size(), 1u);
    EXPECT_NEAR(body_cmd.velocity[0], -0.5, 1e-12);
}

TEST(WbCommandPublisher, RejectsPlanWithMismatchedDimensions) {
    const auto params = makeParams();
    WbCommandPublisher publisher(
        params, std::make_shared<rclcpp::Clock>(RCL_SYSTEM_TIME),
        rclcpp::get_logger("test_wb_command_publisher"));
    WbControlPlan plan = makePlan(false);
    plan.num_steps = 2;
    FeedbackSnapshot feedback;
    sensor_msgs::msg::JointState body_cmd;
    geometry_msgs::msg::Twist cmd_vel;

    publisher.applyLimitAndFill(body_cmd, cmd_vel, plan, 0, feedback, false);

    EXPECT_TRUE(body_cmd.name.empty());
}

}  // namespace
