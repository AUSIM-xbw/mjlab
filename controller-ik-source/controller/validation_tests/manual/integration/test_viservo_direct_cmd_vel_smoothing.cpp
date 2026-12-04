#include <chrono>
#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>

#include <gtest/gtest.h>
#include <rclcpp/rclcpp.hpp>

#include "morphi_msgs/msg/fsm_state.hpp"
#include "viservo_chain.h"

namespace {

bool hasMovingHub(const sensor_msgs::msg::JointState& command) {
    for (size_t index = 0; index < command.name.size(); ++index) {
        if (command.name[index].find("Hub_Joint") != std::string::npos &&
            index < command.velocity.size() &&
            std::abs(command.velocity[index]) > 0.0) {
            return true;
        }
    }
    return false;
}

double jointValue(
    const sensor_msgs::msg::JointState& command,
    const std::vector<double>& values,
    const std::string& joint_name) {
    const auto it = std::find(command.name.begin(), command.name.end(), joint_name);
    if (it == command.name.end()) throw std::runtime_error("missing joint " + joint_name);
    const auto index = static_cast<size_t>(std::distance(command.name.begin(), it));
    if (index >= values.size()) throw std::runtime_error("missing value for " + joint_name);
    return values[index];
}

geometry_msgs::msg::Twist command(double vx, double vy, double wz) {
    geometry_msgs::msg::Twist result;
    result.linear.x = vx;
    result.linear.y = vy;
    result.angular.z = wz;
    return result;
}

ViservoInput acceptedInput() {
    ViservoInput input;
    input.fsm_state_code = morphi_msgs::msg::FsmState::STATE_TELEOP;
    return input;
}

TEST(ViservoDirectCmdVelSmoothing, DisabledConfigurationIsCompatible) {
    ViservoParams params;
    WorkChainStateMachine state_machine;
    VIservo_chain chain(
        params, {}, std::make_shared<rclcpp::Clock>(RCL_SYSTEM_TIME),
        rclcpp::get_logger("test_viservo_smoothing"), state_machine, [] {});
    const auto input = acceptedInput();
    chain.ingestCmdVel(command(0.4, -0.3, 0.2));
    chain.activateIfReady(input);
    chain.tick(input);

    sensor_msgs::msg::JointState body_cmd;
    geometry_msgs::msg::Twist cmd_vel;
    chain.readControlInto(body_cmd, cmd_vel, FeedbackSnapshot{});

    EXPECT_DOUBLE_EQ(cmd_vel.linear.x, 0.4);
    EXPECT_DOUBLE_EQ(cmd_vel.linear.y, -0.3);
    EXPECT_DOUBLE_EQ(cmd_vel.angular.z, 0.2);
}

TEST(ViservoDirectCmdVelSmoothing, ClearPlanResetsHistoryBeforeReentry) {
    ViservoParams params;
    params.direct_cmd_vel_smoothing.enabled = true;
    params.direct_cmd_vel_smoothing.tau_sec = 0.0;
    params.direct_cmd_vel_smoothing.max_accel_x = 10.0;
    WorkChainStateMachine state_machine;
    VIservo_chain chain(
        params, {}, std::make_shared<rclcpp::Clock>(RCL_SYSTEM_TIME),
        rclcpp::get_logger("test_viservo_smoothing"), state_machine, [] {});
    const auto input = acceptedInput();
    const auto target = command(0.4, 0.0, 0.0);
    chain.ingestCmdVel(target);
    chain.activateIfReady(input);
    chain.tick(input);

    sensor_msgs::msg::JointState body_cmd;
    geometry_msgs::msg::Twist cmd_vel;
    chain.readControlInto(body_cmd, cmd_vel, FeedbackSnapshot{});
    EXPECT_DOUBLE_EQ(cmd_vel.linear.x, 0.0);
    EXPECT_FALSE(hasMovingHub(body_cmd));
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    chain.readControlInto(body_cmd, cmd_vel, FeedbackSnapshot{});
    ASSERT_GT(cmd_vel.linear.x, 0.0);
    EXPECT_TRUE(hasMovingHub(body_cmd));

    chain.clearPlan();
    chain.ingestCmdVel(target);
    chain.activateIfReady(input);
    chain.tick(input);
    chain.readControlInto(body_cmd, cmd_vel, FeedbackSnapshot{});
    EXPECT_DOUBLE_EQ(cmd_vel.linear.x, 0.0);
}

TEST(ViservoDirectCmdVelSmoothing, TimeoutRampsTowardZeroWithoutJump) {
    ViservoParams params;
    params.chassis_cmd_timeout_sec = 0.001;
    params.direct_cmd_vel_smoothing.enabled = true;
    params.direct_cmd_vel_smoothing.tau_sec = 0.0;
    params.direct_cmd_vel_smoothing.dt_cap_sec = 0.05;
    params.direct_cmd_vel_smoothing.max_accel_x = 10.0;
    WorkChainStateMachine state_machine;
    VIservo_chain chain(
        params, {}, std::make_shared<rclcpp::Clock>(RCL_SYSTEM_TIME),
        rclcpp::get_logger("test_viservo_smoothing"), state_machine, [] {});
    const auto input = acceptedInput();
    chain.ingestCmdVel(command(0.4, 0.0, 0.0));
    chain.activateIfReady(input);
    chain.tick(input);

    sensor_msgs::msg::JointState body_cmd;
    geometry_msgs::msg::Twist cmd_vel;
    chain.readControlInto(body_cmd, cmd_vel, FeedbackSnapshot{});
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    chain.readControlInto(body_cmd, cmd_vel, FeedbackSnapshot{});
    const double before_timeout = cmd_vel.linear.x;
    ASSERT_GT(before_timeout, 0.0);

    chain.tick(input);
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
    chain.readControlInto(body_cmd, cmd_vel, FeedbackSnapshot{});
    EXPECT_GE(cmd_vel.linear.x, 0.0);
    EXPECT_LT(cmd_vel.linear.x, before_timeout);
}

TEST(ViservoDirectCmdVelSmoothing, ZeroTakeoverKeepsMeasuredSteerPose) {
    constexpr std::array<const char*, 4> steer_names = {
        "LFSteer_Joint", "RFSteer_Joint", "RRSteer_Joint", "LRSteer_Joint"};
    constexpr std::array<const char*, 4> hub_names = {
        "LFHub_Joint", "RFHub_Joint", "RRHub_Joint", "LRHub_Joint"};

    ViservoParams params;
    for (auto& limit : params.steer_limits) limit = {-2.3, 2.3};
    WorkChainStateMachine state_machine;
    VIservo_chain chain(
        params, {}, std::make_shared<rclcpp::Clock>(RCL_SYSTEM_TIME),
        rclcpp::get_logger("test_viservo_zero_takeover"), state_machine, [] {});
    auto input = acceptedInput();
    FeedbackSnapshot feedback;
    feedback.has_body_state = true;
    for (const char* name : steer_names) feedback.body_state_pos[name] = 0.0;
    input.has_body_state = true;
    input.body_state_pos_map = &feedback.body_state_pos;

    // Leave a lateral-motion target in VISERVO's private steering history.
    chain.ingestCmdVel(command(0.0, 0.2, 0.0));
    chain.activateIfReady(input);
    chain.tick(input);
    sensor_msgs::msg::JointState body_cmd;
    geometry_msgs::msg::Twist cmd_vel;
    chain.readControlInto(body_cmd, cmd_vel, feedback);
    for (const char* name : steer_names) {
        ASSERT_NEAR(std::abs(jointValue(body_cmd, body_cmd.position, name)), M_PI_2, 1e-9);
    }

    // Simulate another owner changing the physical steer pose before a zero
    // command causes VISERVO to take control again.
    chain.clearPlan();
    state_machine.withLock([](auto& state) { state.finishToIdle(true); });
    const std::array<double, 4> measured = {0.20, -0.20, 0.30, -0.30};
    for (size_t i = 0; i < steer_names.size(); ++i) {
        feedback.body_state_pos[steer_names[i]] = measured[i];
    }
    chain.ingestCmdVel(command(0.0, 0.0, 0.0));
    chain.activateIfReady(input);
    chain.tick(input);
    body_cmd = sensor_msgs::msg::JointState();
    chain.readControlInto(body_cmd, cmd_vel, feedback);

    EXPECT_DOUBLE_EQ(cmd_vel.linear.x, 0.0);
    EXPECT_DOUBLE_EQ(cmd_vel.linear.y, 0.0);
    EXPECT_DOUBLE_EQ(cmd_vel.angular.z, 0.0);
    for (size_t i = 0; i < steer_names.size(); ++i) {
        EXPECT_DOUBLE_EQ(jointValue(body_cmd, body_cmd.position, steer_names[i]), measured[i]);
        EXPECT_DOUBLE_EQ(jointValue(body_cmd, body_cmd.velocity, steer_names[i]), 0.0);
        EXPECT_DOUBLE_EQ(jointValue(body_cmd, body_cmd.velocity, hub_names[i]), 0.0);
    }
}

}  // namespace
