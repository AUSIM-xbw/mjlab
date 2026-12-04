#include "viservo_chain.h"
#include "morphi_msgs/msg/fsm_state.hpp"
#include <gtest/gtest.h>
#include <limits>

TEST(ModelIkViservo, RequiresDedicatedOwnershipAndPreservesPartialTargets) {
    using Fsm = morphi_msgs::msg::FsmState;
    auto clock = std::make_shared<rclcpp::Clock>(RCL_SYSTEM_TIME);
    WorkChainStateMachine state_machine;
    ViservoParams params;
    for (const auto& name : {"Waist1_Joint", "Waist2_Joint", "Waist3_Joint",
                            "Larm1_Joint", "Rarm1_Joint", "Lgripper_Joint", "Rgripper_Joint"}) {
        params.body_joint_limit_map[name] = JointLimitConfig{-2.0, 2.0, 1.0, 2.0};
    }
    for (auto& limit : params.steer_limits) limit = {-3.14, 3.14};
    VIservo_chain* ptr = nullptr;
    VIservo_chain chain(params, {}, clock, rclcpp::get_logger("model_ik_test"),
                        state_machine, [&]() { ptr->clearPlan(); });
    ptr = &chain;
    std::unordered_map<std::string, double> measured = {
        {"Waist1_Joint", 0.16}, {"Waist2_Joint", -0.31415927}, {"Waist3_Joint", 0.0},
        {"Larm1_Joint", 0.0}, {"Rarm1_Joint", 0.0},
        {"Lgripper_Joint", 0.5}, {"Rgripper_Joint", 0.5}};
    ViservoInput input;
    input.has_body_state = true;
    input.body_state_pos_map = &measured;
    input.fsm_state_code = Fsm::STATE_MODEL;
    chain.activateIfReady(input);
    EXPECT_EQ(state_machine.snapshot().chain, WorkChainState::IDLE);
    EXPECT_FALSE(VIservo_chain::isAcceptableFsmState(Fsm::STATE_MODEL));
    input.model_ik_selected = true;
    chain.activateIfReady(input);  // No message, no takeover of joint control.
    EXPECT_EQ(state_machine.snapshot().chain, WorkChainState::IDLE);

    trajectory_msgs::msg::JointTrajectory raw, validated;
    raw.joint_names = {"Waist1_Joint", "Waist2_Joint", "Waist3_Joint",
                       "Larm1_Joint", "Rarm1_Joint", "Lgripper_Joint", "Rgripper_Joint"};
    raw.points.resize(1);
    raw.points[0].positions = {NAN, NAN, NAN,
                              std::numeric_limits<double>::quiet_NaN(), 0.1, 0.8, 0.7};
    ASSERT_TRUE(chain.validateIkJointTrajectory(raw, validated));
    EXPECT_EQ(validated.joint_names.size(), 3U);
    chain.ingestIkJointPosition(validated);
    chain.activateIfReady(input);
    EXPECT_EQ(state_machine.snapshot().chain, WorkChainState::VISERVO_ACTIVE);
    chain.tick(input);
    FeedbackSnapshot feedback;
    feedback.has_body_state = true;
    feedback.body_state_pos = measured;
    sensor_msgs::msg::JointState command;
    geometry_msgs::msg::Twist velocity;
    chain.readControlInto(command, velocity, feedback);
    auto position = [&](const std::string& name) {
        const auto it = std::find(command.name.begin(), command.name.end(), name);
        EXPECT_NE(it, command.name.end());
        return it == command.name.end() ? NAN : command.position[std::distance(command.name.begin(), it)];
    };
    EXPECT_EQ(std::find(command.name.begin(), command.name.end(), "Waist1_Joint"), command.name.end());
    EXPECT_EQ(std::find(command.name.begin(), command.name.end(), "Waist2_Joint"), command.name.end());
    EXPECT_DOUBLE_EQ(position("Rarm1_Joint"), 0.1);
    EXPECT_DOUBLE_EQ(position("Lgripper_Joint"), 0.8);
    EXPECT_EQ(std::find(command.name.begin(), command.name.end(), "Larm1_Joint"), command.name.end());
    EXPECT_DOUBLE_EQ(velocity.linear.x, 0.0);

    input.fsm_state_code = Fsm::STATE_NO_CONTROL;
    input.model_ik_selected = false;
    chain.tick(input);
    EXPECT_EQ(state_machine.snapshot().chain, WorkChainState::IDLE);
    EXPECT_EQ(state_machine.snapshot().hold, UpperHoldState::HOLD_ON);
    input.fsm_state_code = Fsm::STATE_MODEL;
    input.model_ik_selected = true;
    chain.activateIfReady(input);
    EXPECT_EQ(state_machine.snapshot().chain, WorkChainState::IDLE);  // Old target was cleared.
}
