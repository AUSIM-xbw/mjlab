#include <atomic>
#include <memory>
#include <vector>

#include <gtest/gtest.h>
#include <rclcpp/rclcpp.hpp>

#include "wb_chain.h"
#include "wb_trajectory_manager.h"

namespace {

class WbTrajectoryManagerTest : public ::testing::Test {
protected:
    void SetUp() override {
        params_.wb_dt = 0.1;
        params_.wb_T = 3;
        clock_ = std::make_shared<rclcpp::Clock>(RCL_SYSTEM_TIME);
    }

    std::unique_ptr<WbTrajectoryManager> makeManager() {
        return std::make_unique<WbTrajectoryManager>(
            params_, clock_, rclcpp::get_logger("test_wb_trajectory_manager"),
            state_machine_, deadzone_scale_x10_);
    }

    WbRuntimeData makeRuntime(bool with_base) const {
        WbRuntimeData runtime;
        runtime.traj.joint_names = with_base
            ? std::vector<std::string>{
                "base_x_joint", "base_y_joint", "base_yaw_joint", "Larm1_Joint"}
            : std::vector<std::string>{"Larm1_Joint"};
        for (size_t i = 0; i < runtime.traj.joint_names.size(); ++i) {
            runtime.joint_name_to_index[runtime.traj.joint_names[i]] = i;
        }
        runtime.body_joint_names = {"Larm1_Joint"};
        for (int k = 0; k < 3; ++k) {
            trajectory_msgs::msg::JointTrajectoryPoint point;
            point.positions.assign(runtime.traj.joint_names.size(), 0.1 * k);
            point.velocities.assign(runtime.traj.joint_names.size(), 0.2);
            if (with_base) {
                point.positions[0] = 1.0 + k;
                point.positions[1] = 2.0 + k;
                point.positions[2] = 3.0 + k;
            }
            runtime.traj.points.push_back(point);
        }
        return runtime;
    }

    WbParams params_;
    rclcpp::Clock::SharedPtr clock_;
    WorkChainStateMachine state_machine_;
    std::atomic<int> deadzone_scale_x10_{25};
};

TEST_F(WbTrajectoryManagerTest, TimeGatesPendingTrajectory) {
    auto manager = makeManager();
    const double start = clock_->now().seconds() + 1.0;
    manager->ingestPending(makeRuntime(false), start);

    EXPECT_TRUE(manager->pendingValid());
    EXPECT_DOUBLE_EQ(manager->pendingStartTimeSec(), start);
    EXPECT_FALSE(manager->pendingReady(start - 0.01));
    bool finish_sign_published = true;
    EXPECT_EQ(manager->activateIfReady(
                  start - 0.01, false, true, finish_sign_published),
              ActivateResult::NOT_READY);
    EXPECT_TRUE(finish_sign_published);
}

TEST_F(WbTrajectoryManagerTest, DropsBaseTrajectoryWhenOdometryIsMissing) {
    auto manager = makeManager();
    const double start = clock_->now().seconds();
    manager->ingestPending(makeRuntime(true), start);

    bool finish_sign_published = true;
    EXPECT_EQ(manager->activateIfReady(
                  start, false, true, finish_sign_published),
              ActivateResult::FAILED);
    EXPECT_TRUE(finish_sign_published);
    EXPECT_FALSE(manager->pendingValid());
    EXPECT_FALSE(manager->running().valid);
    EXPECT_EQ(state_machine_.snapshot().chain, WorkChainState::IDLE);
}

TEST_F(WbTrajectoryManagerTest, ActivatesArmOnlyTrajectoryAndResetsLifecycle) {
    auto manager = makeManager();
    manager->setHolding(makeRuntime(false), 1.0);
    const double start = clock_->now().seconds();
    manager->ingestPending(makeRuntime(false), start);

    bool finish_sign_published = true;
    ASSERT_EQ(manager->activateIfReady(
                  start, false, true, finish_sign_published),
              ActivateResult::ACTIVATED);
    EXPECT_FALSE(finish_sign_published);
    EXPECT_TRUE(manager->running().valid);
    EXPECT_FALSE(manager->pendingValid());
    EXPECT_FALSE(manager->holding().valid);
    EXPECT_EQ(state_machine_.snapshot().chain, WorkChainState::WB_ACTIVE);
    EXPECT_EQ(state_machine_.snapshot().hold, UpperHoldState::HOLD_OFF);
    EXPECT_EQ(deadzone_scale_x10_.load(), 10);
}

TEST_F(WbTrajectoryManagerTest, CarriesBaseGoalIntoRunningTrajectory) {
    auto manager = makeManager();
    const double start = clock_->now().seconds();
    manager->ingestPending(makeRuntime(true), start);

    bool finish_sign_published = true;
    ASSERT_EQ(manager->activateIfReady(
                  start, true, true, finish_sign_published),
              ActivateResult::ACTIVATED);
    ASSERT_TRUE(manager->running().has_goal);
    EXPECT_DOUBLE_EQ(manager->running().goal_x, 3.0);
    EXPECT_DOUBLE_EQ(manager->running().goal_y, 4.0);
    EXPECT_DOUBLE_EQ(manager->running().goal_yaw, 5.0);
}

TEST_F(WbTrajectoryManagerTest, KeepsPendingOnStateMismatch) {
    auto manager = makeManager();
    state_machine_.withLock([](auto& state) {
        state.activateDdr();
    });
    const double start = clock_->now().seconds();
    manager->ingestPending(makeRuntime(false), start);

    bool finish_sign_published = true;
    EXPECT_EQ(manager->activateIfReady(
                  start, false, true, finish_sign_published),
              ActivateResult::FAILED);
    EXPECT_TRUE(finish_sign_published);
    EXPECT_TRUE(manager->pendingValid());
    EXPECT_FALSE(manager->running().valid);
}

TEST_F(WbTrajectoryManagerTest, AppliesIkOverrideOnceToRunningBodyJoints) {
    auto manager = makeManager();
    const double start = clock_->now().seconds();
    manager->ingestPending(makeRuntime(false), start);
    bool finish_sign_published = true;
    ASSERT_EQ(manager->activateIfReady(
                  start, false, true, finish_sign_published),
              ActivateResult::ACTIVATED);

    auto ik = std::make_shared<trajectory_msgs::msg::JointTrajectory>();
    ik->joint_names = {"Larm1_Joint"};
    trajectory_msgs::msg::JointTrajectoryPoint point;
    point.positions = {0.8};
    point.velocities = {0.0};
    ik->points.push_back(point);
    manager->ingestIkOverride(ik);
    manager->activateIkOverride();
    manager->applyActiveIkOverride();

    for (const auto& output : manager->running().traj.traj.points) {
        ASSERT_EQ(output.positions.size(), 1u);
        ASSERT_EQ(output.velocities.size(), 1u);
        EXPECT_DOUBLE_EQ(output.positions.front(), 0.8);
        EXPECT_DOUBLE_EQ(output.velocities.front(), 0.0);
    }

    manager->running().traj.traj.points.front().positions.front() = 0.4;
    manager->applyActiveIkOverride();
    EXPECT_DOUBLE_EQ(
        manager->running().traj.traj.points.front().positions.front(), 0.4);
}

}  // namespace
