#pragma once

#include <gtest/gtest.h>
#include <algorithm>
#include <chrono>
#include <deque>
#include <limits>
#include <thread>
#include <unordered_set>
#include <rclcpp/rclcpp.hpp>
#include <rcl/time.h>
#include "force_control/shared_trajectory.hpp"
#include <tf2/utils.h>
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>
#include "four_wis_kinematics.h"
#include "pure_rotation_steer_policy.h"
#include "ddr_chain.h"
#include "wb_chain.h"
#include "viservo_chain.h"
#include "controller_command_pipeline.h"
#include "controller_coordinator.h"
#include "controller_inbox.h"
#include "work_chain_state_machine.h"
#include "controller_parameter_loader.h"
#include "chassis_parameter_loader.h"
#include "wb_relative_frame.h"
#include "force_control/forcectrl_processor.hpp"

// Native callback contracts need access without widening the production API.
#define private public
#include "wheel_odom.h"
#include "mpc.h"
#undef private

namespace runtime_contract {
constexpr double kTolerance = 1e-9;
constexpr double kArmTarget = 0.2;
constexpr double kArmSpeed = 0.3;
constexpr int64_t kRosEpochNs = 1792800000000000000LL;
constexpr int64_t kInputStepNs = 20000000LL;

class MpcRuntimeContract : public testing::Test {
 protected:
  void SetUp() override {
    const char* arguments[] = {"runtime_contract", "--ros-args", "--params-file",
                              MPC_RUNTIME_PROFILE, "-p", "use_sim_time:=true", "-p",
                              "urdf_path:=" MPC_RUNTIME_URDF};
    rclcpp::init(static_cast<int>(std::size(arguments)), arguments);
    controller_ = std::make_unique<MpcController>();
    // Direct callback assertions run only after every runtime writer has exited.
    controller_->running_.store(false);
    controller_->solve_thread_.join();
    controller_->publish_thread_.join();
    controller_->odom_thread_.join();
    ASSERT_EQ(rcl_set_ros_time_override(controller_->get_clock()->get_clock_handle(),
                                        kRosEpochNs), RCL_RET_OK);
  }

  void TearDown() override {
    controller_.reset();
    rclcpp::shutdown();
  }

  void SetState(uint8_t state_code) {
    auto message = std::make_shared<morphi_msgs::msg::FsmState>();
    message->state_code = state_code;
    controller_->FsmStateCallback(message);
  }

  sensor_msgs::msg::JointState FullFeedback(double chassis_speed = 0.0) const {
    sensor_msgs::msg::JointState message;
    for (const auto& joint : kRequiredBodyJoints) message.name.push_back(joint);
    for (const auto& joint : kSteerJointNames) message.name.push_back(joint);
    for (const auto& joint : kHubJointNames) message.name.push_back(joint);
    message.position.resize(message.name.size(), 0.0);
    message.velocity.resize(message.name.size(), 0.0);
    for (size_t index = 0; index < kHubJointNames.size(); ++index) {
      const size_t slot = JointIndex(message, kHubJointNames[index]);
      message.velocity[slot] = chassis_speed *
          controller_->wheel_odom_->hub_velocity_direction_signs_[index] /
          controller_->wheel_odom_->wheel_radius_;
    }
    return message;
  }

  static size_t JointIndex(const sensor_msgs::msg::JointState& message,
                           const std::string& name) {
    const auto found = std::find(message.name.begin(), message.name.end(), name);
    return static_cast<size_t>(std::distance(message.name.begin(), found));
  }

  trajectory_msgs::msg::JointTrajectory ArmTrajectory() const {
    trajectory_msgs::msg::JointTrajectory message;
    message.header.stamp = rclcpp::Time(kRosEpochNs);
    message.joint_names = {"Larm1_Joint", kGripperJointNames[0]};
    trajectory_msgs::msg::JointTrajectoryPoint point;
    point.positions = {kArmTarget, 0.5};
    point.velocities = {kArmSpeed, 2.0};
    point.effort = {0.0, 0.8};
    message.points.push_back(point);
    return message;
  }

  void SupplyOdomAndBody(double chassis_speed = 0.0) {
    auto odom = std::make_shared<nav_msgs::msg::Odometry>();
    odom->pose.pose.orientation.w = 1.0;
    controller_->OdomCallback(odom);
    controller_->BodyStateCallback(
        std::make_shared<sensor_msgs::msg::JointState>(FullFeedback(chassis_speed)));
  }

  std::unique_ptr<MpcController> controller_;
};
}  // namespace runtime_contract
