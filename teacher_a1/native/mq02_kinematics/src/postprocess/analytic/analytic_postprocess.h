#pragma once
#include "postprocess/analytic/head_control.h"
#include "common/solver_io_description.h"
#include "common/analytic_transport_types.h"
#include "common/robot_model/global_params.h"
#include <Eigen/Dense>
#ifndef FORCE_CONTROL_STANDALONE
#include <sensor_msgs/msg/joint_state.hpp>
#include <trajectory_msgs/msg/joint_trajectory.hpp>
#endif
#include <optional>
namespace ik::transport {
#ifdef FORCE_CONTROL_STANDALONE
using force_control::transport::JointState;
using force_control::transport::JointTrajectory;
#else
using JointState = sensor_msgs::msg::JointState;
using JointTrajectory = trajectory_msgs::msg::JointTrajectory;
#endif
}
namespace ik::postprocess {
struct AnalyticCommand {
    std::array<float, 3> waist{};
    Eigen::VectorXf left;
    Eigen::VectorXf right;
    std::array<float, 2> gripper{};
    std::array<bool, 2> gripper_enabled{true, true};
    bool from_model = false;
    bool gripper_only = false;
    bool pose_driven = false;
    const HeadFollowTarget* head_target = nullptr;
    transport::Time stamp;
    std::chrono::steady_clock::time_point now;
};
struct TargetValidity {
    bool waist_orientation_valid = false;
    bool waist_height_valid = false;
    std::array<bool, 2> arm_pose_valid{};
    std::array<bool, 2> ik_success{};
    std::array<bool, 3> force_waist_valid{};
    std::array<bool, 2> force_arm_valid{};
};
struct AnalyticOutputPlan {
    transport::JointState joints;
    transport::JointTrajectory trajectory;
    HeadController next_head;
    std::size_t source = 0;
    bool commit_head = false;
};
// No ROS node or publisher. The transport serializes prepare/send/commit so a
// failed required publish cannot advance the head's actual-output history.
class AnalyticPostprocess {
public:
    explicit AnalyticPostprocess(const WaistIoDescription& description) : waist_io_(description) {}
    void configure(bool compensate, bool follow, const HeadControlConfig& config,
        const HeadFollowHandConfig& following, double timeout, bool arm_base);
    std::optional<AnalyticOutputPlan> prepare(const AnalyticCommand& input) const;
    std::optional<AnalyticCommand> mask(const AnalyticCommand& input, const TargetValidity& valid) const;
    void commit(const AnalyticOutputPlan& plan);
    void resetTracking();
    bool armBaseTargets() const { return head_targets_in_arm_base_link_; }
private:
    const WaistIoDescription waist_io_;
    std::array<HeadController, 2> head_controllers_;
    bool head_targets_in_arm_base_link_ = false;
};
}
