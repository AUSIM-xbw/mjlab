#pragma once
#include "common/config/skeleton_runtime_config.h"
#include <trajectory_msgs/msg/joint_trajectory.hpp>
namespace analytic_ik_service {
// One instantaneous point: 22 joint values (20 chassis/waist/arm plus the two
// gripper joints at 20/21) followed by same-frame world arm08 targets as
// x/y/z/qw/qx/qy/qz. The header retains the source frame timestamp.
trajectory_msgs::msg::JointTrajectory makeRetargetMessage(
    const std_msgs::msg::Header& source_header, const RetargetSolution& solution,
    const human2robot::RobotConstraints& targets, const Eigen::Vector2f& gripper_positions,
    const RetargetRuntimeConfig& config);

// Gripper-only frame: identical 36-field layout, all 20 joint values and all 14
// target fields NaN, only the two gripper slots valid. Published on a
// /target_gripper event when no reference frame went out in the same loop, so
// the gripper stays commandable while the skeleton stream is silent. There is
// deliberately no all-NaN release frame: it would be indistinguishable from
// this one on a single topic, so a release is signalled by the update stopping,
// which the downstream times out.
trajectory_msgs::msg::JointTrajectory makeRetargetGripperMessage(
    const std_msgs::msg::Header& source_header, const RetargetRuntimeConfig& config,
    const Eigen::Vector2f& gripper_positions);

}
