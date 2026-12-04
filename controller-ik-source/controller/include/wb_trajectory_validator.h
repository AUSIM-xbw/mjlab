#ifndef MPC_CONTROLLER_WB_TRAJECTORY_VALIDATOR_H_
#define MPC_CONTROLLER_WB_TRAJECTORY_VALIDATOR_H_

#include <memory>

#include <rclcpp/rclcpp.hpp>
#include <geometry_msgs/msg/twist.hpp>
#include <nav_msgs/msg/path.hpp>
#include <trajectory_msgs/msg/joint_trajectory.hpp>

#include "wb_chain.h"
#include "wb_relative_frame.h"

// Result of validating and normalizing one incoming WB trajectory.  The
// validator builds the diagnostic base path but deliberately does not publish
// it; WbChain keeps the existing publish/ingest side-effect order.
struct WbTrajectoryValidationResult {
    WbRuntimeData runtime;
    double start_sec = -1.0;
    double now_sec = 0.0;
    bool path_has_base = false;
    nav_msgs::msg::Path whole_body_base_path;
};

// Solve-thread-only, configuration-backed trajectory boundary.  It owns no
// lifecycle state and never touches the controller state machine or ROS pubs.
class WbTrajectoryValidator {
public:
    WbTrajectoryValidator(const WbParams& params,
                          rclcpp::Clock::SharedPtr clock,
                          rclcpp::Logger logger,
                          const WbRelativeFrame* relative_frame = nullptr,
                          bool new_jerk_time_semantics = false);

    // Clamp the complete input before any ownership split or batch decoding.
    // Only finite body positions change; timestamps, NaN and metadata survive.
    bool clampInputPositions(trajectory_msgs::msg::JointTrajectory& trajectory);

    // Preserve the legacy callback preprocessing order.  This intentionally
    // mutates the callback-owned message just as WbChain::validateTraj did.
    void preprocess(const trajectory_msgs::msg::JointTrajectory::SharedPtr& msg,
                    std::shared_ptr<geometry_msgs::msg::Twist>& rm_ctrl_cmd_vel);

    // Validate dimensions, normalize canonical joint order, clamp limits and
    // construct runtime data plus the whole-body base path.
    bool normalize(const trajectory_msgs::msg::JointTrajectory::SharedPtr& msg,
                   const std::shared_ptr<geometry_msgs::msg::Twist>& rm_ctrl_cmd_vel,
                   WbTrajectoryValidationResult& result);

    // Validate one-point IK override without changing the input message.
    bool validateIk(const trajectory_msgs::msg::JointTrajectory& input,
                    trajectory_msgs::msg::JointTrajectory& output);

private:
    const WbParams& params_;
    rclcpp::Clock::SharedPtr clock_;
    rclcpp::Logger logger_;
    const WbRelativeFrame* relative_frame_ = nullptr;
    const bool new_jerk_time_semantics_ = false;
};

#endif
