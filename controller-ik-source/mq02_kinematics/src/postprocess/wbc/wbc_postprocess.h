#pragma once
#include "solver/jacobian_wbc/jacobian_wbc_solver.h"
#include "common/config/wbc_input_config.h"
#include <rclcpp/duration.hpp>
#include <trajectory_msgs/msg/joint_trajectory.hpp>
namespace embodied_robot_deploy {
rclcpp::Duration AbsolutePointTime(int64_t base_nanoseconds, double offset_sec);
int64_t PointTimeNanoseconds(const builtin_interfaces::msg::Duration&);
int64_t StampNanoseconds(const builtin_interfaces::msg::Time&);
extern const std::vector<std::string> kMpcJointNames;
extern const std::vector<std::string> kMpcJointNamesRmCtrn;
struct WbcOutputOptions {
    std::string map_frame_id{};
    std::vector<std::string> joint_names{};
    std::string left_end_effector_link{};
    std::string right_end_effector_link{};
    double base_link_to_vehicle_x{};
    double cmd_vel_deadzone{};
    double exec_step_s{};
    bool publish_velocity{};
    bool use_rm_ctrn_base_joints{};
    bool enable_trajectory_smoothing{};
    int smoothing_max_iterations{};
    std::array<double, 22> acceleration_limits{};
};
struct WbcOutputPlan {
    trajectory_msgs::msg::JointTrajectory command;
    std::optional<trajectory_msgs::msg::JointTrajectory> diagnostic;
};
class WbcPostprocess {
public:
    explicit WbcPostprocess(WbcOutputOptions options) : options_(std::move(options)) {}
    WbcOutputPlan prepare(const ik::JacobianOutput& output, const InputSourceConfig& source,
        const embodied_robot_model::RobotState& measured,
        const std::vector<embodied_robot_model::EndEffectorPose>& targets,
        const Eigen::Vector2d& gripper, const builtin_interfaces::msg::Time& stamp) const;
    std::optional<trajectory_msgs::msg::JointTrajectory> hold(
        const embodied_robot_model::RobotState& state, const Eigen::Vector2d& gripper,
        const builtin_interfaces::msg::Time& stamp) const;
private:
    void SmoothTrajectoryAcceleration(trajectory_msgs::msg::JointTrajectory& traj) const;
    void UpdateTimeFromStart(trajectory_msgs::msg::JointTrajectory& traj, int64_t first_point_nanoseconds) const;
    const WbcOutputOptions options_;
};
}
