#include "embodied_robot_model/tracking_task.hpp"

#include "embodied_robot_model/utility.hpp"

#include <cmath>

namespace embodied_robot_model {

namespace {

Eigen::Vector3d RotationError(
    const Eigen::Matrix3d& target_rotation,
    const Eigen::Matrix3d& current_rotation)
{
    const Eigen::Matrix3d delta_rotation = target_rotation * current_rotation.transpose();
    const Eigen::AngleAxisd angle_axis(delta_rotation);
    if (std::abs(angle_axis.angle()) < 1.0e-12) {
        return Eigen::Vector3d::Zero();
    }
    return angle_axis.axis() * angle_axis.angle();
}

// Feedforward lookup, matched by link name so a partially populated velocity list
// stays usable. Returns nullptr when the target has no velocity entry.
const EndEffectorVelocity* FindTargetVelocity(
    const std::vector<EndEffectorVelocity>& target_velocities,
    const std::string& link_name)
{
    for (const EndEffectorVelocity& velocity : target_velocities) {
        if (velocity.link_name == link_name) {
            return &velocity;
        }
    }
    return nullptr;
}

}  // namespace

TrackingTask::TrackingTask(const RobotModel& robot_model)
    : robot_model_(robot_model)
{
}

TaskProperty TrackingTask::Track(
    const RobotState& current_state,
    const std::vector<EndEffectorPose>& target_poses,
    const WholeBodyIKOptions& options,
    const std::vector<EndEffectorVelocity>& target_velocities) const
{
    return Track(
        robot_model_.ComputeKinematics(current_state), target_poses, options,
        target_velocities);
}

TaskProperty TrackingTask::Track(
    const RobotKinematicsSnapshot& kinematics,
    const std::vector<EndEffectorPose>& target_poses,
    const WholeBodyIKOptions& options,
    const std::vector<EndEffectorVelocity>& target_velocities) const
{
    TaskProperty task;
    if (target_poses.empty()) {
        task.qvel = Eigen::VectorXd();
        task.jacobian = Eigen::MatrixXd(0, 0);
        return task;
    }

    const Eigen::Index target_rows = 6 * static_cast<Eigen::Index>(target_poses.size());
    const Eigen::Index full_velocity_size =
        6 + static_cast<Eigen::Index>(robot_model_.GetActiveJointNames().size());
    Eigen::VectorXd error = Eigen::VectorXd::Zero(target_rows);
    Eigen::MatrixXd full_jacobian = Eigen::MatrixXd::Zero(target_rows, full_velocity_size);

    // Feedforward: shift each pose error by lead_time * target_velocity, so the
    // pseudo-inverse aims at the target's lead_time-seconds-ahead pose. In the
    // deploy node's frozen-target rollout this moves the convergence point past the
    // target by exactly the distance it travels in lead_time, which is what cancels
    // the standing lag of the proportional term. Applied in world frame, matching
    // the world-frame errors below; the units stay metres/radians, so every
    // downstream gain (tracking_weight, velocity_gain, the scales, the command
    // limits) keeps its calibration.
    const double lead_time = options.feedforward_lead_time_s;

    for (Eigen::Index i = 0; i < static_cast<Eigen::Index>(target_poses.size()); ++i) {
        const EndEffectorPose& target = target_poses[static_cast<std::size_t>(i)];
        const Eigen::Isometry3d current_pose =
            kinematics.GetLinkPoseInWorld(target.link_name);
        const Eigen::Index row = 6 * i;

        Eigen::Vector3d position_error = target.position - current_pose.translation();
        Eigen::Vector3d rotation_error =
            RotationError(target.orientation, current_pose.linear());
        if (lead_time != 0.0) {
            const EndEffectorVelocity* velocity =
                FindTargetVelocity(target_velocities, target.link_name);
            if (velocity != nullptr) {
                position_error += lead_time * velocity->linear;
                rotation_error += lead_time * velocity->angular;
            }
        }
        error.segment<3>(row) = position_error;
        error.segment<3>(row + 3) = rotation_error;
        full_jacobian.block(row, 0, 6, full_velocity_size) =
            kinematics.GetLinkJacobian(target.link_name);
    }

    task.jacobian = options.enable_chassis
        ? full_jacobian
        : full_jacobian.rightCols(full_velocity_size - 6);
    if (options.enable_chassis) {
        ApplyPlanarChassisConstraint(task.jacobian);
    }
    task.qvel = DampedLeastSquaresPseudoInverse(task.jacobian) * error;
    return task;
}

std::vector<EndEffectorPose> TrackingTask::GetEndEffectorPose(
    const RobotState& state) const
{
    const std::vector<LinkModel> links = robot_model_.GetEndEffectorLinks();
    const RobotKinematicsSnapshot kinematics =
        robot_model_.ComputeKinematics(state);
    std::vector<EndEffectorPose> poses;
    poses.reserve(links.size());

    for (const LinkModel& link : links) {
        const Eigen::Isometry3d pose =
            kinematics.GetLinkPoseInWorld(link.link_name);
        EndEffectorPose end_effector_pose;
        end_effector_pose.link_name = link.link_name;
        end_effector_pose.position = pose.translation();
        end_effector_pose.orientation = pose.linear();
        poses.push_back(end_effector_pose);
    }

    return poses;
}

}  // namespace embodied_robot_model
