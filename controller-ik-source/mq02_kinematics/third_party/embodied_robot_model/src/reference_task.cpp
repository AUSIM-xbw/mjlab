#include "embodied_robot_model/reference_task.hpp"

#include <cmath>
#include <stdexcept>

namespace embodied_robot_model {

namespace {

constexpr Eigen::Index kChassisVelocitySize = 6;
constexpr Eigen::Index kBaseXVelocityIndex = 0;
constexpr Eigen::Index kBaseYVelocityIndex = 1;
constexpr Eigen::Index kBaseYawVelocityIndex = 5;

double NormalizeAngle(double angle) {
    while (angle > M_PI) angle -= 2.0 * M_PI;
    while (angle < -M_PI) angle += 2.0 * M_PI;
    return angle;
}

void ValidateStateDimensions(
    const RobotState& current_state,
    const RobotState& reference_state)
{
    if (current_state.qpos.size() != reference_state.qpos.size()) {
        throw std::invalid_argument("ReferenceTask qpos dimension mismatch");
    }
    if (current_state.qvel.size() != 0 && reference_state.qvel.size() != 0 &&
        current_state.qvel.size() != reference_state.qvel.size()) {
        throw std::invalid_argument("ReferenceTask qvel dimension mismatch");
    }
}

bool IsJointEnabled(
    const WholeBodyIKOptions& options,
    const Eigen::Index joint_index,
    const Eigen::Index joint_count)
{
    if (options.enable_waist_list.empty()) {
        return true;
    }
    if (static_cast<Eigen::Index>(options.enable_waist_list.size()) != joint_count) {
        throw std::invalid_argument("ReferenceTask enable_waist_list dimension mismatch");
    }
    return options.enable_waist_list[static_cast<std::size_t>(joint_index)];
}

}  // namespace

TaskProperty ReferenceTask::Compute(
    const RobotState& current_state,
    const RobotState& reference_state,
    const WholeBodyIKOptions& options) const
{
    ValidateStateDimensions(current_state, reference_state);

    const Eigen::Index joint_count = current_state.qpos.size();
    const Eigen::Index column_offset = options.enable_chassis ? kChassisVelocitySize : 0;
    const Eigen::Index velocity_size = column_offset + joint_count;

    TaskProperty task;
    task.qvel = Eigen::VectorXd::Zero(velocity_size);

    std::vector<Eigen::Index> enabled_joint_indices;
    enabled_joint_indices.reserve(static_cast<std::size_t>(joint_count));
    for (Eigen::Index i = 0; i < joint_count; ++i) {
        if (!IsJointEnabled(options, i, joint_count)) {
            continue;
        }

        task.qvel(column_offset + i) =
            reference_state.qpos(i) - current_state.qpos(i);
        enabled_joint_indices.push_back(i);
    }

    const double current_yaw = std::atan2(
        current_state.base_rot(1, 0), current_state.base_rot(0, 0));

    // The base velocity coordinates are body-frame, while the realtime reference
    // position is map-frame. Rotate the world position error into the current
    // chassis frame before placing it in the base_x/base_y velocity slots.
    const bool enable_chassis_xy =
        options.enable_chassis &&
        options.chassis_xy_follow_reference &&
        options.chassis_reference_position.has_value();
    if (enable_chassis_xy) {
        const Eigen::Vector2d error_map =
            *options.chassis_reference_position - current_state.base_pos.head<2>();
        const Eigen::Vector2d error_body =
            Eigen::Rotation2Dd(current_yaw).inverse() * error_map;
        task.qvel(kBaseXVelocityIndex) = error_body.x();
        task.qvel(kBaseYVelocityIndex) = error_body.y();
    }

    // Chassis yaw can be sourced either from the hand-midpoint heuristic or from
    // the realtime reference topic. Both use the same caller-supplied map yaw.
    const bool enable_chassis_yaw =
        options.enable_chassis &&
        (options.chassis_yaw_follow_hand_midpoint ||
         options.chassis_yaw_follow_reference) &&
        options.chassis_reference_yaw.has_value();
    if (enable_chassis_yaw) {
        task.qvel(kBaseYawVelocityIndex) =
            NormalizeAngle(*options.chassis_reference_yaw - current_yaw);
    }

    const Eigen::Index total_rows =
        (enable_chassis_xy ? 2 : 0) +
        (enable_chassis_yaw ? 1 : 0) +
        static_cast<Eigen::Index>(enabled_joint_indices.size());
    if (total_rows == 0) {
        return TaskProperty{};
    }

    task.jacobian = Eigen::MatrixXd::Zero(total_rows, velocity_size);
    Eigen::Index row = 0;
    if (enable_chassis_xy) {
        task.jacobian(row++, kBaseXVelocityIndex) = 1.0;  // body-frame base_x
        task.jacobian(row++, kBaseYVelocityIndex) = 1.0;  // body-frame base_y
    }
    if (enable_chassis_yaw) {
        task.jacobian(row++, kBaseYawVelocityIndex) = 1.0;  // base_yaw
    }
    for (const Eigen::Index joint_index : enabled_joint_indices) {
        task.jacobian(row++, column_offset + joint_index) = 1.0;
    }

    return task;
}

}  // namespace embodied_robot_model
