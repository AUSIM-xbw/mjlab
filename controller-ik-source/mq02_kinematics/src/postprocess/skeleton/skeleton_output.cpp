#include "postprocess/skeleton/skeleton_output.h"
#include <limits>
namespace analytic_ik_service {
namespace {
void appendTargetPose(trajectory_msgs::msg::JointTrajectory& message, const std::string& side,
                      const Eigen::Matrix4d& world_T_link8, bool enabled)
{
    for (const auto* component : kTargetComponents) {
        message.joint_names.push_back(side + "_target_" + component);
    }
    auto& positions = message.points.front().positions;
    if (!enabled) {
        positions.insert(positions.end(), 7, std::numeric_limits<double>::quiet_NaN());
        return;
    }
    // Same-frame world arm08 target, before analytic EE conversion or IK clipping.
    Eigen::Quaterniond rotation(world_T_link8.topLeftCorner<3, 3>());
    rotation.normalize();
    if (rotation.w() < 0.0) rotation.coeffs() *= -1.0;
    positions.insert(positions.end(), {
        world_T_link8(0, 3), world_T_link8(1, 3), world_T_link8(2, 3),
        rotation.w(), rotation.x(), rotation.y(), rotation.z()});
}

}
trajectory_msgs::msg::JointTrajectory makeRetargetMessage(
    const std_msgs::msg::Header& source_header, const RetargetSolution& solution,
    const human2robot::RobotConstraints& targets, const Eigen::Vector2f& gripper_positions,
    const RetargetRuntimeConfig& config)
{
    if (!solution.valid) {
        throw std::invalid_argument("cannot publish an invalid retarget solution");
    }
    trajectory_msgs::msg::JointTrajectory message;
    message.header = source_header;
    message.header.frame_id = config.output_frame;
    message.joint_names = config.joint_names;
    message.points.emplace_back();
    auto& point = message.points.front();
    // This is the current retarget frame, not a future interpolated waypoint.
    // time_from_start stays zero; velocities/accelerations/effort stay empty.
    const auto& body = solution.body;
    point.positions = {body.chassisX, body.chassisY, body.chassisYaw,
        body.waistHeight * config.waist_direction[0],
        body.waistPitch * config.waist_direction[1],
        body.waistYaw * config.waist_direction[2]};
    for (int i = 0; i < 7; ++i) {
        point.positions.push_back(body.enabled.left ? solution.left[i] : std::numeric_limits<double>::quiet_NaN());
    }
    for (int i = 0; i < 7; ++i) {
        point.positions.push_back(body.enabled.right ? solution.right[i] : std::numeric_limits<double>::quiet_NaN());
    }
    // 夹爪与原 /ik_joint_cmd 同口径：原值透传，不乘任何方向/符号，也不被手臂
    // 使能位抑制——松开控制器不等于要把夹爪置为无效。
    point.positions.push_back(gripper_positions(0));
    point.positions.push_back(gripper_positions(1));
    appendTargetPose(message, "left", targets.leftEE, body.enabled.left);
    appendTargetPose(message, "right", targets.rightEE, body.enabled.right);
    // Joint values use model/FK conventions: no hardware waist_joint_output_sign.
    return message;
}

trajectory_msgs::msg::JointTrajectory makeRetargetGripperMessage(
    const std_msgs::msg::Header& source_header, const RetargetRuntimeConfig& config,
    const Eigen::Vector2f& gripper_positions)
{
    trajectory_msgs::msg::JointTrajectory message;
    message.header = source_header;
    message.header.frame_id = config.output_frame;
    message.joint_names = config.joint_names;
    message.points.emplace_back();
    // 20 个关节位全 NaN（含底盘/腰部/双臂），只有夹爪两项有效。
    message.points.front().positions.assign(20, std::numeric_limits<double>::quiet_NaN());
    message.points.front().positions.push_back(gripper_positions(0));
    message.points.front().positions.push_back(gripper_positions(1));
    // enabled=false 分支只写 NaN、不读矩阵，复用即可，无需另写填充 helper。
    appendTargetPose(message, "left", Eigen::Matrix4d::Identity(), false);
    appendTargetPose(message, "right", Eigen::Matrix4d::Identity(), false);
    return message;
}

}
