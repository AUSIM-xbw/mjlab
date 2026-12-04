#include "transport/ros/analytic_ros.h"
#include "log_manager.h"
void MQ02_Ros::configureHeadCompensation(
    bool enabled, const HeadCompensationConfig& config)
{
    configureHeadControl(enabled, false, config, HeadFollowHandConfig{});
}

void MQ02_Ros::configureHeadControl(bool compensate, bool follow,
    const HeadControlConfig& config, const HeadFollowHandConfig& follow_config,
    double resync_timeout_sec, bool targets_in_arm_base_link)
{
    std::lock_guard<std::mutex> lock(head_control_mutex_);
    postprocess_.configure(compensate, follow, config, follow_config,
        resync_timeout_sec, targets_in_arm_base_link);
}

HeadFollowTarget MQ02_Ros::headFollowTarget(const TargetPoseSnapshot& snapshot,
    const std::array<Eigen::Vector3f, 2>* body_hand_positions) const
{
    HeadFollowTarget target;
    target.received_at = snapshot.received_at;
    target.resync_required = snapshot.resync_required;
    for (std::size_t side = 0; side < target.valid.size(); ++side) {
        if (!snapshot.arm_pose_valid[side] || !snapshot.raw_hand_positions[side].allFinite() ||
            !snapshot.target_poses[side].allFinite()) continue;
        // Body-frame input needs no geometry. Arm-base input requires the value
        // returned by this frame's Solver::step; never consult live feedback.
        if (postprocess_.armBaseTargets() && body_hand_positions == nullptr) continue;
        const auto& position = body_hand_positions ? (*body_hand_positions)[side]
                                                  : snapshot.raw_hand_positions[side];
        target.y[side] = position.y();
        target.valid[side] = position.allFinite();
    }
    return target;
}

void MQ02_Ros::publish_joint_cmd(float waist_height,
                                 float waist_pitch,
                                 float waist_yaw,
                                 const Eigen::VectorXf& left_joint_cmd,
                                 const Eigen::VectorXf& right_joint_cmd,
                                 float left_gripper_cmd, float right_gripper_cmd,
                                 bool enable_left, bool enable_right, bool from_model,
                                 const std::optional<builtin_interfaces::msg::Time>& source_stamp) {
    publishJointCommand(waist_height, waist_pitch, waist_yaw,
        left_joint_cmd, right_joint_cmd, left_gripper_cmd, right_gripper_cmd,
        enable_left, enable_right, from_model, nullptr, false, source_stamp);
}

bool MQ02_Ros::publishJointCommand(float waist_height, float waist_pitch, float waist_yaw,
    const Eigen::VectorXf& left_joint_cmd, const Eigen::VectorXf& right_joint_cmd,
    float left_gripper_cmd, float right_gripper_cmd,
    bool enable_left, bool enable_right, bool from_model,
    const HeadFollowTarget* head_target, bool gripper_only,
    const std::optional<builtin_interfaces::msg::Time>& source_stamp,
    builtin_interfaces::msg::Time* trajectory_stamp)
{
    if (teacher_mode_ && (!source_stamp || gripper_only || from_model)) return false;

    ik::postprocess::AnalyticCommand input;
    input.waist = {waist_height, waist_pitch, waist_yaw};
    input.left = left_joint_cmd;
    input.right = right_joint_cmd;
    input.gripper = {left_gripper_cmd, right_gripper_cmd};
    input.gripper_enabled = {enable_left, enable_right};
    input.from_model = from_model;
    input.gripper_only = gripper_only;
    input.pose_driven = source_stamp.has_value() && !gripper_only;
    input.head_target = head_target;
    input.stamp = source_stamp ? *source_stamp : static_cast<builtin_interfaces::msg::Time>(now());
    input.now = std::chrono::steady_clock::now();
    std::lock_guard<std::mutex> lock(head_control_mutex_);
    const auto plan = postprocess_.prepare(input);
    if (!plan) return false;
    if (teacher_mode_) {
        ik_joint_trajectory_cmd_publisher_->publish(plan->trajectory);
    } else if (from_model) {
        model_trajectory_publisher_->publish(plan->trajectory);
    } else {
        ik_joint_cmd_publisher_->publish(plan->joints);
        ik_joint_trajectory_cmd_publisher_->publish(plan->trajectory);
    }
    postprocess_.commit(*plan);
    if (trajectory_stamp) *trajectory_stamp = plan->trajectory.header.stamp;
    return true;
}

bool MQ02_Ros::publish_target_joint_cmd(const TargetPoseSnapshot& snapshot,
                                        float waist_height,
                                        float waist_pitch,
                                        float waist_yaw,
                                        const Eigen::VectorXf& left_joint_cmd,
                                        const Eigen::VectorXf& right_joint_cmd,
                                        float left_gripper_cmd,
                                        float right_gripper_cmd,
                                        bool left_ik_success,
                                        bool right_ik_success,
                                        std::array<bool, SIZE_WAIST> force_waist_valid,
                                        std::array<bool, 2> force_arm_valid,
                                        const std::array<Eigen::Vector3f, 2>* body_hand_positions,
                                        builtin_interfaces::msg::Time* trajectory_stamp)
{
    ik::postprocess::AnalyticCommand input;
    input.waist = {waist_height, waist_pitch, waist_yaw};
    input.left = left_joint_cmd;
    input.right = right_joint_cmd;
    input.gripper = {left_gripper_cmd, right_gripper_cmd};
    ik::postprocess::TargetValidity valid{snapshot.waist_orientation_valid,
        snapshot.waist_height_valid, snapshot.arm_pose_valid, {left_ik_success, right_ik_success},
        force_waist_valid, force_arm_valid};
    const auto masked = postprocess_.mask(input, valid);
    if (!masked) return false;
    const auto head_target = headFollowTarget(snapshot, body_hand_positions);
    return publishJointCommand(masked->waist[0], masked->waist[1], masked->waist[2],
        masked->left, masked->right, left_gripper_cmd, right_gripper_cmd,
        true, true, snapshot.from_model, &head_target, false, snapshot.source_stamp,
        trajectory_stamp);
}

void MQ02_Ros::publish_gripper_cmd(float left_gripper_cmd, float right_gripper_cmd,
                                   bool from_model)
{
    const float nan = std::numeric_limits<float>::quiet_NaN();
    publishJointCommand(
        nan,
        nan,
        nan,
        Eigen::VectorXf::Constant(SIZE_LEFT_ARM, nan),
        Eigen::VectorXf::Constant(SIZE_RIGHT_ARM, nan),
        left_gripper_cmd,
        right_gripper_cmd,
        true,
        true,
        from_model,
        nullptr,
        true);
}

void MQ02_Ros::publish_ik_result(bool left_success, bool right_success, bool from_model)
{
    std_msgs::msg::Int32MultiArray msg;
    msg.data = {
        left_success ? 1 : 0,
        right_success ? 1 : 0
    };
    (from_model ? model_result_publisher_ : ik_result_publisher_)->publish(msg);
}

void MQ02_Ros::publishTeacherIkResult(const builtin_interfaces::msg::Time& target_stamp,
    const std::array<bool, 2>& arm_success,
    const std::optional<builtin_interfaces::msg::Time>& trajectory_stamp,
    const std::string& reason)
{
    analytic_ik_service::msg::TeacherIkResult message;
    message.header.stamp = target_stamp;
    message.success = trajectory_stamp.has_value();
    message.left_success = arm_success[0];
    message.right_success = arm_success[1];
    message.reason = reason;
    if (trajectory_stamp) message.trajectory_stamp = *trajectory_stamp;
    teacher_result_pub_->publish(message);
}
