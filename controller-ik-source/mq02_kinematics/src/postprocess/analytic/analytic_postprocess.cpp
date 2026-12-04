#include "postprocess/analytic/analytic_postprocess.h"
#include "log_manager.h"
namespace ik::postprocess {
void AnalyticPostprocess::configure(bool compensate, bool follow,
    const HeadControlConfig& config, const HeadFollowHandConfig& follow_config,
    double resync_timeout_sec, bool targets_in_arm_base_link)
{
    if (follow && targets_in_arm_base_link &&
        !waist_io_.lift) {
        throw std::invalid_argument("arm-base head targets require the MZ2501 geometry bridge");
    }
    HeadController next;
    next.configure(compensate, follow, config, follow_config, resync_timeout_sec);
    head_controllers_.fill(next);
    head_targets_in_arm_base_link_ = targets_in_arm_base_link;
}

std::optional<AnalyticOutputPlan> AnalyticPostprocess::prepare(const AnalyticCommand& input) const
{
    const auto [waist_height, waist_pitch, waist_yaw] = input.waist;
    const auto& left_joint_cmd = input.left;
    const auto& right_joint_cmd = input.right;
    const auto [left_gripper_cmd, right_gripper_cmd] = input.gripper;
    const auto [enable_left, enable_right] = input.gripper_enabled;
    const bool from_model = input.from_model;
    const bool gripper_only = input.gripper_only;
    const auto* head_target = input.head_target;
    if (left_joint_cmd.size() != SIZE_LEFT_ARM || right_joint_cmd.size() != SIZE_RIGHT_ARM) {
        LOG_ERROR("Invalid arm joint command sizes: left=%ld right=%ld",
                     static_cast<long>(left_joint_cmd.size()),
                     static_cast<long>(right_joint_cmd.size()));
        return std::nullopt;
    }

    if (waist_io_.output_sign.size() < SIZE_WAIST) {
        LOG_ERROR("Invalid waist joint output sign size: %zu",
                     waist_io_.output_sign.size());
        return std::nullopt;
    }

    constexpr std::size_t kPlannerIkJointCount = 19;
    constexpr std::size_t kPlannerLeftArmStart = 3;
    constexpr std::size_t kPlannerRightArmStart = 10;
    constexpr std::size_t kPlannerLeftGripperIndex = 17;
    constexpr std::size_t kPlannerRightGripperIndex = 18;

    transport::JointState msg;
    msg.header.stamp = input.stamp;
    msg.position.resize(kPlannerIkJointCount);
    const double nan = std::numeric_limits<double>::quiet_NaN();
    msg.velocity.assign(kPlannerIkJointCount, nan);
    msg.effort.assign(kPlannerIkJointCount, nan);
    msg.name = {
        "Waist1_Joint", "Waist2_Joint", "Waist3_Joint",
        "Larm1_Joint", "Larm2_Joint", "Larm3_Joint", "Larm4_Joint", "Larm5_Joint",
        "Larm6_Joint", "Larm7_Joint",
        "Rarm1_Joint", "Rarm2_Joint", "Rarm3_Joint", "Rarm4_Joint", "Rarm5_Joint",
        "Rarm6_Joint", "Rarm7_Joint",
        "Lgripper_Joint", "Rgripper_Joint"
    };

    // 接收关节空间值发布（调用方负责乘 direction），并在此处施加发布边界的输出符号修正。
    // waistJointOutputSign 只补偿硬件「指令方向 vs 反馈方向」的不一致，不参与运动学换算；
    // 酒店版 MZ2501 配 [1, 1, -1]（复刻 main 的实机验证行为），物流版缺省 [1, 1, 1]。
    // 本函数是所有发布路径的唯一出口（遥操作、reset 插值、qpos/rosbag 初始化、夹爪单发），
    // 放在这里才能保证每条路径的符号处理一致。NaN 乘任何符号仍是 NaN，掩码语义不受影响。
    msg.position[0] = waist_height * static_cast<float>(waist_io_.output_sign[0]);
    msg.position[1] = waist_pitch  * static_cast<float>(waist_io_.output_sign[1]);
    msg.position[2] = waist_yaw    * static_cast<float>(waist_io_.output_sign[2]);

    for (int i=0; i<SIZE_LEFT_ARM; i++) {
        msg.position[kPlannerLeftArmStart + i] = left_joint_cmd(i);
    }

    for (int i=0; i<SIZE_RIGHT_ARM; i++) {
        msg.position[kPlannerRightArmStart + i] = right_joint_cmd(i);
    }

    msg.position[kPlannerLeftGripperIndex] = enable_left ?
        left_gripper_cmd : nan;
    msg.position[kPlannerRightGripperIndex] = enable_right ?
        right_gripper_cmd : nan;

    // 相同来源从一个发布快照试算，发布成功后才提交。物流默认关闭时保留 19 槽；
    // 头部有效时先读最终腰指令，酒店 yaw=Waist3、物流 yaw=Waist1。
    const std::size_t source = from_model ? 1 : 0;
    auto next_head = head_controllers_[source];
    const bool append_head = waist_io_.lift || next_head.enabled();
    if (append_head) {
        const std::size_t yaw_index = waist_io_.lift ? 2 : 0;
        const auto head_positions = gripper_only ? std::array<double, 2>{nan, nan} :
            next_head.positions({msg.position[1], msg.position[yaw_index]},
                head_target, input.now);
        for (std::size_t i = 0; i < head_positions.size(); ++i) {
            msg.name.push_back(whole_body::kHeadJointNames[i]);
            msg.position.push_back(head_positions[i]);
            // 下游 NaN 表示保持；有效头部位置配零速度/力矩，旧 19 槽仍保留 NaN。
            const double auxiliary = std::isfinite(head_positions[i]) ? 0.0 : nan;
            msg.velocity.push_back(auxiliary);
            msg.effort.push_back(auxiliary);
        }
    }

    transport::JointTrajectory trajectory_msg;
    trajectory_msg.header.stamp = msg.header.stamp;
    if (input.pose_driven && waist_io_.pose_trajectory_offset_ns != 0) {
        const std::int64_t stamp = std::int64_t(msg.header.stamp.sec) * 1000000000 +
            msg.header.stamp.nanosec + waist_io_.pose_trajectory_offset_ns;
        const auto seconds = stamp >= 0 ? stamp / 1000000000 : (stamp - 999999999) / 1000000000;
        trajectory_msg.header.stamp.sec = static_cast<int32_t>(seconds);
        trajectory_msg.header.stamp.nanosec = static_cast<uint32_t>(stamp - seconds * 1000000000);
    }
    trajectory_msg.joint_names = msg.name;
    trajectory_msg.points.resize(1);
    trajectory_msg.points[0].positions = msg.position;
    trajectory_msg.points[0].velocities = msg.velocity;
    trajectory_msg.points[0].effort = msg.effort;
    trajectory_msg.points[0].time_from_start.sec = trajectory_msg.header.stamp.sec;
    trajectory_msg.points[0].time_from_start.nanosec = trajectory_msg.header.stamp.nanosec;

    return AnalyticOutputPlan{std::move(msg), std::move(trajectory_msg), next_head, source, !gripper_only};
}

std::optional<AnalyticCommand> AnalyticPostprocess::mask(const AnalyticCommand& input, const TargetValidity& valid) const
{
    const auto [waist_height, waist_pitch, waist_yaw] = input.waist;
    const auto& left_joint_cmd = input.left;
    const auto& right_joint_cmd = input.right;
    const auto& force_waist_valid = valid.force_waist_valid;
    const auto& force_arm_valid = valid.force_arm_valid;
    const auto [left_ik_success, right_ik_success] = valid.ik_success;
    if (waist_io_.output_sign.size() < SIZE_WAIST) {
        LOG_ERROR("Invalid waist joint output sign config size: %zu",
                  waist_io_.output_sign.size());
        return std::nullopt;
    }
    if (left_joint_cmd.size() != SIZE_LEFT_ARM || right_joint_cmd.size() != SIZE_RIGHT_ARM) {
        LOG_ERROR("Invalid arm joint command sizes: left=%ld right=%ld",
                  static_cast<long>(left_joint_cmd.size()),
                  static_cast<long>(right_joint_cmd.size()));
        return std::nullopt;
    }

    if (waist_io_.direction.size() < SIZE_WAIST) {
        LOG_ERROR("Invalid waist joint direction config size: %zu",
                  waist_io_.direction.size());
        return std::nullopt;
    }

    const float nan = std::numeric_limits<float>::quiet_NaN();
    Eigen::VectorXf outputWaistJointCmd = Eigen::VectorXf::Constant(SIZE_WAIST, nan);
    Eigen::VectorXf outputLeftJointCmd = Eigen::VectorXf::Constant(SIZE_LEFT_ARM, nan);
    Eigen::VectorXf outputRightJointCmd = Eigen::VectorXf::Constant(SIZE_RIGHT_ARM, nan);

    // rotation 的 Waist1(yaw) 取 orientation；lift 的 Waist1(height) 取 position.z。
    // 三个强制位彼此独立，避免关闭升降柱时把缺失的头显姿态当成有效腰部指令。
    const bool waist1_target_valid = !waist_io_.lift
        ? valid.waist_orientation_valid : valid.waist_height_valid;
    if (waist1_target_valid || force_waist_valid[0]) {
        outputWaistJointCmd[0] = waist_height * static_cast<float>(waist_io_.direction[0]);
    }
    if (valid.waist_orientation_valid || force_waist_valid[1]) {
        outputWaistJointCmd[1] = waist_pitch * static_cast<float>(waist_io_.direction[1]);
    }
    if (valid.waist_orientation_valid || force_waist_valid[2]) {
        outputWaistJointCmd[2] = waist_yaw * static_cast<float>(waist_io_.direction[2]);
    }
    if ((valid.arm_pose_valid[0] || force_arm_valid[0]) && left_ik_success) {
        outputLeftJointCmd = left_joint_cmd;
    }
    if ((valid.arm_pose_valid[1] || force_arm_valid[1]) && right_ik_success) {
        outputRightJointCmd = right_joint_cmd;
    }

    auto command = input;
    command.waist = {outputWaistJointCmd[0], outputWaistJointCmd[1], outputWaistJointCmd[2]};
    command.left = std::move(outputLeftJointCmd);
    command.right = std::move(outputRightJointCmd);
    return command;
}
void AnalyticPostprocess::commit(const AnalyticOutputPlan& plan)
{
    if (plan.commit_head) head_controllers_[plan.source] = plan.next_head;
}
void AnalyticPostprocess::resetTracking()
{
    for (auto& head : head_controllers_) head.resetTracking();
}
}
