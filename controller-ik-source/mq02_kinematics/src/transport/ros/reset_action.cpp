#include "runtime/reset/reset_types.h"

#ifndef MORPHILOG_MODULE
#define MORPHILOG_MODULE "mq02_kinematics"
#endif
#include "log_manager.h"

namespace ik::runtime {
rclcpp_action::GoalResponse handle_reset_goal(
    const rclcpp_action::GoalUUID&,
    std::shared_ptr<const ResetToHome::Goal> goal,
    ResetExecutionState& reset_state,
    const rclcpp::Logger& logger)
{
    (void)logger;
    if (!std::isfinite(goal->phase1_duration_sec)
        || !std::isfinite(goal->phase2_duration_sec)
        || !std::isfinite(goal->timeout_sec)
        || goal->phase1_duration_sec < 0.0 || goal->phase2_duration_sec < 0.0
        || goal->timeout_sec < 0.0) {
        LOG_WARN("Reset goal rejected: invalid duration/timeout");
        return rclcpp_action::GoalResponse::REJECT;
    }
    if (reset_state.stage != ResetExecutionState::Stage::Idle) {
        LOG_WARN( "Reset goal rejected: already running");
        return rclcpp_action::GoalResponse::REJECT;
    }
    LOG_INFO( "Reset goal accepted");
    return rclcpp_action::GoalResponse::ACCEPT_AND_EXECUTE;
}

rclcpp_action::CancelResponse handle_reset_cancel(
    const std::shared_ptr<GoalHandleResetToHome> goal_handle,
    const rclcpp::Logger& logger)
{
    (void)goal_handle;
    (void)logger;
    LOG_INFO( "Reset cancel requested");
    return rclcpp_action::CancelResponse::ACCEPT;
}

// 捕获新鲜反馈作为插值起点，缺失时回退缓存；每次 goal 重置到位计数。
// phase1+phase2 只决定插值时长，timeout 从接收 goal 开始包含整个等待过程。
void handle_reset_accepted(
    const std::shared_ptr<GoalHandleResetToHome> goal_handle,
    ResetExecutionState& reset_state,
    const MQ02GeneralConfig& general_config,
    MQ02_Ros& ros_node,
    const Eigen::VectorXf& waist_joint_cmd,
    const Eigen::VectorXf& left_joint_cmd,
    const Eigen::VectorXf& right_joint_cmd,
    float left_gripper_cmd,
    float right_gripper_cmd,
    const rclcpp::Logger& logger)
{
    (void)logger;
    const auto goal = goal_handle->get_goal();

    ros_node.setTargetPoseReceptionEnabled(false);
    reset_state.goal_handle = goal_handle;
    reset_state.stage = ResetExecutionState::Stage::Running;
    reset_state.start_time = std::chrono::steady_clock::now();
    reset_state.last_feedback_sequence = 0;
    reset_state.settled_samples = 0;

    // 保留显式 goal 的插值时长语义；转为 double 后相加避免 float 溢出。
    const double total_duration = static_cast<double>(goal->phase1_duration_sec)
        + goal->phase2_duration_sec;
    reset_state.duration_sec = total_duration > 0.0
        ? total_duration
        : general_config.reset_default_duration_sec;

    reset_state.timeout_sec = goal->timeout_sec > 0.0
        ? goal->timeout_sec
        : general_config.reset_timeout_sec;

    // reset 的语义是从机器人「当前实际姿态」回 home。正常遥操作时双臂命令
    // 会随 /body_state 刷新，但腰部命令缓存只在初始化/reset 路径更新；如果
    // 这里继续用缓存作为起点，腰部动过之后会在 reset 第一帧直接跳到旧缓存
    // （通常就是 home）。因此优先用最新 /body_state 捕获三段关节起点，只有
    // 在反馈不可用或已陈旧时才回退到内部命令缓存。
    MQ02_Ros::BodyStateSnapshot body_state;
    const bool body_state_available = ros_node.getBodyStateSnapshot(body_state);
    const auto feedback_now = std::chrono::steady_clock::now();
    if (body_state_available && body_state.received_at <= feedback_now
        && feedback_now - body_state.received_at <= kResetFeedbackMaxAge) {
        const Eigen::VectorXf current_waist_joint_state =
            body_state.qpos.segment(START_IDX_WAIST, SIZE_WAIST);
        if (!convertWaistCommandToPublishInput(
                current_waist_joint_state,
                ros_node.waistIo().output_sign,
                reset_state.start_waist_qpos)) {
            reset_state.start_waist_qpos = waist_joint_cmd;
        }
        reset_state.start_left_qpos = body_state.qpos.segment(START_IDX_LEFT_ARM, SIZE_LEFT_ARM);
        reset_state.start_right_qpos = body_state.qpos.segment(START_IDX_RIGHT_ARM, SIZE_RIGHT_ARM);
        LOG_INFO(
            "Reset start captured from body_state: waist_command=[%.6f, %.6f, %.6f], publish_input=[%.6f, %.6f, %.6f]",
            current_waist_joint_state[0],
            current_waist_joint_state[1],
            current_waist_joint_state[2],
            reset_state.start_waist_qpos[0],
            reset_state.start_waist_qpos[1],
            reset_state.start_waist_qpos[2]);
    } else {
        reset_state.start_waist_qpos = waist_joint_cmd;
        reset_state.start_left_qpos = left_joint_cmd;
        reset_state.start_right_qpos = right_joint_cmd;
        LOG_WARN(
            "Reset start fallback to cached command: waist=[%.6f, %.6f, %.6f]",
            reset_state.start_waist_qpos[0],
            reset_state.start_waist_qpos[1],
            reset_state.start_waist_qpos[2]);
    }
    reset_state.start_left_gripper = left_gripper_cmd;
    reset_state.start_right_gripper = right_gripper_cmd;

    LOG_INFO( "Reset to home started, duration=%.1fs, timeout=%.1fs",
                reset_state.duration_sec, reset_state.timeout_sec);
}


}
