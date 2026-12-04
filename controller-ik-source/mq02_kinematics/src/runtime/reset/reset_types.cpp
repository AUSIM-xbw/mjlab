#include "runtime/reset/reset_types.h"
#include <sstream>

#ifndef MORPHILOG_MODULE
#define MORPHILOG_MODULE "mq02_kinematics"
#endif
#include "log_manager.h"

namespace ik::runtime {
bool convertWaistCommandToPublishInput(
    const Eigen::VectorXf& waist_command,
    const std::vector<int>& waist_output_sign,
    Eigen::VectorXf& publish_input)
{
    if (waist_command.size() != SIZE_WAIST) {
        LOG_ERROR(
            "Invalid waist command size for reset: %ld",
            static_cast<long>(waist_command.size()));
        return false;
    }
    if (waist_output_sign.size() < static_cast<std::size_t>(SIZE_WAIST)) {
        LOG_ERROR(
            "Invalid waist_joint_output_sign size for reset: %zu",
            waist_output_sign.size());
        return false;
    }

    publish_input = Eigen::VectorXf::Zero(SIZE_WAIST);
    for (int i = 0; i < SIZE_WAIST; ++i) {
        const int output_sign = waist_output_sign[static_cast<std::size_t>(i)];
        if (output_sign == 0) {
            LOG_ERROR("waist_joint_output_sign[%d] must not be zero", i);
            return false;
        }
        publish_input[i] = waist_command[i] / static_cast<float>(output_sign);
    }
    return true;
}

bool convertWaistCommandToPublishInput(
    const std::array<float, SIZE_WAIST>& waist_command,
    const std::vector<int>& waist_output_sign,
    Eigen::VectorXf& publish_input)
{
    Eigen::VectorXf command_vector(SIZE_WAIST);
    for (int i = 0; i < SIZE_WAIST; ++i) {
        command_vector[i] = waist_command[static_cast<std::size_t>(i)];
    }
    return convertWaistCommandToPublishInput(
        command_vector, waist_output_sign, publish_input);
}

ResetErrors measureResetErrors(const MQ02_Ros::BodyStateSnapshot& state,
                              const MQ02GeneralConfig& config, bool is_lift)
{
    ResetErrors errors;
    if (state.sequence == 0) {
        return errors;
    }
    errors.angular = 0.0f;
    for (int i = 0; i < SIZE_WAIST; ++i) {
        const float error = std::abs(state.qpos[START_IDX_WAIST + i]
                                    - config.reset_home_waist_qpos[i]);
        if (is_lift && i == 0) {
            errors.lift = error;
        } else {
            errors.angular = std::max(errors.angular, error);
        }
    }
    for (int i = 0; i < SIZE_LEFT_ARM; ++i) {
        errors.angular = std::max(errors.angular, std::abs(
            state.qpos[START_IDX_LEFT_ARM + i] - config.reset_home_left_qpos[i]));
        errors.angular = std::max(errors.angular, std::abs(
            state.qpos[START_IDX_RIGHT_ARM + i] - config.reset_home_right_qpos[i]));
    }
    errors.fresh = std::chrono::steady_clock::now() - state.received_at
        <= kResetFeedbackMaxAge;
    return errors;
}

// Action 没有独立的升降误差字段，米制误差及反馈状态放入 message。
// 未测量的末端误差使用 NaN，不能把未知误报为零。
std::shared_ptr<ResetToHome::Result> makeResetResult(
    const std::string& stage, const ResetErrors& errors, bool is_lift)
{
    auto result = std::make_shared<ResetToHome::Result>();
    result->success = stage == "completed";
    result->final_stage = stage;
    result->max_joint_error = errors.angular;
    result->left_pose_error = std::numeric_limits<float>::quiet_NaN();
    result->right_pose_error = std::numeric_limits<float>::quiet_NaN();
    std::ostringstream message;
    message << "reset " << stage << ": max_joint_error_rad=" << errors.angular;
    if (is_lift) {
        message << ", lift_error_m=" << errors.lift;
    }
    message << ", feedback=" << (errors.fresh ? "fresh" : "missing_or_stale");
    result->message = message.str();
    return result;
}


}
