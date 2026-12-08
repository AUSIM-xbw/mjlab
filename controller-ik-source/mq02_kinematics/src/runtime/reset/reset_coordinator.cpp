#include "runtime/reset/reset_coordinator.h"
#include "runtime/loop_timing.h"
#include "runtime/solver_executor.h"
#include "solver/analytic_ik/analytic_types.h"

#ifndef MORPHILOG_MODULE
#define MORPHILOG_MODULE "mq02_kinematics"
#endif
#include "log_manager.h"

namespace ik::runtime {
namespace {
int64_t steadyNs(std::chrono::steady_clock::time_point value) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(value.time_since_epoch()).count();
}
}
ResetCoordinator::ResetCoordinator(const std::shared_ptr<MQ02_Ros>& node, SolverExecutor& backend,
    const MQ02GeneralConfig& config, JointCommands& commands)
    : mq02_ros_node(node), solver(backend), generalConfig(config),
      waistJointCmd(commands.waist), leftJointCmd(commands.left), rightJointCmd(commands.right),
      leftGripperCmd(commands.left_gripper), rightGripperCmd(commands.right_gripper),
      mainLoopPeriod(mainLoopPeriodFromRate(config.main_loop_rate_hz)),
      resetPublishPeriod(config.reset_publish_rate_hz
          ? mainLoopPeriodFromRate(*config.reset_publish_rate_hz, "reset_publish_rate_hz")
          : mainLoopPeriod)
{
    const auto& waistOutputSign = node->waistIo().output_sign;
    if (!convertWaistCommandToPublishInput(config.reset_home_waist_qpos,
            waistOutputSign, resetHomeWaistPublishInput)) {
        throw std::invalid_argument("invalid reset waist output conversion");
    }
    if (!config.reset_action_name.empty()) {
        reset_action_server = rclcpp_action::create_server<ResetToHome>(node, config.reset_action_name,
            [this](const rclcpp_action::GoalUUID& uuid, std::shared_ptr<const ResetToHome::Goal> goal) {
                return handle_reset_goal(uuid, goal, reset_state, mq02_ros_node->get_logger());
            },
            [this](const std::shared_ptr<GoalHandleResetToHome> goal) {
                return handle_reset_cancel(goal, mq02_ros_node->get_logger());
            },
            [this](const std::shared_ptr<GoalHandleResetToHome> goal) {
                handle_reset_accepted(goal, reset_state, generalConfig, *mq02_ros_node,
                    waistJointCmd, leftJointCmd, rightJointCmd, leftGripperCmd, rightGripperCmd,
                    mq02_ros_node->get_logger());
            });
        LOG_INFO("Reset to home action server started on %s, publish_rate_hz=%.6f",
                 config.reset_action_name.c_str(),
                 config.reset_publish_rate_hz.value_or(config.main_loop_rate_hz));
    } else {
        LOG_INFO("Reset to home action server disabled by configuration");
    }
}
bool ResetCoordinator::syncAfterReset(const MQ02_Ros::BodyStateSnapshot& feedback, bool completed)
{
    auto input = std::make_shared<ik::AnalyticResetInput>();
    input->feedback = {feedback.qpos, steadyNs(feedback.received_at), feedback.latest_message_valid};
    input->steady_now_ns = steadyNs(std::chrono::steady_clock::now());
    if (completed) input->home_joints = std::array<Eigen::VectorXf, 2>{leftJointCmd, rightJointCmd};
    input->published_waist_input = std::array<float, 3>{waistJointCmd[0], waistJointCmd[1], waistJointCmd[2]};
    const auto result = solver.reset({"physical reset feedback", input});
    return result.status == ik::SolverStatus::Ready;
}
bool ResetCoordinator::process(std::chrono::steady_clock::time_point loop_start,
    std::shared_ptr<const ik::SolverState>& published_history)
{
    // ========== Reset to Home 处理 ==========
    if (reset_state.stage == ResetExecutionState::Stage::Running) {
        solver.reset({"physical reset running"});
        published_history.reset();
        // 必须包含退出的这一轮；否则积压位姿会在下一轮覆盖 home。
        // 独立夹爪事件保留给 reset 结束后的正常循环。
        mq02_ros_node->discardTargetPose();
        const double elapsed = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - reset_state.start_time).count();
        MQ02_Ros::BodyStateSnapshot body_state;
        mq02_ros_node->getBodyStateSnapshot(body_state);
        const bool is_lift = mq02_ros_node->waistIo().lift;
        const ResetErrors errors = measureResetErrors(body_state, generalConfig, is_lift);

        const bool canceled = reset_state.goal_handle->is_canceling();
        if (canceled || elapsed >= reset_state.timeout_sec) {
            // 超时/取消也可能已把手臂移到另一臂形；下一次 IK 必须先从反馈
            // 重建 seed，不能继续沿用复位前的 theta 采样窗口。
            resetThetaSeedSyncPending = true;
            auto result = makeResetResult(canceled ? "canceled" : "timeout", errors, is_lift);
            if (canceled) {
                reset_state.goal_handle->canceled(result);
            } else {
                reset_state.goal_handle->abort(result);
            }
            reset_state.stage = ResetExecutionState::Stage::Idle;
            reset_state.goal_handle.reset();
            LOG_WARN("%s", result->message.c_str());

            const auto loop_sleep_duration =
                computeLoopSleepDuration(std::chrono::steady_clock::now() - loop_start, mainLoopPeriod);
            if (loop_sleep_duration.count() > 0) {
                std::this_thread::sleep_for(loop_sleep_duration);
            }
            return true;
        }

        // 计算插值 alpha
        const double alpha = std::clamp(elapsed / reset_state.duration_sec, 0.0, 1.0);

        // 腰部 home 配置是最终 /ik_joint_cmd 命令空间；这里插值的是
        // publish_joint_cmd 输入所需的内部关节空间，所以目标使用启动时
        // 已按 waist_joint_output_sign 反补偿后的 resetHomeWaistPublishInput。
        for (int i = 0; i < SIZE_WAIST; ++i) {
            waistJointCmd[i] = alpha >= 1.0 ? resetHomeWaistPublishInput[i]
                : reset_state.start_waist_qpos[i] + static_cast<float>(alpha)
                    * (resetHomeWaistPublishInput[i] - reset_state.start_waist_qpos[i]);
        }
        for (int i = 0; i < SIZE_LEFT_ARM; ++i) {
            leftJointCmd[i] = alpha >= 1.0 ? generalConfig.reset_home_left_qpos[i]
                : reset_state.start_left_qpos[i] + static_cast<float>(alpha)
                    * (generalConfig.reset_home_left_qpos[i] - reset_state.start_left_qpos[i]);
        }
        for (int i = 0; i < SIZE_RIGHT_ARM; ++i) {
            rightJointCmd[i] = alpha >= 1.0 ? generalConfig.reset_home_right_qpos[i]
                : reset_state.start_right_qpos[i] + static_cast<float>(alpha)
                    * (generalConfig.reset_home_right_qpos[i] - reset_state.start_right_qpos[i]);
        }
        // 夹爪保持当前值（不插值）
        leftGripperCmd = reset_state.start_left_gripper;
        rightGripperCmd = reset_state.start_right_gripper;

        // 发布插值后的关节指令
        mq02_ros_node->publish_joint_cmd(
            waistJointCmd[0], waistJointCmd[1], waistJointCmd[2],
            leftJointCmd, rightJointCmd,
            leftGripperCmd, rightGripperCmd,
            true, true
        );

        // 仅插值结束后的新采样可累计；重复读取缓存不能冒充连续到位。
        // 任一超差/失效/陈旧反馈打断累计，控制跟不上时继续发布 home 至超时。
        const bool within_tolerance = errors.fresh
            && errors.angular <= generalConfig.reset_joint_tolerance_rad
            && (!is_lift || errors.lift <= generalConfig.reset_lift_tolerance_m);
        if (alpha < 1.0 || !within_tolerance) {
            reset_state.settled_samples = 0;
        } else if (body_state.sequence != reset_state.last_feedback_sequence
                   && std::chrono::duration<double>(body_state.received_at
                       - reset_state.start_time).count() >= reset_state.duration_sec) {
            ++reset_state.settled_samples;
        }
        reset_state.last_feedback_sequence = body_state.sequence;

        // progress 表示插值进度；达到 1 后仍可能在等待实际关节到位。
        auto feedback = std::make_shared<ResetToHome::Feedback>();
        feedback->stage = alpha < 1.0 ? "interpolating" : "settling";
        feedback->progress = alpha;
        feedback->max_joint_error = errors.angular;
        reset_state.goal_handle->publish_feedback(feedback);

        // 完成检测
        if (reset_state.settled_samples >= kResetSettledSamples) {
            resetThetaSeedSyncPending = !syncAfterReset(body_state, true);

            auto result = makeResetResult("completed", errors, is_lift);
            reset_state.goal_handle->succeed(result);
            reset_state.stage = ResetExecutionState::Stage::Idle;
            reset_state.goal_handle.reset();
            LOG_INFO("%s", result->message.c_str());
        }

        const auto loop_sleep_duration =
            computeLoopSleepDuration(std::chrono::steady_clock::now() - loop_start, resetPublishPeriod);
        if (loop_sleep_duration.count() > 0) {
            std::this_thread::sleep_for(loop_sleep_duration);
        }
        return true;  // 跳过正常 IK 逻辑
    }

    if (resetThetaSeedSyncPending) {
        MQ02_Ros::BodyStateSnapshot body_state;
        mq02_ros_node->getBodyStateSnapshot(body_state);
        resetThetaSeedSyncPending = !syncAfterReset(body_state, false);
        if (resetThetaSeedSyncPending) {
            // 反馈缺失或 theta 反推失败时，消费旧目标会重新选错臂形。
            // 仅保留独立夹爪事件；新鲜反馈到来后再恢复手臂 IK。
            mq02_ros_node->discardTargetPose();
            Eigen::Vector2f target_gripper;
            bool from_model = false;
            if (mq02_ros_node->takeTargetGripper(target_gripper, from_model)) {
                if (!from_model) {
                    leftGripperCmd = target_gripper[0];
                    rightGripperCmd = target_gripper[1];
                }
                mq02_ros_node->publish_gripper_cmd(
                    target_gripper[0], target_gripper[1], from_model);
            }
            const auto loop_sleep_duration = computeLoopSleepDuration(
                std::chrono::steady_clock::now() - loop_start, mainLoopPeriod);
            if (loop_sleep_duration.count() > 0) {
                std::this_thread::sleep_for(loop_sleep_duration);
            }
            return true;
        }
    }

    return false;
}
}
