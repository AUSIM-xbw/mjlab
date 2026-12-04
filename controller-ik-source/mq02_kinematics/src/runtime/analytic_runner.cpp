#include "runtime/pipeline_runner.h"
#include "runtime/reset/reset_coordinator.h"
#include "runtime/cpu_affinity.h"
#include "runtime/loop_timing.h"
#include "runtime/solver_executor.h"
#include "transport/ros/input_executor.h"
#include "solver/analytic_ik/analytic_types.h"
#include <stdexcept>

#ifndef MORPHILOG_MODULE
#define MORPHILOG_MODULE "mq02_kinematics"
#endif
#include "log_manager.h"

namespace ik::runtime {
namespace {
void processTeacherTarget(MQ02_Ros& node, SolverExecutor& solver,
    const PreparedFrame& frame, const AnalyticPreprocess::TargetPoseSnapshot& target,
    const Preprocess::TimeNs steady_now, std::shared_ptr<const SolverState>& history)
{
    // A selected pose always carries its own stamp from the input FIFO.
    const auto stamp = target.source_stamp.value();
    if (stamp.sec < 0 || stamp.nanosec >= 1000000000u ||
        !target.arm_pose_valid[0] || !target.arm_pose_valid[1] ||
        !target.target_poses[0].allFinite() || !target.target_poses[1].allFinite()) {
        node.publishTeacherIkResult(stamp, {}, std::nullopt, "invalid_dual_hand_target");
        return;
    }

    std::array<bool, 2> arms{};
    std::optional<builtin_interfaces::msg::Time> trajectory_stamp;
    std::string reason;
    try {
        const auto result = solver.step(frame, {steady_now, history});
        const auto output = std::dynamic_pointer_cast<const AnalyticOutput>(result.output);
        if (result.status != SolverStatus::Ready || !output) {
            reason = result.message.empty() ? "ik_solver_failed" : result.message;
        } else {
            for (std::size_t side = 0; side < arms.size(); ++side) {
                arms[side] = output->reported_success[side] && output->publishable[side] &&
                             output->joints[side].allFinite();
            }
            if (arms[0] && arms[1]) {
                builtin_interfaces::msg::Time reference_stamp;
                if (node.publish_target_joint_cmd(target, output->waist_publish_input[0],
                        output->waist_publish_input[1], output->waist_publish_input[2],
                        output->joints[0], output->joints[1], target.target_gripper[0],
                        target.target_gripper[1], true, true, output->waist_valid,
                        output->held_target, &output->body_hand_positions, &reference_stamp)) {
                    trajectory_stamp = reference_stamp;
                    recordPublication(result, true, history);
                } else {
                    reason = "ik_reference_rejected";
                }
            } else {
                reason = "ik_no_dual_hand_solution";
            }
        }
    } catch (const std::exception& error) {
        reason = error.what();
    } catch (...) {
        reason = "ik_exception";
    }
    node.publishTeacherIkResult(stamp, arms, trajectory_stamp, reason);
}

bool shouldLogSolveLatency(
    std::chrono::steady_clock::time_point& lastLog,
    std::chrono::milliseconds interval)
{
    const auto now = std::chrono::steady_clock::now();
    if (lastLog.time_since_epoch().count() == 0 || now - lastLog >= interval) {
        lastLog = now;
        return true;
    }
    return false;
}

}
SolverExecutor::~SolverExecutor() { stop(); }

InitResult SolverExecutor::init(const std::function<std::unique_ptr<Solver>()>& make_solver,
                               const SolverInit& request, std::optional<int> cpu)
{
    if (cpu) thread_ = std::thread(&SolverExecutor::run, this);
    InitResult result;
    invoke([&] {
        if (cpu && !analytic_ik_service::pinCurrentThreadToCpuRange(*cpu, *cpu)) {
            throw std::runtime_error("Failed to bind IK solver to CPU " + std::to_string(*cpu));
        }
        if (cpu) pthread_setname_np(pthread_self(), "ik-solver");
        solver_ = make_solver();
        result = solver_->init(request);
    });
    return result;
}

SolverResult SolverExecutor::step(const PreparedFrame& frame, const SolverContext& context)
{
    SolverResult result;
    invoke([&] { result = solver_->step(frame, context); });
    return result;
}

ResetResult SolverExecutor::reset(const ResetContext& context)
{
    ResetResult result;
    invoke([&] { result = solver_->reset(context); });
    return result;
}

void SolverExecutor::invoke(const std::function<void()>& operation)
{
    if (!thread_.joinable()) {
        operation();
        return;
    }
    std::unique_lock lock(mutex_);
    failure_ = nullptr;
    pending_ = &operation;
    work_ready_.notify_one();
    work_done_.wait(lock, [this] { return pending_ == nullptr; });
    if (failure_) std::rethrow_exception(failure_);
}

void SolverExecutor::run()
{
    std::unique_lock lock(mutex_);
    while (true) {
        work_ready_.wait(lock, [this] { return stopping_ || pending_; });
        if (stopping_) break;
        const auto& operation = *pending_;
        lock.unlock();
        std::exception_ptr failure;
        try {
            operation();
        } catch (...) {
            failure = std::current_exception();
        }
        lock.lock();
        failure_ = failure;
        pending_ = nullptr;
        work_done_.notify_one();
    }
    lock.unlock();
    solver_.reset();
}

void SolverExecutor::stop()
{
    if (!thread_.joinable()) return;
    {
        std::lock_guard lock(mutex_);
        stopping_ = true;
    }
    work_ready_.notify_one();
    thread_.join();
}

int runAnalytic(const std::shared_ptr<MQ02_Ros>& mq02_ros_node, SolverExecutor& solver,
    const MQ02GeneralConfig& generalConfig, const HeadControlConfig& headControlConfig,
    const HeadFollowHandConfig& headFollowHandConfig, const char* config_section, bool isolated_solver)
{
    const auto mainLoopPeriod = mainLoopPeriodFromRate(generalConfig.main_loop_rate_hz);
    const bool teacher = mq02_ros_node->teacherMode();
    std::shared_ptr<const ik::SolverState> published_history;
    const auto steadyNs = [](std::chrono::steady_clock::time_point value) {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(value.time_since_epoch()).count();
    };

    analytic_ik_service::InputExecutor input_executor(
        *mq02_ros_node, mq02_ros_node->inputCallbackGroup(), [isolated_solver] {
            // The isolated receiver inherits the verified CPU 0–3 main mask.
            if (isolated_solver) return;
            if (!analytic_ik_service::allowCurrentThreadOnOtherCpus()) {
                LOG_WARN("Input executor CPU affinity could not be verified");
            }
        });
    rclcpp::executors::SingleThreadedExecutor main_executor;
    main_executor.add_node(mq02_ros_node);

    LOG_INFO("MQ02_Ros node created successfully");
    LOG_INFO("IK main loop: section=%s rate_hz=%.6f period_ms=%.6f (new targets only)",
             config_section, generalConfig.main_loop_rate_hz,
             std::chrono::duration<double, std::milli>(mainLoopPeriod).count());
    LOG_INFO("Head control: compensation=%d follow_hand=%d base=[%.6f, %.6f] "
             "yaw_rate=%.6f rad/s switch_confirm=%.6f s",
             generalConfig.enable_head_compensation ? 1 : 0,
             generalConfig.enable_head_follow_hand ? 1 : 0,
             headControlConfig.pitch_base_position, headControlConfig.yaw_base_position,
             headFollowHandConfig.yaw_max_velocity, headFollowHandConfig.switch_confirm_sec);
    LOG_INFO(
        "IK topics: target_pose=[%s] target_gripper=[%s] body_state=%s ik_joint_cmd=%s "
        "ik_joint_trajectory_cmd=%s ik_result=%s reset_action=%s",
        joinTopics(generalConfig.target_pose_topics).c_str(),
        joinTopics(generalConfig.target_gripper_topics).c_str(),
        generalConfig.body_state_topic.c_str(),
        generalConfig.ik_joint_cmd_topic.c_str(),
        generalConfig.ik_joint_trajectory_cmd_topic.c_str(),
        generalConfig.ik_result_topic.c_str(),
        generalConfig.reset_action_name.empty() ? "<disabled>" : generalConfig.reset_action_name.c_str());
    LOG_INFO(
        "Arm target frame: %s",
        generalConfig.target_pose_arms_in_arm_base_link ?
        "Larm/Rarm_base_link" : "current body-frame target");
    LOG_INFO("Waiting for target pose messages on topic: %s",
                joinTopics(generalConfig.target_pose_topics).c_str());

    // ========== 主循环：处理 ROS 回调和 IK 求解 ==========
    JointCommands commands;
    auto& leftJointCmd = commands.left;
    auto& rightJointCmd = commands.right;
    auto& leftGripperCmd = commands.left_gripper;
    auto& rightGripperCmd = commands.right_gripper;
    std::chrono::steady_clock::time_point lastArmHoldLog;
    std::optional<ResetCoordinator> reset;
    if (!teacher) {
        reset.emplace(mq02_ros_node, solver, generalConfig, commands);
        if (!initializeCommands(generalConfig, *mq02_ros_node, main_executor, commands)) {
            rclcpp::shutdown();
            input_executor.stop();
            solver.stop();
            morphilog::shutdown();
            return 1;
        }
    }
    std::chrono::steady_clock::time_point lastSolveLatencyLog;
    std::chrono::steady_clock::time_point lastSolveOverrunLog;

    while (rclcpp::ok()) {
        const auto loop_start = std::chrono::steady_clock::now();

        // Only default-group callbacks (reset action) execute on the main thread.
        main_executor.spin_some();

        if (reset && reset->process(loop_start, published_history)) continue;

        // Reopen only on a normal iteration after reset/seed recovery. The
        // transition clears poses atomically; gripper events survive it.
        mq02_ros_node->setTargetPoseReceptionEnabled(true);
        bool target_pose_consumed = false;
        bool target_joint_cmd_published = false;
        const auto prepared = mq02_ros_node->preprocess()->takePrepared(
            "analytic", mq02_ros_node->now().nanoseconds(), steadyNs(loop_start));
        const auto publication = std::dynamic_pointer_cast<const ik::AnalyticPublication>(prepared.publication);
        MQ02_Ros::TargetPoseSnapshot target_snapshot;
        if (publication) target_snapshot = publication->target;
        if (teacher && prepared.kind == ik::PreparedInput::Kind::Solve && publication) {
            processTeacherTarget(*mq02_ros_node, solver, prepared.frame, target_snapshot,
                                 steadyNs(std::chrono::steady_clock::now()), published_history);
        } else if (prepared.kind == ik::PreparedInput::Kind::Solve && publication) {
            target_pose_consumed = true;
            const auto& feedback = publication->feedback;
            if (!target_snapshot.from_model) {
                leftGripperCmd = target_snapshot.target_gripper[0];
                rightGripperCmd = target_snapshot.target_gripper[1];
            }
            const auto start = std::chrono::steady_clock::now();
            const auto result = solver.step(prepared.frame, {steadyNs(start), published_history});
            const auto duration = std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - start);
            const auto output = std::dynamic_pointer_cast<const ik::AnalyticOutput>(result.output);
            if (result.status == ik::SolverStatus::Ready && output) {
                // Keep finite reset-start fallbacks; failed/disabled output slots
                // still follow the publish mask and remain NaN on the wire.
                leftJointCmd = output->publishable[0] ? output->joints[0] : feedback.qpos.segment(3, 7).eval();
                rightJointCmd = output->publishable[1] ? output->joints[1] : feedback.qpos.segment(10, 7).eval();
                mq02_ros_node->publish_ik_result(output->reported_success[0], output->reported_success[1],
                                                target_snapshot.from_model);
                target_joint_cmd_published = mq02_ros_node->publish_target_joint_cmd(
                    target_snapshot, output->waist_publish_input[0], output->waist_publish_input[1],
                    output->waist_publish_input[2], leftJointCmd, rightJointCmd,
                    target_snapshot.target_gripper[0], target_snapshot.target_gripper[1],
                    output->publishable[0], output->publishable[1], output->waist_valid,
                    output->held_target, &output->body_hand_positions);
                ik::recordPublication(result, target_joint_cmd_published, published_history);
                if (shouldLogSolveLatency(lastSolveLatencyLog, std::chrono::milliseconds(500))) {
                    LOG_INFO("[IK_LATENCY] solve duration_us=%ld", duration.count());
                }
            } else if (shouldLogSolveLatency(lastArmHoldLog, std::chrono::milliseconds(1000))) {
                LOG_WARN("Solver did not produce a command: %s", result.message.c_str());
            }
            if (duration >= mainLoopPeriod &&
                shouldLogSolveLatency(lastSolveOverrunLog, std::chrono::milliseconds(500))) {
                LOG_WARN("[IK_LATENCY] solve exceeded loop period: duration_us=%ld budget_us=%ld",
                    duration.count(), static_cast<long>(std::chrono::duration_cast<std::chrono::microseconds>(
                        mainLoopPeriod).count()));
            }
        }

        if (target_pose_consumed && !target_joint_cmd_published) {
            // Missing feedback or pending initial seeds: preserve this pose's grippers and source.
            mq02_ros_node->publish_gripper_cmd(
                target_snapshot.target_gripper[0], target_snapshot.target_gripper[1],
                target_snapshot.from_model);
        } else if (prepared.kind == ik::PreparedInput::Kind::OutputOnly && publication) {
            if (!target_snapshot.from_model) {
                leftGripperCmd = target_snapshot.target_gripper[0];
                rightGripperCmd = target_snapshot.target_gripper[1];
            }
            mq02_ros_node->publish_gripper_cmd(target_snapshot.target_gripper[0],
                target_snapshot.target_gripper[1], target_snapshot.from_model);
        }

        // 新 pose 优先结束正常等待；沿用本轮起点，不能在发布后重新睡满一个周期。
        // 求解期间到达的目标仍 pending，等待立即返回；超时本身不触发旧目标重算。
        // 周期本身可表示也不代表绝对时间相加安全，极低合法频率须饱和避免溢出忙转。
        const auto latest_deadline =
            std::chrono::steady_clock::time_point::max();
        const auto wait_deadline =
            mainLoopPeriod >= latest_deadline - loop_start
                ? latest_deadline : loop_start + mainLoopPeriod;
        mq02_ros_node->waitForTargetPoseUntil(wait_deadline);
    }

    // ========== 清理与关闭 ==========
    LOG_INFO("Shutting down...");

    // 关闭 ROS2
    rclcpp::shutdown();
    input_executor.stop();
    solver.stop();
    morphilog::shutdown();

    return 0;
}
}
