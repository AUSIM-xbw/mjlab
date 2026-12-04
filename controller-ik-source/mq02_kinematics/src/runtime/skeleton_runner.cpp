#include "runtime/pipeline_runner.h"
#include "runtime/solver_executor.h"
#include "solver/skeleton_wbc/skeleton_wbc_solver.h"

#ifndef MORPHILOG_MODULE
#define MORPHILOG_MODULE "mq02_kinematics"
#endif
#include "log_manager.h"

namespace ik::runtime {
int runSkeleton(const std::shared_ptr<MQ02_Ros>& mq02_ros_node, SolverExecutor& solver,
    const analytic_ik_service::RetargetRuntimeConfig& config)
{
    analytic_ik_service::RetargetRosInterface retarget_io(*mq02_ros_node, config, mq02_ros_node->preprocess());
    std::shared_ptr<const ik::SolverState> published_history;
    rclcpp::WallRate rate(config.rate_hz);
    LOG_INFO("PICO retarget active: %s -> %s, mode=%s, smoothing=%s, check_timestamp=%s",
             config.input_topic.c_str(), config.output_topic.c_str(),
             config.solve.mode == analytic_ik_service::RetargetSolverMode::Theta ?
                 "theta" : "chassis-waist",
             config.solve.temporal_smoothing ? "on (chassis-waist only)" : "off",
             config.check_timestamp ? "true" : "false");
    // 底盘速度支链。整块只在 YAML 显式开启时才存在；关闭时本节点在
    // cmd_vel_topic 上不发也不订阅任何东西。
    //
    // 本链路没有独立的使能门控：骨架 28/29 槽位的 grip 门控已经决定了
    // 何时还有帧，而「有没有新发布的帧」由下面的 target_hold_timeout_sec
    // 兜底。释放握键后 retarget 不再发布，held_target 随之过期，底盘停。
    const bool chassis_enabled = config.chassis_cmd.enable;
    analytic_ik_service::RetargetChassisController chassis_controller;
    if (chassis_enabled) {
        chassis_controller.configure(config.chassis_cmd.options);
        LOG_INFO(
            "PICO retarget chassis command active: retarget chassis pose -> %s "
            "(odom %s within %.2fs, target hold %.2fs), drift_gain=%.2f max_dt=%.3fs max_wz=%.2f",
            config.chassis_cmd.cmd_vel_topic.c_str(),
            config.chassis_cmd.odom_topic.c_str(), config.chassis_cmd.odom_timeout_sec,
            config.chassis_cmd.target_hold_timeout_sec,
            config.chassis_cmd.options.drift_correction_gain,
            config.chassis_cmd.options.max_dt_sec,
            config.chassis_cmd.options.max_cmd_wz_radps);
    }
    // 底盘目标只取自「已成功发布」的那一帧：未采纳的中间量不得驱动实机底盘。
    analytic_ik_service::RetargetChassisPose held_target;
    bool has_held_target = false;
    std::chrono::steady_clock::time_point held_target_at;
    auto chassis_last_step = std::chrono::steady_clock::now();
    bool chassis_active = false;
    // 上一拍的 odom 新鲜度，用于「stale -> fresh」这个唯一的 reset 边沿：
    // 锁存的 T_odom_robotWorld 在 odom 跳变（例如重定位）后会失效，不重新
    // 对齐就会让底盘朝错误的位置追。odom 中途掉线本身不算边沿。
    bool odom_was_fresh = false;
    while (rclcpp::ok()) {
        rclcpp::spin_some(mq02_ros_node);
        const auto prepared = mq02_ros_node->preprocess()->takePrepared("skeleton",
            mq02_ros_node->now().nanoseconds(), std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count());
        retarget_io.reportPreparation(prepared);
        const auto publication = std::dynamic_pointer_cast<const ik::SkeletonPublication>(prepared.publication);
        const bool gripper_consumed = publication && publication->gripper_event;
        const Eigen::Vector2f gripperCmd = publication ? publication->gripper : Eigen::Vector2f::Ones();
        bool frame_published = false;
        if (prepared.kind == ik::PreparedInput::Kind::Solve && publication && publication->target) {
            const auto& frame = publication->target;
            const auto result = solver.step(prepared.frame, {0, published_history});
            const auto output = std::dynamic_pointer_cast<const ik::SkeletonOutput>(result.output);
            if (result.status == ik::SolverStatus::Ready && output && output->constraints) {
                const auto& solution = output->solution;
                if (retarget_io.publish(*frame, solution, *output->constraints, gripperCmd)) {
                    ik::recordPublication(result, true, published_history);
                    frame_published = true;
                    if (chassis_enabled) {
                        held_target.x = solution.body.chassisX;
                        held_target.y = solution.body.chassisY;
                        held_target.yaw = solution.body.chassisYaw;
                        held_target_at = std::chrono::steady_clock::now();
                        has_held_target = true;
                    }
                }
            } else {
                retarget_io.reportFailure(frame->header, result.message.empty()
                    ? "missing retarget constraints" : result.message);
            }
        }
        // 每轮至多一条输出：夹爪事件与成功发布的参考帧同轮时随帧带出，
        // 否则单独发一条只有夹爪有效的帧。骨架断流时夹爪仍可控。
        if (gripper_consumed && !frame_published) {
            retarget_io.publishGripperOnly(gripperCmd);
        }
        if (chassis_enabled) {
            // dt 用相邻两次推进的 steady clock 差，而不是固定的 1/rate_hz：
            // WallRate 只保证周期下限，theta 采样变慢时循环会拉长，弹簧必须在
            // 真实经过的时间上积分。use_sim_time 回放也不改这一点——sim now()
            // 在 bag 循环/seek 时会跳变，反而会污染 dt。
            const auto now = std::chrono::steady_clock::now();
            analytic_ik_service::RetargetChassisPose measured;
            double odom_age = 0.0;
            bool odom_fresh = false;
            if (publication && publication->chassis_odom) {
                const auto& odom = *publication->chassis_odom;
                measured = {odom.pose.x, odom.pose.y, odom.pose.yaw};
                odom_age = std::chrono::duration<double>(now - odom.received).count();
                odom_fresh = odom_age <= config.chassis_cmd.odom_timeout_sec;
            }
            if (odom_fresh && !odom_was_fresh) {
                // odom 恢复：丢弃锁存映射，下一拍用当时的实测位姿重新对齐
                // （重新对齐那一拍误差为 0，不会放出追赶速度）。
                // 底盘本来活跃时下面的停止分支已经重置过一次，这个边沿额外
                // 覆盖「底盘不活跃期间 odom 掉线又恢复」——那段时间里 odom 可能
                // 跳变过，锁存映射已经失效，只是没有停止边沿来触发重置。
                chassis_controller.reset();
                chassis_active = false;
                RCLCPP_INFO(mq02_ros_node->get_logger(),
                            "Retarget chassis relatched: odom recovered");
            }
            odom_was_fresh = odom_fresh;
            const bool target_fresh = has_held_target &&
                now - held_target_at <=
                    std::chrono::duration<double>(config.chassis_cmd.target_hold_timeout_sec);
            const bool chassis_active_now = odom_fresh && target_fresh;
            if (chassis_active_now) {
                const double dt = std::chrono::duration<double>(now - chassis_last_step).count();
                analytic_ik_service::RetargetChassisCommand command;
                if (chassis_controller.update(held_target, measured, dt, command)) {
                    retarget_io.publishChassisVelocity(command);
                    chassis_active = true;
                    chassis_last_step = now;
                }
            } else if (chassis_active) {
                // 不活跃成因（目标过期 / odom 丢）统一成同一条规则：发一条
                // 零速度，然后静默，交给底盘侧的停更看门狗。持续发零会一直
                // 压制共享总线上的其他底盘来源。
                chassis_active = false;
                retarget_io.publishChassisStop();
                // 同时丢弃锁存映射与持有的目标，使下一次使能重新锁存：
                // 底盘目标来自人体在 robot_world 的绝对位置，只有重新锁存才
                // 能把「使能那一刻的人机相对位置」当成新起点。不重置的话第二次
                // 使能会沿用首次使能的映射——人走开又走回后再次使能，机器人会
                // 朝首次使能时它所在的位置自己开回去。重新锁存那一拍误差为 0，
                // 所以不会放出追赶速度。odom 中途掉线不算独立边沿，这里已覆盖。
                chassis_controller.reset();
                has_held_target = false;
                RCLCPP_WARN_THROTTLE(mq02_ros_node->get_logger(), *mq02_ros_node->get_clock(),
                                     2000,
                                     "Retarget chassis stopped: odom=%s(age=%.3fs) target=%s",
                                     odom_fresh ? "fresh" : "stale", odom_age,
                                     target_fresh ? "fresh" : "stale");
            }
        }
        rate.sleep();
    }
    rclcpp::shutdown();
    morphilog::shutdown();
    return 0;
}
}
