#include "transport/ros/skeleton_ros.h"
#include "common/robot_model/global_params.h"

#include <Eigen/Geometry>
#include <Eigen/LU>
#include <filesystem>
#include <cmath>
#include <limits>
#include <set>
#include <stdexcept>

namespace analytic_ik_service {
void RetargetRosInterface::publishChassisVelocity(const RetargetChassisCommand& command)
{
    if (!chassis_publisher_) {
        return;
    }
    geometry_msgs::msg::Twist message;
    message.linear.x = command.body_vx;
    message.linear.y = command.body_vy;
    message.angular.z = command.body_wz;
    // publish 之后才允许重新发停止指令，保证「活跃 -> 不活跃」只发一条零速度。
    chassis_stopped_ = false;
    chassis_publisher_->publish(message);
}

void RetargetRosInterface::publishChassisStop()
{
    if (!chassis_publisher_ || chassis_stopped_) {
        return;
    }
    chassis_publisher_->publish(geometry_msgs::msg::Twist{});
    chassis_stopped_ = true;
}

bool RetargetRosInterface::publish(const RetargetFrame& frame, const RetargetSolution& result,
                                    const human2robot::RobotConstraints& targets,
                                    const Eigen::Vector2f& gripper_positions)
{
    if (!result.valid) {
        reportFailure(frame.header, result.error);
        return false;
    }
    publisher_->publish(makeRetargetMessage(frame.header, result, targets, gripper_positions, config_));
    // Use the same steady-clock receive instant as freshness validation. Stop
    // after publish returns, before diagnostic serialization or solver commit.
    const double receive_to_publish_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - frame.received).count();
    report(frame.header, result.exact ? "exact" : "approximate", &result, RetargetDiagMode::Solved,
           receive_to_publish_ms);
    return true;
}

void RetargetRosInterface::publishGripperOnly(const Eigen::Vector2f& gripper_positions)
{
    // 夹爪事件没有 PICO 源时间戳，用本地时间打戳。这里不得触碰 last_stamp_：
    // 那是源时间戳的单调门控，夹爪帧混进去会让随后合法的参考帧被当作乱序丢掉。
    std_msgs::msg::Header header;
    header.stamp = node_.now();
    publisher_->publish(makeRetargetGripperMessage(header, config_, gripper_positions));
    report(header, "gripper-only", nullptr, RetargetDiagMode::GripperOnly);
}

void RetargetRosInterface::reportFailure(const std_msgs::msg::Header& header, const std::string& reason)
{
    report(header, reason, nullptr);
    RCLCPP_WARN_THROTTLE(node_.get_logger(), *node_.get_clock(), 2000, "Retarget frame skipped: %s", reason.c_str());
}

void RetargetRosInterface::report(const std_msgs::msg::Header& header, const std::string& message,
                                  const RetargetSolution* result, const RetargetDiagMode mode,
                                  std::optional<double> receive_to_publish_ms)
{
    diagnostic_msgs::msg::DiagnosticArray array;
    array.header = header;
    array.header.frame_id = config_.output_frame;
    diagnostic_msgs::msg::DiagnosticStatus status;
    status.name = "human2robot_retarget";
    status.hardware_id = config_.robot_model;
    status.message = message;
    const bool idle = mode == RetargetDiagMode::Idle;
    // 空闲与夹爪单发都是正常输出，不是降级。
    status.level = (idle || mode == RetargetDiagMode::GripperOnly)
        ? 0
        : (!result ? 2 : (result->exact && !result->waist_clamped ? 0 : 1));
    const auto add = [&status](const char* key, auto value) {
        diagnostic_msgs::msg::KeyValue item;
        item.key = key;
        item.value = std::to_string(value);
        status.values.push_back(std::move(item));
    };
    add("status_code", mode == RetargetDiagMode::GripperOnly ? 4
        : (idle ? 3 : (!result ? 0 : (result->exact ? 2 : 1))));
    // 空闲帧仍报 left_enabled/right_enabled（均为 0）；夹爪单发帧不报——它不是
    // 参考帧，没有任何使能信息，报了只会让下游把上一次的读数当成本帧结论。
    if (idle || result) {
        add("left_enabled", result && result->body.enabled.left);
        add("right_enabled", result && result->body.enabled.right);
    }
    if (receive_to_publish_ms) {
        add("receive_to_publish_ms", *receive_to_publish_ms);
    }
    if (result) {
        add("left_exact", result->arms.leftExact);
        add("right_exact", result->arms.rightExact);
        add("left_reach_clamped", result->arms.leftReachClamped);
        add("right_reach_clamped", result->arms.rightReachClamped);
        add("waist_clamped", result->waist_clamped);
        add("requested_waist_height_m", result->requested.waistHeight);
        add("solved_waist_height_m", result->body.waistHeight);
        add("requested_waist_pitch_rad", result->requested.waistPitch);
        add("solved_waist_pitch_rad", result->body.waistPitch);
        add("requested_waist_yaw_rad", result->requested.waistYaw);
        add("solved_waist_yaw_rad", result->body.waistYaw);
        // 连续 IK 重构移除了近似误差幅值，改为独立检查的「是否到达目标」标志。
        add("left_target_reached", result->arms.leftTargetReached);
        add("right_target_reached", result->arms.rightTargetReached);
        add("temporally_smoothed", result->search.temporallySmoothed);
        add("search_budget_exhausted", result->search.budgetExhausted);
        add("solve_ms", result->solve_ms);
    }
    array.status.push_back(std::move(status));
    diagnostics_->publish(array);
}

}  // namespace analytic_ik_service
