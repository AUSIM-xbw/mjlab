#pragma once

#include "preprocess/adapters/skeleton_preprocess.h"
#include "postprocess/skeleton/skeleton_output.h"
#include "runtime/chassis/retarget_chassis.h"

#include <diagnostic_msgs/msg/diagnostic_array.hpp>
#include <geometry_msgs/msg/pose_array.hpp>
#include <geometry_msgs/msg/twist.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <rclcpp/rclcpp.hpp>
#include <trajectory_msgs/msg/joint_trajectory.hpp>

#include <chrono>
#include <mutex>
#include <optional>

namespace analytic_ik_service {

Status adaptPicoFrame(const geometry_msgs::msg::PoseArray& input,
                      const RetargetRuntimeConfig& config, HumanMotionCaptureData& output);

// 诊断类别，是 status_code 与 level 的唯一来源：Solved 下再由 result 细分
// 严格精确/近似（2/1），失败（0）也归在 Solved 里——那时 result 为空。
// Idle = 3，夹爪单发 = 4。集中成一处，避免 level 与 status_code 两套判断各自漂移。
enum class RetargetDiagMode { Solved, Idle, GripperOnly };

class RetargetRosInterface {
public:
    RetargetRosInterface(rclcpp::Node& node, RetargetRuntimeConfig config,
        std::shared_ptr<ik::Preprocess> preprocess = nullptr);
    void reportPreparation(const ik::PreparedInput&);
    std::optional<RetargetFrame> takeFrame();
    bool publish(const RetargetFrame& frame, const RetargetSolution& result,
                 const human2robot::RobotConstraints& targets,
                 const Eigen::Vector2f& gripper_positions);
    // 夹爪事件在本轮没有参考帧发布时走这里。时间戳用本地时间（夹爪事件没有
    // PICO 源时间戳），且不参与源时间戳的单调门控。
    void publishGripperOnly(const Eigen::Vector2f& gripper_positions);
    void reportFailure(const std_msgs::msg::Header& header, const std::string& reason);

    // 底盘速度支链的 I/O。仅在配置 enable 为真时才有订阅与发布者。
    // 非破坏性读取最近一帧 odom：返回 false 表示从未收到，age_sec 是接收年龄。
    bool latestOdom(RetargetChassisPose& pose, double& age_sec) const;
    // 底盘位姿来源的 odom。与 latestOdom 读的是不同订阅：底盘关闭时本路仍要工作。
    bool latestBaseOdom(human2robot::BasePose& pose, double& age_sec) const;
    void publishChassisVelocity(const RetargetChassisCommand& command);
    // 发一条零速度 Twist，用于「活跃 -> 不活跃」的边沿。之后由底盘侧的停更
    // 看门狗接手；持续发零会一直压制共享总线上的其他底盘来源。
    void publishChassisStop();

private:
    void report(const std_msgs::msg::Header& header, const std::string& message,
                const RetargetSolution* result,
                RetargetDiagMode mode = RetargetDiagMode::Solved,
                std::optional<double> receive_to_publish_ms = std::nullopt);
    rclcpp::Node& node_;
    RetargetRuntimeConfig config_;
    std::shared_ptr<ik::Preprocess> preprocess_;
    rclcpp::Subscription<geometry_msgs::msg::PoseArray>::SharedPtr subscription_;
    rclcpp::Publisher<trajectory_msgs::msg::JointTrajectory>::SharedPtr publisher_;
    rclcpp::Publisher<diagnostic_msgs::msg::DiagnosticArray>::SharedPtr diagnostics_;
    // 底盘速度支链仅持有发布状态；odom 数据和锁由 Preprocess 持有。
    bool chassis_stopped_ = false;
    rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_subscription_;
    rclcpp::Publisher<geometry_msgs::msg::Twist>::SharedPtr chassis_publisher_;
    // 底盘位姿来源。与速度支链的 odom 分开，因为底盘关闭时本路仍需工作。
    rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr base_odom_subscription_;
};

}  // namespace analytic_ik_service
