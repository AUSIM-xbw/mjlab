#pragma once
#include "transport/ros/analytic_ros.h"
#include "common/config/general_config.h"
#include <rclcpp_action/rclcpp_action.hpp>
#include "morphi_msgs/action/reset_to_home.hpp"
namespace ik::runtime {
using ResetToHome = morphi_msgs::action::ResetToHome;
using GoalHandleResetToHome = rclcpp_action::ServerGoalHandle<ResetToHome>;
struct ResetExecutionState {
    enum class Stage { Idle, Running };

    Stage stage = Stage::Idle;
    std::chrono::steady_clock::time_point start_time;
    double duration_sec = 0.0;
    double timeout_sec = 0.0;
    uint64_t last_feedback_sequence = 0;
    int settled_samples = 0;

    Eigen::VectorXf start_waist_qpos = Eigen::VectorXf::Zero(SIZE_WAIST);
    Eigen::VectorXf start_left_qpos = Eigen::VectorXf::Zero(SIZE_LEFT_ARM);
    Eigen::VectorXf start_right_qpos = Eigen::VectorXf::Zero(SIZE_RIGHT_ARM);
    float start_left_gripper = 1.0f;
    float start_right_gripper = 1.0f;

    std::shared_ptr<GoalHandleResetToHome> goal_handle;
};

// 控制循环允许短暂调度抖动；超过 200 ms 的反馈不能证明当前到位。
constexpr auto kResetFeedbackMaxAge = std::chrono::milliseconds(200);
constexpr int kResetSettledSamples = 5;

struct ResetErrors {
    float angular = std::numeric_limits<float>::quiet_NaN();
    float lift = std::numeric_limits<float>::quiet_NaN();
    bool fresh = false;
};


bool convertWaistCommandToPublishInput(const Eigen::VectorXf&, const std::vector<int>&, Eigen::VectorXf&);
bool convertWaistCommandToPublishInput(const std::array<float, SIZE_WAIST>&, const std::vector<int>&, Eigen::VectorXf&);
ResetErrors measureResetErrors(const MQ02_Ros::BodyStateSnapshot&, const MQ02GeneralConfig&, bool);
std::shared_ptr<ResetToHome::Result> makeResetResult(const std::string&, const ResetErrors&, bool);
rclcpp_action::GoalResponse handle_reset_goal(
    const rclcpp_action::GoalUUID&,
    std::shared_ptr<const ResetToHome::Goal> goal,
    ResetExecutionState& reset_state,
    const rclcpp::Logger& logger);

rclcpp_action::CancelResponse handle_reset_cancel(
    const std::shared_ptr<GoalHandleResetToHome> goal_handle,
    const rclcpp::Logger& logger);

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
    const rclcpp::Logger& logger);


}
