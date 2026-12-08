//
// Created by robot on 2025/12/21.
//

#ifndef ROS_WRAPPER_H
#define ROS_WRAPPER_H

#include "common/robot_model/global_params.h"
#include "preprocess/adapters/analytic_preprocess.h"
#include "preprocess/target_pose_stream_history.h"
#include "common/config/general_config.h"
#include "postprocess/analytic/analytic_postprocess.h"
#include "common/solver_io_description.h"
#include "analytic_ik_service/msg/teacher_ik_result.hpp"
#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/int32_multi_array.hpp>
#include <std_msgs/msg/float64_multi_array.hpp>
#include <Eigen/Dense>
#include <memory>
#include <mutex>
#include <optional>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include <sensor_msgs/msg/joint_state.hpp>
#include <trajectory_msgs/msg/joint_trajectory.hpp>
#include "geometry_msgs/msg/pose_array.hpp"

class MQ02_Ros : public rclcpp::Node
{
public:
    std::shared_ptr<ik::Preprocess> preprocess() const { return preprocess_; }
    bool teacherMode() const noexcept { return teacher_mode_; }
    // Immutable conversion values supplied by Solver::init; no geometry object.
    const ik::WaistIoDescription& waistIo() const { return waist_io_; }
    using BodyStateSnapshot = ik::AnalyticPreprocess::BodyStateSnapshot;
    // 原子读取最近一帧完整反馈及接收时间；默认拒绝最新消息无效的状态。
    // 普通 IK 可显式读取上次完整帧，但必须保留其原年龄和 latest_message_valid。
    bool getBodyStateSnapshot(BodyStateSnapshot& snapshot, bool require_latest_valid = true);

    // reset 独占关节目标时丢弃旧位姿，不消费独立夹爪事件。
    void discardTargetPose();

    // Transition under the pose lock; closing/reopening never consumes grippers.
    void setTargetPoseReceptionEnabled(bool enabled);

    // Install the selected general/auto timeout before input execution starts;
    // invalid values throw without changing the previous setting.
    void configureTargetPoseResync(double timeout_sec);
    void configureTargetPoseJumpFilter(double position_m, double orientation_rad, bool arm_base);
    rclcpp::CallbackGroup::SharedPtr inputCallbackGroup() const { return input_callback_group_; }

    // 旧程序入口仅选择腰部补偿；非法配置抛异常且保留原状态。
    void configureHeadCompensation(bool enabled, const HeadCompensationConfig& config);

    // 在首次发布前安装两个独立开关和共享关节配置。每个目标来源维护独立历史；
    // arm-base 目标仅支持现有酒店几何桥接。非法参数抛异常且不提交配置。
    void configureHeadControl(bool compensate, bool follow,
        const HeadControlConfig& config, const HeadFollowHandConfig& follow_config,
        double resync_timeout_sec = 0.3, bool targets_in_arm_base_link = false);

    using TargetPoseSnapshot = ik::AnalyticPreprocess::TargetPoseSnapshot;
    using ArmTargetHistoryLatch = ik::AnalyticPreprocess::ArmTargetHistoryLatch;
    /**
     * @brief 构造 ROS2 输入/输出节点，复制已校验的转换描述
     *
     * @param node_name ROS2节点名称
     * @param waistConfigYamlPath 腰部配置文件路径
     * @param leftArmConfigYamlPath 左臂配置文件路径
     * @param rightArmConfigYamlPath 右臂配置文件路径
     */
    MQ02_Ros(const std::string& node_name,
             const ik::WaistIoDescription& waist_io,
             const std::string& waistConfigYamlPath,
             const std::string& leftArmConfigYamlPath,
             const std::string& rightArmConfigYamlPath,
             const std::vector<std::string>& targetPoseTopics,
             const std::vector<std::string>& targetGripperTopics,
             const std::string& bodyStateTopic,
             const std::string& ikJointCmdTopic,
             const std::string& ikJointTrajectoryCmdTopic,
             const std::string& ikResultTopic,
             float targetPoseZOffset,
             bool enableModelInput = false);

    MQ02_Ros(const std::string& node_name,
             const ik::WaistIoDescription& waist_io,
             const YAML::Node& config,
             const std::vector<std::string>& targetPoseTopics,
             const std::vector<std::string>& targetGripperTopics,
             const std::string& bodyStateTopic,
             const std::string& ikJointCmdTopic,
             const std::string& ikJointTrajectoryCmdTopic,
             const std::string& ikResultTopic,
             float targetPoseZOffset,
             bool enableModelInput = false);

    /**
     * @brief 一次性取出最新目标位姿快照。
     *
     * @return true 表示有一条尚未处理的 /target_pose；false 表示主循环不应计算或发布。
     */
    bool takeTargetPose(TargetPoseSnapshot& snapshot);

    /**
     * @brief 等待新 pose 或本轮兜底截止时间，不消费缓存、不执行求解。
     * @param deadline steady_clock 绝对截止时间，通常为本轮起点加配置周期。
     * @return true 表示任一来源有待处理 pose；false 表示超时仍无目标。
     * 仅供求解线程调用；接收 executor 必须独立运行。等待期间释放缓存锁，
     * 返回后仍由 takeTargetPose() 按既有来源顺序取快照。
     */
    bool waitForTargetPoseUntil(std::chrono::steady_clock::time_point deadline);

    /**
     * @brief 一次性取出最新夹爪目标。
     *
     * @return true 表示取出一条可单发的夹爪事件；false 表示无事件或仍在 40 ms 合帧窗口内。
     */
    bool takeTargetGripper(Eigen::Vector2f& target_gripper);
    bool takeTargetGripper(Eigen::Vector2f& target_gripper, bool& from_model);

    bool getInitialBodyState(Eigen::VectorXf& waist_joint_state,
                             Eigen::VectorXf& left_joint_state,
                             Eigen::VectorXf& right_joint_state);

    bool getCurrentBodyState(Eigen::VectorXf& waist_joint_state,
                             Eigen::VectorXf& left_joint_state,
                             Eigen::VectorXf& right_joint_state);

    // 统一发布出口；非法关节尺寸/配置不发布。有 source_stamp 时原样透传
    // （包括零值），否则使用本次事件时间，供 reset/初始化/夹爪单发调用。
    // 两类消息和单点绝对时间共享同一个 stamp，不读取仍在更新的目标缓存。
    void publish_joint_cmd(float waist_height,
                           float waist_pitch,
                           float waist_yaw,
                           const Eigen::VectorXf& left_joint_cmd,
                           const Eigen::VectorXf& right_joint_cmd,
                           float left_gripper_cmd, float right_gripper_cmd,
                           bool enable_left, bool enable_right,
                           bool from_model = false,
                           const std::optional<builtin_interfaces::msg::Time>& source_stamp = std::nullopt);

    // 返回是否完成发布，供主循环在发布后提交连续性历史；非法尺寸/配置返回 false。
    bool publish_target_joint_cmd(const TargetPoseSnapshot& snapshot,
                                  float waist_height,
                                  float waist_pitch,
                                  float waist_yaw,
                                  const Eigen::VectorXf& left_joint_cmd,
                                  const Eigen::VectorXf& right_joint_cmd,
                                  float left_gripper_cmd,
                                  float right_gripper_cmd,
                                  bool left_ik_success,
                                  bool right_ik_success,
                                  // 逐关节强制有效掩码，仅用于被动求解或 reset hold 值。
                                  // 主动模式未提供的姿态仍须按轴输出 NaN，不能因为
                                  // Waist1 固定在 home 就误放行 Waist2/3。
                                  std::array<bool, SIZE_WAIST> force_waist_valid =
                                      {false, false, false},
                                  // 仅被动腰部 held arm 使用。该侧没有本帧操作员目标，
                                  // 但必须发布 IK 补偿以抵消腰部运动；主动/hold 缺省全 false。
                                  std::array<bool, 2> force_arm_valid = {false, false},
                                  // 同一次 step 返回的原始操作手 body 系位置。
                                  // arm-base 模式缺失时不猜测变换；不以 IK 成败筛选。
                                  const std::array<Eigen::Vector3f, 2>* body_hand_positions = nullptr,
                                  builtin_interfaces::msg::Time* trajectory_stamp = nullptr);

    void publish_gripper_cmd(float left_gripper_cmd, float right_gripper_cmd,
                             bool from_model = false);

    void publish_ik_result(bool left_success, bool right_success, bool from_model = false);
    void publishTeacherIkResult(const builtin_interfaces::msg::Time& target_stamp,
        const std::array<bool, 2>& arm_success,
        const std::optional<builtin_interfaces::msg::Time>& trajectory_stamp,
        const std::string& reason = {});

private:
    const ik::WaistIoDescription waist_io_;
    const bool teacher_mode_;
    ik::postprocess::AnalyticPostprocess postprocess_;
    /**
     * @brief 订阅 /target_pose 话题的回调函数
     *
     * @param msg 接收到的PoseArray消息
     */
    void target_pose_callback(const geometry_msgs::msg::PoseArray::SharedPtr msg,
                               bool from_model = false);

    /**
     * @brief 订阅 /target_gripper 话题的回调函数
     *
     * @param msg 接收到的JointState消息
     */
    void target_gripper_callback(const sensor_msgs::msg::JointState::SharedPtr msg, bool from_model = false);
    void model_gripper_callback(const std_msgs::msg::Float64MultiArray::SharedPtr msg);

    void body_state_callback(const sensor_msgs::msg::JointState::SharedPtr msg);

    // 唯一消息生成出口。试算头部副本，仅在对应来源发布后提交历史；
    // gripper_only 不消费/复用目标，也不改变主导手和头部历史。
    bool publishJointCommand(float waist1, float waist2, float waist3,
        const Eigen::VectorXf& left_joint_cmd, const Eigen::VectorXf& right_joint_cmd,
        float left_gripper_cmd, float right_gripper_cmd,
        bool enable_left, bool enable_right, bool from_model,
        const HeadFollowTarget* head_target, bool gripper_only,
        const std::optional<builtin_interfaces::msg::Time>& source_stamp = std::nullopt,
        builtin_interfaces::msg::Time* trajectory_stamp = nullptr);

    // 用原始 EE 点构造兴趣目标；arm-base 模式通过同轮反馈腰位变到 body 系。
    // 无可信坐标的手保持无效，不使用 held FK 或 IK 的腕点代替。
    HeadFollowTarget headFollowTarget(const TargetPoseSnapshot& snapshot,
        const std::array<Eigen::Vector3f, 2>* body_hand_positions) const;

    void initializeRosInterfaces(
        const std::vector<std::string>& targetPoseTopics,
        const std::vector<std::string>& targetGripperTopics,
        const std::string& bodyStateTopic,
        const std::string& ikJointCmdTopic,
        const std::string& ikJointTrajectoryCmdTopic,
        const std::string& ikResultTopic,
        bool enableModelInput);

    // ROS2订阅者
    std::vector<rclcpp::Subscription<geometry_msgs::msg::PoseArray>::SharedPtr> target_pose_subscriptions_;
    std::vector<rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr> target_gripper_subscriptions_;
    rclcpp::Subscription<std_msgs::msg::Float64MultiArray>::SharedPtr model_gripper_subscription_;
    rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr body_state_subscription_;

    // ROS2 publisher
    rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr ik_joint_cmd_publisher_;
    rclcpp::Publisher<trajectory_msgs::msg::JointTrajectory>::SharedPtr ik_joint_trajectory_cmd_publisher_;
    rclcpp::Publisher<std_msgs::msg::Int32MultiArray>::SharedPtr ik_result_publisher_;
    rclcpp::Publisher<analytic_ik_service::msg::TeacherIkResult>::SharedPtr teacher_result_pub_;
    rclcpp::Publisher<trajectory_msgs::msg::JointTrajectory>::SharedPtr model_trajectory_publisher_;
    rclcpp::Publisher<std_msgs::msg::Int32MultiArray>::SharedPtr model_result_publisher_;

    rclcpp::CallbackGroup::SharedPtr input_callback_group_;
    std::shared_ptr<ik::Preprocess> preprocess_;
    ik::AnalyticPreprocess& inputs() const {
        return static_cast<ik::AnalyticPreprocess&>(*preprocess_->adapter("analytic"));
    }
    // 头部配置和发布状态不占用反馈缓存锁；回调只存原始目标，不操作状态机。
    std::mutex head_control_mutex_;
};

#endif //ROS_WRAPPER_H
