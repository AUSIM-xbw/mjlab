#ifndef VISERVO_CHAIN_H
#define VISERVO_CHAIN_H

#include <memory>
#include <atomic>
#include <mutex>
#include <functional>
#include <array>
#include <unordered_map>
#include <unordered_set>
#include <string>

#include <rclcpp/rclcpp.hpp>
#include <Eigen/Geometry>

#include "mpc_common.h"
#include "work_chain_state_machine.h"
#include "four_wis_kinematics.h"
#include "direct_cmd_vel_smoother.h"
#include "viservo_body_command_limiter.h"
#include "sensor_msgs/msg/joint_state.hpp"
#include "geometry_msgs/msg/twist.hpp"
#include "trajectory_msgs/msg/joint_trajectory.hpp"
#include "force_control/trajectory_processor.hpp"
#include "force_control/forcectrl_processor.hpp"

// ==================== 参数结构 ====================
// 注：JointLimitConfig 和 FeedbackSnapshot 在 mpc_common.h 中定义，此处直接使用。

enum class UpperBodyControlMode {
    kPd,
    kForce,
};

struct ViservoParams {
    UpperBodyControlMode upper_body_control_mode = UpperBodyControlMode::kPd;
    // ---- viservo 自身参数 ----
    double body_velocity_feedback_kp = 3.0;   // 上肢 PD 增益（P 项）
    double body_velocity_feedback_kd = 0.0;   // 上肢 PD 增益（D 项）
    double wb_dt = 0.01;                      // 限位预测用 dt（复用 wb_dt）
    double chassis_cmd_timeout_sec = 1.0;     // 底盘超时
    DirectCmdVelSmootherConfig direct_cmd_vel_smoothing;
    double cmd_vel_linear_deadband = 0.0;
    double cmd_vel_angular_deadband = 0.0;

    // 上肢独立限位表（数值复用 whole_body_mpc.joint_limits）
    std::unordered_map<std::string, JointLimitConfig> body_joint_limit_map;
    std::unordered_set<std::string> trajectory_owned_joints;
    bool external_trajectory = false; // controller owns the common absolute-time executor

    // ---- 底盘逆解参数（复用 controller_stage2，与 DDR/WB 同源）----
    double chassis_length = 0.35;
    double chassis_width = 0.33;
    double wheel_radius = 0.075;
    double vx_limit = 0.5;
    double vy_limit = 0.5;
    double omega_z_limit = 1.5;
    int omega_z_direction_sign = 1;
    std::array<int, 4> hub_velocity_direction_signs = {1, -1, -1, 1};
    double steer_vel_ctrl_kp = 6.0;
    double steer_vel_ctrl_kd = 0.5;
    double steer_max_velocity_rad_s = 6.283;
    double steer_static_hold_error_deadband = 0.001;
    double steer_static_hold_target_delta_threshold = 0.000001;
    double chassis_goal_deadzone_radius_xy = 0.02;
    double chassis_goal_deadzone_yaw_deg = 5.0;
    std::array<std::pair<double, double>, 4> steer_limits;
};

struct ViservoPubHandles {
    rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr body_cmd_pub;
    rclcpp::Publisher<geometry_msgs::msg::Twist>::SharedPtr    cmd_vel_pub;
};

struct ViservoInput {
    bool model_ik_selected = false;
    bool has_body_state = false;
    const std::unordered_map<std::string, double>* body_state_pos_map = nullptr;
    uint8_t fsm_state_code = 0;  // solveLoop 每帧锁读 Global_FsmState_ 后传入
};

// ==================== VIservo_chain 类 ====================

class VIservo_chain {
public:
    // 构造函数（8 参数）
    VIservo_chain(const ViservoParams& params,
                  const ViservoPubHandles& pubs,
                  rclcpp::Clock::SharedPtr clock,
                  rclcpp::Logger logger,
                  WorkChainStateMachine& state_machine,
                  std::function<void()> on_transition,
                  std::unique_ptr<TrajectoryProcessor> trajectory_processor = nullptr);

    ~VIservo_chain() = default;

    // ---- viservo 允许态集合判定（静态，编译期固定，无锁安全）----
    static bool isAcceptableFsmState(uint8_t state_code);

    // ---- 主线程：校验函数（回调里调用）----
    bool validateCmdVel(const geometry_msgs::msg::Twist& in,
                        geometry_msgs::msg::Twist& out);
    // 接收上游已解好的关节角轨迹：NaN 关节丢弃、限位 clamp、只保留首点（约定单点）。
    bool validateIkJointTrajectory(const trajectory_msgs::msg::JointTrajectory& in,
                                   trajectory_msgs::msg::JointTrajectory& out);
    bool trajectoryControlEnabled() const noexcept;
    bool trajectoryOwnsJoint(const std::string& joint_name) const noexcept;
    const std::unordered_set<std::string>& trajectoryOwnedJoints() const noexcept {
        return p_.trajectory_owned_joints;
    }
    void ingestTrajectoryRawIk(const trajectory_msgs::msg::JointTrajectory& in);
    void ingestTrajectoryRawBodyState(const sensor_msgs::msg::JointState& in);
    bool stripTrajectoryOwnedJoints(trajectory_msgs::msg::JointTrajectory& trajectory) const;
    void applyTrajectoryLifecycleRequests();

    // ---- 解算线程 ----
    // ingest：主线程经 MpcController 收件箱 → solveLoop 调用，把数据搬进 pending（对称 WB/DDR）。
    void ingestCmdVel(const geometry_msgs::msg::Twist& v);
    void ingestIkJointPosition(const trajectory_msgs::msg::JointTrajectory& t);
    // activateIfReady：无参，对称 WB/DDR。FsmState 门控 + IDLE→ACTIVE 切态 + pending→running 提升（无时间门控）。
    void activateIfReady(const ViservoInput& in);
    // resetPending：清两路 pending（对称 WB/DDR resetPending）。
    void resetPending();
    // setLastBodyCmdPoint：接收发布线程记录的上次 body point（对称 WB）
    void setLastBodyCmdPoint(const sensor_msgs::msg::JointState& p);
    void tick(const ViservoInput& in);

    // ---- 发布线程 ----
    void readControlInto(sensor_msgs::msg::JointState& body_cmd,
                         geometry_msgs::msg::Twist& cmd_vel,
                         const FeedbackSnapshot& fb);
    void readControlInto(sensor_msgs::msg::JointState& body_cmd,
                         geometry_msgs::msg::Twist& cmd_vel,
                         const FeedbackSnapshot& fb,
                         force_control::BodyCmdAux& body_cmd_aux);

    // ---- 状态转移时清场 ----
    void clearPlan();

private:
    // ==================== 参数 & 发布句柄 ====================
    const ViservoParams p_;
    const ViservoPubHandles pubs_;
    rclcpp::Clock::SharedPtr clock_;
    rclcpp::Logger logger_;

    // ==================== 状态机引用 ====================
    WorkChainStateMachine& state_machine_;
    std::function<void()> on_transition_;
    std::unique_ptr<TrajectoryProcessor> trajectory_processor_;
    // Bit 0: activate; bit 1: reset. A later activation must preserve a queued reset.
    std::atomic<int> trajectory_lifecycle_request_{0};
    std::shared_ptr<const trajectory_msgs::msg::JointTrajectory> model_force_running_target_;
    // Publish-thread-only identity of the last submitted MODEL sample.
    std::shared_ptr<const trajectory_msgs::msg::JointTrajectory> model_force_submitted_target_;

    // ==================== 数据槽（pending/running，对称 WB/DDR）====================
    // 解算线程独占。pending 由 ingest 写、activateIfReady 提升后失活；running 被 tick 读。
    // update_sec 记上次写入时刻（cmd_vel 用于底盘超时；关节角不判超时）。
    ViservoSlot<geometry_msgs::msg::Twist>                  cmd_vel_pending_;
    ViservoSlot<geometry_msgs::msg::Twist>                  cmd_vel_running_;
    ViservoSlot<trajectory_msgs::msg::JointTrajectory>     ik_joint_position_viservo_pending_;
    ViservoSlot<trajectory_msgs::msg::JointTrajectory>     ik_joint_position_viservo_running_;

    // ==================== 控制 plan（解算线程写，发布线程读）====================
    std::shared_ptr<ViservoControlPlan> current_plan_;
    mutable std::mutex plan_mutex_;

    // ==================== 解算线程独占：来自发布线程 inbox 的上次 body point（对称 WB）====================
    sensor_msgs::msg::JointState last_body_cmd_point_;
    bool has_last_body_cmd_point_ = false;

    // ==================== 发布线程独占：舵轮历史 + last_body_cmd_pos_ + PD 状态 ====================
    std::array<double, 4> last_steer_position_rad_ = {0, 0, 0, 0};
    std::array<double, 4> last_steer_position_error_rad_ = {0, 0, 0, 0};
    bool has_steer_target_history_ = false;
    ViservoBodyCommandLimiter body_command_limiter_;
    std::atomic<bool> body_command_limiter_reset_requested_{false};

    // Four-wheel independent steering kinematics solver
    std::unique_ptr<mpc_controller::FourWISKinematics> kinematics_;
    DirectCmdVelSmoother direct_cmd_vel_smoother_;
    std::atomic<bool> direct_cmd_vel_reset_requested_{false};

    // ==================== 私有辅助函数 ====================
    // 从 last_body_cmd_point_ 构造 ref_point（保持上次指令位置）
    void buildRefPointFromLastCmd(const ViservoInput& in,
                                  sensor_msgs::msg::JointState& ref_point);
    // 从 body_state 构造 ref_point（候选关节中有反馈的）- 兜底
    void writeStandstillRefPoint(const ViservoInput& in,
                                 sensor_msgs::msg::JointState& ref_point);

    // 发布线程（viservo 自己的副本，零跨类调用）
    void buildBodyCmdFromPoint(const sensor_msgs::msg::JointState& ref_point,
                               sensor_msgs::msg::JointState& body_cmd,
                               const FeedbackSnapshot& fb);
    void fillBodyCmdChassisFromVW(const geometry_msgs::msg::Twist& cmd_vel,
                                  sensor_msgs::msg::JointState& body_cmd,
                                  const FeedbackSnapshot& fb);
};

#endif // VISERVO_CHAIN_H
