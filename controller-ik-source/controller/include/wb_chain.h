#ifndef _WB_CHAIN_H_
#define _WB_CHAIN_H_

#include <vector>
#include <string>
#include <array>
#include <mutex>
#include <atomic>
#include <unordered_map>
#include <utility>

#include <rclcpp/rclcpp.hpp>
#include <Eigen/Eigen>

#include "mpc_common.h"
#include "work_chain_state_machine.h"
#include "four_wis_kinematics.h"
#include "direct_cmd_vel_smoother.h"
#include "wb_trajectory_manager.h"
#include "wb_relative_frame.h"
#include <unordered_set>
#include "trajectory_msgs/msg/joint_trajectory.hpp"
#include "std_msgs/msg/int8.hpp"
#include "sensor_msgs/msg/joint_state.hpp"
#include "geometry_msgs/msg/twist.hpp"
#include "nav_msgs/msg/path.hpp"
class WbCommandPublisher;
class WbMpcSolver;
class WbMpcProblemBuilder;
class WbTrajectoryValidator;
class WbJerkMpc;
class TrajectoryProcessor;
namespace force_control { struct BodyCmdAux; }

// Read-only parameters for the whole-body chain.
struct WbParams {
    double wb_dt = -1.0;
    int    wb_T = 1;
    // Startup-only input timing policy for WB jerk MPC. Legacy WB ignores it.
    bool jerk_use_trajectory_time_intervals = true;
    double jerk_default_point_dt_sec = 1.0 / 30.0;
    double jerk_min_point_dt_sec = 0.001;
    double jerk_max_point_dt_sec = 1.0;
    int    wb_max_iter = 0;
    double wb_max_mpc_time = 10.0;
    double wb_du_threshold = -1.0;
    int    delay_num = 0;
    double body_velocity_feedback_kp = 3.0;
    double body_velocity_feedback_kd = 0.0;   // 上肢 PD 增益（D 项）
    int    wb_gripper_lookahead_steps = 0;   // 夹爪预瞄步数（提前读取未来N步的位置和速度指令）
    bool   wb_immediate_control_enabled = false;
    int    wb_traj_lookahead_points = 0;      // 接收轨迹时丢弃前 N 个 point
    int    wb_plan_extra_lookahead_steps = 0; // 发布侧从 plan 中额外预瞄 N 步
    // 轨迹结束判定的两个独立时间偏置（相对 total_duration，单位秒，可为负）
    double wb_finish_sign_time_offset = 1.0;       // finish_sign 发布时机偏置
    double wb_state_transition_time_offset = 1.0;  // 状态机切回 IDLE 的时机偏置
    double wb_deadzone_scale_switch_time_offset = 1.0;  // 底盘死区放大触发时机偏置（相对 total_duration，单位秒）
    // delta-U chassis accel/angular-accel limits (WB-owned, decision #4)
    double max_accel_x = 0.0;   // WB 底盘 x 方向线加速度上限
    double max_accel_y = 0.0;   // WB 底盘 y 方向线加速度上限
    double max_domega = 0.0;
    DirectCmdVelSmootherConfig direct_cmd_vel_smoothing;
    double cmd_vel_linear_deadband = 0.0;   // WB 发布前底盘线速度死区，单位 m/s
    double cmd_vel_angular_deadband = 0.0;  // WB 发布前底盘角速度死区，单位 rad/s
    bool relative_mode_enabled = false;
    // WB cost weights
    std::vector<double> wb_chassis_matrix_q, wb_chassis_matrix_r, wb_chassis_matrix_rd;
    std::vector<double> wb_arm_matrix_q, wb_arm_matrix_r, wb_arm_matrix_rd;
    std::vector<double> wb_arm_matrix_q_terminal;
    // Gripper cost weights (independent from arm)
    std::vector<double> wb_gripper_matrix_q, wb_gripper_matrix_r, wb_gripper_matrix_rd;
    std::vector<double> wb_gripper_matrix_q_terminal;

    // Gripper staged weights (optional): enables three-stage weight strategy
    bool wb_gripper_enable_staged = true;  // Default: enable three-stage mode
    std::vector<int> wb_gripper_stage_boundaries;  // Stage boundaries [a, b]
    std::vector<double> wb_gripper_matrix_q_stage_0;  // Stage 0 weights
    std::vector<double> wb_gripper_matrix_q_stage_1;  // Stage 1 weights
    std::vector<double> wb_gripper_matrix_q_stage_2;  // Stage 2 weights

    // Joint limits
    std::unordered_map<std::string, JointLimitConfig> body_joint_limit_map;
    bool wb_limits_ready = false;
    // Applied to the complete /mpc_trajectory input before ownership dispatch. MPC
    // solve/output constraints continue to use body_joint_limit_map.
    bool callback_use_comm_proxy_position_limits = false;
    std::unordered_map<std::string, std::pair<double, double>>
        callback_comm_proxy_position_limit_map;
    // Chassis inverse-kinematics params (WB-owned copy)
    double chassis_length = 0.35, chassis_width = 0.33, wheel_radius = 0.075;
    double vx_limit = 0.5, vy_limit = 0.5, omega_z_limit = 1.5;
    double omega_z_direction_sign = 1.0;
    std::array<int, 4> hub_velocity_direction_signs = {1, -1, -1, 1};
    double steer_vel_ctrl_kp = 6.0, steer_vel_ctrl_kd = 0.5;
    double steer_max_velocity_rad_s = 6.283;
    double steer_static_hold_error_deadband = 0.001;
    double steer_static_hold_target_delta_threshold = 0.000001;
    std::array<std::pair<double, double>, 4> steer_limits =
        {{{-2.3, 2.3}, {-2.3, 2.3}, {-2.3, 2.3}, {-2.3, 2.3}}};
};

struct WbPubHandles {
    rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr body_cmd_pub;            // shared with DDR
    rclcpp::Publisher<geometry_msgs::msg::Twist>::SharedPtr    cmd_vel_pub;             // shared with DDR
    rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr          ref_path_pub;            // shared with DDR
    rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr          whole_body_base_path_pub; // WB-only
    rclcpp::Publisher<std_msgs::msg::Int8>::SharedPtr         finish_sign_pub;          // Int8(1) on finish
};

// Per-tick external inputs.
struct WbInput {
    bool has_odom = false;
    bool has_body_state = false;
    uint8_t fsm_state_code = 0;
    const std::unordered_map<std::string, double>* body_state_pos_map = nullptr;
    const FeedbackSnapshot* feedback = nullptr;
};

// Emergency stop trajectory input.
struct EmergencyStopInput {
    // 底盘相关（可选）
    bool has_chassis = false;
    double vx_map = 0.0, vy_map = 0.0, w_map = 0.0;  // map 系速度

    // 必需数据
    double odom_x = 0.0, odom_y = 0.0, odom_yaw = 0.0;  // map 系位置
    std::unordered_map<std::string, double> body_state_pos;
    std::unordered_map<std::string, double> body_state_vel;
};

class WbChain {
    public:
        WbChain(const WbParams& params,
                const WbPubHandles& pubs,
                rclcpp::Clock::SharedPtr clock,
                rclcpp::Logger logger,
                WorkChainStateMachine& state_machine,
                std::atomic<int>& chassis_goal_deadzone_scale_x10,
                std::function<void()> on_transition,
                const WbRelativeFrame* relative_frame = nullptr,
                rclcpp::Node* force_node = nullptr,
                const std::unordered_set<std::string>* external_trajectory_owned = nullptr);
        ~WbChain();
        void observeBatchBodyState(const sensor_msgs::msg::JointState& state);
        bool batchControlEnabled() const { return batch_processor_ != nullptr; }
        bool batchControlActive() const { return batch_running_.load(); }
        const std::unordered_set<std::string>& batchOwnedJoints() const { return batch_owned_; }
        double batchControlPeriod() const { return batch_control_period_; }
        void setExternalTrajectoryElapsed(double elapsed) { external_elapsed_.store(elapsed); }


        // Solve thread: parse + validate + normalize + publish whole_body_base_path.
        // Clamps msg in place before dispatch; callers must provide an owned copy.
        // Touches no solve-thread-owned state. Returns false on reject.
        bool validateTraj(const trajectory_msgs::msg::JointTrajectory::SharedPtr msg,
                          WbRuntimeData& out, double& start_sec_out);
        // WB 执行期 IK 覆盖消息校验：丢 NaN/Inf 关节、丢无限位条目、clamp、只取单点、velocity 补齐
        bool validateWbIkJointTrajectory(const trajectory_msgs::msg::JointTrajectory& in,
                                          trajectory_msgs::msg::JointTrajectory& out);
        // Solve thread: signature compare + solver reset + store pending_.
        void ingestPending(const WbRuntimeData& data, double start_sec);
        // Solve thread: 消费 IK override inbox → ik_override_pending_（覆盖式，任何时刻都调用）
        void ingestIkOverride(const std::shared_ptr<trajectory_msgs::msg::JointTrajectory>& ik);

        // Activation gating and execution.
        ActivateResult activateIfReady(double now_sec, bool has_odom, bool has_body_state,
                                       const WbInput& input = {});
        // Solve thread: 激活 IK override（WB_ACTIVE 时提升 pending→active，非 WB_ACTIVE 时清空 pending）
        void activateIkOverride();
        bool pendingReady(double now_sec) const {
            return trajectory_manager_.pendingReady(now_sec);
        }
        void resetPending() { trajectory_manager_.resetPending(); }
        void resetHolding() { trajectory_manager_.resetHolding(); }
        void clearPlans();

        // Inject state snapshots.
        void setSolveInputState(const MPCState& s) { solve_input_state_ = s; }
        void setPublishInputState(const MPCState& s) { publish_input_state_ = s; }

        // Solve thread: receive last published body point from inbox (strips chassis joints).
        void setLastBodyCmdPoint(const sensor_msgs::msg::JointState& p) {
            last_body_cmd_point_ = p; has_last_body_cmd_point_ = true;
        }

        // Main thread: reverse chassis velocity from last published chassis command.
        // Thread-safe: only reads p_ (const params), no writes to WbChain internal state.
        // Precondition: chassis_cmd must be non-null and contain all 8 chassis motors.
        void reverseChassisVelocity(
            const std::shared_ptr<sensor_msgs::msg::JointState>& chassis_cmd,
            double& vx_out, double& vy_out, double& w_out);

        // Getters for parameters (thread-safe, p_ is const after construction)
        const WbParams& getParams() const { return p_; }

        // Main thread: build emergency stop trajectory.
        // Thread-safe: only reads p_ (const params), no writes to WbChain internal state.
        // Returns a complete trajectory with deceleration + hold phases.
        trajectory_msgs::msg::JointTrajectory buildEmergencyStopTrajectory(
            const EmergencyStopInput& input);

        // Normal WB tick: solve + store WbControlPlan atomically.
        void tick(const WbInput& input);
        // Hold tick: prepareHold + solve + store WbControlPlan (is_hold=true).
        void holdTick(const WbInput& input);

        // Publish thread: read plan, apply limit check + chassis IK with fresh feedback.
        void readControlInto(sensor_msgs::msg::JointState& body_cmd,
                             geometry_msgs::msg::Twist& cmd_vel,
                             const FeedbackSnapshot& fb,
                             force_control::BodyCmdAux* aux = nullptr);
        // Publish thread: upper hold (same as readControlInto on hold plan, drop chassis).
        void readHoldControlInto(sensor_msgs::msg::JointState& body_cmd,
                                 const FeedbackSnapshot& fb);

        // Emergency stop (1:1 migration: WB side currently a no-op placeholder).
        void emergencyStop();

        // Getters for MpcController::logPipelineState.
        bool   hasLastBodyCmdPoint() const { return has_last_body_cmd_point_; }
        bool   hasActivePlan() const;
        bool   pendingValid() const { return trajectory_manager_.pendingValid(); }
        double pendingStartTimeSec() const {
            return trajectory_manager_.pendingStartTimeSec();
        }
        double runningStartTimeSec() const {
            return trajectory_manager_.runningStartTimeSec();
        }

        // Publish thread: read the active trajectory endpoint in the global odom frame.
        // Returns false (and leaves args untouched) when no goal is available
        // (arm-only trajectory, hold plan, or no plan yet).
        bool getActiveGoal(double& x, double& y, double& yaw) const;
        size_t activeJointsSize() const;

    private:
        void clearPlanSnapshots();
        bool tickForceLifecycle(const WbInput& input);
        FeedbackSnapshot solveFeedback(const WbInput& input) const;
        WbRuntimeData forceReference(const WbRuntimeData& runtime) const;
        bool submitForceReference(const PendingData<WbRuntimeData>& reference,
                                  const FeedbackSnapshot& feedback);
        void storeForceReferenceMetadata();
        void normlize_theta(double& th);
        double unwrapAngleNear(double angle, double reference);
        // Solve side: produce plan from wb_exec.
        bool runWholeBodyMpcSolve(const PendingData<WbRuntimeData>& wb_exec,
                                  bool is_hold, const WbInput& input);
        // Solve side: on solve failure, write a hold-in-place plan (arm joints hold at measured
        // body_state position with zero velocity; chassis u=0) so the publish thread does not
        // starve on a stale/absent plan.
        void writeStandstillPlan(const PendingData<WbRuntimeData>& wb_exec,
                                   bool is_hold, const WbInput& input, double solve_time);
        void getWholeBodyRefPoints(const PendingData<WbRuntimeData>& wb_exec, const int T,
                                   bool is_hold, const WbInput& input);
        bool buildWholeBodyActiveJointList(const WbRuntimeData& wb_runtime, const WbInput& input);
        bool prepareHoldWholeBodyTrajectoryFromLastPublished(WbRuntimeData& hold_runtime);
        bool buildWholeBodyBodyReferencePoint(
            const WbRuntimeData& wb_runtime,
            const trajectory_msgs::msg::JointTrajectoryPoint& execution_point,
            sensor_msgs::msg::JointState& body_reference_point,
            std::string& fail_reason) const;
        bool buildWholeBodyReferenceSequences(
            const WbRuntimeData& wb_runtime,
            int horizon,
            int base_index,
            int state_dim,
            Eigen::VectorXd& state_reference,
            Eigen::VectorXd& control_reference,
            std::string& fail_reason);
        bool solveWholeBodyMpc(
            int horizon,
            const PendingData<WbRuntimeData>& wb_exec,
            const WbInput& input,
            Eigen::MatrixXd& u_seq_out,
            Eigen::MatrixXd& x_seq_out,
            sensor_msgs::msg::JointState& body_ref_point_out,
            std::string& fail_reason);
        void DebugPublishWholeBodyFailSign(const std::string& tag);

        WbParams p_;
        WbPubHandles pubs_;
        rclcpp::Clock::SharedPtr clock_;
        rclcpp::Logger logger_;
        WorkChainStateMachine& state_machine_;
        std::atomic<int>& chassis_goal_deadzone_scale_x10_;  // MpcController 拥有，10=1.0
        const WbRelativeFrame* relative_frame_ = nullptr;

        // Intermediates (solve-thread exclusive)
        std::vector<TrajPoint> P_;
        std::vector<std::string> wb_active_joints_;
        std::vector<std::string> qp_joint_order_;
        std::unordered_map<std::string, int> qp_joint_to_idx_;
        std::vector<Eigen::VectorXd> wb_output_buff_;
        std::unique_ptr<WbMpcSolver> mpc_solver_;
        std::unique_ptr<WbMpcProblemBuilder> problem_builder_;
        std::unique_ptr<WbTrajectoryValidator> trajectory_validator_;
        WbTrajectoryManager trajectory_manager_;
        std::unique_ptr<WbJerkMpc> jerk_processor_;
        std::unique_ptr<TrajectoryProcessor> batch_processor_;
        std::unordered_set<std::string> external_trajectory_owned_;
        std::atomic<bool> external_only_running_{false};
        std::atomic<double> external_elapsed_{std::numeric_limits<double>::quiet_NaN()};
        std::unordered_set<std::string> batch_owned_;
        std::atomic<bool> batch_running_{false};
        bool batch_has_other_{false};
        std::shared_ptr<geometry_msgs::msg::Twist> batch_direct_velocity_;
        std::unique_ptr<DirectCmdVelSmoother> batch_direct_smoother_;
        double batch_direct_end_sec_{0};
        double batch_control_period_{0.02};
        std::size_t batch_max_points_{4096};
        mutable std::mutex batch_mutex_;

        uint64_t jerk_reference_revision_ = 0; // solve-thread only

        // Phase B: atomic plans (solve thread writes, publish thread reads)
        std::shared_ptr<WbControlPlan> current_plan_;
        std::shared_ptr<WbControlPlan> hold_plan_;
        mutable std::mutex plan_mutex_;

        // last_body_cmd_point_ written/read by solve thread (setter + prepareHold).
        // has_last_body_cmd_point_ is read cross-thread (publish/main via hasLastBodyCmdPoint),
        // so it is atomic; the JointState payload itself stays solve-thread-owned.
        sensor_msgs::msg::JointState last_body_cmd_point_;
        std::atomic<bool> has_last_body_cmd_point_{false};

        // Publish-thread-only command construction and actuator histories.
        std::unique_ptr<WbCommandPublisher> command_publisher_;

        // Dual state
        MPCState solve_input_state_;
        MPCState publish_input_state_;

        std::function<void()> on_transition_;
        bool just_transitioned_ = false;
        bool finish_sign_published_ = false;

};

#endif
