#ifndef _MPC_COMMON_H_
#define _MPC_COMMON_H_

#include <algorithm>
#include <vector>
#include <string>
#include <array>
#include <unordered_map>
#include <memory>
#include <optional>
#include <cmath>
#include <optional>
#include <utility>

#include <Eigen/Eigen>

#include "trajectory_msgs/msg/joint_trajectory.hpp"
#include "sensor_msgs/msg/joint_state.hpp"
#include "geometry_msgs/msg/twist.hpp"
#include "traj_anal.h"
#include "gripper_command.h"

// ---- Shared state / trajectory point types ----
class MPCState {
    public:
        double x = 0;
        double y = 0;
        double v = 0;
        double theta = 0;
        double w = 0;
};

class TrajPoint {
    public:
        double x = 0;
        double y = 0;
        double v = 0;
        double a = 0;
        double theta = 0;
        double w = 0;
};

// ---- State machine enums (owned by MpcController, referenced by chains) ----
enum class WorkChainState {
    IDLE = 0,
    DDR_ACTIVE = 1,
    WB_ACTIVE = 2,
    VISERVO_ACTIVE = 3,
};
enum class UpperHoldState {
    HOLD_OFF = 0,
    HOLD_ON = 1,
};

// Tri-state result of a chain's pending-activation attempt.
// NOT_READY: pending not ready -> caller may try the other chain.
// FAILED:    pending ready but preconditions failed -> caller must NOT try the other chain.
// ACTIVATED: pending activated.
enum class ActivateResult { NOT_READY, FAILED, ACTIVATED };

// ---- Joint limit config (shared by callback validation and both chains) ----
struct JointLimitConfig {
    double q_min = -1e9;
    double q_max = 1e9;
    double dq_max = 2.0;
    double ddq_max = 2.0;
};

// Reconstruct a comm_proxy position range from a bounded URDF joint and the
// configured deltas. Negative deltas intentionally extend past URDF.
std::optional<std::pair<double, double>> applyPositionLimitDeltas(
    double urdf_min,
    double urdf_max,
    double delta_lower,
    double delta_upper);

// Return the callback-safe intersection of a comm_proxy position range and
// the existing MPC range. Invalid or disjoint ranges have no safe result.
std::optional<std::pair<double, double>> intersectPositionLimits(
    double comm_proxy_min,
    double comm_proxy_max,
    double mpc_min,
    double mpc_max);

// ---- Pending trajectory wrapper (time-gated activation) ----
// goal_* holds the trajectory endpoint (base x/y/yaw). It shares this wrapper's
// lifecycle: set() clears it (a fresh trajectory has no goal until setGoal() runs),
// reset() clears it, and `running_ = pending_` carries it along automatically.
template <typename T>
struct PendingData {
    bool valid = false;
    double start_time_sec = -1.0;
    T traj;
    double goal_x = 0.0, goal_y = 0.0, goal_yaw = 0.0;
    bool   has_goal = false;
    void set(const T& t, double start_sec) {
        traj = t;
        start_time_sec = start_sec;
        valid = true;
        goal_x = goal_y = goal_yaw = 0.0;
        has_goal = false;
    }
    void setGoal(double x, double y, double yaw) {
        goal_x = x; goal_y = y; goal_yaw = yaw; has_goal = true;
    }
    void reset() {
        valid = false;
        start_time_sec = -1.0;
        traj = T();
        goal_x = goal_y = goal_yaw = 0.0;
        has_goal = false;
    }
    bool ready(double now_sec) const {
        return valid && now_sec >= start_time_sec;
    }
};

// ---- VISERVO 强时效数据槽 ----
// 与 PendingData 并列但更轻量。语义差异——pending→running 无时间门控（来一帧即提升），
// valid 即"有数据/激活"，update_sec 为上次写入时刻（底盘超时判定用）。
template <typename T>
struct ViservoSlot {
    bool   valid = false;
    double update_sec = -1e9;
    T      data;
    void set(const T& d, double now_sec) { data = d; update_sec = now_sec; valid = true; }
    void reset() { valid = false; update_sec = -1e9; data = T(); }
};

// ---- Per-chain runtime data ----
struct DdrRuntimeData {
    TrajAnal traj;
    double duration = 0.0;
    bool has_terminal_rotation = false;
    double terminal_rotation_start_time = 0.0;
    bool has_start_rotation = false;
    // End of pure R1. A following D1 settling hold is deliberately excluded.
    double start_rotation_end_time = 0.0;
};
struct WbRuntimeData {
    // Shared joints execute at controller scope; WB owns only the sibling plan/lifecycle.
    bool external_joint_only = false;
    // Original source clock retained for overlapping batch interpolation.
    std::shared_ptr<const trajectory_msgs::msg::JointTrajectory> batch_input;
    // Callback receipt before validation/copying. Jerk timing is monotonic.
    double received_steady_sec = -1.0;
    double received_ros_sec = -1.0;
    // Internal stop request, never inferred from an upstream ROS trajectory.
    bool stop_requested = false;
    // Bind the relative frame to this packet; rolling callbacks may change the
    // shared origin before the solve thread consumes the packet.
    std::optional<MPCState> reference_origin;
    trajectory_msgs::msg::JointTrajectory traj;
    std::vector<std::string> body_joint_names;
    std::unordered_map<std::string, size_t> joint_name_to_index;
    std::shared_ptr<geometry_msgs::msg::Twist> rm_ctrl_cmd_vel;
};

// ---- Shared joint name constants (defined in mpc_common.cpp) ----
extern const std::vector<std::string> kRequiredBodyJoints;
extern const std::array<std::string, 3> kUpstreamChassisJointNames;
extern const std::array<std::string, 2> kGripperJointNames;
extern const std::array<std::string, 4> kSteerJointNames;
extern const std::array<std::string, 4> kHubJointNames;
extern const std::vector<std::string> kBodyCmdPublishJointOrder;
// Canonical WB joint order: base joints first, then the body joints in kRequiredBodyJoints order.
// Used to re-sort incoming /mpc_trajectory joints into a stable order (missing joints skipped,
// unknown joints dropped) so the QP joint order is deterministic across messages.
extern const std::vector<std::string> kWbCanonicalJointOrder;

double pointTimeSec(const trajectory_msgs::msg::JointTrajectoryPoint& point);
double normalizeAngle(double angle);
// A zero chassis command must not restore a cached steer target.  Hold each
// steer at its measured position and command zero velocity to steer and hub.
void holdChassisAtMeasuredSteer(
    sensor_msgs::msg::JointState& body_cmd,
    const std::unordered_map<std::string, size_t>& body_index,
    const std::unordered_map<std::string, double>& body_state_pos_map,
    std::array<double, 4>& last_steer_position_rad,
    std::array<double, 4>& last_steer_position_error_rad);
// Human-readable name for a WorkChainState (for logs). Returns "IDLE"/"DDR_ACTIVE"/"WB_ACTIVE".
const char* workChainStateName(WorkChainState s);

// ---- Phase B: feedback snapshot (publish thread reads once under lock, then uses lock-free) ----
struct FeedbackSnapshot {
    double base_x = 0, base_y = 0, base_yaw = 0;
    bool has_odom = false;
    std::unordered_map<std::string, double> body_state_pos;
    std::unordered_map<std::string, double> body_state_vel;  // 新增：关节速度（用于缓停）
    bool has_body_state = false;
    // Steady-clock receive times, per joint (a partial JointState does not refresh others).
    std::unordered_map<std::string, double> body_state_received_steady_sec;
    // Header stamp on the same ROS clock as the controller; zero if unavailable.
    std::unordered_map<std::string, double> body_state_sample_ros_sec;
    // Active chain's trajectory endpoint (base x/y/yaw), read under the chain's plan_mutex_
    // in updateFeedbackAndState. has_goal=false when IDLE / arm-only / no plan yet.
    double goal_x = 0, goal_y = 0, goal_yaw = 0;
    bool has_goal = false;
};

// ---- Phase B: control plan output by solve thread, read by publish thread ----
// DDR: stores the raw output matrix (2 × num_steps) produced by solveMPCV.
struct DdrControlPlan {
    Eigen::MatrixXd output;       // row 0 = v, row 1 = ω; num_steps columns
    int num_steps = 0;
    int delay_num = 0;
    double step_dt = 0.0;
    double solve_time = 0.0;      // clock->now().seconds() right after solve
    // Trajectory endpoint (base x/y/yaw), copied from running_ at plan build time.
    // Read by the publish thread for the chassis goal deadzone.
    double goal_x = 0.0, goal_y = 0.0, goal_yaw = 0.0;
    bool   has_goal = false;
};

// WB: stores the raw u_seq (nu × N) + x_seq (nx × N) from MPC solve.
// ref_point is kept for iteration convergence check only, not used in publish.
// Chassis IK and limit checking happen in the publish thread using FeedbackSnapshot.
struct WbControlPlan {
    Eigen::MatrixXd u_seq;        // rows: one per qp_joint_order entry; cols: N steps
    Eigen::MatrixXd x_seq;        // state sequence from MPC (nx × N), rows match qp_joint_order
    sensor_msgs::msg::JointState ref_point;       // kept for iteration convergence only
    std::vector<std::string> active_joints;
    std::vector<std::string> qp_joint_order;      // u_seq/x_seq row i → joint name qp_joint_order[i]
    int num_steps = 0;
    int delay_num = 0;
    double step_dt = 0.0;
    double solve_time = 0.0;
    bool is_hold = false;         // true if this came from holdTick (drop chassis joints)
    // Trajectory endpoint (base x/y/yaw), copied from wb_exec at plan build time.
    // Read by the publish thread for the chassis goal deadzone. Never set for hold plans.
    double goal_x = 0.0, goal_y = 0.0, goal_yaw = 0.0;
    bool   has_goal = false;
    std::shared_ptr<geometry_msgs::msg::Twist> rm_ctrl_cmd_vel;
};

// VIservo: stores ref_point (for upper body PD in publish thread) + cmd_vel (chassis v/w).
// Upper body PD happens in publish thread (viservo's own buildBodyCmdFromPoint).
// Chassis逆解 happens in publish thread (viservo's own fillBodyCmdChassisFromVW).
struct ViservoControlPlan {
    // One admitted MODEL sample, shared across solve ticks and consumed once by force control.
    std::shared_ptr<const trajectory_msgs::msg::JointTrajectory> model_force_target;
    sensor_msgs::msg::JointState ref_point;  // name/position=q_ref, velocity=dq_ref (前馈速度，非PD输出)
    bool   has_upper = false;                // 永远true（ref_point可能只含部分关节，逐关节判断）
    geometry_msgs::msg::Twist cmd_vel;       // 底盘 v/w（超时/未激活则为0）
    bool   has_chassis = false;              // 永远true（速度可为0，表示底盘参与控制）
    double solve_time = 0.0;
    bool   chassis_timed_out = false;        // 仅日志/调试用
};

#endif
