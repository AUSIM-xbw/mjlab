#ifndef _DDR_CHAIN_H_
#define _DDR_CHAIN_H_

#include <vector>
#include <string>
#include <array>
#include <mutex>
#include <atomic>
#include <memory>
#include <optional>
#include <unordered_map>

#include <rclcpp/rclcpp.hpp>
#include <Eigen/Eigen>

#include "mpc_common.h"
#include "work_chain_state_machine.h"
#include "four_wis_kinematics.h"
#include "pure_rotation_steer_policy.h"
#include "morphi_msgs/msg/nav_poly_traj.hpp"
#include "sensor_msgs/msg/joint_state.hpp"
#include "sensor_msgs/msg/point_cloud2.hpp"
#include "geometry_msgs/msg/twist.hpp"
#include "geometry_msgs/msg/pose_stamped.hpp"
#include "nav_msgs/msg/path.hpp"
#include "std_msgs/msg/int8.hpp"
#include "mpc_base/mpc_solver.h"

struct DdrParams {
    double dt = -1.0;
    int    T = 0;
    int    delay_num = 0;
    double du_th = -1.0;
    int    max_iter = 0;
    double max_mpc_time = 10.0;
    std::vector<double> Q, R, Rd;
    double max_omega = 0.0, max_domega = 0.0, max_speed = 0.0, min_speed = 0.0, max_accel = 0.0;
    double max_comega = 0.0;
    double max_cv = 0.0;
    double chassis_length = 0.35, chassis_width = 0.33, wheel_radius = 0.075;
    double vx_limit = 0.5, vy_limit = 0.5, omega_z_limit = 1.5;
    double omega_z_direction_sign = 1.0;
    std::array<int, 4> hub_velocity_direction_signs = {1, -1, -1, 1};
    double steer_vel_ctrl_kp = 6.0, steer_vel_ctrl_kd = 0.5;
    double steer_max_velocity_rad_s = 6.283;
    double steer_static_hold_error_deadband = 0.001;
    double steer_static_hold_target_delta_threshold = 0.000001;
    bool pure_rotation_steer_lock_enabled = false;
    std::array<std::pair<double, double>, 4> steer_limits =
        {{{-2.3, 2.3}, {-2.3, 2.3}, {-2.3, 2.3}, {-2.3, 2.3}}};
    double state_seq_res = 1.0;
    int    integral_appr_resInt = 10;
};

struct DdrPubHandles {
    rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr    body_cmd_pub;
    rclcpp::Publisher<geometry_msgs::msg::Twist>::SharedPtr       cmd_vel_pub;
    rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr             ref_path_pub;
    rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr             cmd_path_pub;
    rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr ref_vel_pub;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr   sequence_pub;
    rclcpp::Publisher<std_msgs::msg::Int8>::SharedPtr            finish_sign_pub;  // Int8(1) on finish
};

struct DdrInput {
    bool has_odom = false;
    const std::unordered_map<std::string, double>* body_state_pos_map = nullptr;
};

class DdrChainTestPeer;

class DdrChain {
    public:
        DdrChain(const DdrParams& params,
                 const DdrPubHandles& pubs,
                 rclcpp::Clock::SharedPtr clock,
                 rclcpp::Logger logger,
                 WorkChainStateMachine& state_machine,
                 std::atomic<int>& chassis_goal_deadzone_scale_x10,
                 std::function<void()> on_transition);

        // Main thread: validate + build trajectory + side-effect publishes (sequencePub).
        // Produces runtime data only; touches no solve-thread-owned state. Returns false on reject.
        bool validateTraj(const morphi_msgs::msg::NavPolyTraj::SharedPtr msg,
                          DdrRuntimeData& out, double& start_sec_out);
        // Solve thread: store validated trajectory into pending_.
        void ingestPending(const DdrRuntimeData& data, double start_sec);
        ActivateResult activateIfReady(double now_sec, bool has_odom);
        bool pendingReady(double now_sec) const { return pending_.ready(now_sec); }
        void resetPending() { pending_.reset(); }
        void clearPlan() { std::lock_guard<std::mutex> lk(plan_mutex_); current_plan_.reset(); }

        void setSolveInputState(const MPCState& s) { solve_input_state_ = s; }
        void setPublishInputState(const MPCState& s) { publish_input_state_ = s; }

        // Solve thread: solve + atomically store plan; debug publishes happen here.
        void tick(const DdrInput& input);

        // Publish thread: read plan, apply chassis IK + limit with fresh feedback, publish.
        void readControlInto(sensor_msgs::msg::JointState& body_cmd,
                             geometry_msgs::msg::Twist& cmd_vel,
                             const FeedbackSnapshot& fb);

        // Publish thread: IDLE chassis hold.
        void idleChassisHold(sensor_msgs::msg::JointState& body_cmd,
                             geometry_msgs::msg::Twist& cmd_vel,
                             const FeedbackSnapshot& fb);

        void emergencyStop();

        bool   pendingValid() const { return pending_.valid; }
        double pendingStartTimeSec() const { return pending_.start_time_sec; }
        double runningStartTimeSec() const { return running_.start_time_sec; }

        // Publish thread: read the active plan's trajectory endpoint (base x/y/yaw).
        // Returns false (and leaves args untouched) when no goal is available.
        bool getActiveGoal(double& x, double& y, double& yaw) const;

    private:
        friend class DdrChainTestPeer;
        void normlize_theta(double& th);
        void smooth_yaw(void);
        void getLinearModel(const MPCState& s, Eigen::MatrixXd& A,
                            Eigen::MatrixXd& B, Eigen::VectorXd& C);
        void stateTrans(MPCState& s, double a, double yaw_dot);
        void predictMotion(void);
        void predictMotion(MPCState* b);
        void solveMPCV(void);
        void getCmd(void);
        void getRefPoints(const int T, double dt);
        // Chassis IK helper used by publish-thread methods (steer history owned by publish thread).
        void fillBodyCmdChassisFromVW(const geometry_msgs::msg::Twist& cmd_vel,
                                      sensor_msgs::msg::JointState& body_cmd,
                                      const FeedbackSnapshot& fb);
        void sequencePub();

        DdrParams p_;
        DdrPubHandles pubs_;
        rclcpp::Clock::SharedPtr clock_;
        rclcpp::Logger logger_;
        WorkChainStateMachine& state_machine_;
        std::atomic<int>& chassis_goal_deadzone_scale_x10_;  // MpcController 拥有，10=1.0

        TrajAnal ddr_new_traj_;
        double ddr_new_traj_start_time_ = 0.0;
        PendingData<DdrRuntimeData> pending_;
        PendingData<DdrRuntimeData> running_;

        // Solve-thread-exclusive intermediates
        MPCState xbar[500];
        MPCState xopt[500];
        Eigen::MatrixXd xref, dref, output, last_output;
        std::vector<Eigen::Vector2d> output_buff;
        std::vector<bool> start_rotation_reference_mask_;
        std::vector<bool> terminal_rotation_reference_mask_;
        Eigen::Vector2d current_output;
        double Last_plan_time = -1;
        std::vector<TrajPoint> P;
        std::optional<mpc_base::MpcSolver> ddr_solver_;

        // Phase B: atomic plan (solve thread writes, publish thread reads)
        std::shared_ptr<DdrControlPlan> current_plan_;
        mutable std::mutex plan_mutex_;

        // Publish-thread-exclusive steer history
        std::array<double, 4> last_steer_position_rad_ = {0.0, 0.0, 0.0, 0.0};
        std::array<double, 4> last_steer_position_error_rad_ = {0.0, 0.0, 0.0, 0.0};
        bool has_steer_target_history_ = false;
        mpc_controller::PureRotationSteerPolicy pure_rotation_steer_policy_;

        // Four-wheel independent steering kinematics solver
        std::unique_ptr<mpc_controller::FourWISKinematics> kinematics_;

        MPCState solve_input_state_;
        MPCState publish_input_state_;

        std::function<void()> on_transition_;
        bool just_transitioned_ = false;
};

#endif
