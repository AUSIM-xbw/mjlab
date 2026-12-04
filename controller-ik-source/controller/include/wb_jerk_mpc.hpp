#pragma once

#include <cstdint>
#include <cstddef>
#include <condition_variable>
#include <functional>
#include <thread>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <vector>
#include <unordered_map>

#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <rclcpp/rclcpp.hpp>
#include <geometry_msgs/msg/twist.hpp>
#include <sensor_msgs/msg/joint_state.hpp>

#include "force_control/forcectrl_processor.hpp"
#include "direct_cmd_vel_smoother.h"
#include "mpc_common.h"
#include "wb_chain.h"

namespace mpc_base { class OsqpSolver; }
class WbQpBackend;

// An invariant braking domain for one joint. The backup is an overdamped
// linear jerk law; finite rollout facets plus a modal tail certificate bound
// the entire infinite braking trajectory, including its final position.
// The QP terminal state and publisher fallback consume the same immutable
// model. Intermediate QP states have physical q/v/a/j limits and a committed
// remaining sequence leading into this domain.
class JointBrakingModel {
public:
    struct Facet { Eigen::Vector3d coefficients; double lower, upper; };
    JointBrakingModel(double dt, double q_min, double q_max,
                      double velocity_limit, double acceleration_limit,
                      double jerk_limit);
    const std::vector<Facet>& facets() const noexcept { return facets_; }
    double jerk(const Eigen::Vector3d& state, bool& feasible) const;
    bool certifiesPosition(double lower, double upper) const noexcept;
    bool certifiesDerivatives(double velocity, double acceleration) const noexcept;
private:
    double dt_, jerk_limit_, acceleration_limit_;
    double position_lower_, position_upper_, velocity_limit_;
    Eigen::RowVector3d feedback_;
    std::vector<Facet> facets_;
};

// ROS/FSM-agnostic constrained joint-space third-order QP. Reusable by future
// force teleoperation adapter; the controller owns the unique executed state.
struct JointJerkMpcConfig {
    int horizon = 15;
    double dt = 0.02;
    double position_weight = 1500.0;
    double velocity_weight = 0.05;
    double acceleration_weight = 0.003;
    double terminal_position_weight = 1500.0;
    double jerk_weight = 1e-5;
    double solve_time_limit_sec = 0.015; // one attempt; fits a 20-ms publication period
    Eigen::VectorXd state_lower, state_upper;  // [q, v, a]
    Eigen::VectorXd jerk_lower, jerk_upper;
    std::vector<JointBrakingModel> braking_models; // optional precomputed domains
};

class JointJerkMpc {
public:
    JointJerkMpc();
    ~JointJerkMpc();
    JointJerkMpc(const JointJerkMpc&) = delete;
    JointJerkMpc& operator=(const JointJerkMpc&) = delete;
    void configure(const JointJerkMpcConfig& config);
    void setIterationLimit(int iterations, double absolute_tolerance=1e-5,
                           double relative_tolerance=1e-5);
    struct SolveResult { bool successful; int solver_status; int refinement_retries = 0; };
    SolveResult solve(const Eigen::VectorXd& initial_state,
                      const Eigen::MatrixXd& state_reference,
                      const Eigen::MatrixXd& jerk_reference,
                      Eigen::MatrixXd& predicted_states,
                      Eigen::MatrixXd& predicted_jerks);
private:
    std::unique_ptr<WbQpBackend> solver_;
    Eigen::VectorXd state_scale_, jerk_scale_;
    Eigen::MatrixXd model_A_, model_B_;
    Eigen::MatrixXd prediction_F_, prediction_G_, extra_offset_;
    Eigen::MatrixXd jerk_transform_, jerk_offset_;
    Eigen::SparseMatrix<double> hessian_, constraints_;
    Eigen::VectorXd q_weights_, r_weights_, lower_, upper_;
    std::vector<JointBrakingModel> warm_braking_models_;
    std::vector<int> facet_counts_;
    Eigen::MatrixXd previous_states_, previous_inputs_, previous_reference_;
    Eigen::VectorXd previous_dual_;
    int horizon_=0, dimensions_=0;
    double model_dt_=0.02;
    double solve_time_limit_sec_=0.015;
};

// The only commanded q/v/a trajectory state, independent of ROS/FSM/reference
// and QP implementation. Only the execution owner advances it.
class MpcExecutorState {
public:
    void initialize(Eigen::VectorXd initial_state);
    void clear() noexcept;
    void advance(const Eigen::VectorXd& applied_jerk, double dt);
    static Eigen::VectorXd integrated(const Eigen::VectorXd& x,
                                      const Eigen::VectorXd& jerk, double dt);
    const Eigen::VectorXd& state() const noexcept { return state_; }
    uint64_t step() const noexcept { return step_; }
private:
    Eigen::VectorXd state_;
    uint64_t step_=0;
};

// Immutable PCHIP position/velocity reference snapshot. The adapter supplies
// a t=0 anchor and upstream future points at +k*(1/30)s. This class strictly
// interpolates trusted knots, holds the terminal position with zero velocity,
// and never owns servo state, FSM, ROS publisher or solver.
class TrajectoryReference {
public:
    TrajectoryReference(std::vector<double> times, Eigen::MatrixXd positions,
                        std::vector<double> velocity_limits, double extension_sec,
                        std::vector<bool> linear_joints = {});
    struct Sample { double q, v, a, jerk; };
    Sample kinematics(std::size_t joint_index, double elapsed_sec) const;
    double sample(std::size_t joint_index, double elapsed_sec) const;
    double duration() const noexcept { return times_.back() - times_.front(); }
    std::size_t joints() const noexcept { return static_cast<std::size_t>(positions_.rows()); }
    std::size_t points() const noexcept { return times_.size(); }
private:
    std::vector<double> times_; // WB adapter: t=0 anchor, then future fixed-period knots
    Eigen::MatrixXd positions_; // rows are incoming joint indices, columns are samples
    Eigen::MatrixXd node_slopes_; // per-joint PCHIP dq/dt, built once per reference
    std::vector<bool> linear_joints_; // grippers retain linear interpolation
    std::vector<double> velocity_limits_;
    double extension_sec_;
};

// Fixed-size reference-window sampler. Returns [q_ref; v_ref; zero a_ref].
// The legacy correction/current_position arguments remain for API stability,
// but body_state feedback never modifies this WB reference.
class ReferenceSampler {
public:
    static Eigen::MatrixXd positions(const TrajectoryReference& reference,
                                     const std::vector<std::size_t>& source_indices,
                                     double elapsed_sec, int horizon, double dt,
                                     const Eigen::VectorXd& position_correction,
                                     const Eigen::VectorXd& current_position);
};

// WB numerical executor. WbChain owns outer FSM/ownership; PLAN/HOLD and
// reference coverage belong to this executor. Reference admission
// happens before its manager commits running data. solve/reset/submit: solve thread;
// read: publish thread.
// All state crossing these threads is protected by mutex_; QP work runs outside it.
class WbJerkMpc {
public:
    using MonotonicNow = std::function<double()>;
    WbJerkMpc(rclcpp::Node& node, const WbParams& wb, MonotonicNow monotonic_now = {});
    ~WbJerkMpc();
    bool submit(const WbRuntimeData& traj, double start_sec,
                const FeedbackSnapshot& feedback);
    void solve(double now_sec, const FeedbackSnapshot& feedback);
    void requestSolve(const FeedbackSnapshot& feedback); // one coalescing worker slot
    void reset();
    bool read(sensor_msgs::msg::JointState& body_cmd,
              force_control::BodyCmdAux& aux,
              geometry_msgs::msg::Twist& world_base_velocity,
              bool& has_base, bool& base_direct, double now_sec,
              const FeedbackSnapshot& feedback);

private:
    struct Trajectory {
        WbRuntimeData data;
        double start_sec = 0.0;
            uint64_t id = 0;
        std::vector<std::string> joints;
        std::vector<size_t> input_indices;
        std::shared_ptr<const TrajectoryReference> reference;
    };
    struct Plan {
        Eigen::MatrixXd jerk;
        uint64_t source_reference = 0;
        uint64_t source_step = 0;  // step at which the optimization began
        double source_steady_sec = 0.0; // age from snapshot, including setup/sampling
        Eigen::VectorXd apply_state;
        uint64_t generation = 0; // changes only on execution discontinuity
        uint64_t initial_step = 0;
    };
    double sample(const Trajectory& traj, size_t input_index, double elapsed) const;
    std::shared_ptr<const TrajectoryReference> buildReference(
        const WbRuntimeData& data, const std::vector<double>& anchor) const;
    void printHeartbeat(double now_sec, double steady_sec, const FeedbackSnapshot& fb,
                        const char* mode, const Eigen::VectorXd* jerk = nullptr);
    void reportFault(const char* cause, const std::string& joint, double value,
                     double lower, double upper);
    struct ExecutedSample {
        double ros_sec;
        Eigen::VectorXd q;
    };
    double alignedCommandPosition(int joint, double sample_ros_sec,
                                  double now_ros_sec, bool& aligned) const;
    void rememberExecuted(double now_ros_sec);
    void observeRosClock(double ros_sec, double steady_sec);
    void configure(const Trajectory& traj);
    // Same deterministic bounded brake used by the publisher and by the
    // solver when predicting its one committed execution tick.
    Eigen::VectorXd brakeJerk(const Eigen::VectorXd& state,
                              const std::vector<std::string>& joints) const;
    bool canBrake(const Eigen::VectorXd& state,
                  const std::vector<std::string>& joints) const;
    Eigen::VectorXd scheduledJerk(const Eigen::VectorXd& state, uint64_t step,
                                   const Trajectory& trajectory) const;

    const WbParams wb_;
    rclcpp::Logger logger_;
    rclcpp::Clock::SharedPtr clock_;
    MonotonicNow monotonic_now_;
    std::mutex worker_mutex_, solve_mutex_;
    std::condition_variable worker_ready_;
    std::thread worker_;
    bool worker_stop_ = false, worker_pending_ = false;
    FeedbackSnapshot worker_feedback_;
    double q_weight_ = 1500.0, v_weight_ = 0.05, a_weight_ = 0.003;
    double jerk_weight_ = 0.001, terminal_weight_ = 1500.0;
    double jerk_limit_ = 200.0;
    double reference_extension_sec_ = 0.20;
    double reference_old_plan_grace_sec_ = 0.30;
    static constexpr int kHorizon = 15;
    static constexpr double kDt = 0.02;

    mutable std::mutex mutex_;
    std::condition_variable candidate_consumed_;
    std::shared_ptr<Trajectory> active_;
    std::shared_ptr<const Plan> plan_;      // executing sequence
    std::shared_ptr<const Plan> candidate_; // one reserved next-tick sequence
    MpcExecutorState execution_state_; // the sole commanded [q,v,a] trajectory state
    uint64_t next_id_ = 0, generation_ = 0;
    uint64_t reference_switch_step_ = 0;
    uint64_t old_reference_plan_ticks_ = 0;
    uint64_t stale_reference_adoptions_ = 0;
    uint64_t candidate_deferred_solves_ = 0;
    uint64_t candidate_expired_ = 0;
    uint64_t candidate_state_rejects_ = 0;
    uint64_t qp_numeric_residual_ticks_ = 0;
    uint64_t qp_refinement_retries_ = 0;
    double qp_max_bound_residual_ratio_ = 0.0;
    enum class Mode { PLAN, HOLD };
    Mode mode_ = Mode::HOLD;
    bool safety_blocked_ = false;
    Eigen::VectorXd hold_position_;
    std::unordered_map<std::string, JointBrakingModel> braking_models_;
    void updateMode(double now_sec);
    uint64_t fallback_ticks_ = 0, fallback_total_ticks_ = 0, rejected_plans_ = 0;
    double max_feedback_age_sec_ = 0.15;
    double safety_assumed_delay_sec_ = 0.06;
    double max_solve_age_sec_ = 0.12;
    double solve_time_limit_sec_ = 0.015;
    double max_publish_gap_sec_ = 0.08;
    std::deque<ExecutedSample> executed_history_;
    double last_read_steady_sec_ = 0.0, last_report_steady_sec_ = 0.0;
    double execution_time_steady_sec_ = 0.0;
    double last_ros_sec_ = 0.0, last_ros_observed_steady_sec_ = 0.0;
    uint64_t ros_clock_jumps_ = 0, publish_gap_recoveries_ = 0;
    uint64_t traj_count_ = 0, solve_attempts_ = 0, solve_success_ = 0;
    uint64_t plan_accepts_ = 0, plan_rejects_ = 0;
    uint64_t plan_ticks_ = 0, publish_ticks_ = 0, fault_ticks_ = 0;
    uint64_t inactive_reads_ = 0;
    uint64_t solve_precondition_skips_ = 0;
    double solve_total_ms_ = 0.0, solve_max_ms_ = 0.0, last_solve_ms_ = 0.0;
    double last_pipeline_ms_ = 0.0, pipeline_max_ms_ = 0.0;
    double pipeline_estimate_ms_ = 8.0;
    int last_solver_status_ = -1;
    double last_error_max_ = 0.0;
    std::string last_reject_reason_;
    bool stopping_ = false;
    std::unique_ptr<JointJerkMpc> solver_; // source-independent QP, solve-thread only
    std::vector<std::string> solver_joints_;      // solve-thread only
    int consecutive_failures_ = 0;
    DirectCmdVelSmoother direct_smoother_;
};
