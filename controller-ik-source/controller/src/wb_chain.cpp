#include "wb_chain.h"
#include "wb_jerk_mpc.hpp"
#include "force_control/trajectory_batch_adapter.h"
#include "force_control/trajectory_processor.hpp"
#include "wb_command_publisher.h"
#include "wb_mpc_solver.h"
#include "wb_mpc_problem_builder.h"
#include "wb_trajectory_validator.h"
#include "safe_publish.h"
#include "joint_feedback_policy.h"

#include "mpc_base/mpc_solver.h"
#include "morphi_msgs/msg/fsm_state.hpp"
#include <nav_msgs/msg/path.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <tf2/utils.h>
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>
#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <limits>

namespace {

int baseJointKind(const std::string& name) {
    if (name == "base_x_joint") return 0;
    if (name == "base_y_joint") return 1;
    if (name == "base_yaw_joint") return 2;
    return -1;
}
}  // namespace

WbChain::WbChain(const WbParams& params,
                 const WbPubHandles& pubs,
                 rclcpp::Clock::SharedPtr clock,
                 rclcpp::Logger logger,
                 WorkChainStateMachine& state_machine,
                 std::atomic<int>& chassis_goal_deadzone_scale_x10,
                 std::function<void()> on_transition,
                 const WbRelativeFrame* relative_frame,
                 rclcpp::Node* force_node,
                 const std::unordered_set<std::string>* external_trajectory_owned)
    : p_(params), pubs_(pubs), clock_(clock), logger_(logger),
      state_machine_(state_machine),
      chassis_goal_deadzone_scale_x10_(chassis_goal_deadzone_scale_x10),
      relative_frame_(relative_frame),
      trajectory_manager_(p_, clock_, logger_, state_machine_,
                          chassis_goal_deadzone_scale_x10_,force_node != nullptr),
      jerk_processor_(force_node ? std::make_unique<WbJerkMpc>(*force_node, p_) : nullptr),
      on_transition_(on_transition) {
    if (external_trajectory_owned) {
        external_trajectory_owned_=*external_trajectory_owned;
        batch_direct_smoother_=std::make_unique<DirectCmdVelSmoother>(p_.direct_cmd_vel_smoothing);
    }
    if (force_node && !external_trajectory_owned) {
        const auto boolean=[&](const std::string& key, bool value) {
            return force_node->has_parameter(key) ? force_node->get_parameter(key).as_bool()
                                                 : force_node->declare_parameter<bool>(key,value);
        };
        if (boolean("batch_trajectory.enabled",false)) {
            auto config=force_control::ForceConfigLoader::loadBatchTrajectory(*force_node,
                1.0/force_control::ForceConfigLoader::loadControlPeriod(*force_node,"viservo.force_control"),"/body_state");
            batch_max_points_=config.batch_max_points; batch_control_period_=config.control_period_sec;
            for (const auto& group:config.active_groups)
                batch_owned_.insert(group.joints.begin(),group.joints.end());
            batch_processor_=std::make_unique<TrajectoryProcessor>(config,clock_,logger_);
            batch_direct_smoother_=std::make_unique<DirectCmdVelSmoother>(p_.direct_cmd_vel_smoothing);
        }
    }
    mpc_solver_ = std::make_unique<WbMpcSolver>(p_, logger_);
    problem_builder_ = std::make_unique<WbMpcProblemBuilder>(p_);
    command_publisher_ = std::make_unique<WbCommandPublisher>(
        p_, clock_, logger_, relative_frame_);
    trajectory_validator_ = std::make_unique<WbTrajectoryValidator>(
        p_, clock_, logger_, relative_frame_, static_cast<bool>(jerk_processor_));
}

WbChain::~WbChain() = default;

void WbChain::observeBatchBodyState(const sensor_msgs::msg::JointState& state) {
    if (batch_processor_) batch_processor_->submit(state);
}

void WbChain::clearPlans() {
    std::lock_guard<std::mutex> batch_lock(batch_mutex_);
    if (batch_processor_) batch_processor_->setActive(false);
    batch_running_=false; batch_has_other_=false; external_only_running_=false;
    batch_direct_velocity_.reset();
    if (batch_direct_smoother_) batch_direct_smoother_->reset();
    command_publisher_->requestDirectCmdVelReset();
    if (jerk_processor_) {
        jerk_processor_->reset();
        jerk_reference_revision_ = 0;
    }
    clearPlanSnapshots();
}

void WbChain::clearPlanSnapshots() {
    std::lock_guard<std::mutex> lk(plan_mutex_);
    current_plan_.reset();
    hold_plan_.reset();
}

void WbChain::normlize_theta(double &th){
    while (th > M_PI) th -= 2 * M_PI;
    while (th < -M_PI) th += 2 * M_PI;
}

double WbChain::unwrapAngleNear(double angle, double reference) {
    return reference + std::atan2(std::sin(angle - reference), std::cos(angle - reference));
}

void WbChain::emergencyStop(){
    // 1:1 migration: WB side currently performs no reset (placeholder).
}

FeedbackSnapshot WbChain::solveFeedback(const WbInput& input) const {
    FeedbackSnapshot fb;
    if (input.feedback) fb = *input.feedback;
    else if (input.body_state_pos_map) fb.body_state_pos = *input.body_state_pos_map;
    fb.has_body_state = input.has_body_state;
    fb.has_odom = input.has_odom;
    if (!jerk_processor_ || !input.feedback) {
        fb.base_x = solve_input_state_.x;
        fb.base_y = solve_input_state_.y;
        fb.base_yaw = solve_input_state_.theta;
    }
    return fb;
}

WbRuntimeData WbChain::forceReference(const WbRuntimeData& runtime) const {
    auto reference = runtime;
    if (!reference.reference_origin) return reference;
    const auto& index = reference.joint_name_to_index;
    const auto bx = index.find("base_x_joint"), by = index.find("base_y_joint"), yaw = index.find("base_yaw_joint");
    if (bx == index.end() || by == index.end() || yaw == index.end()) return reference;
    const auto& origin = *reference.reference_origin;
    const double cosine = std::cos(origin.theta), sine = std::sin(origin.theta);
    for (auto& point : reference.traj.points) {
        MPCState relative;
        relative.x = point.positions[bx->second]; relative.y = point.positions[by->second];
        relative.theta = point.positions[yaw->second];
        const auto global = WbRelativeFrame::toGlobal(relative, origin);
        point.positions[bx->second] = global.x; point.positions[by->second] = global.y;
        point.positions[yaw->second] = origin.theta + relative.theta;
        if (point.velocities.size() == reference.traj.joint_names.size()) {
            const double vx = point.velocities[bx->second], vy = point.velocities[by->second];
            point.velocities[bx->second] = cosine * vx - sine * vy;
            point.velocities[by->second] = sine * vx + cosine * vy;
        }
    }
    reference.reference_origin.reset();
    return reference;
}

bool WbChain::submitForceReference(const PendingData<WbRuntimeData>& reference,
                                   const FeedbackSnapshot& feedback) {
    std::lock_guard<std::mutex> batch_lock(batch_mutex_);
    if (!external_trajectory_owned_.empty()) {
        if (reference.traj.external_joint_only) {
            jerk_processor_->reset(); external_only_running_=true;
            batch_direct_velocity_=reference.traj.rm_ctrl_cmd_vel;
            const double received=reference.traj.received_steady_sec>=0 ? reference.traj.received_steady_sec :
                std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
            batch_direct_end_sec_=received+std::max(0.0,pointTimeSec(reference.traj.traj.points.back())-
                                                       pointTimeSec(reference.traj.traj.points.front()));
            return true;
        }
        external_only_running_=false;
    }
    if (batch_processor_ && batch_running_ && reference.traj.stop_requested) {
        auto other=forceReference(reference.traj);
        const auto original=other.traj;
        other.batch_input.reset();other.traj.joint_names.clear();
        other.body_joint_names.clear();other.joint_name_to_index.clear();
        for (auto& point:other.traj.points) {
            point.positions.clear();point.velocities.clear();point.accelerations.clear();point.effort.clear();
        }
        for (std::size_t i=0;i<original.joint_names.size();++i) {
            const auto& name=original.joint_names[i];if(batch_owned_.count(name))continue;
            other.joint_name_to_index[name]=other.traj.joint_names.size();other.traj.joint_names.push_back(name);
            if(baseJointKind(name)<0)other.body_joint_names.push_back(name);
            for(std::size_t k=0;k<original.points.size();++k)
                other.traj.points[k].positions.push_back(original.points[k].positions[i]);
        }
        const bool has_other=!other.traj.joint_names.empty();
        if (has_other && !jerk_processor_->submit(other,reference.start_time_sec,feedback)) return false;
        if (!has_other) jerk_processor_->reset();
        batch_processor_->requestBatchStop();
        batch_has_other_=has_other;batch_direct_velocity_.reset();batch_direct_smoother_->reset();
        return true;
    }
    if (batch_processor_ && reference.traj.batch_input && !reference.traj.stop_requested) {
        const auto& raw=*reference.traj.batch_input;
        auto owned=raw;
        owned.joint_names.clear();
        for (auto& point:owned.points) {
            point.positions.clear(); point.velocities.clear(); point.accelerations.clear(); point.effort.clear();
        }
        auto other=forceReference(reference.traj);
        other.batch_input.reset();
        other.traj.joint_names.clear(); other.body_joint_names.clear(); other.joint_name_to_index.clear();
        for (auto& point:other.traj.points) {
            point.positions.clear(); point.velocities.clear(); point.accelerations.clear(); point.effort.clear();
        }
        for (std::size_t i=0;i<raw.joint_names.size();++i) if (batch_owned_.count(raw.joint_names[i])) {
            owned.joint_names.push_back(raw.joint_names[i]);
            for (std::size_t k=0;k<raw.points.size();++k) owned.points[k].positions.push_back(raw.points[k].positions[i]);
        }
        const auto transformed=forceReference(reference.traj);
        for (std::size_t i=0;i<transformed.traj.joint_names.size();++i) {
            const auto& name=transformed.traj.joint_names[i];
            if (batch_owned_.count(name)) continue;
            other.joint_name_to_index[name]=other.traj.joint_names.size();
            other.traj.joint_names.push_back(name);
            if (baseJointKind(name)<0) other.body_joint_names.push_back(name);
            for (std::size_t k=0;k<other.traj.points.size();++k)
                other.traj.points[k].positions.push_back(transformed.traj.points[k].positions[i]);
        }
        // Base-only updates retain the existing arm reference, if any.
        if (owned.joint_names.empty()) {
            if (batch_running_ && std::abs(batch_control_period_-0.02)>1e-9) return false;
            if (!jerk_processor_->submit(other,reference.start_time_sec,feedback)) return false;
            batch_has_other_=true; batch_direct_velocity_.reset(); return true;
        }
        const bool starting=!batch_running_;
        if (starting) { batch_processor_->setActive(true); (void)batch_processor_->process(); }
        const bool has_other=!other.traj.joint_names.empty();
        if (has_other && std::abs(batch_control_period_-0.02)>1e-9) {
            if (starting) batch_processor_->setActive(false);
            return false;
        }
        const auto admit_other=[&]() {
            if (!other.traj.joint_names.empty())
                return jerk_processor_->submit(other,reference.start_time_sec,feedback);
            jerk_processor_->reset(); return true;
        };
        if (!batch_processor_->submitBatch(owned,admit_other)) {
            if (starting) batch_processor_->setActive(false);
            RCLCPP_WARN(logger_,"[batch trajectory] admission rejected; prior reference retained");
            return false;
        }
        batch_has_other_=has_other; batch_running_=true;
        batch_direct_velocity_=has_other ? nullptr : other.rm_ctrl_cmd_vel;
        const double received=reference.traj.received_steady_sec>=0 ? reference.traj.received_steady_sec :
            std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
        batch_direct_end_sec_=received+std::max(0.0,pointTimeSec(raw.points.back())-pointTimeSec(raw.points.front()));
        return true;
    }
    const auto adapted=forceReference(reference.traj);
    const bool accepted=jerk_processor_->submit(adapted,reference.start_time_sec,feedback);
    if (accepted && reference.traj.stop_requested && batch_processor_) {
        batch_processor_->setActive(false); batch_running_=false; batch_has_other_=false;
        batch_direct_velocity_.reset();batch_direct_smoother_->reset();
    }
    return accepted;
}

ActivateResult WbChain::activateIfReady(double now_sec, bool has_odom, bool has_body_state,
                                       const WbInput& input) {
    const bool stop = trajectory_manager_.pendingStop();
    if (jerk_processor_ && !stop &&
        input.fsm_state_code != morphi_msgs::msg::FsmState::STATE_MOTION &&
        input.fsm_state_code != morphi_msgs::msg::FsmState::STATE_MODEL)
        return ActivateResult::NOT_READY;

    const auto feedback = solveFeedback(input);
    const auto admit = [this, &feedback](const PendingData<WbRuntimeData>& pending) {
        if (jerk_processor_ && !submitForceReference(pending, feedback)) return false;
        if (pending.traj.stop_requested) {
            // Clear stale WB/hold snapshots, retain the new stop executor and
            // its continuous state, then cancel the other chains' plans.
            command_publisher_->requestDirectCmdVelReset();
            clearPlanSnapshots();
            on_transition_();
        }
        return true;
    };
    const auto result = trajectory_manager_.activateIfReady(
        now_sec, has_odom, has_body_state, finish_sign_published_, admit);
    if (result == ActivateResult::ACTIVATED && jerk_processor_) {
        jerk_reference_revision_ = trajectory_manager_.runningRevision();
        storeForceReferenceMetadata();
    }
    return result;
}

void WbChain::storeForceReferenceMetadata() {
    const auto& running = trajectory_manager_.running();
    auto metadata = std::make_shared<WbControlPlan>();
    metadata->active_joints = running.traj.body_joint_names;
    metadata->has_goal = running.has_goal;
    metadata->goal_x = running.goal_x;
    metadata->goal_y = running.goal_y;
    metadata->goal_yaw = running.goal_yaw;
    if (running.traj.reference_origin && metadata->has_goal) {
        MPCState relative;
        relative.x = metadata->goal_x; relative.y = metadata->goal_y; relative.theta = metadata->goal_yaw;
        const auto global = WbRelativeFrame::toGlobal(relative, *running.traj.reference_origin);
        metadata->goal_x = global.x; metadata->goal_y = global.y; metadata->goal_yaw = global.theta;
    }
    std::lock_guard<std::mutex> lock(plan_mutex_);
    current_plan_ = std::move(metadata);
}

void WbChain::tick(const WbInput& input) {
    if (trajectory_manager_.hasActiveIkOverride())
        trajectory_manager_.applyActiveIkOverride();
    if (!jerk_processor_) {
        runWholeBodyMpcSolve(trajectory_manager_.running(), false, input);
        return;
    }
    // An FSM exit resets the numerical executor immediately, before any solve.
    if (!tickForceLifecycle(input)) return;
    const auto feedback = solveFeedback(input);
    const auto& running = trajectory_manager_.running();
    if (jerk_reference_revision_ != trajectory_manager_.runningRevision()) {
        // IK patched this one authoritative reference; it changes targets only.
        if (!submitForceReference(running, feedback)) {
            RCLCPP_ERROR(logger_, "[wb force] authoritative IK reference rejected");
            return;
        }
        jerk_reference_revision_ = trajectory_manager_.runningRevision();
        storeForceReferenceMetadata();
    }
    jerk_processor_->requestSolve(feedback);
}

bool WbChain::tickForceLifecycle(const WbInput& input) {
    const auto& running = trajectory_manager_.running();
    const bool valid = running.valid && !running.traj.traj.points.empty();
    const bool stop = valid && running.traj.stop_requested;
    const bool stopped_by_fsm = !stop &&
        input.fsm_state_code != morphi_msgs::msg::FsmState::STATE_MOTION &&
        input.fsm_state_code != morphi_msgs::msg::FsmState::STATE_MODEL;
    if (!valid || stopped_by_fsm) {
        state_machine_.withLock([this](auto& state) {
            clearPlans();
            on_transition_();
            state.finishToIdle(true);
        });
        return false;
    }
    const auto& points = running.traj.traj.points;
    double duration = std::max(0.0, pointTimeSec(points.back()) - pointTimeSec(points.front()));
    const double now_sec = std::chrono::duration<double>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    double elapsed = now_sec - running.traj.received_steady_sec;
    if (batch_running_ && !stop) {
        std::lock_guard<std::mutex> batch_lock(batch_mutex_);
        const auto batch_elapsed=batch_processor_->batchTimePastEndSec();
        if (!batch_elapsed) return true;  // invalid feedback is not trajectory completion
        // Rolling source time is not re-zeroed at each receipt. For mixed
        // chassis/body packets, wait for both references to finish.
        elapsed=batch_has_other_ ? std::min(elapsed-duration,*batch_elapsed) : *batch_elapsed;
        duration=0.0;
    }
    if (!external_trajectory_owned_.empty() && !stop) {
        const double shared_elapsed=external_elapsed_.load();
        if (!std::isfinite(shared_elapsed) && running.traj.external_joint_only) return true;
        if (std::isfinite(shared_elapsed)) {
            elapsed=running.traj.external_joint_only?shared_elapsed:std::min(elapsed-duration,shared_elapsed);
            duration=0;
        }
    }
    constexpr double kRollingInputQuietSec = 0.50;
    const bool source_quiet = now_sec - trajectory_manager_.lastReferenceUpdateSec() >= kRollingInputQuietSec;
    const bool stop_complete=!(stop && batch_running_) || batch_processor_->batchStopComplete();
    const double finish_offset = stop ? 0.0 : p_.wb_finish_sign_time_offset;
    if (!finish_sign_published_ && stop_complete && source_quiet && elapsed > duration + finish_offset) {
        std_msgs::msg::Int8 sign;
        sign.data = 1;
        safe_publish::safePublish(pubs_.finish_sign_pub, sign, logger_, "/mpc_finish_sign");
        finish_sign_published_ = true;
    }
    // A normal reference tail remains an MPC static-position target and keeps WB ownership.
    // Only explicit stops retain the existing external completion/exit protocol.
    const double transition_offset = stop ? 0.0 : p_.wb_state_transition_time_offset;
    if (stop && stop_complete && source_quiet && elapsed > duration + transition_offset) {
        state_machine_.withLock([this](auto& state) {
            clearPlans();
            on_transition_();
            state.finishToIdle(true);
        });
        return false;
    }
    if (elapsed > duration + p_.wb_deadzone_scale_switch_time_offset)
        chassis_goal_deadzone_scale_x10_.store(200, std::memory_order_relaxed);
    return true;
}

void WbChain::holdTick(const WbInput& input){
    if (!has_last_body_cmd_point_) return;
    WbRuntimeData hold_runtime;
    if (prepareHoldWholeBodyTrajectoryFromLastPublished(hold_runtime)) {
        trajectory_manager_.setHolding(hold_runtime, clock_->now().seconds());
        if (!runWholeBodyMpcSolve(trajectory_manager_.holding(), true, input)) {
            // DebugPublishWholeBodyFailSign("hold");  // 暂时注释，排查单独发布
        }
    }
}

bool WbChain::hasActivePlan() const {
    std::lock_guard<std::mutex> lk(plan_mutex_);
    return current_plan_ != nullptr;
}

size_t WbChain::activeJointsSize() const {
    std::lock_guard<std::mutex> lock(plan_mutex_);
    return current_plan_ ? current_plan_->active_joints.size() : 0;
}

void WbChain::DebugPublishWholeBodyFailSign(const std::string& tag) {
    sensor_msgs::msg::JointState body_cmd;
    body_cmd.header.stamp = clock_->now();
    body_cmd.name.push_back("debug_" + tag + "_wb_failupdate_sign");
    body_cmd.position.push_back(1.0);
    body_cmd.velocity.push_back(0.0);
    safe_publish::safePublish(pubs_.body_cmd_pub, body_cmd, logger_, "/body_cmd");
}

bool WbChain::prepareHoldWholeBodyTrajectoryFromLastPublished(WbRuntimeData& hold_runtime) {
    if (!has_last_body_cmd_point_ || last_body_cmd_point_.name.empty() ||
        last_body_cmd_point_.position.size() != last_body_cmd_point_.name.size()) {
        return false;
    }
    trajectory_msgs::msg::JointTrajectory hold_traj;
    hold_traj.joint_names = last_body_cmd_point_.name;
    trajectory_msgs::msg::JointTrajectoryPoint p;
    p.positions = last_body_cmd_point_.position;
    p.velocities.assign(hold_traj.joint_names.size(), 0.0);
    p.accelerations.assign(hold_traj.joint_names.size(), 0.0);
    hold_traj.points.assign(static_cast<size_t>(std::max(1, p_.wb_T)), p);
    for (size_t k = 0; k < hold_traj.points.size(); ++k) {
        hold_traj.points[k].time_from_start.sec = static_cast<int32_t>(k * p_.wb_dt);
        hold_traj.points[k].time_from_start.nanosec =
            static_cast<uint32_t>((k * p_.wb_dt - hold_traj.points[k].time_from_start.sec) * 1e9);
    }
    hold_runtime = WbRuntimeData();
    hold_runtime.traj = hold_traj;
    for (size_t i = 0; i < hold_traj.joint_names.size(); ++i) {
        hold_runtime.joint_name_to_index[hold_traj.joint_names[i]] = i;
    }
    for (const auto& jn : hold_traj.joint_names) {
        if (std::find(kUpstreamChassisJointNames.begin(),
                      kUpstreamChassisJointNames.end(),
                      jn) != kUpstreamChassisJointNames.end()) {
            continue;
        }
        hold_runtime.body_joint_names.push_back(jn);
    }
    return true;
}

bool WbChain::runWholeBodyMpcSolve(
    const PendingData<WbRuntimeData>& wb_exec,
    bool is_hold,
    const WbInput& input) {
    if (!wb_exec.valid) {
        RCLCPP_WARN_THROTTLE(logger_, *clock_, 1000,
            "[whole-body mpc] runWholeBodyMpcSolve called with invalid wb_exec.");
        return false;
    }
    const double solve_time = clock_->now().seconds();
    const auto wb_t0 = std::chrono::steady_clock::now();
    const auto wb_sample_t0 = std::chrono::steady_clock::now();
    getWholeBodyRefPoints(wb_exec, p_.wb_T, is_hold, input);
    if (just_transitioned_ && !is_hold) { just_transitioned_ = false; return true; }

    const auto wb_sample_t1 = std::chrono::steady_clock::now();
    sensor_msgs::msg::JointState body_ref_point;
    bool wb_solved = false;
    Eigen::VectorXd iter_last_u;
    Eigen::MatrixXd best_u_seq;
    Eigen::MatrixXd best_x_seq;
    int wb_iter_count = 0;
    double wb_iter_solve_ms_sum = 0.0;
    double wb_iter_solve_ms_max = 0.0;
    auto pack_u = [&](const sensor_msgs::msg::JointState& ref, const Eigen::MatrixXd& useq)->Eigen::VectorXd {
        (void)ref;
        // first-column control as the iteration convergence signal
        if (useq.cols() == 0) return Eigen::VectorXd::Zero(0);
        return useq.col(0);
    };
    const double wb_iter_start = clock_->now().seconds();
    bool wb_break_by_timeout = false, wb_break_by_solve_false = false;
    std::string wb_solve_fail_reason;
    const auto wb_iter_t0 = std::chrono::steady_clock::now();
    for (int iter = 0; iter < p_.wb_max_iter; ++iter) {
        if (clock_->now().seconds() - wb_iter_start > p_.wb_max_mpc_time) { wb_break_by_timeout = true; break; }
        sensor_msgs::msg::JointState iter_ref_point;
        Eigen::MatrixXd iter_u_seq;
        Eigen::MatrixXd iter_x_seq;
        const auto wb_one_solve_t0 = std::chrono::steady_clock::now();
        if (!solveWholeBodyMpc(p_.wb_T, wb_exec, input, iter_u_seq, iter_x_seq, iter_ref_point, wb_solve_fail_reason)) {
            wb_break_by_solve_false = true; break;
        }
        const auto wb_one_solve_t1 = std::chrono::steady_clock::now();
        const double one_ms = std::chrono::duration<double, std::milli>(wb_one_solve_t1 - wb_one_solve_t0).count();
        wb_iter_solve_ms_sum += one_ms; wb_iter_solve_ms_max = std::max(wb_iter_solve_ms_max, one_ms);
        wb_iter_count++;
        const Eigen::VectorXd iter_u = pack_u(iter_ref_point, iter_u_seq);
        if (wb_solved && iter_last_u.size() == iter_u.size()) {
            const double du = (iter_u - iter_last_u).cwiseAbs().sum();
            body_ref_point = iter_ref_point; iter_last_u = iter_u; best_u_seq = iter_u_seq; best_x_seq = iter_x_seq;
            if (du < p_.wb_du_threshold) { wb_solved = true; break; }
        } else {
            body_ref_point = iter_ref_point; iter_last_u = iter_u; best_u_seq = iter_u_seq; best_x_seq = iter_x_seq;
        }
        wb_solved = true;
    }
    const auto wb_iter_t1 = std::chrono::steady_clock::now();
    if (!wb_solved) {
        if (wb_break_by_timeout) RCLCPP_ERROR_THROTTLE(logger_, *clock_, 1000, "[whole-body mpc] solve skipped: outer iteration timeout (elapsed > wb_max_mpc_time).");
        else if (wb_break_by_solve_false) RCLCPP_ERROR_THROTTLE(logger_, *clock_, 1000, "\033[33m[whole-body mpc] solve skipped: solveWholeBodyMpc returned false.\033[0m");
        else RCLCPP_ERROR_THROTTLE(logger_, *clock_, 1000, "[whole-body mpc] solve skipped: unknown no-solution path.");
        RCLCPP_ERROR(logger_,
            "\033[33m[WB_TICK_RET_FALSE] reason=wb_solved_false timeout=%d solve_false=%d detail=%s\033[0m",
            wb_break_by_timeout ? 1 : 0, wb_break_by_solve_false ? 1 : 0,
            wb_solve_fail_reason.empty() ? "none" : wb_solve_fail_reason.c_str());
        writeStandstillPlan(wb_exec, is_hold, input, solve_time);
        return false;
    }
    const int nu = static_cast<int>(best_u_seq.rows()), N = static_cast<int>(best_u_seq.cols());
    if (nu <= 0 || N <= 0) {
        RCLCPP_ERROR(logger_,
            "[WB_TICK_RET_FALSE] reason=invalid_u_seq_shape nu=%d N=%d", nu, N);
        writeStandstillPlan(wb_exec, is_hold, input, solve_time);
        return false;
    }

    // Store the raw solved sequence as an atomic plan; the publish thread picks
    // the step for the current time and applies limit check + chassis IK.
    auto plan = std::make_shared<WbControlPlan>();
    plan->u_seq = best_u_seq;
    plan->x_seq = best_x_seq;
    plan->ref_point = body_ref_point;
    plan->active_joints = wb_active_joints_;
    plan->qp_joint_order = qp_joint_order_;
    plan->num_steps = N;
    plan->delay_num = p_.delay_num;
    plan->step_dt = p_.wb_dt;
    plan->solve_time = solve_time;
    plan->is_hold = is_hold;
    if (!is_hold) {
        plan->rm_ctrl_cmd_vel = wb_exec.traj.rm_ctrl_cmd_vel;
    }
    if (!is_hold && wb_exec.has_goal) {
        plan->goal_x = wb_exec.goal_x;
        plan->goal_y = wb_exec.goal_y;
        plan->goal_yaw = wb_exec.goal_yaw;
        plan->has_goal = true;
    }
    {
        std::lock_guard<std::mutex> lk(plan_mutex_);
        if (is_hold) hold_plan_ = plan;
        else current_plan_ = plan;
    }

    // last_body_cmd_point_ is now updated via setLastBodyCmdPoint() from the publish thread inbox.

    const auto wb_t1 = std::chrono::steady_clock::now();
    const double wb_sample_ms = std::chrono::duration<double, std::milli>(wb_sample_t1 - wb_sample_t0).count();
    const double wb_iter_ms = std::chrono::duration<double, std::milli>(wb_iter_t1 - wb_iter_t0).count();
    const double wb_total_ms = std::chrono::duration<double, std::milli>(wb_t1 - wb_t0).count();
    const double wb_iter_solve_ms_avg = (wb_iter_count > 0) ? (wb_iter_solve_ms_sum / static_cast<double>(wb_iter_count)) : 0.0;
    RCLCPP_INFO_THROTTLE(logger_, *clock_, 1000,
        "[wb perf] total=%.2fms sample=%.2fms iter_total=%.2fms iter_cnt=%d solve_avg=%.2fms solve_max=%.2fms hold=%d",
        wb_total_ms, wb_sample_ms, wb_iter_ms, wb_iter_count, wb_iter_solve_ms_avg, wb_iter_solve_ms_max, is_hold ? 1 : 0);
    return true;
}

// On solve failure, write a hold-in-place plan so the publish thread does not starve on a
// stale/absent plan. Arm joints hold at the measured body_state position with zero velocity;
// chassis (base rows of u_seq) gets zero velocity. Built directly from wb_exec.traj (normalized,
// canonical-ordered) so it stays self-consistent regardless of where the solve aborted.
void WbChain::writeStandstillPlan(const PendingData<WbRuntimeData>& wb_exec,
                                    bool is_hold, const WbInput& input, double solve_time) {
    const std::unordered_map<std::string, double> empty_map;
    const auto& body_state_pos_map = input.body_state_pos_map ? *input.body_state_pos_map : empty_map;
    const auto& fb_traj = wb_exec.traj.traj;
    const auto& fb_body_joints = wb_exec.traj.body_joint_names;
    const int fb_T = std::max(1, p_.wb_T);

    // ==================== ① 选择 standstill 上肢锚点 ====================
    std::vector<std::string> valid_body_joints;
    std::vector<std::string> excluded_joints;  // 统计剔除的关节（用于日志）
    std::unordered_map<std::string, double> hold_position_map;

    auto body_state_is_nan = [&](const std::string& jn) {
        const auto bs_it = body_state_pos_map.find(jn);
        return bs_it != body_state_pos_map.end() && !std::isfinite(bs_it->second);
    };
    auto record_excluded_once = [&](const std::string& jn) {
        if (std::find(excluded_joints.begin(), excluded_joints.end(), jn) == excluded_joints.end()) {
            excluded_joints.push_back(jn);
        }
    };
    auto is_traj_body_joint = [&](const std::string& jn) {
        return std::find(fb_body_joints.begin(), fb_body_joints.end(), jn) != fb_body_joints.end();
    };

    if (has_last_body_cmd_point_ && !last_body_cmd_point_.name.empty()) {
        for (size_t i = 0; i < last_body_cmd_point_.name.size(); ++i) {
            if (i >= last_body_cmd_point_.position.size()) continue;
            const auto& jn = last_body_cmd_point_.name[i];
            if (!is_traj_body_joint(jn)) continue;
            if (body_state_is_nan(jn)) {
                record_excluded_once(jn);
                continue;
            }
            if (!std::isfinite(last_body_cmd_point_.position[i])) continue;
            if (hold_position_map.emplace(jn, last_body_cmd_point_.position[i]).second) {
                valid_body_joints.push_back(jn);
            }
        }
    } else {
        for (const auto& jn : fb_body_joints) {
            const auto bs_it = body_state_pos_map.find(jn);
            if (bs_it == body_state_pos_map.end()) continue;
            if (!std::isfinite(bs_it->second)) {
                record_excluded_once(jn);
                continue;
            }
            hold_position_map[jn] = bs_it->second;
            valid_body_joints.push_back(jn);
        }
    }

    // 统计日志：一次性报告所有剔除的关节
    if (!excluded_joints.empty()) {
        std::string excluded_list;
        for (size_t i = 0; i < excluded_joints.size(); ++i) {
            excluded_list += excluded_joints[i];
            if (i + 1 < excluded_joints.size()) excluded_list += ", ";
        }
        RCLCPP_WARN_THROTTLE(logger_, *clock_, 1000,
            "[wb standstill] excluded %zu joint(s) due to body_state NaN: [%s]",
            excluded_joints.size(), excluded_list.c_str());
    }

    // ==================== ② 构造动态维度的 plan ====================
    auto fb_plan = std::make_shared<WbControlPlan>();

    // qp_joint_order = base + valid_body_joints（动态维度）
    fb_plan->qp_joint_order.clear();
    for (const auto& jn : fb_traj.joint_names) {
        if (jn == "base_x_joint" || jn == "base_y_joint" || jn == "base_yaw_joint") {
            fb_plan->qp_joint_order.push_back(jn);  // base 关节保留
        } else {
            // body 关节：只加入 valid_body_joints 中的
            auto it = std::find(valid_body_joints.begin(), valid_body_joints.end(), jn);
            if (it != valid_body_joints.end()) {
                fb_plan->qp_joint_order.push_back(jn);
            }
        }
    }

    fb_plan->active_joints = valid_body_joints;  // 只含有效关节

    const int nx = static_cast<int>(fb_plan->qp_joint_order.size());  // 动态维度
    fb_plan->u_seq = Eigen::MatrixXd::Zero(nx, fb_T);
    fb_plan->x_seq = Eigen::MatrixXd::Zero(nx, fb_T);

    // ==================== ③ 填充 x_seq（只遍历 qp_joint_order）====================
    for (int k = 0; k < fb_T; ++k) {
        for (int i = 0; i < nx; ++i) {
            const auto& jn = fb_plan->qp_joint_order[i];
            if (jn == "base_x_joint") {
                fb_plan->x_seq(i, k) = input.has_odom ? solve_input_state_.x : 0.0;
            } else if (jn == "base_y_joint") {
                fb_plan->x_seq(i, k) = input.has_odom ? solve_input_state_.y : 0.0;
            } else if (jn == "base_yaw_joint") {
                fb_plan->x_seq(i, k) = input.has_odom ? solve_input_state_.theta : 0.0;
            } else {
                const auto hold_it = hold_position_map.find(jn);
                if (hold_it != hold_position_map.end()) {
                    fb_plan->x_seq(i, k) = hold_it->second;
                }
            }
        }
    }

    // ==================== ④ 构造 ref_point（只含 valid_body_joints）====================
    fb_plan->ref_point.name = valid_body_joints;
    fb_plan->ref_point.position.assign(valid_body_joints.size(), 0.0);
    fb_plan->ref_point.velocity.assign(valid_body_joints.size(), 0.0);
    for (size_t j = 0; j < valid_body_joints.size(); ++j) {
        const auto& jn = valid_body_joints[j];
        const auto hold_it = hold_position_map.find(jn);
        if (hold_it != hold_position_map.end()) {
            fb_plan->ref_point.position[j] = hold_it->second;
        }
    }

    // ==================== ⑤ 元数据 ====================
    fb_plan->num_steps = fb_T;
    fb_plan->delay_num = p_.delay_num;
    fb_plan->step_dt = p_.wb_dt;
    fb_plan->solve_time = solve_time;
    fb_plan->is_hold = is_hold;
    if (!is_hold) {
        fb_plan->rm_ctrl_cmd_vel = wb_exec.traj.rm_ctrl_cmd_vel;
    }
    if (!is_hold && wb_exec.has_goal) {
        fb_plan->goal_x = wb_exec.goal_x;
        fb_plan->goal_y = wb_exec.goal_y;
        fb_plan->goal_yaw = wb_exec.goal_yaw;
        fb_plan->has_goal = true;
    }

    // ==================== ⑥ 写入 plan ====================
    {
        std::lock_guard<std::mutex> lk(plan_mutex_);
        if (is_hold) hold_plan_ = fb_plan;
        else current_plan_ = fb_plan;
    }

    RCLCPP_WARN_THROTTLE(logger_, *clock_, 1000,
        "\033[33m[whole-body mpc] solve failed -> wrote Standstill fallback plan "
        "(body_joints=%zu valid=%zu excluded=%zu qp_dims=%zu T=%d hold=%d).\033[0m",
        fb_body_joints.size(), valid_body_joints.size(), excluded_joints.size(),
        fb_plan->qp_joint_order.size(), fb_T, is_hold ? 1 : 0);
}

bool WbChain::getActiveGoal(double& x, double& y, double& yaw) const {
    std::lock_guard<std::mutex> lk(plan_mutex_);
    if (!current_plan_ || !current_plan_->has_goal) return false;
    x = current_plan_->goal_x;
    y = current_plan_->goal_y;
    yaw = current_plan_->goal_yaw;
    if (!jerk_processor_ && relative_frame_) {
        MPCState relative;
        relative.x = x; relative.y = y; relative.theta = yaw;
        const auto global = relative_frame_->relativePoseToGlobal(relative);
        x = global.x; y = global.y; yaw = global.theta;
    }
    return true;
}

void WbChain::getWholeBodyRefPoints(const PendingData<WbRuntimeData>& wb_exec, const int T,
                                    bool is_hold, const WbInput& input){
    if (!wb_exec.valid) {
        return;
    }
    const auto& wb_runtime = wb_exec.traj;
    P_.clear();
    const auto& ref_traj = wb_runtime.traj;
    const auto& wb_traj_joint_name_to_index = wb_runtime.joint_name_to_index;

    const auto bx_it = wb_traj_joint_name_to_index.find("base_x_joint");
    const auto by_it = wb_traj_joint_name_to_index.find("base_y_joint");
    const auto byaw_it = wb_traj_joint_name_to_index.find("base_yaw_joint");
    const bool has_base_all = (bx_it != wb_traj_joint_name_to_index.end() &&
                               by_it != wb_traj_joint_name_to_index.end() &&
                               byaw_it != wb_traj_joint_name_to_index.end());
    if (!has_base_all) {
        RCLCPP_INFO_THROTTLE(logger_, *clock_, 5000,
            "[whole-body mpc] arm-only trajectory (no base joints), chassis ref sampling skipped.");
    }
    const size_t base_x_idx = has_base_all ? bx_it->second : 0;
    const size_t base_y_idx = has_base_all ? by_it->second : 0;
    const size_t base_yaw_idx = has_base_all ? byaw_it->second : 0;

    const double now_sec = clock_->now().seconds();
    const double t_cur = now_sec - wb_exec.start_time_sec;
    const double total_duration = p_.wb_dt * static_cast<double>(ref_traj.points.size());

    // finish_sign 发布时机（独立超参，可为负）—— 仅在非 hold 状态下生效
    if (!is_hold && !finish_sign_published_ &&
        t_cur > total_duration + p_.wb_finish_sign_time_offset) {
        std_msgs::msg::Int8 finish_sign;
        finish_sign.data = 1;
        RCLCPP_INFO(logger_, "[wb finish sign] publish now=%.9f", now_sec);
        safe_publish::safePublish(
            pubs_.finish_sign_pub, finish_sign, logger_, "/mpc_finish_sign");
        finish_sign_published_ = true;
    }

    // 状态机切回 IDLE 的时机（独立超参，可为负）—— 仅在非 hold 状态下生效
    if (!is_hold && t_cur > total_duration +
        (wb_runtime.stop_requested ? 0.0 : p_.wb_state_transition_time_offset)) {
        state_machine_.withLock([this](auto& state) {
            clearPlans();
            on_transition_();
            just_transitioned_ = true;
            state.finishToIdle(true);
        });
    } else if (!is_hold && !wb_runtime.stop_requested &&
               input.fsm_state_code != morphi_msgs::msg::FsmState::STATE_MOTION &&
               input.fsm_state_code != morphi_msgs::msg::FsmState::STATE_MODEL) {
        // 仅上肢轨迹允许通过切 FSM 状态提前退出 WB 链路。
        state_machine_.withLock([this](auto& state) {
            clearPlans();
            on_transition_();
            just_transitioned_ = true;
            state.finishToIdle(true);
        });
    }

    // 底盘目标死区放大：过 duration 后直接置 200（实际 scale=20）。
    // 仅非 hold 计划参与；hold（is_hold=true）时链路已处于 IDLE/HOLD，has_goal=false，死区本就不生效。
    if (!is_hold && t_cur > total_duration + p_.wb_deadzone_scale_switch_time_offset) {
        chassis_goal_deadzone_scale_x10_.store(200, std::memory_order_relaxed);
    }

    int base_idx = static_cast<int>(std::floor(t_cur / p_.wb_dt));
    if (base_idx < 0) base_idx = 0;

    P_.reserve(T);
    for (int j = 0; j < T; ++j) {
        int idx = base_idx + (j + 1);
        if (idx < 0) idx = 0;
        if (idx >= static_cast<int>(ref_traj.points.size())) {
            idx = static_cast<int>(ref_traj.points.size()) - 1;
        }
        const auto& point = ref_traj.points[static_cast<size_t>(idx)];
        if (!has_base_all || point.positions.size() <= std::max({base_x_idx, base_y_idx, base_yaw_idx})) {
            TrajPoint tp;
            tp.x = solve_input_state_.x;
            tp.y = solve_input_state_.y;
            tp.theta = solve_input_state_.theta;
            tp.v = 0.0;
            tp.w = 0.0;
            normlize_theta(tp.theta);
            P_.push_back(tp);
            continue;
        }
        TrajPoint tp;
        tp.x = point.positions[base_x_idx];
        tp.y = point.positions[base_y_idx];
        tp.theta = point.positions[base_yaw_idx];
        if (point.velocities.size() == point.positions.size()) {
            const double vx = point.velocities[base_x_idx];
            const double vy = point.velocities[base_y_idx];
            tp.v = vx * std::cos(tp.theta) + vy * std::sin(tp.theta);
        } else {
            tp.v = 0.0;
        }
        tp.w = (point.velocities.size() == point.positions.size()) ? point.velocities[base_yaw_idx] : 0.0;
        normlize_theta(tp.theta);
        P_.push_back(tp);
    }

    nav_msgs::msg::Path path;
    path.header.frame_id = "map";
    path.header.stamp = clock_->now();
    for (size_t i = 0; i < P_.size(); i++){
        geometry_msgs::msg::PoseStamped pose;
        pose.header.frame_id = "map";
        pose.header.stamp = clock_->now();
        MPCState path_pose;
        path_pose.x = P_[i].x;
        path_pose.y = P_[i].y;
        path_pose.theta = P_[i].theta;
        if (relative_frame_) path_pose = relative_frame_->relativePoseToGlobal(path_pose);
        pose.pose.position.x = path_pose.x;
        pose.pose.position.y = path_pose.y;
        tf2::Quaternion q;
        q.setRPY(0, 0, path_pose.theta);
        pose.pose.orientation.x = q.x();
        pose.pose.orientation.y = q.y();
        pose.pose.orientation.z = q.z();
        pose.pose.orientation.w = q.w();
        path.poses.push_back(pose);
    }
    safe_publish::safePublish(pubs_.ref_path_pub, path, logger_, "/mpc/Ref_path_wb");
}

bool WbChain::buildWholeBodyActiveJointList(const WbRuntimeData& wb_runtime, const WbInput& input) {
    if (!p_.wb_limits_ready) {
        RCLCPP_ERROR(logger_,
            "[whole-body mpc] strict mode: limit config not ready, whole-body optimization disabled.");
        return false;
    }
    const std::unordered_map<std::string, double> empty_map;
    const auto& body_state_pos_map = input.body_state_pos_map ? *input.body_state_pos_map : empty_map;
    wb_active_joints_.clear();
    wb_active_joints_.reserve(wb_runtime.body_joint_names.size());
    for (const auto& joint_name : wb_runtime.body_joint_names) {
        const auto ddr_traj_it = wb_runtime.joint_name_to_index.find(joint_name);
        if (ddr_traj_it == wb_runtime.joint_name_to_index.end()) {
            RCLCPP_ERROR(logger_,
                "[whole-body mpc] trajectory index missing for joint '%s'.", joint_name.c_str());
            return false;
        }
        const auto limit_it = p_.body_joint_limit_map.find(joint_name);
        if (limit_it == p_.body_joint_limit_map.end()) {
            RCLCPP_ERROR(logger_,
                "[whole-body mpc] limit config missing for joint '%s'.", joint_name.c_str());
            return false;
        }
        const auto meas_it = body_state_pos_map.find(joint_name);
        if (meas_it == body_state_pos_map.end()) {
            if (mayDropMissingUpperBodyFeedback(joint_name)) {
                RCLCPP_WARN_THROTTLE(logger_, *clock_, 1000,
                    "[whole-body mpc] body_state missing head joint '%s', drop from active joints this tick.",
                    joint_name.c_str());
                continue;
            }
            RCLCPP_ERROR(logger_,
                "[whole-body mpc] body_state missing joint '%s', abort this optimization tick.",
                joint_name.c_str());
            return false;
        }
        if (!std::isfinite(meas_it->second)) {
            if (mayDropNonfiniteUpperBodyFeedback(joint_name)) {
                RCLCPP_WARN_THROTTLE(logger_, *clock_, 1000,
                    "[whole-body mpc] body_state NaN for head/gripper joint '%s', drop from active joints this tick.",
                    joint_name.c_str());
                continue;
            }
            RCLCPP_ERROR(logger_,
                "[whole-body mpc] body_state NaN for joint '%s', abort this optimization tick.",
                joint_name.c_str());
            return false;
        }
        wb_active_joints_.push_back(joint_name);
    }

    // Build QP joint order table from trajectory order (base joints + active arm joints).
    // Base joints are treated symmetrically: present in traj → enter QP; absent → chassis not in QP.
    qp_joint_order_.clear();
    qp_joint_to_idx_.clear();
    for (const auto& jn : wb_runtime.traj.joint_names) {
        const bool is_base =
            std::find(kUpstreamChassisJointNames.begin(),
                      kUpstreamChassisJointNames.end(),
                      jn) != kUpstreamChassisJointNames.end();
        if (is_base) {
            if (wb_runtime.joint_name_to_index.count(jn)) {
                qp_joint_to_idx_[jn] = static_cast<int>(qp_joint_order_.size());
                qp_joint_order_.push_back(jn);
            }
        } else {
            if (std::find(wb_active_joints_.begin(), wb_active_joints_.end(), jn) != wb_active_joints_.end()) {
                qp_joint_to_idx_[jn] = static_cast<int>(qp_joint_order_.size());
                qp_joint_order_.push_back(jn);
            }
        }
    }

    mpc_solver_->resetIfJointOrderChanged(qp_joint_order_);
    return true;
}

bool WbChain::buildWholeBodyBodyReferencePoint(
    const WbRuntimeData& wb_runtime,
    const trajectory_msgs::msg::JointTrajectoryPoint& execution_point,
    sensor_msgs::msg::JointState& body_reference_point,
    std::string& fail_reason) const {
    body_reference_point.name = wb_runtime.body_joint_names;
    body_reference_point.position.resize(wb_runtime.body_joint_names.size(), 0.0);
    body_reference_point.velocity.resize(wb_runtime.body_joint_names.size(), 0.0);
    for (size_t j = 0; j < wb_runtime.body_joint_names.size(); ++j) {
        const auto it = wb_runtime.joint_name_to_index.find(wb_runtime.body_joint_names[j]);
        if (it == wb_runtime.joint_name_to_index.end()) {
            RCLCPP_ERROR(logger_,
                "[whole-body mpc] exec point index missing for joint '%s'.",
                wb_runtime.body_joint_names[j].c_str());
            fail_reason = "exec_pt_index_missing:" + wb_runtime.body_joint_names[j];
            return false;
        }
        const size_t src = it->second;
        if (src >= execution_point.positions.size()) {
            RCLCPP_ERROR(logger_,
                "[whole-body mpc] exec point position OOB. joint='%s' src=%zu size=%zu",
                wb_runtime.body_joint_names[j].c_str(), src, execution_point.positions.size());
            fail_reason = "exec_pt_pos_oob:" + wb_runtime.body_joint_names[j];
            return false;
        }
        body_reference_point.position[j] = execution_point.positions[src];
        body_reference_point.velocity[j] =
            (execution_point.velocities.size() == execution_point.positions.size())
                ? execution_point.velocities[src] : 0.0;
    }
    return true;
}

bool WbChain::buildWholeBodyReferenceSequences(
    const WbRuntimeData& wb_runtime,
    int horizon,
    int base_index,
    int state_dim,
    Eigen::VectorXd& state_reference,
    Eigen::VectorXd& control_reference,
    std::string& fail_reason) {
    const int N = std::max(1, horizon);
    const int nu = state_dim;
    const auto& trajectory = wb_runtime.traj;
    const auto& trajectory_indices = wb_runtime.joint_name_to_index;
    auto x_index = [state_dim](int k, int i) { return k * state_dim + i; };
    auto u_index = [nu](int k, int i) { return k * nu + i; };

    double unwrapped_ref_yaw = solve_input_state_.theta;
    for (int k = 0; k < N; ++k) {
        const int idx = std::min(
            static_cast<int>(trajectory.points.size()) - 1,
            base_index + k + 1);
        const auto& point = trajectory.points[static_cast<size_t>(idx)];
        const bool has_vel = point.velocities.size() == point.positions.size();
        for (int i = 0; i < state_dim; ++i) {
            const auto& joint_name = qp_joint_order_[static_cast<size_t>(i)];
            const int base_kind = baseJointKind(joint_name);
            if (base_kind >= 0) {
                const auto trajectory_it = trajectory_indices.find(joint_name);
                const bool in_trajectory =
                    trajectory_it != trajectory_indices.end() &&
                    trajectory_it->second < point.positions.size();
                if (in_trajectory) {
                    double reference_position = point.positions[trajectory_it->second];
                    if (base_kind == 2) {
                        reference_position = unwrapAngleNear(reference_position, unwrapped_ref_yaw);
                        unwrapped_ref_yaw = reference_position;
                    }
                    state_reference[x_index(k, i)] = reference_position;
                    control_reference[u_index(k, i)] =
                        has_vel ? point.velocities[trajectory_it->second] : 0.0;
                } else {
                    state_reference[x_index(k, i)] =
                        (base_kind == 0) ? solve_input_state_.x :
                        (base_kind == 1) ? solve_input_state_.y : solve_input_state_.theta;
                    control_reference[u_index(k, i)] = 0.0;
                }
                continue;
            }

            const auto trajectory_it = trajectory_indices.find(joint_name);
            if (trajectory_it == trajectory_indices.end()) {
                RCLCPP_ERROR(logger_,
                    "[whole-body mpc] sample index missing for joint '%s'.", joint_name.c_str());
                fail_reason = "sample_index_missing:" + joint_name;
                return false;
            }
            const size_t source_index = trajectory_it->second;
            if (source_index >= point.positions.size()) {
                RCLCPP_ERROR(logger_,
                    "[whole-body mpc] sample position OOB. joint='%s' src=%zu size=%zu",
                    joint_name.c_str(), source_index, point.positions.size());
                fail_reason = "sample_pos_oob:" + joint_name;
                return false;
            }
            state_reference[x_index(k, i)] = point.positions[source_index];
            control_reference[u_index(k, i)] =
                has_vel ? point.velocities[source_index] : 0.0;
        }
    }
    return true;
}

bool WbChain::solveWholeBodyMpc(
    int horizon,
    const PendingData<WbRuntimeData>& wb_exec,
    const WbInput& input,
    Eigen::MatrixXd& u_seq_out,
    Eigen::MatrixXd& x_seq_out,
    sensor_msgs::msg::JointState& body_ref_point,
    std::string& fail_reason) {
    if (!wb_exec.valid) {
        RCLCPP_ERROR(logger_, "[whole-body mpc] invalid wb_exec.");
        fail_reason = "invalid_wb_exec"; return false;
    }
    const std::unordered_map<std::string, double> empty_map;
    const auto& body_state_pos_map = input.body_state_pos_map ? *input.body_state_pos_map : empty_map;
    const auto& wb_runtime = wb_exec.traj;
    const auto& wb_current_traj = wb_runtime.traj;
    const auto& wb_traj_joint_name_to_index = wb_runtime.joint_name_to_index;
    if (wb_current_traj.points.empty()) {
        RCLCPP_ERROR(logger_, "[whole-body mpc] empty trajectory points.");
        fail_reason = "empty_traj_points"; return false;
    }
    if (!buildWholeBodyActiveJointList(wb_runtime, input)) {
        fail_reason = "build_active_joint_list_failed"; return false;
    }
    const int N = std::max(1, horizon);
    const int J = static_cast<int>(wb_active_joints_.size());   // arm joints only
    const int MDIM = static_cast<int>(qp_joint_order_.size());  // total QP dims = base(0|3) + arm
    if (MDIM <= 0) {
        RCLCPP_WARN_THROTTLE(logger_, *clock_, 1000,
            "[whole-body mpc] no valid QP joints remain after body_state filtering; "
            "skip solve and use standstill fallback. active_body_joints=%d",
            J);
        fail_reason = "empty_qp_joint_order_after_body_state_filter";
        return false;
    }
    const int nx = MDIM; // [..joints in qp_joint_order_ order..]
    const int nu = MDIM;
    const int dimx = N * nx;
    const int dimu = N * nu;
    const int nvar = dimx + dimu;
    const int ncons_box_u = dimu;
    const int ncons_dyn = N * nx;
    const int ncons_du = std::max(0, (N - 1) * nu);
    const int ncons_box_x = N * J; // position box constraints only for arm joints
    const int ncons = ncons_box_u + ncons_dyn + ncons_du + ncons_box_x;
    RCLCPP_INFO_THROTTLE(logger_, *clock_, 1000,
        "[whole-body mpc] active joints=%d horizon=%d nx=%d nu=%d nvar=%d ncons=%d",
        J, N, nx, nu, nvar, ncons);

    const double now_sec = clock_->now().seconds();
    const double t_cur = now_sec - wb_exec.start_time_sec;
    const int base_idx = std::max(0, static_cast<int>(std::floor(t_cur / p_.wb_dt)));

    Eigen::VectorXd u_ref = Eigen::VectorXd::Zero(dimu);
    Eigen::VectorXd x_ref = Eigen::VectorXd::Zero(dimx);
    const int exec_idx = std::min(
        static_cast<int>(wb_current_traj.points.size()) - 1,
        base_idx + std::max(1, p_.delay_num));
    const auto& exec_pt = wb_current_traj.points[static_cast<size_t>(exec_idx)];
    if (!buildWholeBodyBodyReferencePoint(wb_runtime, exec_pt, body_ref_point, fail_reason)) {
        return false;
    }
    if (!wb_active_joints_.empty()) {
        std::string show;
        const size_t n = std::min<size_t>(3, wb_active_joints_.size());
        for (size_t i = 0; i < n; ++i) {
            if (i > 0) show += ", ";
            show += wb_active_joints_[i];
        }
        RCLCPP_INFO_THROTTLE(logger_, *clock_, 1000,
            "[whole-body mpc] active joints preview: %s", show.c_str());
    }

    if (!buildWholeBodyReferenceSequences(
            wb_runtime, N, base_idx, nx, x_ref, u_ref, fail_reason)) {
        return false;
    }

    const mpc_base::MpcWeights w = problem_builder_->buildWeights(qp_joint_order_, N);
    if (!mpc_solver_->ensureConfigured(N, J, qp_joint_order_, w, fail_reason)) {
        return false;
    }

    // current state x0
    Eigen::VectorXd x0 = Eigen::VectorXd::Zero(nx);
    int body_state_clamp_cnt = 0;
    bool body_state_oob_other_joint = false;
    for (int i = 0; i < nx; ++i) {
        const auto& joint_name = qp_joint_order_[i];
        const int bk = baseJointKind(joint_name);
        if (bk == 0) { x0[i] = solve_input_state_.x; continue; }
        if (bk == 1) { x0[i] = solve_input_state_.y; continue; }
        if (bk == 2) { x0[i] = solve_input_state_.theta; continue; }
        const auto meas_it = body_state_pos_map.find(joint_name);
        const auto lim_it = p_.body_joint_limit_map.find(joint_name);
        if (lim_it == p_.body_joint_limit_map.end()) {
            RCLCPP_ERROR(logger_,
                "[whole-body mpc] joint limit missing for '%s'.", joint_name.c_str());
            fail_reason = "x0_limit_missing:" + joint_name; return false;
        }
        const double q_min = lim_it->second.q_min;
        const double q_max = lim_it->second.q_max;
        if (meas_it != body_state_pos_map.end()) {
            double q_meas = meas_it->second;
            if (q_meas < q_min || q_meas > q_max) {
                if (joint_name == "Waist1_Joint" || joint_name == "Waist2_Joint") {
                    const double q_clamped = std::clamp(q_meas, q_min, q_max);
                    RCLCPP_WARN_THROTTLE(logger_, *clock_, 1000,
                        "[whole-body mpc] %s out-of-bound, clamp before solve: q=%.6f -> %.6f lim=[%.6f, %.6f].",
                        joint_name.c_str(), q_meas, q_clamped, q_min, q_max);
                    q_meas = q_clamped;
                    body_state_clamp_cnt++;
                } else {
                    body_state_oob_other_joint = true;
                    fail_reason = "body_state_oob:" + joint_name;
                    RCLCPP_ERROR_THROTTLE(logger_, *clock_, 1000,
                        "\033[33m[whole-body mpc] body_state out-of-bound, reject tick. joint=%s q=%.6f lim=[%.6f, %.6f].\033[0m",
                        joint_name.c_str(), q_meas, q_min, q_max);
                }
            }
            x0[i] = q_meas;
        } else {
            const auto trj_it = wb_traj_joint_name_to_index.find(joint_name);
            if (trj_it == wb_traj_joint_name_to_index.end() || trj_it->second >= exec_pt.positions.size()) {
                RCLCPP_ERROR(logger_,
                    "[whole-body mpc] x0 init failed for joint '%s'.", joint_name.c_str());
                fail_reason = "x0_init_failed:" + joint_name; return false;
            }
            x0[i] = exec_pt.positions[trj_it->second];
        }
    }
    if (body_state_clamp_cnt > 0) {
        RCLCPP_WARN_THROTTLE(logger_, *clock_, 1000,
            "[whole-body mpc] pre-solve body_state clamp count=%d (Waist1/Waist2).", body_state_clamp_cnt);
    }
    if (body_state_oob_other_joint) return false;

    Eigen::MatrixXd x_ref_mat, u_ref_mat;
    problem_builder_->reshapeReferences(
        x_ref, u_ref, N, nx, x_ref_mat, u_ref_mat);

    Eigen::MatrixXd x_opt, u_opt;
    const auto st = mpc_solver_->solve(x0, x_ref_mat, u_ref_mat, x_opt, u_opt);
    if (st != mpc_base::MpcStatus::kSuccess) {
        RCLCPP_ERROR(logger_, "[whole-body mpc] solve failed status=%d.",
            static_cast<int>(st));
        fail_reason = "mpc_solve_failed_status:" + std::to_string(static_cast<int>(st));
        return false;
    }
    // Output the full control and state sequences (rows follow qp_joint_order_; cols: N steps).
    u_seq_out = u_opt;
    x_seq_out = x_opt;
    // body_ref_point.position already holds q_ref (exec point) from the setup above;
    // Velocities are filled from the first control step for the iteration convergence signal.
    for (size_t j = 0; j < body_ref_point.name.size(); ++j) {
        const auto& name = body_ref_point.name[j];
        const auto qit = qp_joint_to_idx_.find(name);
        if (qit == qp_joint_to_idx_.end()) {
            continue;
        }
        body_ref_point.velocity[j] = u_opt(qit->second, 0);
    }
    // First-step base velocities for logging (0 if chassis not in QP).
    auto u0_of = [&](const char* n) -> double {
        const auto it = qp_joint_to_idx_.find(n);
        return (it == qp_joint_to_idx_.end()) ? 0.0 : u_opt(it->second, 0);
    };
    RCLCPP_INFO_THROTTLE(logger_, *clock_, 1000,
        "[whole-body mpc] solved seq: N=%d nu=%d vx0=%.3f vy0=%.3f w0=%.3f",
        N, nu, u0_of("base_x_joint"), u0_of("base_y_joint"), u0_of("base_yaw_joint"));
    return true;
}


void WbChain::readControlInto(sensor_msgs::msg::JointState& body_cmd,
                              geometry_msgs::msg::Twist& cmd_vel,
                              const FeedbackSnapshot& fb,
                              force_control::BodyCmdAux* aux) {
    if (jerk_processor_) {
        std::lock_guard<std::mutex> batch_lock(batch_mutex_);
        force_control::BodyCmdAux unused_aux;
        bool has_base = false, base_direct = false;
        geometry_msgs::msg::Twist velocity;
        if (!external_only_running_ && (!batch_running_ || batch_has_other_) &&
            !jerk_processor_->read(body_cmd, aux ? *aux : unused_aux, velocity,
                has_base, base_direct, clock_->now().seconds(), fb)) {
            if (!batch_running_) return;
            body_cmd=sensor_msgs::msg::JointState();
        }
        if (batch_running_ || external_only_running_) {
            if (!has_base && batch_direct_velocity_) {
                const double steady=std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
                velocity=batch_direct_smoother_->update(steady<batch_direct_end_sec_ ?
                    *batch_direct_velocity_ : geometry_msgs::msg::Twist(),steady);
                has_base=true; base_direct=true;
            }
            const auto output=batch_processor_ ? batch_processor_->process() : TrajectoryProcessor::Output();
            body_cmd.name.insert(body_cmd.name.end(),output.command.name.begin(),output.command.name.end());
            body_cmd.position.insert(body_cmd.position.end(),output.command.position.begin(),output.command.position.end());
            body_cmd.velocity.insert(body_cmd.velocity.end(),output.command.velocity.begin(),output.command.velocity.end());
            body_cmd.effort.resize(body_cmd.name.size(),0.0);
            auto& frame=aux ? *aux : unused_aux;
            frame.acceleration.name.insert(frame.acceleration.name.end(),output.acceleration.name.begin(),output.acceleration.name.end());
            frame.acceleration.acceleration.insert(frame.acceleration.acceleration.end(),output.acceleration.value.begin(),output.acceleration.value.end());
            frame.tracking_reference_required=true;
            frame.tracking_reference=output.reference;
        }
        if (aux && !batch_running_) {
            for (const char side : {'L', 'R'}) {
                const auto belongs = [side](const std::string& name) {
                    for (int j = 1; j <= 7; ++j)
                        if (name == std::string(1, side) + "arm" + std::to_string(j) + "_Joint") return true;
                    return false;
                };
                auto& acceleration = aux->acceleration;
                const auto count = std::count_if(acceleration.name.begin(), acceleration.name.end(), belongs);
                if (count == 0 || count == 7) continue;
                for (size_t i = acceleration.name.size(); i-- > 0;) {
                    if (!belongs(acceleration.name[i])) continue;
                    acceleration.name.erase(acceleration.name.begin() + static_cast<long>(i));
                    acceleration.acceleration.erase(acceleration.acceleration.begin() + static_cast<long>(i));
                }
            }
        }
        command_publisher_->fillChassis(body_cmd, cmd_vel, velocity, has_base, base_direct, fb);
        return;
    }
    std::shared_ptr<WbControlPlan> plan;
    {
        std::lock_guard<std::mutex> lk(plan_mutex_);
        plan = current_plan_;
    }
    if (!plan || plan->num_steps <= 0) {
        RCLCPP_WARN_THROTTLE(logger_, *clock_, 1000,
            "\033[33m[wb publish] no active plan, skip body publish this tick.\033[0m");
        return;
    }
    const double t_now = clock_->now().seconds();
    const int idx = plan->delay_num + p_.wb_plan_extra_lookahead_steps +
        static_cast<int>(std::floor((t_now - plan->solve_time) / plan->step_dt));
    command_publisher_->applyLimitAndFill(body_cmd, cmd_vel, *plan, idx, fb, false);
}

void WbChain::readHoldControlInto(sensor_msgs::msg::JointState& body_cmd,
                                  const FeedbackSnapshot& fb) {
    std::shared_ptr<WbControlPlan> plan;
    {
        std::lock_guard<std::mutex> lk(plan_mutex_);
        plan = hold_plan_;
    }
    if (!plan || plan->num_steps <= 0) {
        RCLCPP_WARN_THROTTLE(logger_, *clock_, 1000,
            "\033[33m[wb hold publish] no hold plan, skip this tick.\033[0m");
        return;
    }
    const double t_now = clock_->now().seconds();
    const int idx = plan->delay_num + p_.wb_plan_extra_lookahead_steps +
        static_cast<int>(std::floor((t_now - plan->solve_time) / plan->step_dt));
    geometry_msgs::msg::Twist dummy;
    command_publisher_->applyLimitAndFill(body_cmd, dummy, *plan, idx, fb, true);
}

bool WbChain::validateTraj(const trajectory_msgs::msg::JointTrajectory::SharedPtr msg,
                           WbRuntimeData& out, double& start_sec_out) {
    // All consumers must see the same bounded input, including shared-owned
    // joints and batch_input, which bypass legacy normalize() below.
    if (!trajectory_validator_->clampInputPositions(*msg)) return false;
    const bool batch_format=batch_processor_ || !external_trajectory_owned_.empty();
    auto adapted = batch_format ? std::make_shared<trajectory_msgs::msg::JointTrajectory>(*msg) : msg;
    std::shared_ptr<const trajectory_msgs::msg::JointTrajectory> batch_input;
    if (batch_format) {
        force_control::TimedTrajectoryBatch decoded; std::string error;
        if (!force_control::decodeTrajectoryBatch(*msg,batch_max_points_,decoded,error,
                                                  &kWbCanonicalJointOrder,
                                                  !external_trajectory_owned_.empty())) {
            if (error=="no_controlled_joints")
                RCLCPP_INFO(logger_,"[batch trajectory] ignored: no controlled position targets");
            else RCLCPP_WARN(logger_,"[batch trajectory] %s",error.c_str());
            if (error!="no_controlled_joints" || external_trajectory_owned_.empty() || decoded.uncontrolled_names.empty()) return false;
        }
        // Drop only NaN ownership columns here. Keep unknown RM metadata until
        // preprocess has consumed it. The decoder's finite projection is the
        // source-clock input for the MPC, independent of legacy normalization.
        for (std::size_t i=adapted->joint_names.size();i-- > 0;) {
            if (!external_trajectory_owned_.count(adapted->joint_names[i]) &&
                std::find(decoded.uncontrolled_names.begin(),decoded.uncontrolled_names.end(),
                          adapted->joint_names[i])==decoded.uncontrolled_names.end()) continue;
            adapted->joint_names.erase(adapted->joint_names.begin()+i);
            for (auto& point:adapted->points) {
                for (auto* values:{&point.positions,&point.velocities,&point.accelerations,&point.effort})
                    if (i<values->size()) values->erase(values->begin()+i);
            }
        }
        auto clean=std::make_shared<trajectory_msgs::msg::JointTrajectory>();
        clean->header=msg->header; clean->joint_names=decoded.names;
        clean->points.resize(msg->points.size());
        for (std::size_t k=0;k<msg->points.size();++k) {
            clean->points[k].time_from_start=msg->points[k].time_from_start;
            clean->points[k].positions=decoded.positions[k];
        }
        batch_input=std::move(clean);
        if (!decoded.uncontrolled_names.empty()) {
            std::string skipped;
            for (const auto& name:decoded.uncontrolled_names) skipped+=name+" ";
            RCLCPP_INFO_THROTTLE(logger_,*clock_,2000,
                "[batch trajectory] NaN means uncontrolled; skipped=[%s] retained=%zu",
                skipped.c_str(),decoded.names.size());
        }
    }
    if (jerk_processor_) {
        // Only one-point expansion mutates jerk input. Normalization owns the
        // q/time contract; RM and gripper metadata come from the original input.
        if (!batch_format && msg->points.size() == 1)
            adapted = std::make_shared<trajectory_msgs::msg::JointTrajectory>(*msg);
    }
    std::shared_ptr<geometry_msgs::msg::Twist> rm_ctrl_cmd_vel;
    trajectory_validator_->preprocess(adapted, rm_ctrl_cmd_vel);
    // RM metadata must be read before dropping noncanonical columns. An
    // arm-only packet may otherwise look nonempty here and be rejected by the
    // legacy normalizer after it drops the same unknown columns.
    if (!external_trajectory_owned_.empty()) {
        for (std::size_t i=adapted->joint_names.size();i-- > 0;) {
            if (std::find(kWbCanonicalJointOrder.begin(),kWbCanonicalJointOrder.end(),
                          adapted->joint_names[i])!=kWbCanonicalJointOrder.end()) continue;
            adapted->joint_names.erase(adapted->joint_names.begin()+i);
            for (auto& point:adapted->points) {
                for (auto* values:{&point.positions,&point.velocities,&point.accelerations,&point.effort})
                    if (i<values->size()) values->erase(values->begin()+i);
            }
        }
    }
    if (!external_trajectory_owned_.empty() && adapted->joint_names.empty()) {
        out=WbRuntimeData(); out.external_joint_only=true; out.traj=*adapted;
        out.rm_ctrl_cmd_vel=rm_ctrl_cmd_vel; start_sec_out=clock_->now().seconds();
        return !out.traj.points.empty();
    }
    {
        const auto state = state_machine_.snapshot().chain;
        if (external_trajectory_owned_.empty() && state != WorkChainState::IDLE &&
            state != WorkChainState::WB_ACTIVE) {
            RCLCPP_WARN(logger_,
                "[WB callback reject] work_chain_state=%s is neither IDLE nor WB_ACTIVE.",
                workChainStateName(state));
            return false;
        }
    }

    WbTrajectoryValidationResult result;
    if (!trajectory_validator_->normalize(adapted, rm_ctrl_cmd_vel, result)) {
        return false;
    }
    out = std::move(result.runtime);
    if (batch_processor_) out.batch_input=std::move(batch_input);
    if (jerk_processor_ && relative_frame_) {
        const auto frame = relative_frame_->snapshot();
        if (frame.active()) out.reference_origin = frame.origin;
    }
    start_sec_out = result.start_sec;
    safe_publish::safePublish(
        pubs_.whole_body_base_path_pub, result.whole_body_base_path,
        logger_, "/mpc/whole_body_base_path");

    RCLCPP_INFO(logger_,
        "[whole-body traj] accepted as pending: points=%zu joints=%zu start=%.6f.",
        out.traj.points.size(), out.traj.joint_names.size(), start_sec_out);
    const auto& index = out.joint_name_to_index;
    const auto base_x = index.find("base_x_joint");
    const auto base_y = index.find("base_y_joint");
    const auto base_yaw = index.find("base_yaw_joint");
    const auto& first_point = out.traj.points.front();
    const auto& last_point = out.traj.points.back();
    const bool has_base_indices = base_x != index.end() && base_y != index.end() &&
        base_yaw != index.end();
    const size_t max_base_index = has_base_indices
        ? std::max({base_x->second, base_y->second, base_yaw->second}) : 0;
    if (has_base_indices && first_point.positions.size() > max_base_index &&
        last_point.positions.size() > max_base_index) {
        RCLCPP_INFO(logger_,
            "[cmd pipeline] whole-body pending detail: now=%.6f start_delay=%.3f duration=%.3f first_base=(%.3f, %.3f, %.3f) last_base=(%.3f, %.3f, %.3f).",
            result.now_sec, start_sec_out - result.now_sec,
            pointTimeSec(last_point) - pointTimeSec(first_point),
            first_point.positions[base_x->second], first_point.positions[base_y->second],
            first_point.positions[base_yaw->second], last_point.positions[base_x->second],
            last_point.positions[base_y->second], last_point.positions[base_yaw->second]);
    } else {
        RCLCPP_INFO(logger_,
            "[cmd pipeline] whole-body pending detail: now=%.6f start_delay=%.3f duration=%.3f base_ref=degraded.",
            result.now_sec, start_sec_out - result.now_sec,
            pointTimeSec(last_point) - pointTimeSec(first_point));
    }
    return true;
}
void WbChain::ingestPending(const WbRuntimeData& data, double start_sec) {
    const auto& running = trajectory_manager_.running();
    if (!data.stop_requested && (trajectory_manager_.pendingStop() ||
        (state_machine_.snapshot().chain == WorkChainState::WB_ACTIVE &&
         running.valid && running.traj.stop_requested))) return;
    trajectory_manager_.ingestPending(data, start_sec);
}

void WbChain::ingestIkOverride(const std::shared_ptr<trajectory_msgs::msg::JointTrajectory>& ik) {
    const auto& running = trajectory_manager_.running();
    if (trajectory_manager_.pendingStop() ||
        (state_machine_.snapshot().chain == WorkChainState::WB_ACTIVE &&
         running.valid && running.traj.stop_requested)) return;
    trajectory_manager_.ingestIkOverride(ik);
}

void WbChain::activateIkOverride() {
    trajectory_manager_.activateIkOverride();
}

bool WbChain::validateWbIkJointTrajectory(
    const trajectory_msgs::msg::JointTrajectory& in,
    trajectory_msgs::msg::JointTrajectory& out) {
    if (batch_processor_) {
        RCLCPP_WARN_THROTTLE(logger_,*clock_,2000,"[batch trajectory] WB IK override disabled; update /mpc_trajectory instead");
        return false;
    }
    return trajectory_validator_->validateIk(in, out);
}
void WbChain::reverseChassisVelocity(
    const std::shared_ptr<sensor_msgs::msg::JointState>& chassis_cmd,
    double& vx_out, double& vy_out, double& w_out) {
    // Precondition: chassis_cmd must be non-null (caller's responsibility)

    // Precondition: chassis_cmd must be non-null (caller's responsibility)

    // 构建索引
    std::unordered_map<std::string, size_t> idx;
    for (size_t i = 0; i < chassis_cmd->name.size(); ++i) {
        idx[chassis_cmd->name[i]] = i;
    }

    // 使用前 2 轮（左前 LF、右前 RF）
    const std::string LF_STEER = "LFSteer_Joint";
    const std::string RF_STEER = "RFSteer_Joint";
    const std::string LF_HUB = "LFHub_Joint";
    const std::string RF_HUB = "RFHub_Joint";


    // 读取指令（左前、右前）
    double steer_pos_lf = chassis_cmd->position[idx[LF_STEER]];
    double steer_pos_rf = chassis_cmd->position[idx[RF_STEER]];
    double hub_vel_lf = chassis_cmd->velocity[idx[LF_HUB]];
    double hub_vel_rf = chassis_cmd->velocity[idx[RF_HUB]];

    // 从 WbChain 的参数读取底盘参数
    double chassis_width = p_.chassis_width;
    double wheel_radius = p_.wheel_radius;
    double half_width = chassis_width * 0.5;

    // 轮子位置（左前 y=+half_width、右前 y=-half_width）
    double wheel_y_lf = half_width;
    double wheel_y_rf = -half_width;

    // 1. 轮毂速度 → 轮速
    double wheel_speed_lf = hub_vel_lf * wheel_radius;
    double wheel_speed_rf = hub_vel_rf * wheel_radius;

    // 2. 舵轮角度 → 轮速分量
    double wheel_vx_lf = wheel_speed_lf * std::cos(-steer_pos_lf);
    double wheel_vy_lf = wheel_speed_lf * std::sin(-steer_pos_lf);
    double wheel_vx_rf = wheel_speed_rf * std::cos(-steer_pos_rf);
    double wheel_vy_rf = wheel_speed_rf * std::sin(-steer_pos_rf);

    // 3. 轮速分量 → 底盘速度（base_link 系）
    // 正向：wheel_vx = vx - w * wheel_y
    //       wheel_vy = vy + w * wheel_x

    // 从两轮的 wheel_vx 方程相减求 w
    w_out = (wheel_vx_lf - wheel_vx_rf) / (wheel_y_rf - wheel_y_lf);

    // 从 w 反推 vx（两轮平均）
    double vx_from_lf = wheel_vx_lf + w_out * wheel_y_lf;
    double vx_from_rf = wheel_vx_rf + w_out * wheel_y_rf;
    vx_out = (vx_from_lf + vx_from_rf) * 0.5;

    // 从两轮的 wheel_vy 求 vy（两轮 x 坐标相同，直接平均）
    double chassis_length = p_.chassis_length;
    double half_length = chassis_length * 0.5;
    vy_out = (wheel_vy_lf + wheel_vy_rf) * 0.5 - w_out * half_length;

    
}

trajectory_msgs::msg::JointTrajectory WbChain::buildEmergencyStopTrajectory(
    const EmergencyStopInput& input) {

    trajectory_msgs::msg::JointTrajectory traj;

    // 1. 构建关节名（底盘 3 + 上肢，排除 NaN）
    std::vector<std::string> joint_names;
    size_t base_joint_count = 0;

    if (input.has_chassis) {
        joint_names.insert(joint_names.end(),
                           kUpstreamChassisJointNames.begin(),
                           kUpstreamChassisJointNames.end());
        base_joint_count = kUpstreamChassisJointNames.size();
    }

    // 追加上肢关节（排除底盘 8 电机 + NaN 关节）
    auto is_chassis_motor = [](const std::string& n) {
        for (const auto& s : kSteerJointNames) if (n == s) return true;
        for (const auto& h : kHubJointNames) if (n == h) return true;
        return false;
    };

    for (const auto& [jn, pos] : input.body_state_pos) {
        if (is_chassis_motor(jn) || p_.body_joint_limit_map.count(jn) == 0) {
            continue;  // 跳过底盘电机
        }

        // 检查 position 和 velocity 是否有 NaN
        double vel = input.body_state_vel.count(jn) ? input.body_state_vel.at(jn) : 0.0;
        if (!std::isfinite(pos) || !std::isfinite(vel)) {
            continue;  // 跳过含 NaN 的关节
        }

        joint_names.push_back(jn);
    }

    traj.joint_names = joint_names;

    // 2. 时间参数
    double wb_dt = p_.wb_dt;
    int decel_steps = static_cast<int>(std::ceil(0.5 / wb_dt));
    int hold_steps = static_cast<int>(std::ceil(5.0 / wb_dt));
    int total_steps = decel_steps + hold_steps;

    // 3. 构建点（减速段 + 保持段）
    for (int i = 0; i <= total_steps; ++i) {
        trajectory_msgs::msg::JointTrajectoryPoint pt;

        // 时间戳（相对时间）
        double t_rel = i * wb_dt;
        pt.time_from_start.sec = static_cast<int32_t>(t_rel);
        pt.time_from_start.nanosec =
            static_cast<uint32_t>((t_rel - static_cast<double>(pt.time_from_start.sec)) * 1e9);

        double alpha = 0.0;  // 减速比例
        if (i <= decel_steps) {
            alpha = static_cast<double>(i) / decel_steps;  // 0 → 1
        } else {
            alpha = 1.0;  // 保持段
        }

        // 底盘部分
        if (input.has_chassis) {
            double T = 0.5;
            double t_rel_local = i * wb_dt;
            if (t_rel_local > T) t_rel_local = T;

            // 位置（精确积分，确保 dx/dt = vx）
            double dx = input.vx_map * (t_rel_local - t_rel_local * t_rel_local / (2.0 * T));
            double dy = input.vy_map * (t_rel_local - t_rel_local * t_rel_local / (2.0 * T));
            double dyaw = input.w_map * (t_rel_local - t_rel_local * t_rel_local / (2.0 * T));

            pt.positions.push_back(input.odom_x + dx);
            pt.positions.push_back(input.odom_y + dy);
            pt.positions.push_back(input.odom_yaw + dyaw);

            // 速度（线性减速）
            pt.velocities.push_back(input.vx_map * (1.0 - alpha));
            pt.velocities.push_back(input.vy_map * (1.0 - alpha));
            pt.velocities.push_back(input.w_map * (1.0 - alpha));
        }

        // 上肢部分（带内联 Clamp）
        for (size_t j = base_joint_count; j < joint_names.size(); ++j) {
            const auto& jn = joint_names[j];

            double q = input.body_state_pos.count(jn) ? input.body_state_pos.at(jn) : 0.0;
            double dq_init = input.body_state_vel.count(jn) ? input.body_state_vel.at(jn) : 0.0;
            double dq = dq_init * (1.0 - alpha);

            // 内联 Clamp
            auto lim_it = p_.body_joint_limit_map.find(jn);
            if (lim_it != p_.body_joint_limit_map.end()) {
                q = std::clamp(q, lim_it->second.q_min, lim_it->second.q_max);
                dq = std::clamp(dq, -lim_it->second.dq_max, lim_it->second.dq_max);
            }

            pt.positions.push_back(q);
            pt.velocities.push_back(dq);
        }

        traj.points.push_back(pt);
    }

    return traj;
}
