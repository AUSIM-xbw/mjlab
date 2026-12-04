#include "viservo_chain.h"
#include "joint_feedback_policy.h"
#include "morphi_msgs/msg/fsm_state.hpp"
#include <algorithm>
#include <cmath>
#include <limits>

// ==================== 构造函数 ====================

VIservo_chain::VIservo_chain(
    const ViservoParams& params,
    const ViservoPubHandles& pubs,
    rclcpp::Clock::SharedPtr clock,
    rclcpp::Logger logger,
    WorkChainStateMachine& state_machine,
    std::function<void()> on_transition,
    std::unique_ptr<TrajectoryProcessor> trajectory_processor)
    : p_(params), pubs_(pubs), clock_(clock), logger_(logger),
      state_machine_(state_machine), on_transition_(on_transition),
      trajectory_processor_(std::move(trajectory_processor)),
      body_command_limiter_({params.body_velocity_feedback_kp,
                             params.body_velocity_feedback_kd,
                             params.wb_dt,
                             params.body_joint_limit_map}),
      direct_cmd_vel_smoother_(p_.direct_cmd_vel_smoothing)
{
    if (p_.upper_body_control_mode == UpperBodyControlMode::kForce &&
        !trajectory_processor_ && !p_.external_trajectory) {
        throw std::runtime_error("viservo force mode requires a TrajectoryProcessor");
    }
    // 上游已自行求解 IK，本链路直接接收关节角，不再加载/构造任何 IK 求解器。
    // Initialize FourWISKinematics solver
    mpc_controller::FourWISParams kinematics_params;
    kinematics_params.chassis_length = p_.chassis_length;
    kinematics_params.chassis_width = p_.chassis_width;
    kinematics_params.wheel_radius = p_.wheel_radius;
    kinematics_params.steer_limits = p_.steer_limits;
    kinematics_params.hub_velocity_direction_signs = p_.hub_velocity_direction_signs;
    kinematics_.reset(new mpc_controller::FourWISKinematics(kinematics_params));

    RCLCPP_INFO(logger_, "[viservo] VIservo_chain initialized (direct joint-angle input, no IK)");
}

bool VIservo_chain::trajectoryControlEnabled() const noexcept {
    return p_.upper_body_control_mode == UpperBodyControlMode::kForce &&
           (trajectory_processor_ != nullptr || p_.external_trajectory);
}

bool VIservo_chain::trajectoryOwnsJoint(const std::string& joint_name) const noexcept {
    return trajectoryControlEnabled() &&
           p_.trajectory_owned_joints.find(joint_name) !=
               p_.trajectory_owned_joints.end();
}

void VIservo_chain::ingestTrajectoryRawIk(
    const trajectory_msgs::msg::JointTrajectory& in) {
    if (trajectory_processor_) trajectory_processor_->submit(in);
}

void VIservo_chain::ingestTrajectoryRawBodyState(
    const sensor_msgs::msg::JointState& in) {
    if (trajectory_processor_) trajectory_processor_->submit(in);
}

bool VIservo_chain::stripTrajectoryOwnedJoints(
    trajectory_msgs::msg::JointTrajectory& trajectory) const {
    if (!trajectoryControlEnabled() || trajectory.points.empty()) {
        return !trajectory.joint_names.empty();
    }
    const auto& source = trajectory.points.front();
    trajectory_msgs::msg::JointTrajectoryPoint point;
    point.time_from_start = source.time_from_start;
    std::vector<std::string> names;
    names.reserve(trajectory.joint_names.size());
    for (std::size_t i = 0; i < trajectory.joint_names.size(); ++i) {
        if (trajectoryOwnsJoint(trajectory.joint_names[i])) continue;
        names.push_back(trajectory.joint_names[i]);
        if (i < source.positions.size()) point.positions.push_back(source.positions[i]);
        point.velocities.push_back(
            i < source.velocities.size() ? source.velocities[i] : 0.0);
    }
    trajectory.joint_names = std::move(names);
    trajectory.points.clear();
    if (!trajectory.joint_names.empty()) trajectory.points.push_back(std::move(point));
    return !trajectory.joint_names.empty();
}

void VIservo_chain::applyTrajectoryLifecycleRequests() {
    if (!trajectory_processor_) return;
    const int request = trajectory_lifecycle_request_.exchange(0, std::memory_order_acq_rel);
    if (request & 2) {
        trajectory_processor_->setActive(false);
        model_force_submitted_target_.reset();
    }
    if (request & 1) {
        trajectory_processor_->setActive(true);
        // Seed from retained feedback before submitting the first MODEL target.
        // The force backend deliberately discards IK during its A -> B recovery tick.
        (void)trajectory_processor_->process();
    }
}

// ==================== 静态：viservo 允许态集合判定 ====================

bool VIservo_chain::isAcceptableFsmState(uint8_t state_code) {
    // viservo 允许态集合（accept set）：编译期固定，运行时只读，无锁安全。
    // 包含 STATE_TELEOP、STATE_SERVO_ALIGN、STATE_TRACK_EXEC、STATE_TELEOP_MANUAL 四个状态。
    static const std::array<uint8_t, 4> kAcceptStates = {
        morphi_msgs::msg::FsmState::STATE_TELEOP,
        morphi_msgs::msg::FsmState::STATE_SERVO_ALIGN,
        morphi_msgs::msg::FsmState::STATE_TRACK_EXEC,
        morphi_msgs::msg::FsmState::STATE_TELEOP_MANUAL,
    };
    for (uint8_t s : kAcceptStates) {
        if (state_code == s) return true;
    }
    return false;
}

// __CONTINUE_HERE__

// ==================== 主线程：校验函数 ====================

bool VIservo_chain::validateCmdVel(const geometry_msgs::msg::Twist& in,
                                    geometry_msgs::msg::Twist& out) {
    // NaN 任一 → reject
    if (std::isnan(in.linear.x) || std::isnan(in.linear.y) || std::isnan(in.angular.z)) {
        RCLCPP_WARN_THROTTLE(logger_, *clock_, 1000,
            "[viservo] validateCmdVel: NaN detected, rejecting");
        return false;
    }
    out = in;
    return true;
}

bool VIservo_chain::validateIkJointTrajectory(const trajectory_msgs::msg::JointTrajectory& in,
                                              trajectory_msgs::msg::JointTrajectory& out) {
    // 上游已解好关节角，约定单点。本函数：丢 NaN 关节、丢无限位关节、clamp、只保留 points[0]。
    if (in.joint_names.empty()) {
        RCLCPP_WARN_THROTTLE(logger_, *clock_, 1000,
            "[viservo] validateIkJointTrajectory: joint_names empty, reject");
        return false;
    }
    if (in.points.empty()) {
        RCLCPP_WARN_THROTTLE(logger_, *clock_, 1000,
            "[viservo] validateIkJointTrajectory: points empty, reject");
        return false;
    }

    const auto& pt = in.points.front();
    const size_t njoint = in.joint_names.size();
    if (pt.positions.size() != njoint) {
        RCLCPP_WARN_THROTTLE(logger_, *clock_, 1000,
            "[viservo] validateIkJointTrajectory: positions size=%zu != joint_names size=%zu, reject",
            pt.positions.size(), njoint);
        return false;
    }
    const bool has_vel = !pt.velocities.empty();
    if (has_vel && pt.velocities.size() != njoint) {
        RCLCPP_WARN_THROTTLE(logger_, *clock_, 1000,
            "[viservo] validateIkJointTrajectory: velocities size=%zu != joint_names size=%zu, reject",
            pt.velocities.size(), njoint);
        return false;
    }

    // 逐关节过滤 + clamp，装进单点输出
    out = trajectory_msgs::msg::JointTrajectory();
    out.header = in.header;
    trajectory_msgs::msg::JointTrajectoryPoint out_pt;
    out_pt.time_from_start = pt.time_from_start;

    std::string nan_dropped, no_limit_dropped;
    for (size_t i = 0; i < njoint; ++i) {
        const std::string& jn = in.joint_names[i];
        const double q = pt.positions[i];
        // position NaN/Inf → 丢弃该关节
        if (!std::isfinite(q)) {
            if (!nan_dropped.empty()) nan_dropped += ", ";
            nan_dropped += jn;
            continue;
        }
        // 无限位条目 → 丢弃（保护发布线程 buildBodyCmdFromPoint，它要求每关节都有 limit，否则 abort）
        const auto lim_it = p_.body_joint_limit_map.find(jn);
        if (lim_it == p_.body_joint_limit_map.end()) {
            if (!no_limit_dropped.empty()) no_limit_dropped += ", ";
            no_limit_dropped += jn;
            continue;
        }
        // clamp 到 [q_min, q_max]
        const double q_clamped = std::clamp(q, lim_it->second.q_min, lim_it->second.q_max);

        // velocity：提供且有限则用作前馈，否则补 0
        double v = 0.0;
        if (has_vel && std::isfinite(pt.velocities[i])) v = pt.velocities[i];

        out.joint_names.push_back(jn);
        out_pt.positions.push_back(q_clamped);
        out_pt.velocities.push_back(v);
    }

    if (!nan_dropped.empty()) {
        RCLCPP_WARN_THROTTLE(logger_, *clock_, 1000,
            "[viservo] validateIkJointTrajectory: dropped NaN/Inf joints: [%s]", nan_dropped.c_str());
    }
    if (!no_limit_dropped.empty()) {
        RCLCPP_WARN_THROTTLE(logger_, *clock_, 5000,
            "[viservo] validateIkJointTrajectory: dropped joints without limit entry: [%s]",
            no_limit_dropped.c_str());
    }
    if (out.joint_names.empty()) {
        RCLCPP_WARN_THROTTLE(logger_, *clock_, 1000,
            "[viservo] validateIkJointTrajectory: all joints dropped (NaN/no-limit), reject");
        return false;
    }

    out.points.push_back(std::move(out_pt));
    return true;
}

// ==================== 解算线程：ingest（搬进 pending，对称 WB/DDR）====================

void VIservo_chain::ingestCmdVel(const geometry_msgs::msg::Twist& v) {
    cmd_vel_pending_.set(v, clock_->now().seconds());
}

void VIservo_chain::ingestIkJointPosition(const trajectory_msgs::msg::JointTrajectory& t) {
    ik_joint_position_viservo_pending_.set(t, clock_->now().seconds());
    RCLCPP_INFO_THROTTLE(logger_, *clock_, 2000,
        "[viservo] ingestIkJointPosition: received %zu joints, set to pending",
                t.joint_names.size());
}

void VIservo_chain::resetPending() {
    cmd_vel_pending_.reset();
    ik_joint_position_viservo_pending_.reset();
}

// ==================== 解算线程：setLastBodyCmdPoint ====================
// 接收发布线程记录的上次 body point（对称 WB）

void VIservo_chain::setLastBodyCmdPoint(const sensor_msgs::msg::JointState& p) {
    last_body_cmd_point_ = p;
    has_last_body_cmd_point_ = true;
}

// ==================== 解算线程：activateIfReady ====================
// 无参，对称 WB/DDR。FsmState 门控 + IDLE→ACTIVE 切态 + pending→running 提升（无时间门控）。

void VIservo_chain::activateIfReady(const ViservoInput& in)
{
    RCLCPP_INFO_THROTTLE(logger_, *clock_, 2000,
        "[viservo] activateIfReady: enter (has_body_state=%d cmd_vel_pending=%d ik_joint_pending=%d)",
        in.has_body_state, cmd_vel_pending_.valid, ik_joint_position_viservo_pending_.valid);

    // ---- FsmState 门控 ----
    const bool model_ik = in.fsm_state_code == morphi_msgs::msg::FsmState::STATE_MODEL &&
        in.model_ik_selected;
    if (!isAcceptableFsmState(in.fsm_state_code) && !model_ik) {
        RCLCPP_WARN_THROTTLE(logger_, *clock_, 10000,
            "[viservo] activateIfReady: FsmState %d not in viservo accept set, skip activation",
            static_cast<int>(in.fsm_state_code));
        return;
    }

    if (model_ik && !ik_joint_position_viservo_pending_.valid &&
        !ik_joint_position_viservo_running_.valid) return;

    // ---- 状态切换（进入边沿：只切状态，不调 on_transition_）----
    {
        const int activation = state_machine_.withLock([](auto& state) {
            if (!state.accepts(WorkChainState::VISERVO_ACTIVE)) return 0;
            if (state.chain() == WorkChainState::IDLE) {
                state.activateViservo();
                return 2;
            }
            return 1;
        });
        if (activation == 0) return;  // 别的链路在跑，等
        if (activation == 2) {
            trajectory_lifecycle_request_.fetch_or(1, std::memory_order_acq_rel);
            RCLCPP_INFO(logger_, "\033[34m[viservo] activate: IDLE -> VISERVO_ACTIVE, HOLD_OFF\033[0m");
        }
    }

    // ---- pending → running 提升（无 now>=start 时间门控；来一帧即提升）----
    // 底盘：直接发 v/w 速度指令，不需要 odom 闭环；上肢：发布线程 PD 需 body_state 反馈。
    if (cmd_vel_pending_.valid) {
        cmd_vel_running_ = cmd_vel_pending_;  // 含 update_sec，供 tick 超时判定
        cmd_vel_pending_.reset();
    }

    if (ik_joint_position_viservo_pending_.valid) {
        if (!in.has_body_state || ik_joint_position_viservo_pending_.data.points.empty()) {
            RCLCPP_WARN_THROTTLE(logger_, *clock_, 1000,
                "[viservo] activateIfReady: ik_joint pending but gate failed "
                "(has_body_state=%d points_size=%zu), skip promote",
                in.has_body_state, ik_joint_position_viservo_pending_.data.points.size());
        } else {
            ik_joint_position_viservo_running_ = ik_joint_position_viservo_pending_;
            if (model_ik && trajectoryControlEnabled()) {
                model_force_running_target_ =
                    std::make_shared<const trajectory_msgs::msg::JointTrajectory>(
                        ik_joint_position_viservo_pending_.data);
            }
            ik_joint_position_viservo_pending_.reset();
            RCLCPP_INFO_THROTTLE(logger_, *clock_, 2000,
                "[viservo] activateIfReady: promoted ik_joint_position to running");
        }
    }
}

// ==================== 解算线程：tick ====================

void VIservo_chain::tick(const ViservoInput& in) {
    // ---- FsmState 检查（离开允许态 → 结束）----
    const bool model_ik = in.fsm_state_code == morphi_msgs::msg::FsmState::STATE_MODEL &&
        in.model_ik_selected;
    if (!isAcceptableFsmState(in.fsm_state_code) && !model_ik) {
        state_machine_.withLock([this](auto& state) {
            on_transition_();  // 清场（唯一调用点）
            state.finishToIdle(true);
        });
        RCLCPP_INFO(logger_, "[viservo] tick: FsmState left accept set -> IDLE + HOLD_ON");
        return;
    }

    const double now = clock_->now().seconds();
    ViservoControlPlan plan;
    plan.solve_time = now;
    if (model_ik) plan.model_force_target = model_force_running_target_;

    // ---- 底盘处理（永远参与控制，has_chassis=true）----
    // 超时 = running 没被新数据更新（update_sec 距今超过 chassis_cmd_timeout_sec）。
    if (cmd_vel_running_.valid) {
        if (now - cmd_vel_running_.update_sec > p_.chassis_cmd_timeout_sec) {
            plan.cmd_vel = geometry_msgs::msg::Twist();  // 超时：归零
            plan.chassis_timed_out = true;
            RCLCPP_WARN_THROTTLE(logger_, *clock_, 1000,
                "[viservo] tick: chassis cmd timeout, setting velocity to 0");
        } else {
            plan.cmd_vel = cmd_vel_running_.data;  // 正常
        }
    } else {
        plan.cmd_vel = geometry_msgs::msg::Twist();  // 从未激活：速度为0
    }
    plan.has_chassis = true;  // 永远true

    // ---- 上肢：三级优先级（ik 指令 > last_body_cmd_point_ > body_state）----
    if (ik_joint_position_viservo_running_.valid &&
        !ik_joint_position_viservo_running_.data.points.empty()) {
        const auto& jt = ik_joint_position_viservo_running_.data;
        const auto& pt = jt.points.front();

        // 准备 body_state_pos_map（对称 WB 的 empty_map 兜底）
        const std::unordered_map<std::string, double> empty_map;
        const auto& body_state_pos = in.body_state_pos_map ? *in.body_state_pos_map : empty_map;

        // 逐关节过滤：Head 允许丢弃，非 Head 无反馈/NaN → abort 整个上肢（对齐 WB）
        plan.ref_point.name.clear();
        plan.ref_point.position.clear();
        plan.ref_point.velocity.clear();
        bool abort_upper = false;
        for (size_t i = 0; i < jt.joint_names.size(); ++i) {
            const std::string& jn = jt.joint_names[i];
            const auto meas_it = body_state_pos.find(jn);
            if (meas_it == body_state_pos.end()) {
                if (mayDropMissingUpperBodyFeedback(jn)) {
                    RCLCPP_WARN_THROTTLE(logger_, *clock_, 1000,
                        "[viservo tick] body_state missing head joint '%s', drop", jn.c_str());
                    continue;
                }
                RCLCPP_ERROR_THROTTLE(logger_, *clock_, 1000,
                    "[viservo tick] body_state missing joint '%s', abort this tick", jn.c_str());
                abort_upper = true;
                break;
            }
            if (!std::isfinite(meas_it->second)) {
                if (mayDropNonfiniteUpperBodyFeedback(jn)) {
                    RCLCPP_WARN_THROTTLE(logger_, *clock_, 1000,
                        "[viservo tick] body_state NaN for head/gripper joint '%s', drop", jn.c_str());
                    continue;
                }
                RCLCPP_ERROR_THROTTLE(logger_, *clock_, 1000,
                    "[viservo tick] body_state NaN for joint '%s', abort this tick", jn.c_str());
                abort_upper = true;
                break;
            }
            plan.ref_point.name.push_back(jn);
            plan.ref_point.position.push_back(pt.positions[i]);
            plan.ref_point.velocity.push_back(i < pt.velocities.size() ? pt.velocities[i] : 0.0);
        }

        if (abort_upper || plan.ref_point.name.empty()) {
            // ★ abort 时优先用 last_body_cmd_point_
            if (has_last_body_cmd_point_ && !last_body_cmd_point_.name.empty()) {
                buildRefPointFromLastCmd(in, plan.ref_point);
            } else {
                // 回退：body_state
                writeStandstillRefPoint(in, plan.ref_point);
            }
        }
        plan.has_upper = true;
    } else {
        // 无 ik 指令：优先用 last_body_cmd_point_
        if (has_last_body_cmd_point_ && !last_body_cmd_point_.name.empty()) {
            buildRefPointFromLastCmd(in, plan.ref_point);
        } else {
            // 回退：body_state
            RCLCPP_WARN_THROTTLE(logger_, *clock_, 1000,
                "[viservo] no valid ik_joint_position received yet, using standstill plan");
            writeStandstillRefPoint(in, plan.ref_point);
        }
        plan.has_upper = true;
    }

    // ★ plan 永远完整写入（has_chassis=true + has_upper=true）
    {
        std::lock_guard<std::mutex> lk(plan_mutex_);
        current_plan_ = std::make_shared<ViservoControlPlan>(plan);
    }
}

// ==================== 解算线程：standstill 辅助函数 ====================

// 从 last_body_cmd_point_ 构造 ref_point（保持上次指令位置）
void VIservo_chain::buildRefPointFromLastCmd(const ViservoInput& in,
                                             sensor_msgs::msg::JointState& ref_point)
{
    const std::unordered_map<std::string, double> empty_map;
    const auto& body_state_pos = in.body_state_pos_map ? *in.body_state_pos_map : empty_map;

    ref_point.name.clear();
    ref_point.position.clear();
    ref_point.velocity.clear();

    std::vector<std::string> dropped_nan;
    for (size_t i = 0; i < last_body_cmd_point_.name.size(); ++i) {
        if (i >= last_body_cmd_point_.position.size()) continue;
        const auto& jn = last_body_cmd_point_.name[i];
        const auto bs_it = body_state_pos.find(jn);
        if (bs_it != body_state_pos.end() && !std::isfinite(bs_it->second)) {
            dropped_nan.push_back(jn);
            continue;
        }
        if (!std::isfinite(last_body_cmd_point_.position[i])) continue;
        ref_point.name.push_back(jn);
        ref_point.position.push_back(last_body_cmd_point_.position[i]);
        ref_point.velocity.push_back(0.0);
    }

    if (!dropped_nan.empty()) {
        std::string list;
        for (const auto& jn : dropped_nan) {
            if (!list.empty()) list += ", ";
            list += jn;
        }
        RCLCPP_WARN_THROTTLE(logger_, *clock_, 1000,
            "[viservo] buildRefPointFromLastCmd: dropped body_state NaN joints: [%s]",
            list.c_str());
    }

    RCLCPP_INFO_THROTTLE(logger_, *clock_, 2000,
        "[viservo] buildRefPointFromLastCmd: using last body_cmd (%zu joints)",
        ref_point.name.size());
}

// 从 body_state 构造 ref_point（候选关节中有反馈的）- 兜底
void VIservo_chain::writeStandstillRefPoint(const ViservoInput& in,
                                             sensor_msgs::msg::JointState& ref_point)
{
    static const std::array<const char*, 17> kCandidateJoints = {
        "Waist1_Joint", "Waist2_Joint", "Waist3_Joint",
        "Larm1_Joint", "Larm2_Joint", "Larm3_Joint", "Larm4_Joint",
        "Larm5_Joint", "Larm6_Joint", "Larm7_Joint",
        "Rarm1_Joint", "Rarm2_Joint", "Rarm3_Joint", "Rarm4_Joint",
        "Rarm5_Joint", "Rarm6_Joint", "Rarm7_Joint"
    };

    const std::unordered_map<std::string, double> empty_map;
    const auto& body_state_pos = in.body_state_pos_map ? *in.body_state_pos_map : empty_map;

    ref_point.name.clear();
    ref_point.position.clear();
    ref_point.velocity.clear();

    // 逐关节判断：只控制有反馈且为有限值的关节
    for (const char* jn : kCandidateJoints) {
        auto it = body_state_pos.find(jn);
        if (it != body_state_pos.end() && std::isfinite(it->second)) {
            ref_point.name.push_back(jn);
            ref_point.position.push_back(it->second);  // body_state 测量值
            ref_point.velocity.push_back(0.0);
        }
        // 如果 body_state 不存在或为 NaN，跳过该关节
    }

    RCLCPP_WARN_THROTTLE(logger_, *clock_, 2000,
        "[viservo] writeStandstillRefPoint: fallback to body_state (%zu joints)",
        ref_point.name.size());
}

// ==================== 发布线程：readControlInto ====================

void VIservo_chain::readControlInto(sensor_msgs::msg::JointState& body_cmd,
                                     geometry_msgs::msg::Twist& cmd_vel,
                                     const FeedbackSnapshot& fb)
{
    force_control::BodyCmdAux ignored;
    readControlInto(body_cmd, cmd_vel, fb, ignored);
}

void VIservo_chain::readControlInto(sensor_msgs::msg::JointState& body_cmd,
                                     geometry_msgs::msg::Twist& cmd_vel,
                                     const FeedbackSnapshot& fb,
                                     force_control::BodyCmdAux& body_cmd_aux)
{
    body_cmd_aux = {};
    applyTrajectoryLifecycleRequests();
    if (body_command_limiter_reset_requested_.exchange(false, std::memory_order_acq_rel)) {
        body_command_limiter_.reset();
    }
    if (direct_cmd_vel_reset_requested_.exchange(false, std::memory_order_acq_rel)) {
        direct_cmd_vel_smoother_.reset();
    }
    std::shared_ptr<ViservoControlPlan> plan;
    {
        std::lock_guard<std::mutex> lk(plan_mutex_);
        plan = current_plan_;
    }
    if (!plan) {
        RCLCPP_WARN_THROTTLE(logger_, *clock_, 1000,
            "[viservo] readControlInto: no plan available (first tick not yet run)");
        return;
    }

    if (trajectoryControlEnabled()) {
        if (trajectory_processor_ && plan->model_force_target &&
            plan->model_force_target != model_force_submitted_target_) {
            trajectory_processor_->submit(*plan->model_force_target);
            model_force_submitted_target_ = plan->model_force_target;
        }
        const auto trajectory = trajectory_processor_ ? trajectory_processor_->process() : TrajectoryProcessor::Output{};
        body_cmd = trajectory.command;
        body_cmd_aux.acceleration.name = trajectory.acceleration.name;
        body_cmd_aux.acceleration.acceleration = trajectory.acceleration.value;
        body_cmd_aux.tracking_reference_required = true;
        body_cmd_aux.tracking_reference = trajectory.reference;
        if (plan->has_upper && !plan->ref_point.name.empty()) {
            sensor_msgs::msg::JointState legacy_ref;
            legacy_ref.header = plan->ref_point.header;
            for (std::size_t i = 0; i < plan->ref_point.name.size(); ++i) {
                if (trajectoryOwnsJoint(plan->ref_point.name[i])) continue;
                legacy_ref.name.push_back(plan->ref_point.name[i]);
                legacy_ref.position.push_back(
                    i < plan->ref_point.position.size() ? plan->ref_point.position[i] : 0.0);
                legacy_ref.velocity.push_back(
                    i < plan->ref_point.velocity.size() ? plan->ref_point.velocity[i] : 0.0);
            }
            if (!legacy_ref.name.empty()) {
                sensor_msgs::msg::JointState legacy_upper;
                buildBodyCmdFromPoint(legacy_ref, legacy_upper, fb);
                for (std::size_t i = 0; i < legacy_upper.name.size(); ++i) {
                    body_cmd.name.push_back(legacy_upper.name[i]);
                    body_cmd.position.push_back(legacy_upper.position[i]);
                    body_cmd.velocity.push_back(legacy_upper.velocity[i]);
                    body_cmd.effort.push_back(0.0);
                }
            }
        }
    } else if (plan->has_upper) {
        buildBodyCmdFromPoint(plan->ref_point, body_cmd, fb);
    }

    // 底盘：v/w 逆解 8 电机（viservo 自己的 fillBodyCmdChassisFromVW）
    if (plan->has_chassis) {
        // An explicit stop must take effect immediately.  Feeding it through
        // the smoother would retain its previous tail and keep hub motors
        // moving for one or more publish cycles.
        constexpr double kIkZeroDeadband = 1e-6;
        const bool stop_requested =
            std::abs(plan->cmd_vel.linear.x) <= std::max(p_.cmd_vel_linear_deadband, kIkZeroDeadband) &&
            std::abs(plan->cmd_vel.linear.y) <= std::max(p_.cmd_vel_linear_deadband, kIkZeroDeadband) &&
            std::abs(plan->cmd_vel.angular.z) <= std::max(p_.cmd_vel_angular_deadband, kIkZeroDeadband);
        geometry_msgs::msg::Twist smoothed;
        if (stop_requested) {
            direct_cmd_vel_smoother_.reset();
        } else {
            smoothed = direct_cmd_vel_smoother_.update(
                plan->cmd_vel, clock_->now().seconds());
        }
        DirectCmdVelSmoother::applyDeadband(
            smoothed, p_.cmd_vel_linear_deadband,
            p_.cmd_vel_angular_deadband);
        fillBodyCmdChassisFromVW(smoothed, body_cmd, fb);
        cmd_vel = smoothed;
    } else {
        direct_cmd_vel_smoother_.reset();
        cmd_vel = geometry_msgs::msg::Twist();  // 不动底盘（死分支，仅防御）
    }
}

// ==================== 发布线程：buildBodyCmdFromPoint（viservo 副本）====================
// ★ 这是 VIservo_chain 自己的成员函数（复制 WB 逻辑），零跨类调用。
// 唯一差异：Waist 容差豁免名单只含 Waist2_Joint（WB 含 Waist1+Waist2，viservo 不控 Waist1）。

void VIservo_chain::buildBodyCmdFromPoint(
    const sensor_msgs::msg::JointState& ref_point,
    sensor_msgs::msg::JointState& body_cmd,
    const FeedbackSnapshot& fb)
{
    const auto& body_state_pos_map = fb.body_state_pos;
    body_cmd.header.stamp = clock_->now();
    body_cmd.name = ref_point.name;
    body_cmd.position = ref_point.position;
    body_cmd.velocity = ref_point.velocity;
    if (body_cmd.velocity.size() != body_cmd.position.size()) {
        body_cmd.velocity.resize(body_cmd.position.size(), 0.0);
    }

    const auto result = body_command_limiter_.apply(
        body_cmd, body_state_pos_map, clock_->now().seconds());
    for (const auto& joint : result.dropped_nonfinite_feedback) {
        RCLCPP_WARN_THROTTLE(logger_, *clock_, 5000,
            "[viservo cmd pipeline] body_state NaN for joint=%s, drop from body_cmd this tick",
            joint.c_str());
    }
    if (!result.ok) {
        RCLCPP_ERROR(logger_, "[viservo cmd] invalid command or joint limit missing: joint=%s",
                     result.missing_limit_joint.c_str());
        return;
    }
    for (const auto& joint : result.position_risk_joints) {
        RCLCPP_WARN(logger_,
            "[viservo cmd] joint limit risk, force zero velocity and clamp position. joint=%s",
            joint.c_str());
    }
}

// ==================== 发布线程：fillBodyCmdChassisFromVW（viservo 副本）====================
// ★ 这是 VIservo_chain 自己的成员函数（复制 DDR/WB 逻辑），零跨类调用。

void VIservo_chain::fillBodyCmdChassisFromVW(
    const geometry_msgs::msg::Twist& cmd_vel,
    sensor_msgs::msg::JointState& body_cmd,
    const FeedbackSnapshot& fb)
{
    const auto& body_state_pos_map = fb.body_state_pos;
    if (body_cmd.position.size() != body_cmd.name.size()) {
        body_cmd.position.resize(body_cmd.name.size(), 0.0);
    }
    if (body_cmd.velocity.size() != body_cmd.name.size()) {
        body_cmd.velocity.resize(body_cmd.name.size(), 0.0);
    }

    std::unordered_map<std::string, size_t> body_index;
    body_index.reserve(body_cmd.name.size() + 8);
    for (size_t i = 0; i < body_cmd.name.size(); ++i) {
        body_index[body_cmd.name[i]] = i;
    }

    auto ensure_joint_exists = [&](const std::string& joint_name) {
        if (body_index.find(joint_name) != body_index.end()) {
            return;
        }
        body_cmd.name.push_back(joint_name);
        body_cmd.position.push_back(0.0);
        body_cmd.velocity.push_back(0.0);
        body_index[joint_name] = body_cmd.name.size() - 1;
    };

    for (size_t i = 0; i < 4; ++i) {
        ensure_joint_exists(kSteerJointNames[i]);
        ensure_joint_exists(kHubJointNames[i]);
    }

    // Prepare chassis velocity command for kinematics solver
    const double clipped_vx = std::clamp(cmd_vel.linear.x, -p_.vx_limit, p_.vx_limit);
    const double clipped_vy = std::clamp(cmd_vel.linear.y, -p_.vy_limit, p_.vy_limit);
    const double clipped_omega = std::clamp(cmd_vel.angular.z, -p_.omega_z_limit, p_.omega_z_limit);

    mpc_controller::ChassisVelocity chassis_cmd;
    chassis_cmd.vx = clipped_vx;
    chassis_cmd.vy = clipped_vy;
    chassis_cmd.omega = clipped_omega * p_.omega_z_direction_sign;

    // Solve inverse kinematics with angle continuity
    mpc_controller::FourWISResult ik_result = kinematics_->solveWithContinuity(chassis_cmd, last_steer_position_rad_);

    // A zero chassis command means "do not move the chassis".  Adopt the
    // measured steer pose instead of driving back to a stale VISERVO target.
    if (ik_result.is_static) {
        holdChassisAtMeasuredSteer(
            body_cmd, body_index, body_state_pos_map,
            last_steer_position_rad_, last_steer_position_error_rad_);
        has_steer_target_history_ = true;
        return;
    }

    // Dynamic case: apply IK result with PD control for steering
    for (size_t i = 0; i < 4; ++i) {
        const auto steer_it = body_index.find(kSteerJointNames[i]);
        const auto hub_it = body_index.find(kHubJointNames[i]);
        if (steer_it == body_index.end() || hub_it == body_index.end()) continue;

        const double target_steer = ik_result.wheels[i].steer_angle_rad;
        const double target_hub_vel = ik_result.wheels[i].hub_velocity_rad_s;

        // PD control for steering angle
        const double effective_current = body_state_pos_map.count(kSteerJointNames[i]) ?
            body_state_pos_map.at(kSteerJointNames[i]) : last_steer_position_rad_[i];
        const double error = normalizeAngle(target_steer - effective_current);
        const double error_delta = error - last_steer_position_error_rad_[i];
        double steer_vel = p_.steer_vel_ctrl_kp * error + p_.steer_vel_ctrl_kd * error_delta;
        const double target_delta = has_steer_target_history_ ?
            normalizeAngle(target_steer - last_steer_position_rad_[i]) : 0.0;
        if (std::abs(target_delta) <= p_.steer_static_hold_target_delta_threshold &&
            std::abs(error) <= p_.steer_static_hold_error_deadband) {
            steer_vel = 0.0;
        }
        steer_vel = std::clamp(steer_vel, -p_.steer_max_velocity_rad_s, p_.steer_max_velocity_rad_s);
        last_steer_position_error_rad_[i] = error;

        // Fill command
        body_cmd.position[steer_it->second] = target_steer;
        body_cmd.velocity[steer_it->second] = steer_vel;
        body_cmd.position[hub_it->second] = 0.0;
        body_cmd.velocity[hub_it->second] = target_hub_vel;

        // Update history
        last_steer_position_rad_[i] = target_steer;
    }

    has_steer_target_history_ = true;
}

// ==================== 状态转移时清场 ====================

void VIservo_chain::clearPlan() {
    if (trajectoryControlEnabled()) {
        trajectory_lifecycle_request_.store(2, std::memory_order_release);
    }
    direct_cmd_vel_reset_requested_.store(true, std::memory_order_release);
    body_command_limiter_reset_requested_.store(true, std::memory_order_release);
    // 1. 清控制 plan
    {
        std::lock_guard<std::mutex> lk(plan_mutex_);
        current_plan_.reset();
    }

    // 2. 清数据槽（pending + running 两路）
    cmd_vel_running_.reset();
    ik_joint_position_viservo_running_.reset();
    model_force_running_target_.reset();
    resetPending();

    // 3. 清上次 body point（解算线程独占）
    last_body_cmd_point_ = sensor_msgs::msg::JointState();
    has_last_body_cmd_point_ = false;

    // 注：MpcController 的 inbox 无需在此清——它是"消费即置空"的 shared_ptr，
    // 退出后即使残留一条旧数据，下帧 ingest 进 pending 后 activateIfReady 因
    // FsmState 已离开 accept set 会直接 return 不激活，无害。

    RCLCPP_INFO(logger_, "[viservo] clearPlan: all viservo data cleared");
}
