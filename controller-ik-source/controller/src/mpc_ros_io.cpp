#include "mpc.h"
#include "safe_publish.h"

#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstdint>
#include <sstream>
#include <iomanip>
#include <type_traits>

#include <tf2/utils.h>
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>

namespace {
std::int64_t sharedSteadyNow() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}
force_control::SharedTrajectory::Source sharedSource(uint8_t code, ModelControlGate::Source owner = ModelControlGate::Source::None) {
    using Fsm=morphi_msgs::msg::FsmState;
    using Source=force_control::SharedTrajectory::Source;
    if (code==Fsm::STATE_TELEOP || code==Fsm::STATE_TELEOP_MANUAL) return Source::Ik;
    if (code==Fsm::STATE_MODEL) {
        if (owner==ModelControlGate::Source::Ik) return Source::ModelIk;
        if (owner==ModelControlGate::Source::Joint) return Source::Batch;
        return Source::None;
    }
    if (code==Fsm::STATE_MOTION) return Source::Batch;
    if (code==Fsm::STATE_SERVO_ALIGN || code==Fsm::STATE_TRACK_EXEC) return Source::AutoIk;
    return Source::None;
}

bool hasBothArmReferences(const trajectory_msgs::msg::JointTrajectory& msg) {
    if (msg.points.size() != 1 || msg.points.front().positions.size() != msg.joint_names.size())
        return false;
    const auto& positions = msg.points.front().positions;
    for (const auto& name : kRequiredBodyJoints) {
        if (name.rfind("Larm", 0) != 0 && name.rfind("Rarm", 0) != 0) continue;
        const auto entry = std::find(msg.joint_names.begin(), msg.joint_names.end(), name);
        if (entry == msg.joint_names.end() ||
            !std::isfinite(positions[entry - msg.joint_names.begin()])) return false;
    }
    return true;
}

static_assert(
    std::is_same_v<
        morphi_msgs::msg::DdiSnapshotTriggerMsg::_trigger_id_type,
        std::int32_t>,
    "DdiSnapshotTriggerMsg.trigger_id must be int32. Remove stale morphi_msgs "
    "generated headers and rebuild the controller against the deployed schema.");
}  // namespace

void MpcController::createSubscriptions(const ControllerQosParams& qos_params) {
    if (distillation_mode_ == DistillationMode::Teacher) {
        body_state_sub_ = create_subscription<sensor_msgs::msg::JointState>(
            body_state_topic_, 10,
            std::bind(&MpcController::BodyStateCallback, this, std::placeholders::_1));
        fsm_state_sub_ = create_subscription<morphi_msgs::msg::FsmState>(
            fsm_state_topic_, 10,
            std::bind(&MpcController::FsmStateCallback, this, std::placeholders::_1));
        manual_ik_sub_ = create_subscription<trajectory_msgs::msg::JointTrajectory>(
            "/teacher/ik_joint_trajectory_cmd", 10,
            std::bind(&MpcController::ManualIkCallback, this, std::placeholders::_1));
        return;
    }
    if (distillation_mode_ == DistillationMode::Policy) {
        policy_acceleration_sub_ = create_subscription<trajectory_msgs::msg::JointTrajectory>(
            "/policy/acceleration", rclcpp::QoS(1).best_effort(),
            [this](const trajectory_msgs::msg::JointTrajectory& msg) { PolicyAccelerationCallback(msg); });
    }
    emergency_stop_sub_ = this->create_subscription<std_msgs::msg::Bool>(
        emergency_stop_topic_, 1,
        std::bind(&MpcController::emergencyStop, this, std::placeholders::_1));
    controller_stop_request_sub_ = this->create_subscription<std_msgs::msg::Int8>(
        controller_stop_request_topic_, 10,
        std::bind(&MpcController::ControllerStopRequestCallback, this, std::placeholders::_1));
    ddr_traj_sub_ = this->create_subscription<morphi_msgs::msg::NavPolyTraj>(
        ddr_traj_topic_, 1, std::bind(&MpcController::TrajCallback, this, std::placeholders::_1));
    wb_traj_sub_ = this->create_subscription<trajectory_msgs::msg::JointTrajectory>(
        wb_traj_topic_, 1, std::bind(&MpcController::WholeBodyTrajCallback, this, std::placeholders::_1));

    auto wb_ik_override_qos = rclcpp::QoS(rclcpp::KeepLast(1)).best_effort();
    wb_ik_override_sub_ = this->create_subscription<trajectory_msgs::msg::JointTrajectory>(
        wb_ik_override_topic_, wb_ik_override_qos,
        std::bind(&MpcController::WbIkOverrideCallback, this, std::placeholders::_1));

    auto body_state_qos = rclcpp::QoS(rclcpp::KeepLast(10));
    if (qos_params.body_state_reliable) {
        body_state_qos.reliability(rclcpp::ReliabilityPolicy::Reliable);
    } else {
        body_state_qos.reliability(rclcpp::ReliabilityPolicy::BestEffort);
    }
    body_state_sub_ = this->create_subscription<sensor_msgs::msg::JointState>(
        body_state_topic_, body_state_qos, std::bind(&MpcController::BodyStateCallback, this, std::placeholders::_1));
    gripper_ctrl_sub_ = this->create_subscription<sensor_msgs::msg::JointState>(
        gripper_ctrl_topic_, 10, std::bind(&MpcController::GripperCtrlCallback, this, std::placeholders::_1));
    odom_sub_ = this->create_subscription<nav_msgs::msg::Odometry>(
        odom_topic_, 1, std::bind(&MpcController::OdomCallback, this, std::placeholders::_1));
    fsm_state_sub_ = this->create_subscription<morphi_msgs::msg::FsmState>(
        fsm_state_topic_, 10, std::bind(&MpcController::FsmStateCallback, this, std::placeholders::_1));

    auto auto_ik_qos = rclcpp::QoS(rclcpp::KeepLast(1));
    if (qos_params.auto_ik_reliable) {
        auto_ik_qos.reliability(rclcpp::ReliabilityPolicy::Reliable);
    } else {
        auto_ik_qos.reliability(rclcpp::ReliabilityPolicy::BestEffort);
    }
    const auto manual_ik_qos = rclcpp::QoS(rclcpp::KeepLast(1)).best_effort();
    manual_ik_sub_ = this->create_subscription<trajectory_msgs::msg::JointTrajectory>(
        manual_ik_topic_, manual_ik_qos,
        std::bind(&MpcController::ManualIkCallback, this, std::placeholders::_1));
    auto_ik_sub_ = this->create_subscription<trajectory_msgs::msg::JointTrajectory>(
        auto_ik_topic_, auto_ik_qos,
        std::bind(&MpcController::AutoIkCallback, this, std::placeholders::_1));
    model_ik_sub_ = this->create_subscription<trajectory_msgs::msg::JointTrajectory>(
        model_ik_topic_, rclcpp::QoS(1).best_effort(),
        std::bind(&MpcController::ModelIkCallback, this, std::placeholders::_1));
    manual_cmd_vel_sub_ = this->create_subscription<geometry_msgs::msg::Twist>(
        manual_cmd_vel_topic_, 10,
        std::bind(&MpcController::ManualCmdVelCallback, this, std::placeholders::_1));
    model_cmd_vel_sub_ = this->create_subscription<geometry_msgs::msg::Twist>(
        model_cmd_vel_topic_, 10,
        std::bind(&MpcController::ModelCmdVelCallback, this, std::placeholders::_1));
    model_chassis_cmd_vel_sub_ = this->create_subscription<geometry_msgs::msg::Twist>(
        model_chassis_cmd_vel_topic_, rclcpp::QoS(1),
        std::bind(&MpcController::ModelChassisCmdVelCallback, this, std::placeholders::_1));
    RCLCPP_INFO(get_logger(), "[MODEL chassis] subscribed: %s, timeout %.3f s",
        model_chassis_cmd_vel_topic_.c_str(), model_chassis_timeout_ns_ * 1e-9);
    auto_cmd_vel_sub_ = this->create_subscription<geometry_msgs::msg::Twist>(
        auto_cmd_vel_topic_, 10,
        std::bind(&MpcController::AutoCmdVelCallback, this, std::placeholders::_1));

    RCLCPP_INFO(this->get_logger(),
        "[mpc_node] VISERVO subscribed to 5 sources: manual_ik=%s auto_ik=%s manual_cmd_vel=%s model_cmd_vel=%s auto_cmd_vel=%s",
        manual_ik_topic_.c_str(), auto_ik_topic_.c_str(), manual_cmd_vel_topic_.c_str(),
        model_cmd_vel_topic_.c_str(), auto_cmd_vel_topic_.c_str());
}

void MpcController::createPublishers(const ControllerTopicParams& topic_params) {
    if (distillation_mode_ == DistillationMode::Teacher) {
        teacher_acceleration_pub_ = create_publisher<mpc_controller::msg::TeacherAcceleration>(
            "/teacher/acceleration", rclcpp::QoS(10).best_effort());
        return;
    }
    if (ddi_traj_stale_enabled_) {
        ddi_traj_stale_pub_ = this->create_publisher<morphi_msgs::msg::DdiSnapshotTriggerMsg>(
            "/ddi_manager/snapshot_trigger", rclcpp::QoS(10));
    }
    sequence_pub_ = this->create_publisher<sensor_msgs::msg::PointCloud2>(sequence_topic_, 1);
    cmd_vel_pub_ = this->create_publisher<geometry_msgs::msg::Twist>(cmd_vel_topic_, 10);
    cmd_vel_stamped_pub_ = this->create_publisher<geometry_msgs::msg::TwistStamped>(cmd_vel_stamped_topic_, 10);
    body_cmd_pub_ = this->create_publisher<sensor_msgs::msg::JointState>(body_cmd_topic_, 10);
    Ref_path_pub_ = this->create_publisher<nav_msgs::msg::Path>(ref_path_topic_, 10);
    Ref_path_wb_pub_ = this->create_publisher<nav_msgs::msg::Path>("/mpc/Ref_path_wb", 10);
    whole_body_base_path_pub_ = this->create_publisher<nav_msgs::msg::Path>(whole_body_base_path_topic_, 10);
    cmd_path_pub_ = this->create_publisher<nav_msgs::msg::Path>(cmd_path_topic_, 10);
    Ref_velocity_pub_ = this->create_publisher<geometry_msgs::msg::PoseStamped>(ref_velocity_topic_, 10);
    Real_velocity_pub_ = this->create_publisher<geometry_msgs::msg::PoseStamped>(real_velocity_topic_, 10);
    mpc_finish_sign_pub_ = this->create_publisher<std_msgs::msg::Int8>(mpc_finish_sign_topic_, 10);
    wheel_odom_pub_ = this->create_publisher<nav_msgs::msg::Odometry>(topic_params.wheel_odom, 10);
    wheel_vel_pub_ = this->create_publisher<sensor_msgs::msg::JointState>(topic_params.wheel_velocity, 10);
    wheel_odom_path_pub_ = this->create_publisher<nav_msgs::msg::Path>(topic_params.wheel_odom_path, 10);

    geometry_msgs::msg::PoseStamped ref_v;
    safe_publish::safePublish(
        Ref_velocity_pub_, ref_v, this->get_logger(), "/mpc/Ref_velocity");

    RCLCPP_INFO(this->get_logger(),
        "[mpc_node] topics: emergency_stop=%s controller_stop_request=%s traj=%s wb_traj=%s body_state=%s gripper_ctrl=%s odom=%s fsm_state=%s cmd_vel=%s",
        emergency_stop_topic_.c_str(), controller_stop_request_topic_.c_str(),
        ddr_traj_topic_.c_str(), wb_traj_topic_.c_str(), body_state_topic_.c_str(),
        gripper_ctrl_topic_.c_str(), odom_topic_.c_str(), fsm_state_topic_.c_str(),
        cmd_vel_topic_.c_str());
}

void MpcController::updateGripperCommandFromTrajectory(
    const trajectory_msgs::msg::JointTrajectory& traj,
    const char* source)
{
    if (shared_trajectory_ || gripper_profile_ != GripperProfile::kLegacy ||
        traj.joint_names.empty() || traj.points.empty()) return;

    const auto& pt = traj.points.front();
    auto find_joint = [&](const std::string& joint_name) {
        return std::find(traj.joint_names.begin(), traj.joint_names.end(), joint_name);
    };
    const bool has_l = find_joint(kGripperJointNames[0]) != traj.joint_names.end();
    const bool has_r = find_joint(kGripperJointNames[1]) != traj.joint_names.end();
    if (!has_l && !has_r) return;

    const double default_velocity = gripper_command_default_velocity_;
    const double default_effort = gripper_command_default_effort_;
    double next_velocity = default_velocity;
    double next_effort = default_effort;
    bool velocity_updated = false;
    bool effort_updated = false;

    auto update_from_joint = [&](const std::string& joint_name) {
        const auto it = find_joint(joint_name);
        if (it == traj.joint_names.end()) return;
        const size_t idx = static_cast<size_t>(std::distance(traj.joint_names.begin(), it));
        if (idx < pt.velocities.size() && std::isfinite(pt.velocities[idx])) {
            next_velocity = pt.velocities[idx];
            velocity_updated = true;
        }
        if (idx < pt.effort.size() && std::isfinite(pt.effort[idx])) {
            next_effort = pt.effort[idx];
            effort_updated = true;
        }
    };

    update_from_joint(kGripperJointNames[0]);
    update_from_joint(kGripperJointNames[1]);

    if (!velocity_updated) next_velocity = default_velocity;
    if (!effort_updated) next_effort = default_effort;
    gripper_command_velocity_.store(next_velocity, std::memory_order_relaxed);
    gripper_command_effort_.store(next_effort, std::memory_order_relaxed);

    RCLCPP_INFO_THROTTLE(this->get_logger(), *this->get_clock(), 5000,
        "[%s] gripper_command updated: velocity=%.6f%s effort=%.6f%s",
        source,
        next_velocity,
        velocity_updated ? "" : " (default)",
        next_effort,
        effort_updated ? "" : " (default)");
}

void MpcController::OdomCallback(const nav_msgs::msg::Odometry::SharedPtr msg){
    auto s = std::make_shared<MPCState>();
    s->x = msg->pose.pose.position.x;
    s->y = msg->pose.pose.position.y;
    s->theta = tf2::getYaw(msg->pose.pose.orientation);
    s->v = 0.0;
    s->w = 0.0;
    wb_relative_frame_.updateGlobalOdom(*s);
    inbox_.storeOdom(std::move(s));
}

void MpcController::TrajCallback(const morphi_msgs::msg::NavPolyTraj::SharedPtr msg){
    const auto session = inbox_.modelSession();
    if (ControllerInbox::stopMode(session.state_code) != ControllerInbox::StopMode::Normal) return;
    if (ddi_traj_stale_enabled_) {
        // Check at callback entry, before trajectory validation or inbox processing.
        const auto received_ros = this->now();
        const auto observation = ddr_trajectory_age_monitor_.observe(
            received_ros.nanoseconds(), rclcpp::Time(msg->header.stamp).nanoseconds(),
            DdrTrajectoryAgeMonitor::SteadyClock::now());
        if (observation.status != DdrTrajectoryAgeMonitor::Observation::StampStatus::Valid) {
            RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 5000,
                "[DDR trajectory age] Cannot measure age on %s: header timestamp is %s",
                ddr_traj_topic_.c_str(),
                observation.status == DdrTrajectoryAgeMonitor::Observation::StampStatus::Missing
                    ? "missing/zero" : "in the future");
        } else if (observation.report) {
            RCLCPP_WARN(this->get_logger(),
                "[DDR trajectory age] stale topic=%s age_ms=%.3f threshold_ms=%lld",
                ddr_traj_topic_.c_str(), observation.age_ms,
                static_cast<long long>(ddi_traj_stale_threshold_ms_));
            morphi_msgs::msg::DdiSnapshotTriggerMsg trigger;
            constexpr int32_t kTrajectoryStaleTriggerId = 55003;
            trigger.trigger_id = kTrajectoryStaleTriggerId;
            std::ostringstream description;
            description << std::fixed << std::setprecision(3)
                << "node=mpc_node topic=" << ddr_traj_topic_
                << " age_ms=" << observation.age_ms
                << " threshold_ms=" << ddi_traj_stale_threshold_ms_
                << " header_stamp_ns=" << rclcpp::Time(msg->header.stamp).nanoseconds()
                << " received_ros_ns=" << received_ros.nanoseconds();
            trigger.description = description.str();
            // DDI uses its receipt time; robust to different ROS time domains.
            trigger.trigger_timestamp_ms = 0;
            ddi_traj_stale_pub_->publish(trigger);
        }
    }
    DdrRuntimeData rt;
    double start_sec = 0.0;
    if (!ddr_chain_->validateTraj(msg, rt, start_sec)) return;
    auto box = std::make_shared<PendingData<DdrRuntimeData>>();
    box->set(rt, start_sec);
    inbox_.commitMotionInput(session.epoch, [&] { inbox_.storeDdrPending(std::move(box)); });
}

void MpcController::WholeBodyTrajCallback(const trajectory_msgs::msg::JointTrajectory::SharedPtr input) {
    std::unique_lock<std::mutex> shared_lock(shared_trajectory_mutex_);
    if (ControllerInbox::stopMode(inbox_.fsmStateCode()) != ControllerInbox::StopMode::Normal) return;
    if (shared_trajectory_) {
        const auto session = inbox_.modelSession();
        if (session.state_code != morphi_msgs::msg::FsmState::STATE_MODEL &&
            sharedSource(session.state_code) != force_control::SharedTrajectory::Source::Batch) return;
    }

    const double received_steady = std::chrono::duration<double>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    const double received_ros = this->get_clock()->now().seconds();
    const auto session = inbox_.modelSession();
    if (session.state_code == morphi_msgs::msg::FsmState::STATE_MODEL &&
        session.source == ModelControlGate::Source::Ik) return;
    // Validation clamps this owned copy before dispatch. Every consumer below
    // uses it, while other subscribers can retain the original ROS message.
    const auto msg = std::make_shared<trajectory_msgs::msg::JointTrajectory>(*input);
    if (wb_relative_frame_.enabled()) {
        const auto odom = inbox_.odomSnapshot();
        if (odom) {
            wb_relative_frame_.recordOrigin(*odom);
        } else {
            wb_relative_frame_.clearOrigin();
            RCLCPP_WARN(this->get_logger(),
                "[wb relative] Cannot record origin: odom not received yet");
        }
    }
    WbRuntimeData rt;
    double start_sec = 0.0;
    if (!wb_chain_->validateTraj(msg, rt, start_sec)) return;
    if (shared_trajectory_) {
        if (!rt.external_joint_only && shared_trajectory_->controlPeriod(
                force_control::SharedTrajectory::Source::Batch)!=20000000LL) {
            RCLCPP_WARN_THROTTLE(get_logger(),*get_clock(),2000,
                "[shared batch] mixed legacy WB/chassis reference requires a 20 ms control period");
            return;
        }
        const auto previous_source = shared_trajectory_->source();
        shared_trajectory_->setSource(force_control::SharedTrajectory::Source::Batch,
            sharedSteadyNow(), this->now().nanoseconds(), shared_source_event_stamp_ns_);
        std::string error;
        if (!shared_trajectory_->submit(*msg,force_control::SharedTrajectory::Source::Batch,sharedSteadyNow(),error) &&
            error!="no_controlled_joints") {
            shared_trajectory_->setSource(previous_source, sharedSteadyNow(),
                this->now().nanoseconds(), shared_source_event_stamp_ns_);
            RCLCPP_WARN_THROTTLE(get_logger(),*get_clock(),2000,"[shared batch] %s",error.c_str());
            return;
        }
    }
    rt.received_steady_sec = received_steady;
    rt.received_ros_sec = received_ros;
    auto box = std::make_shared<PendingData<WbRuntimeData>>();
    box->set(rt, start_sec);
    inbox_.commitModelInput(session.epoch, ModelControlGate::Source::Joint, [&]() {
        updateGripperCommandFromTrajectory(*msg, "WB callback");
        inbox_.storeWbPending(std::move(box));
    });
}

void MpcController::ModelIkCallback(const trajectory_msgs::msg::JointTrajectory::SharedPtr msg) {
    std::unique_lock<std::mutex> shared_lock(shared_trajectory_mutex_);
    const auto session = inbox_.modelSession();
    if (session.state_code != morphi_msgs::msg::FsmState::STATE_MODEL ||
        session.source == ModelControlGate::Source::Joint) return;
    if (shared_trajectory_ && msg->points.size() != 1) {
        RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
            "[shared model IK] rejected: expected one trajectory point");
        return;
    }
    trajectory_msgs::msg::JointTrajectory validated;
    if (!viservo_chain_->validateIkJointTrajectory(*msg, validated)) return;
    if (shared_trajectory_) {
        const auto previous_source = shared_trajectory_->source();
        shared_trajectory_->setSource(force_control::SharedTrajectory::Source::ModelIk,
            sharedSteadyNow(), this->now().nanoseconds(), shared_source_event_stamp_ns_);
        std::string error;
        // Apply the existing joint-limit clamp before shared execution. Dropped
        // NaN/omitted columns retain hold; header.stamp remains absolute time.
        if (!shared_trajectory_->submit(validated, force_control::SharedTrajectory::Source::ModelIk,
                                       sharedSteadyNow(), error)) {
            shared_trajectory_->setSource(previous_source, sharedSteadyNow(),
                this->now().nanoseconds(), shared_source_event_stamp_ns_);
            RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
                "[shared model IK] rejected: %s", error.c_str());
            return;
        }
    }
    inbox_.commitModelInput(session.epoch, ModelControlGate::Source::Ik, [&]() {
        // The admitted sample also reaches force control from the active plan,
        // after lifecycle activation, so a single MODEL command is not dropped.
        if (shared_trajectory_ && session.source == ModelControlGate::Source::None) {
            RCLCPP_INFO(get_logger(), "[shared MODEL] admitted model IK stream: topic=%s epoch=%llu",
                model_ik_topic_.c_str(), static_cast<unsigned long long>(session.epoch));
        }
        updateGripperCommandFromTrajectory(*msg, "model_ik");
        inbox_.storeModelIk(std::make_shared<trajectory_msgs::msg::JointTrajectory>(std::move(validated)));
    });
}

void MpcController::WbIkOverrideCallback(const trajectory_msgs::msg::JointTrajectory::SharedPtr msg) {
    const auto session = inbox_.modelSession();
    if (shared_trajectory_) return;
    const uint8_t fsm_code = inbox_.fsmStateCode();
    if (fsm_code != morphi_msgs::msg::FsmState::STATE_MOTION) {
        RCLCPP_DEBUG_THROTTLE(this->get_logger(), *this->get_clock(), 5000,
            "[wb_ik override] rejected: fsm_code=%d != STATE_MOTION", static_cast<int>(fsm_code));
        return;
    }

    trajectory_msgs::msg::JointTrajectory out;
    if (!wb_chain_->validateWbIkJointTrajectory(*msg, out)) return;

    // 写入 inbox
    auto box = std::make_shared<trajectory_msgs::msg::JointTrajectory>(out);
    inbox_.commitMotionInput(session.epoch, [&] {
        updateGripperCommandFromTrajectory(*msg, "wb_ik override");
        inbox_.storeWbIkOverride(std::move(box));
    });
}

void MpcController::BodyStateCallback(sensor_msgs::msg::JointState::SharedPtr msg) {
    if (waist_velocity_reduction_enabled_ && !msg->velocity.empty()) {
        // Convert a private copy once, before every consumer. Positions are already joint-side.
        msg = std::make_shared<sensor_msgs::msg::JointState>(*msg);
        const auto count = std::min(msg->name.size(), msg->velocity.size());
        for (std::size_t i = 0; i < count; ++i) {
            if (msg->name[i] == "Waist2_Joint" || msg->name[i] == "Waist3_Joint") {
                msg->velocity[i] /= 101.0;
            }
        }
    }
    if (msg->name.empty() || msg->position.empty()) {
        RCLCPP_WARN(this->get_logger(), "[body_state] empty message: name size=%zu, position size=%zu.",
            msg->name.size(), msg->position.size());
        return;
    }
    if (msg->name.size() != msg->position.size()) {
        RCLCPP_WARN(this->get_logger(), "[body_state] invalid message: name size=%zu != position size=%zu.",
            msg->name.size(), msg->position.size());
        return;
    }
    if (!msg->velocity.empty() && msg->velocity.size() != msg->name.size()) {
        RCLCPP_INFO(this->get_logger(),
            "[body_state] Rejected: name size=%zu, position size=%zu, velocity size=%zu (must be equal or velocity empty).",
            msg->name.size(), msg->position.size(), msg->velocity.size());
        return;
    }
    std::unique_lock<std::mutex> shared_lock(shared_trajectory_mutex_);
    if (distillation_mode_ == DistillationMode::Teacher) {
        shared_trajectory_->observe(*msg, sharedSteadyNow());
        return;
    }
    if (!stop_hold_positions_.empty()) {
        const auto previous = inbox_.bodyStateSnapshot();
        for (auto it = stop_hold_positions_.begin(); it != stop_hold_positions_.end();) {
            const auto old = previous ? previous->body_state_pos.find(it->first) :
                std::unordered_map<std::string, double>::const_iterator{};
            if (!previous || old == previous->body_state_pos.end() || !std::isfinite(old->second))
                it = stop_hold_positions_.erase(it);
            else ++it;
        }
    }
    // All consumers retain valid samples with their original per-joint times.
    inbox_.mergeBodyState(*msg);
    if (forcectrl_processor_) forcectrl_processor_->observeBodyState(*msg);
    if (shared_trajectory_) {
        if (gripper_profile_ == GripperProfile::kMappingOnly) {
            auto trajectory_feedback = *msg;
            normalizeMappedGripperFeedback(
                trajectory_feedback, gripper_position_output_min_, gripper_position_output_max_);
            shared_trajectory_->observe(trajectory_feedback, sharedSteadyNow());
        } else {
            shared_trajectory_->observe(*msg, sharedSteadyNow());
        }
    }
    if (wb_chain_) wb_chain_->observeBatchBodyState(*msg);
    if (viservo_chain_ && viservo_chain_->trajectoryControlEnabled()) {
        viservo_chain_->ingestTrajectoryRawBodyState(*msg);
    }
}

void MpcController::GripperCtrlCallback(const sensor_msgs::msg::JointState::SharedPtr msg) {
    if (msg->name.empty()) return;
    const auto session = inbox_.modelSession();

    const double input_min = gripper_profile_ == GripperProfile::kLegacy
        ? gripper_input_min_ : 0.0;
    const double input_max = gripper_profile_ == GripperProfile::kLegacy
        ? gripper_input_max_ : 1.0;
    inbox_.commitMotionInput(session.epoch, [&] { inbox_.updateGripperControl(*msg, input_min, input_max); });
}

void MpcController::FsmStateCallback(const morphi_msgs::msg::FsmState::SharedPtr msg) {
    // const rclcpp::Time now_time = this->now();
    // const rclcpp::Time msg_time(msg->header.stamp);
    // const double time_diff_sec = (now_time - msg_time).seconds();

    // RCLCPP_INFO(
    //     this->get_logger(),
    //     "[fsm state time] now=%.9f msg_stamp=%.9f now_minus_msg=%.9fs",
    //     now_time.seconds(), msg_time.seconds(), time_diff_sec);

    std::unique_lock<std::mutex> shared_lock(shared_trajectory_mutex_);
    const auto previous = inbox_.modelSession();
    inbox_.storeFsmState(*msg);
    const auto session = inbox_.modelSession();
    if (distillation_mode_ == DistillationMode::Teacher) {
        using Source = force_control::SharedTrajectory::Source;
        const auto source = sharedSource(session.state_code) == Source::Ik ? Source::Ik : Source::None;
        if (source != shared_trajectory_->source()) {
            teacher_has_reference_ = false;
            if (source == Source::None) shared_trajectory_->reset();
            else shared_trajectory_->setSource(source, sharedSteadyNow(), now().nanoseconds(),
                                               rclcpp::Time(msg->header.stamp).nanoseconds());
        }
        return;
    }
    if (previous.stop_revision != session.stop_revision) {
        const auto mode = ControllerInbox::stopMode(session.state_code);
        const auto old_mode = ControllerInbox::stopMode(previous.state_code);
        stop_hold_positions_.clear();
        if (mode == ControllerInbox::StopMode::Disable || old_mode == ControllerInbox::StopMode::Disable)
            last_published_body_cmd_ = {};
        if (mode == ControllerInbox::StopMode::Hold) {
            for (size_t i = 0; i < last_published_body_cmd_.name.size(); ++i)
                if (i < last_published_body_cmd_.position.size() &&
                    std::isfinite(last_published_body_cmd_.position[i]))
                    stop_hold_positions_[last_published_body_cmd_.name[i]] = last_published_body_cmd_.position[i];
        }
        fallback_hold_positions_.clear();
        if (shared_trajectory_) shared_trajectory_->reset();
        if (forcectrl_processor_) forcectrl_processor_->resetReference();
        RCLCPP_INFO(get_logger(), "[FSM stop] state=%u mode=%s, old targets discarded",
            session.state_code, mode == ControllerInbox::StopMode::Disable ? "NAN" :
            mode == ControllerInbox::StopMode::Hold ? "HOLD" : "NORMAL");
    }
    if (shared_trajectory_) {
        if (previous.state_code != session.state_code) {
            shared_source_event_stamp_ns_ = rclcpp::Time(msg->header.stamp).nanoseconds();
            if (!shared_source_event_stamp_ns_) shared_source_event_stamp_ns_ = this->now().nanoseconds();
        }
        // Repeated MODEL heartbeats preserve the already admitted owner/curve.
        auto source = sharedSource(session.state_code, session.source);
        if (source == force_control::SharedTrajectory::Source::Ik &&
            distillation_mode_ == DistillationMode::Policy)
            source = force_control::SharedTrajectory::Source::Policy;
        shared_trajectory_->setSource(source,
            sharedSteadyNow(), this->now().nanoseconds(), shared_source_event_stamp_ns_);
    }
}

void MpcController::ManualIkCallback(const trajectory_msgs::msg::JointTrajectory::SharedPtr msg) {
    std::unique_lock<std::mutex> shared_lock(shared_trajectory_mutex_);
    const uint8_t fsm_code = inbox_.fsmStateCode();
    if (fsm_code != morphi_msgs::msg::FsmState::STATE_TELEOP &&
        fsm_code != morphi_msgs::msg::FsmState::STATE_TELEOP_MANUAL) {
        RCLCPP_DEBUG_THROTTLE(this->get_logger(), *this->get_clock(), 5000,
            "[manual_ik] rejected: fsm_code=%d not in accept set (TELEOP=2 | TELEOP_MANUAL=98)",
            static_cast<int>(fsm_code));
        return;
    }

    const bool teacher = distillation_mode_ == DistillationMode::Teacher;
    if (teacher && !hasBothArmReferences(*msg)) {
        RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
            "[teacher IK reference] expected finite positions for both arms");
        return;
    }
    if (shared_trajectory_.get()) {
        std::string error;
        const auto source = distillation_mode_ == DistillationMode::Policy
            ? force_control::SharedTrajectory::Source::Policy : force_control::SharedTrajectory::Source::Ik;
        if (!shared_trajectory_.get()->submit(*msg,source,sharedSteadyNow(),error)) {
            RCLCPP_WARN_THROTTLE(get_logger(),*get_clock(),2000,"[shared IK] %s",error.c_str());
            return;
        }
        if (teacher) {
            teacher_has_reference_ = true;
            return;
        }
    } else if (viservo_chain_->trajectoryControlEnabled()) {
        viservo_chain_->ingestTrajectoryRawIk(*msg);
    }
    trajectory_msgs::msg::JointTrajectory out;
    if (!viservo_chain_->validateIkJointTrajectory(*msg, out)) return;
    updateGripperCommandFromTrajectory(*msg, "manual_ik");
    if (!viservo_chain_->stripTrajectoryOwnedJoints(out)) return;

    auto box = std::make_shared<trajectory_msgs::msg::JointTrajectory>(out);
    inbox_.storeViservoJointPosition(std::move(box));
}

void MpcController::PolicyAccelerationCallback(const trajectory_msgs::msg::JointTrajectory& msg) {
    std::lock_guard<std::mutex> shared_lock(shared_trajectory_mutex_);
    auto* trajectory = shared_trajectory_.get();
    if (!trajectory || trajectory->source() != force_control::SharedTrajectory::Source::Policy) return;

    const auto& stamp = msg.header.stamp;
    if (msg.points.size() != 1 || stamp.sec < 0 || stamp.nanosec >= 1000000000u) {
        RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
            "[policy acceleration] expected one point with a valid ROS timestamp");
        return;
    }
    const auto stamp_ns = static_cast<std::int64_t>(stamp.sec) * 1000000000 + stamp.nanosec;
    std::string error;
    if (!trajectory->submitAcceleration({msg.joint_names, msg.points.front().accelerations},
          stamp_ns, now().nanoseconds(), sharedSteadyNow(), error)) {
        RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
            "[policy acceleration] %s", error.c_str());
    }
}

void MpcController::publishTeacherAcceleration() {
    const auto* trajectory = shared_trajectory_.get();
    if (!trajectory || trajectory->source() != force_control::SharedTrajectory::Source::Ik) return;

    const auto& tick = trajectory->brakeFrame().context;
    const auto frame = std::make_pair(tick.epoch, tick.sequence);
    if (!tick.sequence || frame == last_teacher_frame_ ||
        tick.source != static_cast<int>(force_control::SharedTrajectory::Source::Ik)) return;

    using Message = mpc_controller::msg::TeacherAcceleration;
    Message message;
    message.epoch = tick.epoch;
    message.sequence = tick.sequence;
    message.decision_stamp = rclcpp::Time(tick.ros_ns);
    message.header.stamp = message.decision_stamp;
    for (const auto& sample : trajectory->accelerationSamples()) {
        message.joint_names.push_back(sample.name);
        message.acceleration.push_back(sample.acceleration);
        message.status.push_back(static_cast<std::uint8_t>(sample.status));
        message.feedback_stamp.push_back(sample.feedback_stamp);
        message.reference_time_ns.push_back(sample.reference_time_ns);
        message.integration_start_ns.push_back(sample.start.time_ns);
        message.integration_period_ns.push_back(sample.integration_period_ns);
        message.position_start.push_back(sample.start.q);
        message.velocity_start.push_back(sample.start.v);
        message.previous_acceleration.push_back(sample.previous_acceleration);
    }
    if (safe_publish::safePublish(teacher_acceleration_pub_, message, get_logger(), "/teacher/acceleration"))
        last_teacher_frame_ = frame;
}

void MpcController::AutoIkCallback(const trajectory_msgs::msg::JointTrajectory::SharedPtr msg) {
    std::unique_lock<std::mutex> shared_lock(shared_trajectory_mutex_);
    const uint8_t fsm_code = inbox_.fsmStateCode();
    if (fsm_code != morphi_msgs::msg::FsmState::STATE_SERVO_ALIGN &&
        fsm_code != morphi_msgs::msg::FsmState::STATE_TRACK_EXEC) {
        RCLCPP_DEBUG_THROTTLE(this->get_logger(), *this->get_clock(), 5000,
            "[auto_ik] rejected: fsm_code=%d not in accept set (SERVO_ALIGN=6 | TRACK_EXEC=7)",
            static_cast<int>(fsm_code));
        return;
    }

    if (shared_trajectory_) {
        std::string error;
        if (!shared_trajectory_->submit(*msg,force_control::SharedTrajectory::Source::AutoIk,sharedSteadyNow(),error)) {
            RCLCPP_WARN_THROTTLE(get_logger(),*get_clock(),2000,"[shared IK] %s",error.c_str());
            return;
        }
    } else if (viservo_chain_->trajectoryControlEnabled()) {
        viservo_chain_->ingestTrajectoryRawIk(*msg);
    }
    trajectory_msgs::msg::JointTrajectory out;
    if (!viservo_chain_->validateIkJointTrajectory(*msg, out)) return;
    updateGripperCommandFromTrajectory(*msg, "auto_ik");
    if (!viservo_chain_->stripTrajectoryOwnedJoints(out)) return;

    auto box = std::make_shared<trajectory_msgs::msg::JointTrajectory>(out);
    inbox_.storeViservoJointPosition(std::move(box));
}

void MpcController::ManualCmdVelCallback(const geometry_msgs::msg::Twist::SharedPtr msg) {
    const auto session = inbox_.modelSession();
    const uint8_t fsm_code = session.state_code;
    if (fsm_code != morphi_msgs::msg::FsmState::STATE_TELEOP &&
        fsm_code != morphi_msgs::msg::FsmState::STATE_TELEOP_MANUAL) {
        RCLCPP_DEBUG_THROTTLE(this->get_logger(), *this->get_clock(), 5000,
            "[manual_cmd_vel] rejected: fsm_code=%d not in accept set (TELEOP=2 | TELEOP_MANUAL=98)",
            static_cast<int>(fsm_code));
        return;
    }

    geometry_msgs::msg::Twist out;
    if (!viservo_chain_->validateCmdVel(*msg, out)) return;

    auto box = std::make_shared<geometry_msgs::msg::Twist>(out);
    inbox_.commitMotionInput(session.epoch, [&] { inbox_.storeViservoCmdVel(std::move(box)); });
}

void MpcController::ModelChassisCmdVelCallback(
    const geometry_msgs::msg::Twist::SharedPtr msg) {
    const auto session = inbox_.modelSession();
    if (session.state_code != morphi_msgs::msg::FsmState::STATE_MODEL) return;
    // Twist 无 header：用接收端 steady clock 判静默，不把 ROS 时钟回跳当续期。
    if (!inbox_.storeModelChassisCmdVel(session.epoch, *msg, sharedSteadyNow())) {
        RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
            "[MODEL chassis] rejected invalid or previous-session velocity");
    }
}

void MpcController::ModelCmdVelCallback(const geometry_msgs::msg::Twist::SharedPtr msg) {
    const auto session = inbox_.modelSession();
    const uint8_t fsm_code = session.state_code;
    if (fsm_code != morphi_msgs::msg::FsmState::STATE_SERVO_ALIGN) {
        RCLCPP_DEBUG_THROTTLE(this->get_logger(), *this->get_clock(), 5000,
            "[model_cmd_vel] rejected: fsm_code=%d not in accept set (SERVO_ALIGN=6)",
            static_cast<int>(fsm_code));
        return;
    }

    geometry_msgs::msg::Twist out;
    if (!viservo_chain_->validateCmdVel(*msg, out)) return;

    auto box = std::make_shared<geometry_msgs::msg::Twist>(out);
    inbox_.commitMotionInput(session.epoch, [&] { inbox_.storeViservoCmdVel(std::move(box)); });
}

void MpcController::AutoCmdVelCallback(const geometry_msgs::msg::Twist::SharedPtr msg) {
    const auto session = inbox_.modelSession();
    const uint8_t fsm_code = session.state_code;
    if (fsm_code != morphi_msgs::msg::FsmState::STATE_TRACK_EXEC) {
        RCLCPP_DEBUG_THROTTLE(this->get_logger(), *this->get_clock(), 5000,
            "[auto_cmd_vel] rejected: fsm_code=%d not in accept set (TRACK_EXEC=7)",
            static_cast<int>(fsm_code));
        return;
    }

    geometry_msgs::msg::Twist out;
    if (!viservo_chain_->validateCmdVel(*msg, out)) return;

    auto box = std::make_shared<geometry_msgs::msg::Twist>(out);
    inbox_.commitMotionInput(session.epoch, [&] { inbox_.storeViservoCmdVel(std::move(box)); });
}

void MpcController::emergencyStop(const std_msgs::msg::Bool::SharedPtr msg){
    (void)msg;
    // Emergency stop is currently DISABLED: the original 1:1-migrated DdrChain::emergencyStop()
    // resets running_ from this (main/ROS) thread, which races the solve thread that owns
    // running_. Until a thread-safe emergency path (e.g. an inbox flag consumed by solveLoop)
    // is designed, this callback is a no-op. Re-enable by routing through the solve thread.
    RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 1000,
        "[emergency_stop] received but emergency stop is currently disabled (no-op).");
}

void MpcController::ControllerStopRequestCallback(const std_msgs::msg::Int8::SharedPtr msg) {
    (void)msg;
    std::lock_guard<std::mutex> shared_lock(shared_trajectory_mutex_);
    if (ControllerInbox::stopMode(inbox_.fsmStateCode()) != ControllerInbox::StopMode::Normal) return;
    // 无 odom/body_state 时也必须停止已接纳的模型速度。
    inbox_.stopModelChassisCmdVel();
    if (shared_trajectory_) {
        shared_trajectory_->stop();
    }
    RCLCPP_INFO(this->get_logger(), "[stop] Emergency stop requested");

    const auto odom_snap = inbox_.odomSnapshot();
    if (!odom_snap) {
        RCLCPP_ERROR(this->get_logger(), "[stop] No odom available, abort emergency stop");
        return;
    }

    const auto body_state = inbox_.bodyStateSnapshot();
    if (!body_state || !body_state->has_body_state) {
        RCLCPP_ERROR(this->get_logger(), "[stop] No body_state available, abort emergency stop");
        return;
    }
    const auto& body_state_pos = body_state->body_state_pos;
    const auto& body_state_vel = body_state->body_state_vel;

    const auto chassis_cmd_snap = inbox_.lastChassisCommandSnapshot();

    bool has_chassis_cmd = (chassis_cmd_snap != nullptr);
    bool need_chassis = false;
    double vx_map = 0.0, vy_map = 0.0, w_map = 0.0;

    if (has_chassis_cmd) {
        double vx_base = 0.0, vy_base = 0.0, w_base = 0.0;
        wb_chain_->reverseChassisVelocity(chassis_cmd_snap, vx_base, vy_base, w_base);
        RCLCPP_INFO(this->get_logger(), "[stop] Reversed velocity: vx=%.3f vy=%.3f w=%.3f (base_link frame)",
                    vx_base, vy_base, w_base);

        double yaw_map = wb_relative_frame_.selectWbSolveState(*odom_snap).theta;
        vx_map = std::cos(yaw_map) * vx_base - std::sin(yaw_map) * vy_base;
        vy_map = std::sin(yaw_map) * vx_base + std::cos(yaw_map) * vy_base;
        w_map = w_base;

        double speed = std::hypot(vx_base, vy_base);
        if (speed > 1e-6 || std::abs(w_base) > 1e-6) {
            need_chassis = true;
        }
    } else {
        RCLCPP_WARN(this->get_logger(), "[stop] No chassis command recorded, emergency stop will be upper-body only");
    }

    EmergencyStopInput stop_input;
    stop_input.has_chassis = need_chassis;
    stop_input.vx_map = vx_map;
    stop_input.vy_map = vy_map;
    stop_input.w_map = w_map;
    const auto stop_pose = wb_relative_frame_.selectWbSolveState(*odom_snap);
    stop_input.odom_x = stop_pose.x;
    stop_input.odom_y = stop_pose.y;
    stop_input.odom_yaw = stop_pose.theta;
    stop_input.body_state_pos = body_state_pos;
    stop_input.body_state_vel = body_state_vel;

    trajectory_msgs::msg::JointTrajectory traj = wb_chain_->buildEmergencyStopTrajectory(stop_input);

    if (traj.joint_names.empty() || traj.points.empty()) {
        RCLCPP_ERROR(this->get_logger(), "[stop] Failed to build emergency stop trajectory");
        return;
    }

    WbRuntimeData runtime_data;
    runtime_data.traj = traj;
    runtime_data.stop_requested = true;
    const auto stop_frame = wb_relative_frame_.snapshot();
    if (force_mode_ && stop_frame.active()) runtime_data.reference_origin = stop_frame.origin;

    // 提取非底盘关节名
    for (const auto& jn : traj.joint_names) {
        if (std::find(kUpstreamChassisJointNames.begin(),
                      kUpstreamChassisJointNames.end(),
                      jn) == kUpstreamChassisJointNames.end()) {
            runtime_data.body_joint_names.push_back(jn);
        }
    }

    for (size_t i = 0; i < traj.joint_names.size(); ++i) {
        runtime_data.joint_name_to_index[traj.joint_names[i]] = i;
    }

    double now = this->now().seconds();
    auto stop_traj = std::make_shared<PendingData<WbRuntimeData>>();
    stop_traj->set(runtime_data, now);

    if (need_chassis && !traj.points.empty()) {
        double final_x = traj.points.back().positions[0];
        double final_y = traj.points.back().positions[1];
        double final_yaw = traj.points.back().positions[2];
        stop_traj->setGoal(final_x, final_y, final_yaw);
    }

    // Dedicated slot prevents a normal rolling packet from overwriting stop.
    // Activation, preemption and all plan resets belong to the solve thread.
    inbox_.storeWbStop(std::move(stop_traj));

    const WbParams& wb_params = wb_chain_->getParams();
    double total_duration = (traj.points.size() - 1) * wb_params.wb_dt;
    RCLCPP_INFO(this->get_logger(),
        "[stop] Emergency stop trajectory sent: %zu points, %.2fs duration, %zu joints (%d chassis + %zu upper)",
        traj.points.size(), total_duration, traj.joint_names.size(),
        need_chassis ? 3 : 0, runtime_data.body_joint_names.size());
}
