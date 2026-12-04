#include "preprocess/adapters/wbc_preprocess.h"
#include "log_manager.h"
#include <Eigen/Geometry>
#include <algorithm>
#include <chrono>
namespace embodied_robot_deploy {
using embodied_robot_model::CollisionAvoidanceOptions;
using embodied_robot_model::WholeBodyIKOptions;
using embodied_robot_model::WholeBodyIKRequest;
constexpr double kChassisYawReferenceMinDistance = 0.05;
WbcPreprocess::WbcPreprocess(WbcPreprocessConfig config,
    std::shared_ptr<const ik::JacobianModelDescription> model)
    : WbcPreprocessConfig(std::move(config)), model_description_(std::move(model)) {
    if (!model_description_) throw std::invalid_argument("missing WBC model description");
    const auto& active_joint_names = model_description_->joint_names;
    active_joint_index_by_name_.reserve(active_joint_names.size());
    for (std::size_t index = 0; index < active_joint_names.size(); ++index) {
        active_joint_index_by_name_.emplace(active_joint_names[index], index);
    }
}
void WbcPreprocess::configure() {
    store().registerStream("jacobian");
    for (const auto& channel : {"jacobian/body", "jacobian/reference", "jacobian/gripper", "jacobian/base_target", "jacobian/tf"})
        store().registerFeedback(channel);
    // Maps stay in a single resource slot; TF history is small and independent.
    store().registerFeedback("jacobian/environment", 1);
    store().registerSolver(requirements("jacobian", {"jacobian/body", "jacobian/reference", "jacobian/gripper",
        "jacobian/base_target", "jacobian/tf", "jacobian/environment"}, true));
}
void WbcPreprocess::push(const ik::DecodedInput& event) {
    auto lock = store().lockInputs();
    if (const auto* body = dynamic_cast<const WbcBodyEvent*>(&event)) {
        ingestBody(*body);
    } else if (const auto* target = dynamic_cast<const WbcTargetEvent*>(&event)) {
        if (target->targets.empty()) return;
        TargetRecord record;
        const auto previous = store().lastTarget("jacobian");
        if (previous) record = *ik::frameValue<TargetRecord>(previous->data);
        UpdateTargetVelocities(record, target->targets, target->stamp, input_cfg_, target->received);
        record.last_pose_update = target->received;
        ik::Preprocess::TargetFrame frame;
        frame.stamp_ns = target->stamp.nanoseconds();
        frame.received_steady_ns = target->received_steady_ns;
        frame.data = ik::frameValue(std::move(record));
        store().appendFrame("jacobian", std::move(frame));
    } else if (const auto* reference = dynamic_cast<const WbcReferenceEvent*>(&event)) {
        ingestReference(*reference);
    } else if (const auto* gripper = dynamic_cast<const WbcGripperEvent*>(&event)) {
        Eigen::Vector2d value = latest<Eigen::Vector2d>("jacobian/gripper").value_or(Eigen::Vector2d::Zero());
        for (int i = 0; i < 2; ++i) {
            if (std::isfinite(gripper->value[i])) value[i] = gripper->value[i];
        }
        append("jacobian/gripper", value);
    } else if (const auto* base = dynamic_cast<const WbcBaseTargetEvent*>(&event)) {
        append("jacobian/base_target", *base);
    } else if (const auto* resources = dynamic_cast<const WbcResourcesEvent*>(&event)) {
        ingestResources(*resources);
    } else throw std::invalid_argument("unsupported WBC input event");
}
void WbcPreprocess::ingestBody(const WbcBodyEvent& event)
{
    BodyRecord record = latest<BodyRecord>("jacobian/body").value_or(BodyRecord{
        model_description_->zero_state, std::vector<bool>(model_description_->joint_names.size(), false), false, {}, {}});
    record.updated.assign(record.observed.size(), false);
    if (record.field_sequence.empty()) record.field_sequence.resize(record.observed.size(), 0);
    const auto sequence = store().feedbackView("jacobian/body").sequence + 1;
    if (event.name.empty() || event.position.size() != event.name.size()) {
        append("jacobian/body", record, false, event.received_steady_ns, event.source_stamp_ns);
        return;
    }

    std::unordered_map<std::string, std::size_t> index_by_name;
    for (std::size_t i = 0; i < event.name.size(); ++i) {
        index_by_name.emplace(event.name[i], i);
    }

    const auto& body_state_names = model_description_->body_state_names;
    if (record.state.qpos.size() != static_cast<Eigen::Index>(body_state_names.size())) {
        record.state.qpos = Eigen::VectorXd::Zero(body_state_names.size());
        record.state.qvel = Eigen::VectorXd::Zero(body_state_names.size());
    }

    // Only configured WBC joints are required. Head/wheel feedback is unrelated
    // to this state; absent or non-finite values there must not gate arm solving.
    for (std::size_t i = 0; i < body_state_names.size(); ++i) {
        auto it = index_by_name.find(body_state_names[i]);
        if (it == index_by_name.end()) {
            continue;  // Joint missing in /body_state
        }
        const std::size_t msg_idx = it->second;
        const double pos = event.position[msg_idx];
        if (!std::isfinite(pos)) {
            continue;
        }
        record.state.qpos(static_cast<Eigen::Index>(i)) = pos;

        // Read velocity
        double vel = (msg_idx < event.velocity.size() && std::isfinite(event.velocity[msg_idx]))
                         ? event.velocity[msg_idx] : 0.0;

        // IMPORTANT: Waist2_Joint and Waist3_Joint velocities in /body_state are scaled by 101
        // Must divide by 101 to get true values
        const std::string& joint_name = body_state_names[i];
        if (joint_name == "Waist2_Joint" || joint_name == "Waist3_Joint") {
            vel /= 101.0;
        }

        record.state.qvel(static_cast<Eigen::Index>(i)) = vel;
        record.observed[i] = true;
        record.updated[i] = true;
        record.field_sequence[i] = sequence;
    }

    record.complete = std::all_of(record.observed.begin(), record.observed.end(), [](bool v) { return v; });
    const bool updated = std::any_of(record.updated.begin(), record.updated.end(), [](bool v) { return v; });
    append("jacobian/body", record, record.complete && updated, event.received_steady_ns, event.source_stamp_ns);
}

void WbcPreprocess::UpdateTargetVelocities(
    TargetRecord& state,
    const std::vector<EndEffectorPose>& targets,
    const rclcpp::Time& stamp,
    const InputSourceConfig& cfg, const rclcpp::Time& received)
{
    // Plausible sampling gap. Outside it (first frame, publisher stall, clock jump)
    // the velocity is left at zero, so the feedforward contributes nothing for that
    // sample rather than a spike from dividing by a bad dt.
    constexpr double kMinDt = 1.0e-4;
    constexpr double kMaxDt = 1.0;

    const rclcpp::Time sample_time = stamp.nanoseconds() > 0 ? stamp : received;
    const double dt = !state.target_poses.empty()
        ? (sample_time - state.sample_time).seconds()
        : 0.0;
    const bool usable_dt = !state.target_poses.empty() && dt >= kMinDt && dt <= kMaxDt;

    std::vector<EndEffectorVelocity> velocities;
    velocities.reserve(targets.size());
    for (const EndEffectorPose& target : targets) {
        EndEffectorVelocity velocity;
        velocity.link_name = target.link_name;

        if (usable_dt) {
            const auto previous = std::find_if(
                state.target_poses.begin(), state.target_poses.end(),
                [&](const EndEffectorPose& pose) { return pose.link_name == target.link_name; });
            if (previous != state.target_poses.end()) {
                velocity.linear = (target.position - previous->position) / dt;
                // Same axis*angle convention as TrackingTask::RotationError, so the
                // feedforward stays consistent with the error it is added to.
                const Eigen::AngleAxisd angle_axis(
                    target.orientation * previous->orientation.transpose());
                if (std::abs(angle_axis.angle()) > 1.0e-12) {
                    velocity.angular = angle_axis.axis() * (angle_axis.angle() / dt);
                }
            }
        }

        // Clamp before the low-pass: /target_pose is step-like (a teleop or planner
        // jump), and raw differencing turns each step into a one-frame full-scale
        // spike. Clamping bounds it, and blending two bounded vectors cannot grow.
        const double linear_norm = velocity.linear.norm();
        if (linear_norm > cfg.feedforward_max_linear_mps) {
            velocity.linear *= cfg.feedforward_max_linear_mps / linear_norm;
        }
        const double angular_norm = velocity.angular.norm();
        if (angular_norm > cfg.feedforward_max_angular_radps) {
            velocity.angular *= cfg.feedforward_max_angular_radps / angular_norm;
        }

        if (cfg.feedforward_filter_alpha < 1.0) {
            const auto smoothed = std::find_if(
                state.target_velocities.begin(), state.target_velocities.end(),
                [&](const EndEffectorVelocity& v) { return v.link_name == target.link_name; });
            if (smoothed != state.target_velocities.end()) {
                velocity.linear =
                    cfg.feedforward_filter_alpha * velocity.linear +
                    (1.0 - cfg.feedforward_filter_alpha) * smoothed->linear;
                velocity.angular =
                    cfg.feedforward_filter_alpha * velocity.angular +
                    (1.0 - cfg.feedforward_filter_alpha) * smoothed->angular;
            }
        }

        velocities.push_back(std::move(velocity));
    }

    state.target_poses = targets;
    state.sample_time = sample_time;
    state.target_velocities = std::move(velocities);
}

void WbcPreprocess::ingestReference(const WbcReferenceEvent& event)
{
    const auto* msg = &event.sample;
    auto reference = latest<RealtimeReferenceCache>("jacobian/reference").value_or(RealtimeReferenceCache{});
    if (reference.joint_positions.empty()) reference.joint_positions.resize(model_description_->joint_names.size());

    RealtimeReferenceOptions options;
    options.map_frame_id = map_frame_id_;
    options.require_map_frame = realtime_reference_require_map_frame_;
    options.max_xy_jump_m = realtime_reference_max_xy_jump_m_;

    RealtimeReferenceUpdateResult result;
    bool first_valid_update = false;
    {
        first_valid_update = !reference.has_valid_update;
        result = ApplyRealtimeReferenceSample(
            *msg, active_joint_index_by_name_, options, event.received, reference);
    }

    for (const RealtimeReferenceRejection rejection : result.rejections) {
        switch (rejection) {
        case RealtimeReferenceRejection::kMismatchedNameAndPositionCount:
            LOG_WARN("reference_state rejected: name count %zu does not match position count %zu",
                     msg->name.size(), msg->position.size());
            break;
        case RealtimeReferenceRejection::kInvalidBaseFrame:
            LOG_WARN("reference_state base fields rejected: expected frame '%s', got '%s'",
                     map_frame_id_.c_str(), msg->frame_id.c_str());
            break;
        case RealtimeReferenceRejection::kDuplicateName:
            LOG_WARN("reference_state field rejected: duplicate name");
            break;
        case RealtimeReferenceRejection::kNonFiniteValue:
            LOG_WARN("reference_state field rejected: value is not finite");
            break;
        case RealtimeReferenceRejection::kUnknownJoint:
            LOG_WARN("reference_state field rejected: not an active joint");
            break;
        case RealtimeReferenceRejection::kBaseXyJump:
            LOG_WARN("reference_state base XY rejected: jump exceeds %.3fm",
                     realtime_reference_max_xy_jump_m_);
            break;
        }
    }
    append("jacobian/reference", reference, result.accepted);
    if (result.accepted && first_valid_update) {
        LOG_INFO("Received first valid realtime reference");
    }
}

void WbcPreprocess::ingestResources(const WbcResourcesEvent& event) {
    TfRecord record;
    record.valid = event.valid_tf;
    record.position = event.position;
    record.rotation = event.rotation;
    record.stamp = event.stamp;
    const auto previous = latest<TfRecord>("jacobian/tf", true);
    if (record.valid && previous) {
        const double dt = (record.stamp - previous->stamp).seconds();
        if (dt > 1e-6 && dt < 1.0) {
            record.linear_velocity = record.rotation.transpose() * ((record.position - previous->position) / dt);
            const Eigen::AngleAxisd angle_axis(record.rotation * previous->rotation.transpose());
            if (angle_axis.angle() > 1e-9) record.angular_velocity = angle_axis.axis() * (angle_axis.angle() / dt);
        }
    }
    append("jacobian/tf", record, record.valid, -1, event.stamp.nanoseconds());
    append("jacobian/environment", EnvironmentRecord{event.environment_source, event.environment});
}
ik::PreparedInput WbcPreprocess::prepare(ik::Preprocess::TimeNs ros_now, ik::Preprocess::TimeNs steady_now) {
    auto lock = store().lockInputs();
    ik::PreparedInput result;
    auto selected = store().takePrepared("jacobian", "jacobian", ros_now, steady_now);
    result.frame.input = std::move(selected.frame);
    const auto& views = result.frame.input.feedback;
    if (views.size() < 6) {
        result.message = "invalid WBC snapshot selection clock";
        return result;
    }
    const auto body = views[0].history.empty() ? nullptr : ik::frameValue<BodyRecord>(views[0].history.front().data);
    const auto tf = views[4].history.empty() ? nullptr : ik::frameValue<TfRecord>(views[4].history.front().data);
    if (!body || !body->complete || !tf || !tf->valid) {
        result.message = "WBC waiting for complete body_state and valid TF";
        return result;
    }
    if (selected.status != ik::Preprocess::Status::Ready) {
        result.message = "WBC waiting for first valid target_pose";
        return result;
    }
    const auto& target = *ik::frameValue<TargetRecord>(result.frame.input.targets[result.frame.input.anchor_offset].data);
    const auto now = [ros_now] { return rclcpp::Time(ros_now, RCL_ROS_TIME); };
    RobotState state_snapshot = body->state;
    state_snapshot.base_pos = tf->position;
    state_snapshot.base_rot = tf->rotation;
    state_snapshot.base_lin_vel = tf->linear_velocity;
    state_snapshot.base_ang_vel = tf->angular_velocity;
    const auto& targets_snapshot = target.target_poses;
    const auto& target_velocities_snapshot = target.target_velocities;
    Eigen::Vector2d gripper_snapshot = Eigen::Vector2d::Zero();
    if (!views[2].history.empty()) gripper_snapshot = *ik::frameValue<Eigen::Vector2d>(views[2].history.front().data);
    RobotState reference_state_snapshot = model_description_->reference_state;
    RealtimeReferenceCache reference;
    if (!views[1].history.empty()) reference = *ik::frameValue<RealtimeReferenceCache>(views[1].history.front().data);
    std::optional<Eigen::Vector2d> realtime_reference_position;
    std::optional<double> realtime_reference_yaw;
    bool realtime_reference_fresh = false;
    const auto* active_cfg = &input_cfg_;
    const auto active_pose_stamp = target.last_pose_update;
    const auto base_target = views[3].history.empty() ? nullptr : ik::frameValue<WbcBaseTargetEvent>(views[3].history.front().data);
    EnvironmentRecord environment;
    if (!views[5].history.empty()) environment = *ik::frameValue<EnvironmentRecord>(views[5].history.front().data);
    if (realtime_reference_enable_ && reference.has_valid_update) {
        const double age_s = (now() - reference.last_valid_update).seconds();
        realtime_reference_fresh = age_s <= realtime_reference_stale_timeout_s_;
        if (realtime_reference_fresh) {
            for (std::size_t index = 0; index < reference.joint_positions.size(); ++index) {
                if (reference.joint_positions[index]) reference_state_snapshot.qpos(static_cast<Eigen::Index>(index)) = *reference.joint_positions[index];
            }
            if (reference.base_x && reference.base_y) realtime_reference_position = Eigen::Vector2d(*reference.base_x, *reference.base_y);
            realtime_reference_yaw = reference.base_yaw;
        }
    }

    // Target-stream watchdog: if nothing has arrived for
    // target_stale_timeout_s_ the stream is dead — stop solving rather than keep
    // reacting to a frozen target (which otherwise keeps accumulating lazy-base
    // demand and produces a low-frequency chassis limit cycle).
    auto publication = std::make_shared<WbcPublication>();
    publication->state = state_snapshot;
    publication->targets = targets_snapshot;
    publication->gripper = gripper_snapshot;
    result.publication = publication;
    if (target_stale_timeout_s_ > 0.0 &&
        (now() - active_pose_stamp).seconds() > target_stale_timeout_s_) {
        if (!target_stale_) {
            target_stale_ = true;
            result.kind = ik::PreparedInput::Kind::Stop;
            result.message = "target stream stale: publish one zero-velocity hold";
        }
        return result;
    }
    if (target_stale_) {
        target_stale_ = false;
        result.reset_solver = true;
        result.message = "target stream resumed";
    }

    if (targets_snapshot.empty()) {
        // This usually means ParseTargetPoses returned empty (all hands disabled or parse error)
        // Already logged in OnTargetPose, so no need for periodic warning here
        return result;
    }

    // Explicit chassis target: active only while lazy_base is enabled, the feature
    // is turned on, at least one baselink_target_pose message has ever arrived, and
    // the most recent one is not older than the stale timeout. Stale/absent falls
    // back to the existing arm-driven chassis path with no other change in behavior.
    bool use_baselink_target = false;
    if (baselink_target_pose_enable_ && lazy_base_enable_ &&
        base_target) {
        const double age_s = (now() - base_target->received).seconds();
        use_baselink_target = age_s <= baselink_target_pose_stale_timeout_s_;
    }
    if (use_baselink_target != baselink_target_active_) {
        baselink_target_active_ = use_baselink_target;
        LOG_INFO("Chassis control source switched to %s",
                 use_baselink_target ? "baselink_target_pose (explicit)"
                                     : "arm-driven (lazy_base velocity path)");
    }

    if (realtime_reference_enable_ && !realtime_reference_fresh &&
        !realtime_reference_stale_) {
        realtime_reference_stale_ = true;
        LOG_WARN("Realtime reference stream stale; falling back to YAML reference state");
    } else if (realtime_reference_fresh && realtime_reference_stale_) {
        realtime_reference_stale_ = false;
        LOG_INFO("Realtime reference stream resumed");
    }

    // Chassis yaw reference: point the chassis (B = base_link origin, map frame)
    // toward A = midpoint of the two hand targets projected on the ground, so the
    // reference yaw is the direction of the B→A line. Left unset — the reference
    // task then adds no chassis row — when a hand is missing or A is too close to B
    // for a stable atan2 direction.
    std::optional<double> chassis_reference_yaw;
    bool chassis_yaw_follow_realtime = false;
    if (realtime_reference_fresh && realtime_reference_yaw &&
        realtime_reference_overrides_yaw_) {
        chassis_reference_yaw = realtime_reference_yaw;
        chassis_yaw_follow_realtime = true;
    } else if (chassis_yaw_follow_hand_midpoint_) {
        const EndEffectorPose* left_target = nullptr;
        const EndEffectorPose* right_target = nullptr;
        for (const auto& target : targets_snapshot) {
            if (target.link_name == left_end_effector_link_)  left_target  = &target;
            if (target.link_name == right_end_effector_link_) right_target = &target;
        }
        if (left_target && right_target) {
            const Eigen::Vector2d midpoint =
                0.5 * (left_target->position.head<2>() + right_target->position.head<2>());
            const Eigen::Vector2d to_midpoint = midpoint - state_snapshot.base_pos.head<2>();
            if (to_midpoint.norm() >= kChassisYawReferenceMinDistance) {
                chassis_reference_yaw = std::atan2(to_midpoint.y(), to_midpoint.x());
            }
        }
    }

    if (chassis_yaw_follow_realtime != realtime_reference_yaw_active_) {
        realtime_reference_yaw_active_ = chassis_yaw_follow_realtime;
        LOG_INFO("Chassis yaw source switched to %s",
                 chassis_yaw_follow_realtime ? "realtime reference" : "hand midpoint");
    }

    // Build collision options from the input source
    CollisionAvoidanceOptions col_opts;
    col_opts.enable_self_collision = active_cfg->enable_self_collision;
    col_opts.enable_environment    = active_cfg->enable_environment_collision;
    col_opts.safety_distance       = active_cfg->safety_distance;

    if (col_opts.enable_environment && !environment.map) {
        col_opts.enable_environment = false;
        if (environment.source) {
            LOG_WARN("[%s] ESDF not ready yet, disabling environment collision this cycle",
                     active_cfg->name.c_str());
        }
    }

    // Helper: fill WholeBodyIKOptions from the input source
    auto make_options = [&]() -> WholeBodyIKOptions {
        WholeBodyIKOptions o;
        o.enable_chassis = true;
        o.base_x_jacobian_scale  = active_cfg->base_x_jacobian_scale;
        o.base_y_jacobian_scale  = active_cfg->base_y_jacobian_scale;
        o.base_yaw_jacobian_scale = active_cfg->base_yaw_jacobian_scale;
        o.joint_jacobian_scale  = active_cfg->joint_jacobian_scale;
        o.iteration_step_scale = active_cfg->iteration_step_scale;
        o.collision_avoidance_weight = active_cfg->collision_avoidance_weight;
        o.tracking_weight            = active_cfg->tracking_weight;
        o.reference_weight           = active_cfg->reference_weight;
        o.chassis_xy_follow_reference = realtime_reference_fresh &&
            realtime_reference_position.has_value();
        o.chassis_reference_position = realtime_reference_position;
        o.chassis_yaw_follow_hand_midpoint =
            chassis_yaw_follow_hand_midpoint_ && !chassis_yaw_follow_realtime;
        o.chassis_yaw_follow_reference = chassis_yaw_follow_realtime;
        o.chassis_reference_yaw = chassis_reference_yaw;
        o.feedforward_lead_time_s = active_cfg->feedforward_lead_time_s;
        return o;
    };

    // 3. Iterative IK refinement
    WholeBodyIKRequest request;
    request.target_poses    = targets_snapshot;
    request.target_velocities = target_velocities_snapshot;
    request.reference_state = reference_state_snapshot;
    request.time_step       = exec_step_s_;
    request.options         = make_options();

    request.current_state = state_snapshot;
    auto input = std::make_shared<ik::JacobianInput>();
    input->request = std::move(request);
    input->collision = col_opts;
    input->environment = environment.map;
    if (use_baselink_target) {
        input->chassis_target = Eigen::Vector3d(
            base_target->value.x(), base_target->value.y(), base_target->value.z());
    }
    result.frame.payload = input;
    result.kind = ik::PreparedInput::Kind::Solve;
    return result;
}
}
