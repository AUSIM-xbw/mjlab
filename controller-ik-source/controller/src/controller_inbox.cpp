#include "controller_inbox.h"
#include <chrono>

#include <utility>

ControllerInbox::ControllerInbox() {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    for (const auto& name : kGripperJointNames) {
        gripper_control_.name.push_back(name);
        gripper_control_.position.push_back(nan);
        gripper_control_.velocity.push_back(nan);
    }
}

void ControllerInbox::storeOdom(std::shared_ptr<MPCState> value) {
    odom_.store(std::move(value));
}

std::shared_ptr<MPCState> ControllerInbox::odomSnapshot() const {
    return odom_.snapshot();
}

void ControllerInbox::storeDdrPending(
    std::shared_ptr<PendingData<DdrRuntimeData>> value) {
    ddr_pending_.store(std::move(value));
}

std::shared_ptr<PendingData<DdrRuntimeData>> ControllerInbox::consumeDdrPending() {
    return ddr_pending_.consume();
}

void ControllerInbox::storeWbPending(
    std::shared_ptr<PendingData<WbRuntimeData>> value) {
    wb_pending_.store(std::move(value));
}

std::shared_ptr<PendingData<WbRuntimeData>> ControllerInbox::consumeWbPending() {
    return wb_pending_.consume();
}

void ControllerInbox::storeWbStop(std::shared_ptr<PendingData<WbRuntimeData>> value) {
    wb_stop_.store(std::move(value));
}

std::shared_ptr<PendingData<WbRuntimeData>> ControllerInbox::consumeWbStop() {
    return wb_stop_.consume();
}

void ControllerInbox::configureBodyStateTimeout(double timeout_sec) {
    std::lock_guard<std::mutex> lock(body_state_mutex_);
    valid_body_state_.setTimeout(timeout_sec);
}

void ControllerInbox::mergeBodyState(const sensor_msgs::msg::JointState& value) {
    std::lock_guard<std::mutex> lock(body_state_mutex_);
    const auto receipt_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    if (!valid_body_state_.observe(value,receipt_ns)) return;
    auto next = std::make_shared<FeedbackSnapshot>();
    for (const auto& entry:valid_body_state_.samples()) {
        const auto& sample=entry.second;
        next->body_state_sample_ros_sec[entry.first] =
            static_cast<double>(sample.stamp.sec)+1e-9*sample.stamp.nanosec;
        next->body_state_received_steady_sec[entry.first] = sample.receipt_ns*1e-9;
        next->body_state_pos[entry.first] = sample.position;
        next->body_state_vel[entry.first] = sample.velocity;
    }
    next->has_body_state = true;
    body_state_.store(std::move(next));
}

std::shared_ptr<FeedbackSnapshot> ControllerInbox::bodyStateSnapshot() const {
    std::lock_guard<std::mutex> lock(body_state_mutex_);
    const auto stored=body_state_.snapshot();
    if (!stored) return nullptr;
    auto snapshot=std::make_shared<FeedbackSnapshot>(*stored);
    const auto now=std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    for (auto& entry:snapshot->body_state_pos) {
        if (valid_body_state_.healthy(entry.first,now)) continue;
        entry.second=std::numeric_limits<double>::quiet_NaN();
        snapshot->body_state_vel[entry.first]=entry.second;
    }
    return snapshot;
}

void ControllerInbox::storeWbIkOverride(
    std::shared_ptr<trajectory_msgs::msg::JointTrajectory> value) {
    wb_ik_override_.store(std::move(value));
}

std::shared_ptr<trajectory_msgs::msg::JointTrajectory>
ControllerInbox::consumeWbIkOverride() {
    return wb_ik_override_.consume();
}

void ControllerInbox::storeViservoCmdVel(
    std::shared_ptr<geometry_msgs::msg::Twist> value) {
    viservo_cmd_vel_.store(std::move(value));
}

std::shared_ptr<geometry_msgs::msg::Twist> ControllerInbox::consumeViservoCmdVel() {
    return viservo_cmd_vel_.consume();
}

void ControllerInbox::storeViservoJointPosition(
    std::shared_ptr<trajectory_msgs::msg::JointTrajectory> value) {
    viservo_joint_position_.store(std::move(value));
}

std::shared_ptr<trajectory_msgs::msg::JointTrajectory>
ControllerInbox::consumeViservoJointPosition() {
    return viservo_joint_position_.consume();
}

void ControllerInbox::storeFsmState(const morphi_msgs::msg::FsmState& value) {
    std::lock_guard<std::mutex> lock(fsm_mutex_);
    const auto epoch = model_gate_.epoch();
    const bool stop_changed = stopMode(value.state_code) != stopMode(fsm_state_.state_code);
    model_gate_.setModel(value.state_code == morphi_msgs::msg::FsmState::STATE_MODEL);
    if (stop_changed) ++stop_revision_;
    if (epoch != model_gate_.epoch() || stop_changed) {
        ++command_epoch_;
        // New-session callbacks may enqueue immediately after this lock is released.
        // Clear inboxes here, not later in the solve tick.
        wb_pending_.consume();
        wb_stop_.consume();
        ddr_pending_.consume();
        wb_ik_override_.consume();
        viservo_cmd_vel_.consume();
        viservo_joint_position_.consume();
        model_ik_.consume();
        model_chassis_command_.clear();
        if (stop_changed) {
            auto gripper = gripperControlSnapshot();
            gripper.position.assign(gripper.name.size(), NAN);
            gripper.velocity.assign(gripper.name.size(), NAN);
            replaceGripperControl(gripper);
        }
    }
    fsm_state_ = value;
}

ControllerInbox::ModelSession ControllerInbox::modelSession() const {
    std::lock_guard<std::mutex> lock(fsm_mutex_);
    return {fsm_state_.state_code, model_gate_.source(), command_epoch_, stop_revision_};
}

bool ControllerInbox::storeModelChassisCmdVel(
    uint64_t epoch, const geometry_msgs::msg::Twist& value, int64_t received_ns) {
    std::lock_guard<std::mutex> lock(fsm_mutex_);
    if (epoch != command_epoch_ ||
        fsm_state_.state_code != morphi_msgs::msg::FsmState::STATE_MODEL) return false;
    return model_chassis_command_.store(value, received_ns);
}

std::optional<geometry_msgs::msg::Twist> ControllerInbox::modelChassisCmdVel(
    uint64_t epoch, int64_t now_ns, int64_t timeout_ns) const {
    std::lock_guard<std::mutex> lock(fsm_mutex_);
    if (epoch != command_epoch_ ||
        fsm_state_.state_code != morphi_msgs::msg::FsmState::STATE_MODEL) return std::nullopt;
    return model_chassis_command_.sample(now_ns, timeout_ns);
}

void ControllerInbox::stopModelChassisCmdVel() {
    std::lock_guard<std::mutex> lock(fsm_mutex_);
    model_chassis_command_.stop();
}

void ControllerInbox::storeModelIk(
    std::shared_ptr<trajectory_msgs::msg::JointTrajectory> value) {
    model_ik_.store(std::move(value));
}

std::shared_ptr<trajectory_msgs::msg::JointTrajectory> ControllerInbox::consumeModelIk() {
    return model_ik_.consume();
}

uint8_t ControllerInbox::fsmStateCode() const {
    std::lock_guard<std::mutex> lock(fsm_mutex_);
    return fsm_state_.state_code;
}

void ControllerInbox::updateGripperControl(
    const sensor_msgs::msg::JointState& value,
    double input_min,
    double input_max) {
    std::lock_guard<std::mutex> lock(gripper_mutex_);
    for (size_t input_index = 0; input_index < value.name.size(); ++input_index) {
        const auto& joint_name = value.name[input_index];
        const auto known = std::find(kGripperJointNames.begin(),
                                     kGripperJointNames.end(), joint_name);
        if (known == kGripperJointNames.end()) continue;

        const auto stored = std::find(gripper_control_.name.begin(),
                                      gripper_control_.name.end(), joint_name);
        if (stored == gripper_control_.name.end()) continue;
        const size_t stored_index = static_cast<size_t>(
            std::distance(gripper_control_.name.begin(), stored));

        if (input_index < value.position.size() &&
            !std::isnan(value.position[input_index])) {
            gripper_control_.position[stored_index] =
                std::clamp(value.position[input_index], input_min, input_max);
        }
        if (input_index < value.velocity.size() &&
            !std::isnan(value.velocity[input_index])) {
            gripper_control_.velocity[stored_index] = value.velocity[input_index];
        } else {
            gripper_control_.velocity[stored_index] = 0.0;
        }
    }
}

sensor_msgs::msg::JointState ControllerInbox::gripperControlSnapshot() const {
    std::lock_guard<std::mutex> lock(gripper_mutex_);
    return gripper_control_;
}

void ControllerInbox::replaceGripperControl(
    const sensor_msgs::msg::JointState& value) {
    std::lock_guard<std::mutex> lock(gripper_mutex_);
    gripper_control_ = value;
}

void ControllerInbox::updateLastBodyPointFromFeedback(
    const std::unordered_map<std::string, double>& body_state_pos,
    const builtin_interfaces::msg::Time& stamp,
    double now_sec,
    double trust_delay_sec) {
    std::lock_guard<std::mutex> lock(body_history_mutex_);
    auto& snapshot = last_body_point_;
    snapshot.header.stamp = stamp;
    if (snapshot.position.size() < snapshot.name.size()) {
        snapshot.position.resize(snapshot.name.size(), 0.0);
    }
    if (snapshot.velocity.size() < snapshot.name.size()) {
        snapshot.velocity.resize(snapshot.name.size(), 0.0);
    }

    auto erase_at = [&](size_t index) {
        snapshot.name.erase(snapshot.name.begin() + static_cast<long>(index));
        if (index < snapshot.position.size()) {
            snapshot.position.erase(snapshot.position.begin() + static_cast<long>(index));
        }
        if (index < snapshot.velocity.size()) {
            snapshot.velocity.erase(snapshot.velocity.begin() + static_cast<long>(index));
        }
        if (index < snapshot.effort.size()) {
            snapshot.effort.erase(snapshot.effort.begin() + static_cast<long>(index));
        }
    };

    for (size_t remaining = snapshot.name.size(); remaining > 0; --remaining) {
        const size_t index = remaining - 1;
        const auto feedback = body_state_pos.find(snapshot.name[index]);
        if (feedback != body_state_pos.end() && !std::isfinite(feedback->second)) {
            erase_at(index);
        }
    }
    for (const auto& entry : body_state_pos) {
        if (!std::isfinite(entry.second)) pending_body_points_.erase(entry.first);
    }

    std::unordered_map<std::string, size_t> index_by_name;
    index_by_name.reserve(snapshot.name.size());
    for (size_t index = 0; index < snapshot.name.size(); ++index) {
        index_by_name[snapshot.name[index]] = index;
    }
    for (auto it = pending_body_points_.begin(); it != pending_body_points_.end();) {
        if (index_by_name.find(it->first) != index_by_name.end()) {
            it = pending_body_points_.erase(it);
        } else {
            ++it;
        }
    }

    for (const auto& joint_name : kRequiredBodyJoints) {
        if (std::find(kGripperJointNames.begin(), kGripperJointNames.end(), joint_name) !=
            kGripperJointNames.end()) {
            continue;
        }
        if (index_by_name.find(joint_name) != index_by_name.end()) continue;
        const auto feedback = body_state_pos.find(joint_name);
        if (feedback == body_state_pos.end() || !std::isfinite(feedback->second)) continue;
        const auto pending = pending_body_points_.find(joint_name);
        if (pending == pending_body_points_.end()) {
            pending_body_points_[joint_name] = PendingBodyPoint{now_sec, feedback->second};
        } else {
            pending->second.position = feedback->second;
        }
    }

    for (auto it = pending_body_points_.begin(); it != pending_body_points_.end();) {
        const auto feedback = body_state_pos.find(it->first);
        if (feedback == body_state_pos.end() || !std::isfinite(feedback->second) ||
            now_sec - it->second.first_seen_sec < trust_delay_sec) {
            ++it;
            continue;
        }
        snapshot.name.push_back(it->first);
        snapshot.position.push_back(it->second.position);
        snapshot.velocity.push_back(0.0);
        it = pending_body_points_.erase(it);
    }
}

void ControllerInbox::recordLastPublishedCommands(
    const sensor_msgs::msg::JointState& body_cmd) {
    if (body_cmd.name.empty()) return;

    auto is_chassis = [](const std::string& name) {
        for (const auto& steer : kSteerJointNames) if (name == steer) return true;
        for (const auto& hub : kHubJointNames) if (name == hub) return true;
        return false;
    };

    {
        std::lock_guard<std::mutex> lock(body_history_mutex_);
        last_body_point_.header = body_cmd.header;
        if (last_body_point_.position.size() < last_body_point_.name.size()) {
            last_body_point_.position.resize(last_body_point_.name.size(), 0.0);
        }
        if (last_body_point_.velocity.size() < last_body_point_.name.size()) {
            last_body_point_.velocity.resize(last_body_point_.name.size(), 0.0);
        }
        std::unordered_map<std::string, size_t> body_index;
        body_index.reserve(last_body_point_.name.size());
        for (size_t index = 0; index < last_body_point_.name.size(); ++index) {
            body_index[last_body_point_.name[index]] = index;
        }
        for (size_t index = 0; index < body_cmd.name.size(); ++index) {
            const auto& joint_name = body_cmd.name[index];
            if (is_chassis(joint_name) || index >= body_cmd.position.size() ||
                !std::isfinite(body_cmd.position[index])) {
                continue;
            }
            const auto stored = body_index.find(joint_name);
            if (stored == body_index.end()) {
                last_body_point_.name.push_back(joint_name);
                last_body_point_.position.push_back(body_cmd.position[index]);
                last_body_point_.velocity.push_back(0.0);
                body_index[joint_name] = last_body_point_.name.size() - 1;
            } else {
                last_body_point_.position[stored->second] = body_cmd.position[index];
                last_body_point_.velocity[stored->second] = 0.0;
            }
            pending_body_points_.erase(joint_name);
        }
    }

    std::unordered_map<std::string, size_t> command_index;
    for (size_t index = 0; index < body_cmd.name.size(); ++index) {
        command_index[body_cmd.name[index]] = index;
    }
    bool has_full_chassis = true;
    for (const auto& steer : kSteerJointNames) {
        if (command_index.find(steer) == command_index.end()) has_full_chassis = false;
    }
    for (const auto& hub : kHubJointNames) {
        if (command_index.find(hub) == command_index.end()) has_full_chassis = false;
    }
    if (!has_full_chassis) return;

    auto chassis = std::make_shared<sensor_msgs::msg::JointState>();
    chassis->header = body_cmd.header;
    auto append = [&](const std::string& joint_name) {
        const size_t index = command_index[joint_name];
        chassis->name.push_back(body_cmd.name[index]);
        if (index < body_cmd.position.size()) chassis->position.push_back(body_cmd.position[index]);
        if (index < body_cmd.velocity.size()) chassis->velocity.push_back(body_cmd.velocity[index]);
    };
    for (const auto& steer : kSteerJointNames) append(steer);
    for (const auto& hub : kHubJointNames) append(hub);
    {
        std::lock_guard<std::mutex> lock(chassis_history_mutex_);
        last_chassis_command_ = std::move(chassis);
    }
}

std::shared_ptr<sensor_msgs::msg::JointState>
ControllerInbox::lastBodyPointSnapshot() const {
    std::lock_guard<std::mutex> lock(body_history_mutex_);
    return std::make_shared<sensor_msgs::msg::JointState>(last_body_point_);
}

std::shared_ptr<sensor_msgs::msg::JointState>
ControllerInbox::lastChassisCommandSnapshot() const {
    std::lock_guard<std::mutex> lock(chassis_history_mutex_);
    return last_chassis_command_;
}
