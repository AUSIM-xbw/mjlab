#include "mpc.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <unordered_set>

void MpcController::updateFeedbackAndState(FeedbackSnapshot& fb,
                                           WorkChainState& chain_state,
                                           UpperHoldState& hold_state){
    const auto odom = inbox_.odomSnapshot();
    if (odom) {
        fb.base_x = odom->x;
        fb.base_y = odom->y;
        fb.base_yaw = odom->theta;
        fb.has_odom = true;
    }
    const auto body_state = inbox_.bodyStateSnapshot();
    if (body_state) {
        fb.body_state_pos = body_state->body_state_pos;
        fb.body_state_vel = body_state->body_state_vel;
        fb.body_state_received_steady_sec = body_state->body_state_received_steady_sec;
        fb.body_state_sample_ros_sec = body_state->body_state_sample_ros_sec;
        fb.has_body_state = body_state->has_body_state;
    }
    const auto state_snapshot = state_machine_.snapshot();
    chain_state = state_snapshot.chain;
    hold_state = state_snapshot.hold;
    // Active chain's trajectory endpoint (for the chassis goal deadzone). IDLE has no
    // active goal; arm-only / no-plan cases leave has_goal=false.
    if (chain_state == WorkChainState::DDR_ACTIVE) {
        fb.has_goal = ddr_chain_->getActiveGoal(fb.goal_x, fb.goal_y, fb.goal_yaw);
    } else if (chain_state == WorkChainState::WB_ACTIVE) {
        fb.has_goal = wb_chain_->getActiveGoal(fb.goal_x, fb.goal_y, fb.goal_yaw);
    }
}

void MpcController::updateLastPublishedBodyPointFromBodyState(
    const std::unordered_map<std::string, double>& body_state_pos_map)
{
    const auto stamp = now();
    inbox_.updateLastBodyPointFromFeedback(
        body_state_pos_map, stamp, stamp.seconds(),
        last_body_point_trust_delay_sec_);
}

void MpcController::recordLastPublishedCommands(const sensor_msgs::msg::JointState& body_cmd) {
    inbox_.recordLastPublishedCommands(body_cmd);
}

void MpcController::buildStoppedCommand(
    ControllerInbox::StopMode mode, const FeedbackSnapshot& feedback,
    sensor_msgs::msg::JointState& command, force_control::BodyCmdAux& aux) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    command = sensor_msgs::msg::JointState{};
    command.header.stamp = now();
    command.name.assign(kBodyCmdPublishJointOrder.begin(), kBodyCmdPublishJointOrder.end());
    command.position.assign(command.name.size(), nan);
    command.velocity.assign(command.name.size(), nan);
    command.effort.assign(command.name.size(), nan);
    aux = {};
    if (mode == ControllerInbox::StopMode::Disable) return;

    // Same reference as natural window exhaustion: last issued q, fresh zero v/a.
    // Feedback faults discard the anchor; recovery seeds once from valid feedback.
    for (size_t i = 0; i < command.name.size(); ++i) {
        const auto& name = command.name[i];
        const auto measured = feedback.body_state_pos.find(name);
        if (!feedback.has_body_state || measured == feedback.body_state_pos.end() ||
            !std::isfinite(measured->second)) {
            stop_hold_positions_.erase(name);
            continue;
        }
        command.position[i] = stop_hold_positions_.emplace(name, measured->second).first->second;
        command.velocity[i] = command.effort[i] = 0;
        const auto grip = std::find(kGripperJointNames.begin(), kGripperJointNames.end(), name);
        if (grip != kGripperJointNames.end() && gripper_profile_ == GripperProfile::kLegacy) {
            // PVT velocity/effort are actuator limits. The position is already mapped.
            const auto& limits = gripper_joint_commands_[std::distance(kGripperJointNames.begin(), grip)];
            command.velocity[i] = shared_trajectory_ ? limits.velocity :
                gripper_command_velocity_.load(std::memory_order_relaxed);
            command.effort[i] = shared_trajectory_ ? limits.effort :
                gripper_command_effort_.load(std::memory_order_relaxed);
        }
    }
    const auto steady = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    const auto dt = shared_trajectory_ ? shared_trajectory_->controlPeriod() :
        static_cast<int64_t>(1e9 / publish_rate_hz_);
    force_control::ForceControlFrame frame{0, ++stop_reference_sequence_, steady, steady + dt,
        command.name, command.position, std::vector<double>(command.name.size(), 0),
        std::vector<double>(command.name.size(), 0)};
    aux.acceleration = {frame.name, frame.acceleration};
    aux.tracking_reference_required = true;
    aux.tracking_reference = std::move(frame);
}


void MpcController::fillMissingJointsFromLastCommandOrNaN(
    sensor_msgs::msg::JointState& body_cmd,
    const bool trajectory_viservo_active){
    // First absorb missing upper joints from the last published body command, then fill any
    // still-missing known joints (upper body + chassis) with NaN.
    const double nan = std::numeric_limits<double>::quiet_NaN();
    body_cmd.position.resize(body_cmd.name.size(), nan);
    body_cmd.velocity.resize(body_cmd.name.size(), nan);
    body_cmd.effort.resize(body_cmd.name.size(), 0.0);
    const auto last_body_cmd = inbox_.lastBodyPointSnapshot();
    const auto feedback = inbox_.bodyStateSnapshot();
    for (auto it=fallback_hold_positions_.begin();it!=fallback_hold_positions_.end();) {
        const auto found=feedback?feedback->body_state_pos.find(it->first):
            std::unordered_map<std::string,double>::const_iterator{};
        if (!feedback || found==feedback->body_state_pos.end() || !std::isfinite(found->second))
            it=fallback_hold_positions_.erase(it);
        else ++it;
    }

    auto is_gripper = [](const std::string& name) {
        return std::find(kGripperJointNames.begin(), kGripperJointNames.end(), name) !=
               kGripperJointNames.end();
    };
    auto append_from_last = [&](const std::string& n, size_t i) {
        if (i >= last_body_cmd->position.size()) return;
        double position = fallback_hold_positions_.at(n);
        double velocity = 0.0;
        const bool legacy_gripper = gripper_profile_ == GripperProfile::kLegacy && is_gripper(n);
        if (legacy_gripper && std::isfinite(position)) {
            velocity = gripper_command_velocity_.load(std::memory_order_relaxed);
        }
        body_cmd.name.push_back(n);
        body_cmd.position.push_back(position);
        body_cmd.velocity.push_back(velocity);
        body_cmd.effort.push_back(legacy_gripper ?
            gripper_command_effort_.load(std::memory_order_relaxed) : 0.0);
    };

    std::unordered_set<std::string> present(body_cmd.name.begin(), body_cmd.name.end());

    if (last_body_cmd) {
        for (size_t i = 0; i < last_body_cmd->name.size(); ++i) {
            const auto& n = last_body_cmd->name[i];
            if (present.count(n)) continue;
            if (!fallback_hold_positions_.count(n)) continue;
            if (shared_trajectory_ && shared_trajectory_->ownedJoints().count(n)) continue;
            if (trajectory_viservo_active &&
                (wb_chain_->batchControlActive() ||
                 viservo_chain_->trajectoryOwnsJoint(n))) continue;
            if (std::find(kRequiredBodyJoints.begin(), kRequiredBodyJoints.end(), n) ==
                kRequiredBodyJoints.end()) {
                continue;
            }
            append_from_last(n, i);
            present.insert(n);
        }
    }

    auto fill_nan = [&](const std::string& n) {
        if (present.count(n)) return;
        body_cmd.name.push_back(n);
        body_cmd.position.push_back(nan);
        body_cmd.velocity.push_back(nan);
        body_cmd.effort.push_back(nan);
        present.insert(n);
    };
    for (const auto& n : kRequiredBodyJoints) fill_nan(n);
    for (const auto& n : kSteerJointNames) fill_nan(n);
    for (const auto& n : kHubJointNames) fill_nan(n);
    // Shared joints already have a timed q/v/a reference. Only complete the
    // other joints here; never repair a shared solver/frame error at this layer.
    for (size_t i=0;i<body_cmd.name.size();++i) {
        const auto& name=body_cmd.name[i];
        // A position-only waist target has zero requested velocity.
        if (force_mode_ && std::isfinite(body_cmd.position[i]) && std::isnan(body_cmd.velocity[i]) &&
            (name == "Waist1_Joint" || name == "Waist2_Joint" || name == "Waist3_Joint")) {
            body_cmd.velocity[i] = 0.0;
        }
        if (shared_trajectory_ && shared_trajectory_->ownedJoints().count(name)) continue;
        if (!feedback) continue;
        const auto measured=feedback->body_state_pos.find(name);
        if (measured==feedback->body_state_pos.end() || !std::isfinite(measured->second)) continue;
        if (std::isfinite(body_cmd.position[i]) && std::isfinite(body_cmd.velocity[i])) {
            fallback_hold_positions_[name]=body_cmd.position[i];
        } else {
            auto held=fallback_hold_positions_.emplace(name,measured->second).first;
            body_cmd.position[i]=held->second;
            body_cmd.velocity[i]=0;
            body_cmd.effort[i]=0;
            if (gripper_profile_==GripperProfile::kLegacy && is_gripper(name)) {
                body_cmd.velocity[i]=gripper_command_velocity_.load(std::memory_order_relaxed);
                body_cmd.effort[i]=gripper_command_effort_.load(std::memory_order_relaxed);
            }
        }
    }
}

void MpcController::applyFeedbackFaultMask(
    sensor_msgs::msg::JointState& body_cmd, force_control::BodyCmdAux* aux) {
    const auto feedback=inbox_.bodyStateSnapshot();
    const double nan=std::numeric_limits<double>::quiet_NaN();
    auto healthy=[&](const std::string& name) {
        if (!feedback) return false;
        const auto it=feedback->body_state_pos.find(name);
        return it!=feedback->body_state_pos.end() && std::isfinite(it->second);
    };
    body_cmd.position.resize(body_cmd.name.size(),nan);
    body_cmd.velocity.resize(body_cmd.name.size(),nan);
    body_cmd.effort.resize(body_cmd.name.size(),nan);
    for (size_t i=0;i<body_cmd.name.size();++i) if (!healthy(body_cmd.name[i])) {
        body_cmd.position[i]=body_cmd.velocity[i]=body_cmd.effort[i]=nan;
        fallback_hold_positions_.erase(body_cmd.name[i]);
        stop_hold_positions_.erase(body_cmd.name[i]);
    }
    // A group may expire between reference generation and this check. Mask the
    // same entries in the frame, so one failed arm cannot invalidate the other
    // arm through a command/reference mismatch in the force postprocessor.
    if (aux && aux->tracking_reference && aux->tracking_reference->hasConsistentSizes()) {
        auto& frame=*aux->tracking_reference;
        for (size_t i=0;i<frame.name.size();++i) if (!healthy(frame.name[i])) {
            frame.position[i] = nan;
            if (!frame.velocity.empty()) frame.velocity[i] = nan;
            if (!frame.acceleration.empty()) frame.acceleration[i] = nan;
        }
    }
}

void MpcController::augmentWithGripperCtrl(sensor_msgs::msg::JointState& body_cmd){
    // Read the gripper-control inbox (initialized with NaN). For each joint in the inbox:
    // - if it is NOT already present in body_cmd AND position is non-NaN: append it
    // - if it IS already present in body_cmd AND body_cmd value is non-NaN: overwrite inbox (reverse update)
    auto gripper = inbox_.gripperControlSnapshot();
    if (gripper.name.empty()) return;

    // Build index map for body_cmd
    std::unordered_map<std::string, size_t> body_cmd_idx;
    for (size_t i = 0; i < body_cmd.name.size(); ++i) {
        body_cmd_idx[body_cmd.name[i]] = i;
    }

    for (size_t i = 0; i < gripper.name.size(); ++i) {
        const auto it = body_cmd_idx.find(gripper.name[i]);
        if (it == body_cmd_idx.end()) {
            if (i < gripper.position.size() && !std::isnan(gripper.position[i])) {
                body_cmd.name.push_back(gripper.name[i]);
                body_cmd.position.push_back(gripper.position[i]);
                body_cmd.velocity.push_back(i < gripper.velocity.size() ? gripper.velocity[i] : 0.0);
            }
        } else {
            const size_t body_idx = it->second;
            if (i < gripper.position.size() && body_idx < body_cmd.position.size()) {
                if (!std::isnan(body_cmd.position[body_idx])) {
                    gripper.position[i] = body_cmd.position[body_idx];
                }
            }
            if (i < gripper.velocity.size() && body_idx < body_cmd.velocity.size()) {
                if (!std::isnan(body_cmd.velocity[body_idx])) {
                    gripper.velocity[i] = body_cmd.velocity[body_idx];
                }
            }
        }
    }

    // Write back updated gripper to inbox
    inbox_.replaceGripperControl(gripper);
}

void MpcController::applyLegacyEffortDefaults(
    sensor_msgs::msg::JointState& body_cmd,
    bool trajectory_viservo_active) const {
    // Preserve the historical rule outside Force trajectory-owned joints:
    // legacy/non trajectory-owned joints publish zero effort.
    if (body_cmd.effort.size() < body_cmd.name.size()) {
        body_cmd.effort.resize(body_cmd.name.size(), 0.0);
    }
    for (size_t i = 0; i < body_cmd.name.size(); ++i) {
        if (!(trajectory_viservo_active && viservo_chain_->trajectoryOwnsJoint(body_cmd.name[i]))) {
            body_cmd.effort[i] = 0.0;
        }
    }
}

void MpcController::applyGripperMitCommand(
    sensor_msgs::msg::JointState& body_cmd,
    const FeedbackSnapshot& fb) {
    const GripperMitCommandParams params{
        gripper_command_max_velocity_,
        gripper_position_output_min_,
        gripper_position_output_max_};
    applyMappedGripperCommands(
        body_cmd, params, fb.has_body_state, fb.body_state_pos);
}

void MpcController::applyChassisGoalDeadzone(sensor_msgs::msg::JointState& body_cmd,
                                             geometry_msgs::msg::Twist& cmd_vel,
                                             const FeedbackSnapshot& fb){
    // Goal (active chain's trajectory endpoint) is captured in updateFeedbackAndState.
    // IDLE has no active goal, so the deadzone is a no-op there (idleChassisHold already
    // freezes the chassis).
    if (!fb.has_goal || !fb.has_odom || !fb.has_body_state) return;

    const int scale_x10 =
        chassis_goal_deadzone_scale_x10_.load(std::memory_order_relaxed);
    const double scale = static_cast<double>(scale_x10) / 10.0;

    const double dx = fb.base_x - fb.goal_x;
    const double dy = fb.base_y - fb.goal_y;
    const double dyaw = std::fabs(normalizeAngle(fb.goal_yaw - fb.base_yaw));

    const bool xy_reached = std::hypot(dx, dy) < chassis_goal_deadzone_radius_xy_ * scale;
    if (!xy_reached) {
        chassis_goal_deadzone_scale_x10_.store(10, std::memory_order_relaxed);
        return;  // XY goal not reached; keep normal chassis control.
    }

    const bool yaw_reached = dyaw < chassis_goal_deadzone_yaw_rad_ * scale;

    cmd_vel.linear.x = 0.0;
    cmd_vel.linear.y = 0.0;
    if (yaw_reached) {
        cmd_vel.angular.z = 0.0;

        int expected =
            chassis_goal_deadzone_scale_x10_.load(std::memory_order_relaxed);
        int retry_count = 0;
        while (expected < 200 && retry_count < 100 &&
               !chassis_goal_deadzone_scale_x10_.compare_exchange_weak(
                   expected, expected + 1,
                   std::memory_order_relaxed,
                   std::memory_order_relaxed)) {
            ++retry_count;
        }
    } else {
        chassis_goal_deadzone_scale_x10_.store(10, std::memory_order_relaxed);
    }

    solveChassisMotorsFromVW(cmd_vel, body_cmd, fb);

    RCLCPP_INFO_THROTTLE(this->get_logger(), *this->get_clock(), 200,
        "\033[35m[chassis deadzone] xy_reached=1 yaw_reached=%d dist_xy=%.4fm dyaw=%.3frad\033[0m",
        static_cast<int>(yaw_reached), std::hypot(dx, dy), dyaw);
}

bool MpcController::applyModelChassisCmdVel(
    sensor_msgs::msg::JointState& body_cmd, geometry_msgs::msg::Twist& cmd_vel,
    const FeedbackSnapshot& feedback, uint64_t epoch) {
    const auto now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    const auto command = inbox_.modelChassisCmdVel(epoch, now_ns, model_chassis_timeout_ns_);
    if (!command) {
        model_chassis_was_active_ = false;
        return false;
    }
    if (!model_chassis_was_active_ || model_chassis_publish_epoch_ != epoch) {
        for (size_t wheel = 0; wheel < kSteerJointNames.size(); ++wheel) {
            const auto measured = feedback.body_state_pos.find(kSteerJointNames[wheel]);
            chassis_dz_ik_.last_steer_position_rad[wheel] =
                measured != feedback.body_state_pos.end() && std::isfinite(measured->second)
                ? measured->second : 0.0;
        }
        chassis_dz_ik_.last_steer_position_error_rad.fill(0.0);
        chassis_dz_ik_.has_steer_target_history = false;
        chassis_dz_ik_.pure_rotation_steer_policy.reset();
    }
    model_chassis_was_active_ = true;
    model_chassis_publish_epoch_ = epoch;
    cmd_vel = *command;
    cmd_vel.linear.x = std::clamp(cmd_vel.linear.x, -chassis_dz_ik_.vx_limit, chassis_dz_ik_.vx_limit);
    cmd_vel.linear.y = std::clamp(cmd_vel.linear.y, -chassis_dz_ik_.vy_limit, chassis_dz_ik_.vy_limit);
    cmd_vel.angular.z = std::clamp(cmd_vel.angular.z, -chassis_dz_ik_.omega_z_limit, chassis_dz_ik_.omega_z_limit);
    // 与 VISERVO 共用逐轴死区，Twist 和八电机必须使用同一清零结果。
    DirectCmdVelSmoother::applyDeadband(
        cmd_vel, model_chassis_linear_deadband_, model_chassis_angular_deadband_);
    for (const auto& name : kSteerJointNames) {
        const auto measured = feedback.body_state_pos.find(name);
        if (!feedback.has_body_state || measured == feedback.body_state_pos.end() ||
            !std::isfinite(measured->second)) cmd_vel = geometry_msgs::msg::Twist{};
    }
    // 使用现有 4WIS、方向补偿、舵角连续化与 PD；零速保持舵角并停止轮毂。
    solveChassisMotorsFromVW(cmd_vel, body_cmd, feedback);
    return true;
}

// 停车死区与 MODEL 速度共用的发布线程 4WIS；历史独立于各条控制链。
void MpcController::solveChassisMotorsFromVW(const geometry_msgs::msg::Twist& cmd_vel,
                                             sensor_msgs::msg::JointState& body_cmd,
                                             const FeedbackSnapshot& fb) {
    const auto& body_state_pos_map = fb.body_state_pos;
    if (body_cmd.position.size() != body_cmd.name.size())
        body_cmd.position.resize(body_cmd.name.size(), 0.0);
    if (body_cmd.velocity.size() != body_cmd.name.size())
        body_cmd.velocity.resize(body_cmd.name.size(), 0.0);

    std::unordered_map<std::string, size_t> body_index;
    body_index.reserve(body_cmd.name.size() + 8);
    for (size_t i = 0; i < body_cmd.name.size(); ++i) body_index[body_cmd.name[i]] = i;

    auto ensure_joint_exists = [&](const std::string& joint_name) {
        if (body_index.find(joint_name) != body_index.end()) return;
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
    const double clipped_vx = std::clamp(cmd_vel.linear.x, -chassis_dz_ik_.vx_limit, chassis_dz_ik_.vx_limit);
    const double clipped_vy = std::clamp(cmd_vel.linear.y, -chassis_dz_ik_.vy_limit, chassis_dz_ik_.vy_limit);
    const double clipped_omega = std::clamp(cmd_vel.angular.z, -chassis_dz_ik_.omega_z_limit, chassis_dz_ik_.omega_z_limit);

    mpc_controller::ChassisVelocity chassis_cmd;
    chassis_cmd.vx = clipped_vx;
    chassis_cmd.vy = clipped_vy;
    chassis_cmd.omega = clipped_omega * chassis_dz_ik_.omega_z_dir_sign;

    // Solve inverse kinematics with angle continuity
    mpc_controller::FourWISResult ik_result = chassis_dz_ik_.kinematics->solveWithContinuity(
        chassis_cmd, chassis_dz_ik_.last_steer_position_rad);

    const auto canonical_rotation = chassis_dz_ik_.pure_rotation_steer_policy.update(
        chassis_cmd.vx, chassis_cmd.vy, chassis_cmd.omega,
        chassis_dz_ik_.length, chassis_dz_ik_.width,
        chassis_dz_ik_.wheel_radius, chassis_dz_ik_.hub_signs);
    if (canonical_rotation) {
        for (size_t i = 0; i < 4; ++i) {
            const auto steer_it = body_index.find(kSteerJointNames[i]);
            const auto hub_it = body_index.find(kHubJointNames[i]);
            if (steer_it == body_index.end() || hub_it == body_index.end()) continue;

            const double target = canonical_rotation->steer_targets[i];
            const double effective_current = body_state_pos_map.count(kSteerJointNames[i])
                ? body_state_pos_map.at(kSteerJointNames[i])
                : chassis_dz_ik_.last_steer_position_rad[i];
            const double error = target - effective_current;
            const double error_delta = canonical_rotation->lock_entry
                ? 0.0 : error - chassis_dz_ik_.last_steer_position_error_rad[i];
            const double steer_velocity = std::clamp(
                chassis_dz_ik_.steer_kp * error + chassis_dz_ik_.steer_kd * error_delta,
                -chassis_dz_ik_.steer_max_vel, chassis_dz_ik_.steer_max_vel);

            body_cmd.position[steer_it->second] = target;
            body_cmd.velocity[steer_it->second] = steer_velocity;
            body_cmd.position[hub_it->second] = 0.0;
            body_cmd.velocity[hub_it->second] = canonical_rotation->hub_velocities[i];
            chassis_dz_ik_.last_steer_position_rad[i] = target;
            chassis_dz_ik_.last_steer_position_error_rad[i] = error;
        }
        chassis_dz_ik_.has_steer_target_history = true;
        return;
    }

    // Static case: apply PD control to hold current position
    if (ik_result.is_static) {
        for (size_t i = 0; i < 4; ++i) {
            const auto steer_it = body_index.find(kSteerJointNames[i]);
            const auto hub_it = body_index.find(kHubJointNames[i]);
            if (steer_it == body_index.end() || hub_it == body_index.end()) continue;

            const double target = chassis_dz_ik_.last_steer_position_rad[i];
            const double effective_current = body_state_pos_map.count(kSteerJointNames[i]) ?
                body_state_pos_map.at(kSteerJointNames[i]) : chassis_dz_ik_.last_steer_position_rad[i];
            const double error = normalizeAngle(target - effective_current);
            const double error_delta = error - chassis_dz_ik_.last_steer_position_error_rad[i];
            double steer_vel = chassis_dz_ik_.steer_kp * error + chassis_dz_ik_.steer_kd * error_delta;
            const double target_delta = chassis_dz_ik_.has_steer_target_history ?
                normalizeAngle(target - chassis_dz_ik_.last_steer_position_rad[i]) : 0.0;
            if (std::abs(target_delta) <= chassis_dz_ik_.steer_static_hold_target_delta_threshold &&
                std::abs(error) <= chassis_dz_ik_.steer_static_hold_error_deadband) {
                steer_vel = 0.0;
            }
            steer_vel = std::clamp(steer_vel, -chassis_dz_ik_.steer_max_vel, chassis_dz_ik_.steer_max_vel);
            chassis_dz_ik_.last_steer_position_error_rad[i] = error;

            body_cmd.position[steer_it->second] = target;
            body_cmd.velocity[steer_it->second] = steer_vel;
            body_cmd.position[hub_it->second] = 0.0;
            body_cmd.velocity[hub_it->second] = 0.0;
        }
        chassis_dz_ik_.has_steer_target_history = true;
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
            body_state_pos_map.at(kSteerJointNames[i]) : chassis_dz_ik_.last_steer_position_rad[i];
        const double error = normalizeAngle(target_steer - effective_current);
        const double error_delta = error - chassis_dz_ik_.last_steer_position_error_rad[i];
        double steer_vel = chassis_dz_ik_.steer_kp * error + chassis_dz_ik_.steer_kd * error_delta;
        const double target_delta = chassis_dz_ik_.has_steer_target_history ?
            normalizeAngle(target_steer - chassis_dz_ik_.last_steer_position_rad[i]) : 0.0;
        if (std::abs(target_delta) <= chassis_dz_ik_.steer_static_hold_target_delta_threshold &&
            std::abs(error) <= chassis_dz_ik_.steer_static_hold_error_deadband) {
            steer_vel = 0.0;
        }
        steer_vel = std::clamp(steer_vel, -chassis_dz_ik_.steer_max_vel, chassis_dz_ik_.steer_max_vel);
        chassis_dz_ik_.last_steer_position_error_rad[i] = error;

        // Fill command
        body_cmd.position[steer_it->second] = target_steer;
        body_cmd.velocity[steer_it->second] = steer_vel;
        body_cmd.position[hub_it->second] = 0.0;
        body_cmd.velocity[hub_it->second] = target_hub_vel;

        // Update history
        chassis_dz_ik_.last_steer_position_rad[i] = target_steer;
    }
    chassis_dz_ik_.has_steer_target_history = true;
}
