#include "wb_command_publisher.h"

#include "wb_chain.h"

#include <algorithm>
#include <cmath>
#include <unordered_map>
#include <utility>
#include <vector>

WbCommandPublisher::WbCommandPublisher(const WbParams& params,
                                       rclcpp::Clock::SharedPtr clock,
                                       rclcpp::Logger logger,
                                       const WbRelativeFrame* relative_frame)
    : p_(params), clock_(std::move(clock)), logger_(logger),
      relative_frame_(relative_frame),
      direct_cmd_vel_smoother_(p_.direct_cmd_vel_smoothing) {
    mpc_controller::FourWISParams kinematics_params;
    kinematics_params.chassis_length = p_.chassis_length;
    kinematics_params.chassis_width = p_.chassis_width;
    kinematics_params.wheel_radius = p_.wheel_radius;
    kinematics_params.steer_limits = p_.steer_limits;
    kinematics_params.hub_velocity_direction_signs = p_.hub_velocity_direction_signs;
    kinematics_ = std::make_unique<mpc_controller::FourWISKinematics>(kinematics_params);
}

geometry_msgs::msg::Twist WbCommandPublisher::transformPlanarVelocityToBaseLink(
    const geometry_msgs::msg::Twist& world_velocity,
    double base_yaw_in_world) const {
    const double cos_yaw = std::cos(base_yaw_in_world);
    const double sin_yaw = std::sin(base_yaw_in_world);

    geometry_msgs::msg::Twist base_velocity;
    base_velocity.linear.x =
        cos_yaw * world_velocity.linear.x + sin_yaw * world_velocity.linear.y;
    base_velocity.linear.y =
        -sin_yaw * world_velocity.linear.x + cos_yaw * world_velocity.linear.y;
    base_velocity.linear.z = world_velocity.linear.z;
    base_velocity.angular = world_velocity.angular;
    return base_velocity;
}

bool WbCommandPublisher::buildBodyCmdFromPoint(
    const sensor_msgs::msg::JointState& point,
    sensor_msgs::msg::JointState& body_cmd,
    const FeedbackSnapshot& fb) {
    const auto& body_state_pos_map = fb.body_state_pos;
    body_cmd.header.stamp = clock_->now();
    body_cmd.name = point.name;
    body_cmd.position = point.position;
    body_cmd.velocity = point.velocity;
    if (body_cmd.velocity.size() != body_cmd.position.size()) {
        body_cmd.velocity.resize(body_cmd.position.size(), 0.0);
    }

    std::vector<size_t> nan_indices;
    for (size_t j = 0; j < body_cmd.name.size(); ++j) {
        const auto it = body_state_pos_map.find(body_cmd.name[j]);
        if (it != body_state_pos_map.end() && !std::isfinite(it->second)) {
            nan_indices.push_back(j);
            RCLCPP_WARN_THROTTLE(logger_, *clock_, 5000,
                "[cmd pipeline] body_state NaN for joint=%s, drop from body_cmd this tick",
                body_cmd.name[j].c_str());
        }
    }
    for (auto rit = nan_indices.rbegin(); rit != nan_indices.rend(); ++rit) {
        const size_t k = *rit;
        body_cmd.name.erase(body_cmd.name.begin() + static_cast<long>(k));
        if (k < body_cmd.position.size()) {
            body_cmd.position.erase(body_cmd.position.begin() + static_cast<long>(k));
        }
        if (k < body_cmd.velocity.size()) {
            body_cmd.velocity.erase(body_cmd.velocity.begin() + static_cast<long>(k));
        }
        if (k < body_cmd.effort.size()) {
            body_cmd.effort.erase(body_cmd.effort.begin() + static_cast<long>(k));
        }
    }

    if (last_body_cmd_pos_.size() != static_cast<int>(body_cmd.name.size())) {
        last_body_cmd_pos_ = Eigen::VectorXd::Zero(static_cast<int>(body_cmd.name.size()));
    }
    if (last_body_err_pos_.size() != static_cast<int>(body_cmd.name.size())) {
        last_body_err_pos_ = Eigen::VectorXd::Zero(static_cast<int>(body_cmd.name.size()));
    }

    for (size_t j = 0; j < body_cmd.name.size(); ++j) {
        if (j >= body_cmd.position.size() || j >= body_cmd.velocity.size()) {
            continue;
        }
        const double q_ref = body_cmd.position[j];
        const double dq_ref = body_cmd.velocity[j];
        double q_meas = q_ref;
        const auto it = body_state_pos_map.find(body_cmd.name[j]);
        if (it != body_state_pos_map.end()) {
            q_meas = it->second;
        } else if (last_body_cmd_pos_.size() == static_cast<int>(body_cmd.name.size())) {
            q_meas = last_body_cmd_pos_[static_cast<int>(j)];
        }

        const double err = q_ref - q_meas;
        const double derr = err - last_body_err_pos_[static_cast<int>(j)];
        body_cmd.velocity[j] = dq_ref + p_.body_velocity_feedback_kp * err
                                     + p_.body_velocity_feedback_kd * derr;
        last_body_err_pos_[static_cast<int>(j)] = err;

        const auto limit_it = p_.body_joint_limit_map.find(body_cmd.name[j]);
        if (limit_it == p_.body_joint_limit_map.end()) {
            RCLCPP_ERROR(logger_,
                "[cmd pipeline] joint limit index missing, abort. joint=%s",
                body_cmd.name[j].c_str());
            return false;
        }

        const double lower = limit_it->second.q_min;
        const double upper = limit_it->second.q_max;
        const double dq_max = limit_it->second.dq_max;
        body_cmd.velocity[j] = std::clamp(body_cmd.velocity[j], -dq_max, dq_max);
        double future_position = q_meas + body_cmd.velocity[j] * p_.wb_dt;
        if (future_position < lower || future_position > upper) {
            body_cmd.velocity[j] = std::clamp(dq_ref, -dq_max, dq_max);
            future_position = q_meas + body_cmd.velocity[j] * p_.wb_dt;
            if (future_position < lower || future_position > upper) {
                const bool is_waist_tolerated =
                    body_cmd.name[j] == "Waist1_Joint" || body_cmd.name[j] == "Waist2_Joint";
                const double dist_before =
                    q_meas < lower ? lower - q_meas : (q_meas > upper ? q_meas - upper : 0.0);
                const double dist_after = future_position < lower
                    ? lower - future_position
                    : (future_position > upper ? future_position - upper : 0.0);
                const bool moving_towards_limit =
                    ((q_meas < lower && future_position > q_meas) ||
                     (q_meas > upper && future_position < q_meas)) &&
                    dist_after < dist_before;
                if (is_waist_tolerated && moving_towards_limit) {
                    RCLCPP_WARN_THROTTLE(logger_, *clock_, 1000,
                        "[cmd pipeline] waist tolerance pass: joint=%s q_meas=%.6f future_position=%.6f limit=[%.6f, %.6f] dist_before=%.6f dist_after=%.6f",
                        body_cmd.name[j].c_str(), q_meas, future_position, lower, upper,
                        dist_before, dist_after);
                } else {
                    body_cmd.velocity[j] = 0.0;
                    body_cmd.position[j] = std::clamp(body_cmd.position[j], lower, upper);
                    RCLCPP_WARN(logger_,
                        "[cmd pipeline] joint limit risk, force zero velocity and clamp position. joint=%s, q_ref(position)=%.6f->%.6f, dq_ref(velocity)=%.6f, q_meas(position)=%.6f, limit=[%.6f, %.6f], future_position=%.6f",
                        body_cmd.name[j].c_str(), q_ref, body_cmd.position[j], dq_ref, q_meas,
                        lower, upper, future_position);
                }
            }
        }

        if (last_body_cmd_pos_.size() == static_cast<int>(body_cmd.name.size())) {
            last_body_cmd_pos_[static_cast<int>(j)] = q_ref;
        }
    }
    return true;
}

void WbCommandPublisher::fillBodyCmdChassisFromVW(
    const geometry_msgs::msg::Twist& cmd_vel,
    sensor_msgs::msg::JointState& body_cmd,
    const FeedbackSnapshot& fb) {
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

    mpc_controller::ChassisVelocity chassis_cmd;
    chassis_cmd.vx = std::clamp(cmd_vel.linear.x, -p_.vx_limit, p_.vx_limit);
    chassis_cmd.vy = std::clamp(cmd_vel.linear.y, -p_.vy_limit, p_.vy_limit);
    chassis_cmd.omega = std::clamp(cmd_vel.angular.z, -p_.omega_z_limit, p_.omega_z_limit)
        * p_.omega_z_direction_sign;
    const auto ik_result = kinematics_->solveWithContinuity(chassis_cmd, last_steer_position_rad_);

    if (ik_result.is_static) {
        for (size_t i = 0; i < 4; ++i) {
            const auto steer_it = body_index.find(kSteerJointNames[i]);
            const auto hub_it = body_index.find(kHubJointNames[i]);
            if (steer_it == body_index.end() || hub_it == body_index.end()) continue;

            const double target = last_steer_position_rad_[i];
            const double effective_current = body_state_pos_map.count(kSteerJointNames[i])
                ? body_state_pos_map.at(kSteerJointNames[i]) : last_steer_position_rad_[i];
            const double error = normalizeAngle(target - effective_current);
            const double error_delta = error - last_steer_position_error_rad_[i];
            double steer_vel = p_.steer_vel_ctrl_kp * error + p_.steer_vel_ctrl_kd * error_delta;
            const double target_delta = has_steer_target_history_
                ? normalizeAngle(target - last_steer_position_rad_[i]) : 0.0;
            if (std::abs(target_delta) <= p_.steer_static_hold_target_delta_threshold &&
                std::abs(error) <= p_.steer_static_hold_error_deadband) {
                steer_vel = 0.0;
            }
            steer_vel = std::clamp(
                steer_vel, -p_.steer_max_velocity_rad_s, p_.steer_max_velocity_rad_s);
            last_steer_position_error_rad_[i] = error;

            body_cmd.position[steer_it->second] = target;
            body_cmd.velocity[steer_it->second] = steer_vel;
            body_cmd.position[hub_it->second] = 0.0;
            body_cmd.velocity[hub_it->second] = 0.0;
        }
        has_steer_target_history_ = true;
        return;
    }

    for (size_t i = 0; i < 4; ++i) {
        const auto steer_it = body_index.find(kSteerJointNames[i]);
        const auto hub_it = body_index.find(kHubJointNames[i]);
        if (steer_it == body_index.end() || hub_it == body_index.end()) continue;

        const double target_steer = ik_result.wheels[i].steer_angle_rad;
        const double target_hub_vel = ik_result.wheels[i].hub_velocity_rad_s;
        const double effective_current = body_state_pos_map.count(kSteerJointNames[i])
            ? body_state_pos_map.at(kSteerJointNames[i]) : last_steer_position_rad_[i];
        const double error = normalizeAngle(target_steer - effective_current);
        const double error_delta = error - last_steer_position_error_rad_[i];
        double steer_vel = p_.steer_vel_ctrl_kp * error + p_.steer_vel_ctrl_kd * error_delta;
        const double target_delta = has_steer_target_history_
            ? normalizeAngle(target_steer - last_steer_position_rad_[i]) : 0.0;
        if (std::abs(target_delta) <= p_.steer_static_hold_target_delta_threshold &&
            std::abs(error) <= p_.steer_static_hold_error_deadband) {
            steer_vel = 0.0;
        }
        steer_vel = std::clamp(
            steer_vel, -p_.steer_max_velocity_rad_s, p_.steer_max_velocity_rad_s);
        last_steer_position_error_rad_[i] = error;

        body_cmd.position[steer_it->second] = target_steer;
        body_cmd.velocity[steer_it->second] = steer_vel;
        body_cmd.position[hub_it->second] = 0.0;
        body_cmd.velocity[hub_it->second] = target_hub_vel;
        last_steer_position_rad_[i] = target_steer;
    }
    has_steer_target_history_ = true;
}

void WbCommandPublisher::fillChassis(
    sensor_msgs::msg::JointState& body_cmd,
    geometry_msgs::msg::Twist& cmd_vel,
    const geometry_msgs::msg::Twist& velocity,
    bool has_base, bool base_direct,
    const FeedbackSnapshot& fb) {
    if (direct_cmd_vel_reset_requested_.exchange(false, std::memory_order_acq_rel))
        direct_cmd_vel_smoother_.reset();
    geometry_msgs::msg::Twist base_velocity;
    if (has_base) {
        // The jerk executor keeps virtual base q/v/a in the global odom frame.
        // Legacy relative-frame conversion remains in applyLimitAndFill().
        base_velocity = base_direct ? velocity : transformPlanarVelocityToBaseLink(velocity, fb.base_yaw);
    }
    DirectCmdVelSmoother::applyDeadband(
        base_velocity, p_.cmd_vel_linear_deadband, p_.cmd_vel_angular_deadband);
    // Arm-only WB explicitly emits stationary chassis commands as legacy WB did.
    fillBodyCmdChassisFromVW(base_velocity, body_cmd, fb);
    cmd_vel = base_velocity;
}

void WbCommandPublisher::applyLimitAndFill(
    sensor_msgs::msg::JointState& body_cmd,
    geometry_msgs::msg::Twist& cmd_vel,
    const WbControlPlan& plan,
    int idx,
    const FeedbackSnapshot& fb,
    bool drop_chassis) {
    if (direct_cmd_vel_reset_requested_.exchange(false, std::memory_order_acq_rel)) {
        direct_cmd_vel_smoother_.reset();
    }
    const int nx = static_cast<int>(plan.x_seq.rows());
    const int nu = static_cast<int>(plan.u_seq.rows());
    const int N = plan.num_steps;
    if (nx == 0 || nu == 0 || N == 0) {
        RCLCPP_ERROR_THROTTLE(logger_, *clock_, 1000,
            "[wb publish] empty plan: nx=%d nu=%d N=%d", nx, nu, N);
        return;
    }
    if (plan.x_seq.cols() != plan.u_seq.cols() || plan.x_seq.cols() != N) {
        RCLCPP_ERROR(logger_,
            "[wb publish] x_seq/u_seq dimension mismatch: x_seq=%dx%d u_seq=%dx%d N=%d",
            nx, static_cast<int>(plan.x_seq.cols()), nu,
            static_cast<int>(plan.u_seq.cols()), N);
        return;
    }
    if (nx != nu) {
        RCLCPP_ERROR(logger_, "[wb publish] x_seq rows (%d) != u_seq rows (%d)", nx, nu);
        return;
    }

    if (idx < 0) idx = 0;
    if (idx > N - 1) idx = N - 1;
    const Eigen::VectorXd x_exec = plan.x_seq.col(idx);
    const Eigen::VectorXd u_exec = plan.u_seq.col(idx);
    const int lookahead_steps = p_.wb_gripper_lookahead_steps;
    const int lookahead_idx = std::min(N - 1, idx + lookahead_steps);
    const Eigen::VectorXd x_lookahead = plan.x_seq.col(lookahead_idx);
    const Eigen::VectorXd u_lookahead = plan.u_seq.col(lookahead_idx);
    if (lookahead_idx == N - 1 && idx + lookahead_steps >= N) {
        RCLCPP_WARN_THROTTLE(logger_, *clock_, 5000,
            "[wb publish] Gripper lookahead hit plan end (idx=%d, lookahead=%d, N=%d), using last step",
            idx, lookahead_steps, N);
    }

    sensor_msgs::msg::JointState body_target;
    body_target.name = plan.active_joints;
    body_target.position.resize(plan.active_joints.size(), 0.0);
    body_target.velocity.resize(plan.active_joints.size(), 0.0);
    geometry_msgs::msg::Twist world_base_cmd_vel;
    bool has_base = false;
    for (int i = 0; i < static_cast<int>(plan.qp_joint_order.size()) && i < nu; ++i) {
        const auto& jn = plan.qp_joint_order[i];
        if (jn == "base_x_joint") {
            world_base_cmd_vel.linear.x = u_exec[i];
            has_base = true;
        } else if (jn == "base_y_joint") {
            world_base_cmd_vel.linear.y = u_exec[i];
            has_base = true;
        } else if (jn == "base_yaw_joint") {
            world_base_cmd_vel.angular.z = u_exec[i];
            has_base = true;
        } else {
            const auto it = std::find(body_target.name.begin(), body_target.name.end(), jn);
            if (it == body_target.name.end()) continue;
            const size_t k = static_cast<size_t>(std::distance(body_target.name.begin(), it));
            const bool is_gripper =
                std::find(kGripperJointNames.begin(), kGripperJointNames.end(), jn) !=
                kGripperJointNames.end();
            if (k < body_target.position.size() && i < nx) {
                body_target.position[k] = is_gripper ? x_lookahead[i] : x_exec[i];
            }
            if (k < body_target.velocity.size()) {
                body_target.velocity[k] = is_gripper ? u_lookahead[i] : u_exec[i];
            }
        }
    }

    if (!buildBodyCmdFromPoint(body_target, body_cmd, fb)) {
        RCLCPP_ERROR_THROTTLE(logger_, *clock_, 1000,
            "[wb publish] buildBodyCmdFromPoint failed, body_cmd may be incomplete.");
    }

    if (drop_chassis) {
        direct_cmd_vel_smoother_.reset();
        auto erase_joint_from_cmd = [&](const std::string& joint_name) {
            const auto it = std::find(body_cmd.name.begin(), body_cmd.name.end(), joint_name);
            if (it == body_cmd.name.end()) return;
            const size_t k = static_cast<size_t>(std::distance(body_cmd.name.begin(), it));
            body_cmd.name.erase(body_cmd.name.begin() + static_cast<long>(k));
            if (k < body_cmd.position.size()) {
                body_cmd.position.erase(body_cmd.position.begin() + static_cast<long>(k));
            }
            if (k < body_cmd.velocity.size()) {
                body_cmd.velocity.erase(body_cmd.velocity.begin() + static_cast<long>(k));
            }
            if (k < body_cmd.effort.size()) {
                body_cmd.effort.erase(body_cmd.effort.begin() + static_cast<long>(k));
            }
        };
        for (const auto& name : kSteerJointNames) erase_joint_from_cmd(name);
        for (const auto& name : kHubJointNames) erase_joint_from_cmd(name);
        cmd_vel = geometry_msgs::msg::Twist();
    } else if (has_base) {
        direct_cmd_vel_smoother_.reset();
        const double control_frame_yaw = relative_frame_
            ? relative_frame_->baseYawInControlFrame(fb.base_yaw) : fb.base_yaw;
        auto base_cmd_vel = transformPlanarVelocityToBaseLink(
            world_base_cmd_vel, control_frame_yaw);
        if (std::abs(base_cmd_vel.linear.x) < p_.cmd_vel_linear_deadband) {
            base_cmd_vel.linear.x = 0.0;
        }
        if (std::abs(base_cmd_vel.linear.y) < p_.cmd_vel_linear_deadband) {
            base_cmd_vel.linear.y = 0.0;
        }
        if (std::abs(base_cmd_vel.angular.z) < p_.cmd_vel_angular_deadband) {
            base_cmd_vel.angular.z = 0.0;
        }
        fillBodyCmdChassisFromVW(base_cmd_vel, body_cmd, fb);
        cmd_vel = base_cmd_vel;
    } else {
        geometry_msgs::msg::Twist base_cmd_vel;
        if (plan.rm_ctrl_cmd_vel) {
            base_cmd_vel = *plan.rm_ctrl_cmd_vel;
            RCLCPP_INFO_THROTTLE(logger_, *clock_, 1000,
                "[wb publish] using rm_ctrl_cmd_vel for chassis: vx=%.6f vy=%.6f wz=%.6f",
                base_cmd_vel.linear.x, base_cmd_vel.linear.y, base_cmd_vel.angular.z);
            base_cmd_vel = direct_cmd_vel_smoother_.update(
                base_cmd_vel, clock_->now().seconds());
        } else {
            direct_cmd_vel_smoother_.reset();
        }
        DirectCmdVelSmoother::applyDeadband(
            base_cmd_vel, p_.cmd_vel_linear_deadband,
            p_.cmd_vel_angular_deadband);
        fillBodyCmdChassisFromVW(base_cmd_vel, body_cmd, fb);
        cmd_vel = base_cmd_vel;
    }
}
