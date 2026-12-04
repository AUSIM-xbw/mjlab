#include "mpc.h"
#include "force_control/config.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <unordered_set>
#include <urdf/model.h>

namespace {

std::string legacyUrdfJointAlias(const std::string& joint_name) {
    if (joint_name == "Head1_Joint") return "Head01_Joint";
    if (joint_name == "Head2_Joint") return "Head02_Joint";
    return {};
}

}  // namespace

DdrParams MpcController::loadDdrParams() {
    DdrParams d;
    this->get_parameter("du_threshold", d.du_th);
    this->get_parameter("dt", d.dt);
    this->get_parameter("max_iter", d.max_iter);
    this->get_parameter("predict_steps", d.T);
    this->get_parameter("max_omega_mpc", d.max_omega);
    this->get_parameter("max_domega_mpc", d.max_domega);
    this->get_parameter("max_vel_mpc", d.max_speed);
    this->get_parameter("min_vel_mpc", d.min_speed);
    this->get_parameter("max_acc_mpc", d.max_accel);
    this->get_parameter("delay_num", d.delay_num);
    { double osqp_solve_rate_limit = 0.0; this->get_parameter("osqp_solve_rate_limit", osqp_solve_rate_limit); if (osqp_solve_rate_limit > 0.0) solve_rate_hz_ = osqp_solve_rate_limit; }
    { double publish_rate = 0.0; this->get_parameter("publish_rate", publish_rate); if (publish_rate > 0.0) publish_rate_hz_ = publish_rate; }
    { double r = 0.0; this->get_parameter("chassis_goal_deadzone_radius_xy", r); if (r >= 0.0) chassis_goal_deadzone_radius_xy_ = r; }
    { double yaw_deg = -1.0; this->get_parameter("chassis_goal_deadzone_yaw_deg", yaw_deg); if (yaw_deg >= 0.0) chassis_goal_deadzone_yaw_rad_ = yaw_deg * M_PI / 180.0; }
    { double d = -1.0; this->get_parameter("upper_body_velocity_deadzone", d); if (d >= 0.0) upper_body_velocity_deadzone_ = d; }
    { double d = -1.0; this->get_parameter("last_body_point_trust_delay_sec", d); if (d >= 0.0) last_body_point_trust_delay_sec_ = d; }
    const auto chassis = loadChassisParameterSnapshot(*this);
    chassis_dz_ik_.length = chassis.length; chassis_dz_ik_.width = chassis.width;
    chassis_dz_ik_.wheel_radius = chassis.wheel_radius;
    chassis_dz_ik_.vx_limit = chassis.vx_limit; chassis_dz_ik_.vy_limit = chassis.vy_limit;
    chassis_dz_ik_.omega_z_limit = chassis.omega_z_limit;
    chassis_dz_ik_.omega_z_dir_sign = chassis.omega_z_direction_sign;
    chassis_dz_ik_.hub_signs = chassis.hub_velocity_direction_signs;
    chassis_dz_ik_.steer_kp = chassis.steer_vel_ctrl_kp; chassis_dz_ik_.steer_kd = chassis.steer_vel_ctrl_kd;
    chassis_dz_ik_.steer_max_vel = chassis.steer_max_velocity_rad_s;
    chassis_dz_ik_.steer_static_hold_error_deadband = chassis.steer_static_hold_error_deadband;
    chassis_dz_ik_.steer_static_hold_target_delta_threshold = chassis.steer_static_hold_target_delta_threshold;
    chassis_dz_ik_.steer_limits = chassis.steer_limits;
    this->get_parameter("pure_rotation_steer_lock_enabled",
                        chassis_dz_ik_.pure_rotation_steer_lock_enabled);
    chassis_dz_ik_.pure_rotation_steer_policy.setEnabled(
        chassis_dz_ik_.pure_rotation_steer_lock_enabled);

    // Initialize FourWISKinematics solver for chassis deadzone IK
    mpc_controller::FourWISParams kinematics_params;
    kinematics_params.chassis_length = chassis_dz_ik_.length;
    kinematics_params.chassis_width = chassis_dz_ik_.width;
    kinematics_params.wheel_radius = chassis_dz_ik_.wheel_radius;
    kinematics_params.steer_limits = chassis_dz_ik_.steer_limits;
    kinematics_params.hub_velocity_direction_signs = chassis_dz_ik_.hub_signs;
    chassis_dz_ik_.kinematics.reset(new mpc_controller::FourWISKinematics(kinematics_params));

    this->get_parameter("max_mpc_time", d.max_mpc_time);
    this->get_parameter("matrix_q", d.Q);
    this->get_parameter("matrix_r", d.R);
    this->get_parameter("matrix_rd", d.Rd);
    this->get_parameter("state_seq_res", d.state_seq_res);
    this->get_parameter("Integral_appr_resInt", d.integral_appr_resInt);
    d.max_comega = d.max_domega * d.dt;
    d.max_cv = d.max_accel * d.dt;

    this->get_parameter("chassis_length", d.chassis_length);
    this->get_parameter("chassis_width", d.chassis_width);
    this->get_parameter("wheel_radius", d.wheel_radius);
    this->get_parameter("vx_limit", d.vx_limit);
    this->get_parameter("vy_limit", d.vy_limit);
    this->get_parameter("omega_z_limit", d.omega_z_limit);
    {
        int sign = 1;
        this->get_parameter("omega_z_direction_sign", sign);
        d.omega_z_direction_sign = static_cast<double>(sign);
    }
    {
        std::vector<int64_t> signs;
        this->get_parameter("hub_velocity_direction_signs", signs);
        for (size_t i = 0; i < 4 && i < signs.size(); ++i) {
            d.hub_velocity_direction_signs[i] = static_cast<int>(signs[i]);
        }
    }
    this->get_parameter("steer_vel_ctrl_kp", d.steer_vel_ctrl_kp);
    this->get_parameter("steer_vel_ctrl_kd", d.steer_vel_ctrl_kd);
    this->get_parameter("steer_max_velocity_rad_s", d.steer_max_velocity_rad_s);
    this->get_parameter("steer_static_hold_error_deadband", d.steer_static_hold_error_deadband);
    this->get_parameter("steer_static_hold_target_delta_threshold", d.steer_static_hold_target_delta_threshold);
    this->get_parameter("pure_rotation_steer_lock_enabled",
                        d.pure_rotation_steer_lock_enabled);
    this->get_parameter("steer_joint_limits.LFSteer_Joint.min", d.steer_limits[0].first);
    this->get_parameter("steer_joint_limits.LFSteer_Joint.max", d.steer_limits[0].second);
    this->get_parameter("steer_joint_limits.RFSteer_Joint.min", d.steer_limits[1].first);
    this->get_parameter("steer_joint_limits.RFSteer_Joint.max", d.steer_limits[1].second);
    this->get_parameter("steer_joint_limits.RRSteer_Joint.min", d.steer_limits[2].first);
    this->get_parameter("steer_joint_limits.RRSteer_Joint.max", d.steer_limits[2].second);
    this->get_parameter("steer_joint_limits.LRSteer_Joint.min", d.steer_limits[3].first);
    this->get_parameter("steer_joint_limits.LRSteer_Joint.max", d.steer_limits[3].second);
    return d;
}

WbParams MpcController::loadWbParams() {
    WbParams w;
    double dt = -1.0, du_th = -1.0, max_mpc_time = 10.0;
    int max_iter = -1;
    this->get_parameter("dt", dt);
    this->get_parameter("du_threshold", du_th);
    this->get_parameter("max_iter", max_iter);
    this->get_parameter("max_mpc_time", max_mpc_time);
    this->get_parameter("delay_num", w.delay_num);
    this->get_parameter("whole_body_mpc.wb_max_accel_x", w.max_accel_x);
    this->get_parameter("whole_body_mpc.wb_max_accel_y", w.max_accel_y);
    this->get_parameter("whole_body_mpc.wb_max_domega", w.max_domega);
    this->get_parameter("whole_body_mpc.wb_vx_limit", w.vx_limit);
    this->get_parameter("whole_body_mpc.wb_vy_limit", w.vy_limit);
    this->get_parameter("whole_body_mpc.wb_omega_z_limit", w.omega_z_limit);
    this->get_parameter("whole_body_mpc.direct_cmd_vel_smoothing.enabled",
                        w.direct_cmd_vel_smoothing.enabled);
    this->get_parameter("whole_body_mpc.direct_cmd_vel_smoothing.tau_sec",
                        w.direct_cmd_vel_smoothing.tau_sec);
    this->get_parameter("whole_body_mpc.direct_cmd_vel_smoothing.dt_cap_sec",
                        w.direct_cmd_vel_smoothing.dt_cap_sec);
    this->get_parameter("whole_body_mpc.direct_cmd_vel_smoothing.max_accel_x",
                        w.direct_cmd_vel_smoothing.max_accel_x);
    this->get_parameter("whole_body_mpc.direct_cmd_vel_smoothing.max_accel_y",
                        w.direct_cmd_vel_smoothing.max_accel_y);
    this->get_parameter("whole_body_mpc.direct_cmd_vel_smoothing.max_domega",
                        w.direct_cmd_vel_smoothing.max_domega);
    auto& smoothing = w.direct_cmd_vel_smoothing;
    smoothing.tau_sec = std::max(0.0, smoothing.tau_sec);
    smoothing.dt_cap_sec = std::max(0.0, smoothing.dt_cap_sec);
    smoothing.max_accel_x = std::max(0.0, smoothing.max_accel_x);
    smoothing.max_accel_y = std::max(0.0, smoothing.max_accel_y);
    smoothing.max_domega = std::max(0.0, smoothing.max_domega);
    this->get_parameter("whole_body_mpc.cmd_vel_linear_deadband", w.cmd_vel_linear_deadband);
    this->get_parameter("whole_body_mpc.cmd_vel_angular_deadband", w.cmd_vel_angular_deadband);
    this->get_parameter("whole_body_mpc.relative_mode.enabled", w.relative_mode_enabled);
    if (w.cmd_vel_linear_deadband < 0.0) w.cmd_vel_linear_deadband = 0.0;
    if (w.cmd_vel_angular_deadband < 0.0) w.cmd_vel_angular_deadband = 0.0;

    this->get_parameter("whole_body_mpc.wb_dt", w.wb_dt);
    if (w.wb_dt <= 0.0) {
        w.wb_dt = dt;
    }
    this->get_parameter("whole_body_mpc.jerk_mpc.use_trajectory_time_intervals", w.jerk_use_trajectory_time_intervals);
    this->get_parameter("whole_body_mpc.jerk_mpc.default_point_dt_sec", w.jerk_default_point_dt_sec);
    this->get_parameter("whole_body_mpc.jerk_mpc.min_point_dt_sec", w.jerk_min_point_dt_sec);
    this->get_parameter("whole_body_mpc.jerk_mpc.max_point_dt_sec", w.jerk_max_point_dt_sec);
    this->get_parameter("whole_body_mpc.wb_predict_steps", w.wb_T);
    bool wb_steps_ok = true;
    if (w.wb_T <= 0) {
        RCLCPP_ERROR(this->get_logger(),
            "[whole-body mpc] invalid wb predict steps: wb_predict_steps=%d. "
            "Must be > 0. Whole-body chain disabled.", w.wb_T);
        wb_steps_ok = false;
        w.wb_T = 1;
    }
    this->get_parameter("whole_body_mpc.wb_max_mpc_time", w.wb_max_mpc_time);
    this->get_parameter("whole_body_mpc.wb_max_iter", w.wb_max_iter);
    this->get_parameter("whole_body_mpc.wb_du_threshold", w.wb_du_threshold);
    if (w.wb_max_mpc_time < 0.0) w.wb_max_mpc_time = max_mpc_time;
    if (w.wb_max_iter < 0) w.wb_max_iter = max_iter;
    if (w.wb_du_threshold < 0.0) w.wb_du_threshold = du_th;

    this->get_parameter("whole_body_mpc.wb_finish_sign_time_offset", w.wb_finish_sign_time_offset);
    this->get_parameter("whole_body_mpc.wb_state_transition_time_offset", w.wb_state_transition_time_offset);
    this->get_parameter("whole_body_mpc.wb_deadzone_scale_switch_time_offset", w.wb_deadzone_scale_switch_time_offset);

    this->get_parameter("body_velocity_feedback_kp", w.body_velocity_feedback_kp);
    this->get_parameter("body_velocity_feedback_kd", w.body_velocity_feedback_kd);
    this->get_parameter("whole_body_mpc.gripper_lookahead_steps", w.wb_gripper_lookahead_steps);

    bool immediate_control_enabled = false;
    int trajectory_lookahead_points = 0;
    int wb_plan_extra_lookahead_steps = 0;
    this->get_parameter("whole_body_mpc.immediate_control.enabled", immediate_control_enabled);
    this->get_parameter("whole_body_mpc.immediate_control.trajectory_lookahead_points", trajectory_lookahead_points);
    this->get_parameter("whole_body_mpc.immediate_control.wb_plan_extra_lookahead_steps", wb_plan_extra_lookahead_steps);
    w.wb_immediate_control_enabled = immediate_control_enabled;
    if (w.wb_immediate_control_enabled) {
        w.wb_traj_lookahead_points = std::max(0, trajectory_lookahead_points);
        w.wb_plan_extra_lookahead_steps = std::max(0, wb_plan_extra_lookahead_steps);
    }

    // Validate gripper lookahead parameter
    if (w.wb_gripper_lookahead_steps < 0) {
        RCLCPP_WARN(this->get_logger(),
            "[wb params] gripper_lookahead_steps=%d is negative, clamping to 0",
            w.wb_gripper_lookahead_steps);
        w.wb_gripper_lookahead_steps = 0;
    }
    if (w.wb_gripper_lookahead_steps > w.wb_T) {
        RCLCPP_WARN(this->get_logger(),
            "[wb params] gripper_lookahead_steps=%d exceeds wb_T=%d, clamping to wb_T",
            w.wb_gripper_lookahead_steps, w.wb_T);
        w.wb_gripper_lookahead_steps = w.wb_T;
    }

    this->get_parameter("whole_body_mpc.chassis.matrix_q", w.wb_chassis_matrix_q);
    this->get_parameter("whole_body_mpc.chassis.matrix_r", w.wb_chassis_matrix_r);
    this->get_parameter("whole_body_mpc.chassis.matrix_rd", w.wb_chassis_matrix_rd);
    this->get_parameter("whole_body_mpc.arm.matrix_q", w.wb_arm_matrix_q);
    this->get_parameter("whole_body_mpc.arm.matrix_q_terminal", w.wb_arm_matrix_q_terminal);
    this->get_parameter("whole_body_mpc.arm.matrix_r", w.wb_arm_matrix_r);
    this->get_parameter("whole_body_mpc.arm.matrix_rd", w.wb_arm_matrix_rd);
    // Gripper independent weights (two-stage mode)
    this->get_parameter("whole_body_mpc.gripper.matrix_q", w.wb_gripper_matrix_q);
    this->get_parameter("whole_body_mpc.gripper.matrix_r", w.wb_gripper_matrix_r);
    this->get_parameter("whole_body_mpc.gripper.matrix_rd", w.wb_gripper_matrix_rd);
    this->get_parameter("whole_body_mpc.gripper.matrix_q_terminal", w.wb_gripper_matrix_q_terminal);

    // Gripper staged weights (three-stage mode, optional)
    w.wb_gripper_enable_staged = true;  // Default: enable three-stage mode
    if (this->has_parameter("whole_body_mpc.gripper.enable_staged_weights")) {
        this->get_parameter("whole_body_mpc.gripper.enable_staged_weights",
                            w.wb_gripper_enable_staged);
    }

    if (w.wb_gripper_enable_staged) {
        // Load stage boundaries with default [10, 20]
        if (this->has_parameter("whole_body_mpc.gripper.stage_boundaries")) {
            std::vector<int64_t> boundaries_int64;
            this->get_parameter("whole_body_mpc.gripper.stage_boundaries", boundaries_int64);
            w.wb_gripper_stage_boundaries.clear();
            for (auto b : boundaries_int64) {
                w.wb_gripper_stage_boundaries.push_back(static_cast<int>(b));
            }
        } else {
            w.wb_gripper_stage_boundaries = {10, 20};
            RCLCPP_INFO(this->get_logger(),
                "[wb params] gripper stage_boundaries not set, using default [10, 20]");
        }

        // Validate stage boundaries
        if (w.wb_gripper_stage_boundaries.size() != 2 ||
            w.wb_gripper_stage_boundaries[0] <= 0 ||
            w.wb_gripper_stage_boundaries[1] >= w.wb_T ||
            w.wb_gripper_stage_boundaries[0] >= w.wb_gripper_stage_boundaries[1]) {
            RCLCPP_ERROR(this->get_logger(),
                "[wb params] invalid stage_boundaries (size=%zu, values=[%d, %d], wb_T=%d), "
                "falling back to default [10, 20]",
                w.wb_gripper_stage_boundaries.size(),
                w.wb_gripper_stage_boundaries.size() >= 1 ? w.wb_gripper_stage_boundaries[0] : -1,
                w.wb_gripper_stage_boundaries.size() >= 2 ? w.wb_gripper_stage_boundaries[1] : -1,
                w.wb_T);
            w.wb_gripper_stage_boundaries = {10, 20};
        }

        // Load three-stage weights with defaults [1000000.0]
        auto load_stage_q = [&](const char* param_name, std::vector<double>& target) {
            if (this->has_parameter(param_name)) {
                this->get_parameter(param_name, target);
            } else {
                target = {1000000.0};
                RCLCPP_INFO(this->get_logger(),
                    "[wb params] %s not set, using default [1000000.0]", param_name);
            }
        };

        load_stage_q("whole_body_mpc.gripper.matrix_q_stage_0", w.wb_gripper_matrix_q_stage_0);
        load_stage_q("whole_body_mpc.gripper.matrix_q_stage_1", w.wb_gripper_matrix_q_stage_1);
        load_stage_q("whole_body_mpc.gripper.matrix_q_stage_2", w.wb_gripper_matrix_q_stage_2);

        RCLCPP_INFO(this->get_logger(),
            "[wb params] gripper staged weights enabled: boundaries=[%d, %d], "
            "q=[%.0f, %.0f, %.0f]",
            w.wb_gripper_stage_boundaries[0], w.wb_gripper_stage_boundaries[1],
            w.wb_gripper_matrix_q_stage_0[0], w.wb_gripper_matrix_q_stage_1[0],
            w.wb_gripper_matrix_q_stage_2[0]);
    }

    // Chassis IK params (WB-owned copy)
    this->get_parameter("chassis_length", w.chassis_length);
    this->get_parameter("chassis_width", w.chassis_width);
    this->get_parameter("wheel_radius", w.wheel_radius);
    {
        int sign = 1;
        this->get_parameter("omega_z_direction_sign", sign);
        w.omega_z_direction_sign = static_cast<double>(sign);
    }
    {
        std::vector<int64_t> signs;
        this->get_parameter("hub_velocity_direction_signs", signs);
        for (size_t i = 0; i < 4 && i < signs.size(); ++i) {
            w.hub_velocity_direction_signs[i] = static_cast<int>(signs[i]);
        }
    }
    this->get_parameter("steer_vel_ctrl_kp", w.steer_vel_ctrl_kp);
    this->get_parameter("steer_vel_ctrl_kd", w.steer_vel_ctrl_kd);
    this->get_parameter("steer_max_velocity_rad_s", w.steer_max_velocity_rad_s);
    this->get_parameter("steer_static_hold_error_deadband", w.steer_static_hold_error_deadband);
    this->get_parameter("steer_static_hold_target_delta_threshold", w.steer_static_hold_target_delta_threshold);
    this->get_parameter("steer_joint_limits.LFSteer_Joint.min", w.steer_limits[0].first);
    this->get_parameter("steer_joint_limits.LFSteer_Joint.max", w.steer_limits[0].second);
    this->get_parameter("steer_joint_limits.RFSteer_Joint.min", w.steer_limits[1].first);
    this->get_parameter("steer_joint_limits.RFSteer_Joint.max", w.steer_limits[1].second);
    this->get_parameter("steer_joint_limits.RRSteer_Joint.min", w.steer_limits[2].first);
    this->get_parameter("steer_joint_limits.RRSteer_Joint.max", w.steer_limits[2].second);
    this->get_parameter("steer_joint_limits.LRSteer_Joint.min", w.steer_limits[3].first);
    this->get_parameter("steer_joint_limits.LRSteer_Joint.max", w.steer_limits[3].second);

    // Joint limits (strict mode)
    w.wb_limits_ready = wb_steps_ok;
    w.body_joint_limit_map.reserve(kRequiredBodyJoints.size());
    for (const auto& joint_name : kRequiredBodyJoints) {
        JointLimitConfig cfg;
        this->get_parameter("whole_body_mpc.joint_limits." + joint_name + ".q_min", cfg.q_min);
        this->get_parameter("whole_body_mpc.joint_limits." + joint_name + ".q_max", cfg.q_max);
        this->get_parameter("whole_body_mpc.joint_limits." + joint_name + ".dq_max", cfg.dq_max);
        this->get_parameter("whole_body_mpc.joint_limits." + joint_name + ".ddq_max", cfg.ddq_max);
        if (!std::isfinite(cfg.q_min) || !std::isfinite(cfg.q_max) ||
            !std::isfinite(cfg.dq_max) || !std::isfinite(cfg.ddq_max)) {
            w.wb_limits_ready = false;
            RCLCPP_ERROR(this->get_logger(),
                "[whole-body mpc] strict limit mode: missing/invalid yaml key for joint '%s'. "
                "Require q_min/q_max/dq_max/ddq_max in whole_body_mpc.joint_limits.",
                joint_name.c_str());
            continue;
        }
        w.body_joint_limit_map[joint_name] = cfg;
    }

    this->get_parameter(
        "whole_body_mpc.trajectory_position_clamp.use_comm_proxy_limits",
        w.callback_use_comm_proxy_position_limits);
    w.callback_comm_proxy_position_limit_map.reserve(kRequiredBodyJoints.size());
    urdf::Model callback_limit_model;
    std::string callback_limit_urdf_path;
    this->get_parameter("urdf_path", callback_limit_urdf_path);
    callback_limit_urdf_path =
        force_control::resolveConfiguredPath(callback_limit_urdf_path);
    if (!callback_limit_model.initFile(callback_limit_urdf_path)) {
        throw std::runtime_error("cannot load controller URDF: " + callback_limit_urdf_path);
    }
    publish_joint_names_.clear();
    for (const auto& name : kBodyCmdPublishJointOrder) {
        const auto alias = legacyUrdfJointAlias(name);
        // Fixed gripper joints remain actuator channels; passive URDF-only joints are excluded.
        if (callback_limit_model.getJoint(name) ||
            (!alias.empty() && callback_limit_model.getJoint(alias))) {
            publish_joint_names_.insert(name);
        }
    }
    for (const auto& joint_name : kRequiredBodyJoints) {
        if (!w.callback_use_comm_proxy_position_limits) break;
        const auto mpc_limit_it = w.body_joint_limit_map.find(joint_name);
        if (mpc_limit_it == w.body_joint_limit_map.end()) continue;

        double delta_lower = std::numeric_limits<double>::quiet_NaN();
        double delta_upper = std::numeric_limits<double>::quiet_NaN();
        const std::string parameter_prefix =
            "whole_body_mpc.trajectory_position_clamp.delta." + joint_name;
        this->get_parameter(parameter_prefix + ".lower", delta_lower);
        this->get_parameter(parameter_prefix + ".upper", delta_upper);
        const bool has_lower = std::isfinite(delta_lower);
        const bool has_upper = std::isfinite(delta_upper);
        if (!has_lower && !has_upper) continue;
        if (!has_lower || !has_upper) {
            throw std::runtime_error(
                "comm_proxy delta requires both lower and upper for joint: " +
                joint_name);
        }

        auto urdf_joint = callback_limit_model.getJoint(joint_name);
        if (!urdf_joint) {
            const std::string alias = legacyUrdfJointAlias(joint_name);
            if (!alias.empty()) {
                urdf_joint = callback_limit_model.getJoint(alias);
                if (urdf_joint) {
                    RCLCPP_WARN(this->get_logger(),
                        "[WB callback] URDF joint '%s' not found; using legacy alias '%s'.",
                        joint_name.c_str(), alias.c_str());
                }
            }
        }
        if (!urdf_joint || !urdf_joint->limits ||
            (urdf_joint->type != urdf::Joint::REVOLUTE &&
             urdf_joint->type != urdf::Joint::PRISMATIC)) {
            throw std::runtime_error(
                "comm_proxy delta requires a bounded URDF joint: " + joint_name);
        }
        const auto configured_limit = applyPositionLimitDeltas(
            urdf_joint->limits->lower, urdf_joint->limits->upper,
            delta_lower, delta_upper);
        if (!configured_limit.has_value()) {
            throw std::runtime_error(
                "comm_proxy delta produces an invalid range for joint: " +
                joint_name);
        }
        const auto [configured_min, configured_max] = *configured_limit;

        const double mpc_min = mpc_limit_it->second.q_min;
        const double mpc_max = mpc_limit_it->second.q_max;

        const auto effective_limit = intersectPositionLimits(
            configured_min, configured_max, mpc_min, mpc_max);
        if (!effective_limit.has_value()) {
            throw std::runtime_error(
                "comm_proxy delta range has no overlap with MPC limit for joint '" +
                joint_name + "': comm_proxy=[" + std::to_string(configured_min) +
                ", " + std::to_string(configured_max) + "] MPC=[" +
                std::to_string(mpc_min) + ", " + std::to_string(mpc_max) + "]");
        }
        const auto [effective_min, effective_max] = *effective_limit;

        if (effective_min != configured_min || effective_max != configured_max) {
            RCLCPP_WARN(this->get_logger(),
                "[WB callback] comm_proxy position limit for '%s' was wider than "
                "the MPC limit and has been clamped: [%.6f, %.6f] -> [%.6f, %.6f].",
                joint_name.c_str(), configured_min, configured_max,
                effective_min, effective_max);
        }
        w.callback_comm_proxy_position_limit_map[joint_name] = {
            effective_min, effective_max};
        RCLCPP_INFO(this->get_logger(),
            "[WB callback] delta '%s': URDF=[%.6f, %.6f] "
            "delta=[%.6f, %.6f] comm_proxy=[%.6f, %.6f] effective=[%.6f, %.6f].",
            joint_name.c_str(), urdf_joint->limits->lower, urdf_joint->limits->upper,
            delta_lower, delta_upper, configured_min, configured_max,
            effective_min, effective_max);
    }
    RCLCPP_INFO(this->get_logger(),
        "[WB callback] comm_proxy trajectory position clamp is %s.",
        w.callback_use_comm_proxy_position_limits ? "enabled" : "disabled");
    return w;
}

ViservoParams MpcController::loadViservoParams() {
    ViservoParams p;
    p.upper_body_control_mode = force_mode_ ? UpperBodyControlMode::kForce : UpperBodyControlMode::kPd;
    this->get_parameter("viservo.body_velocity_feedback_kp", p.body_velocity_feedback_kp);
    this->get_parameter("viservo.body_velocity_feedback_kd", p.body_velocity_feedback_kd);
    this->get_parameter("viservo.chassis_cmd_timeout_sec", p.chassis_cmd_timeout_sec);
    this->get_parameter("viservo.direct_cmd_vel_smoothing.enabled",
                        p.direct_cmd_vel_smoothing.enabled);
    this->get_parameter("viservo.direct_cmd_vel_smoothing.tau_sec",
                        p.direct_cmd_vel_smoothing.tau_sec);
    this->get_parameter("viservo.direct_cmd_vel_smoothing.dt_cap_sec",
                        p.direct_cmd_vel_smoothing.dt_cap_sec);
    this->get_parameter("viservo.direct_cmd_vel_smoothing.max_accel_x",
                        p.direct_cmd_vel_smoothing.max_accel_x);
    this->get_parameter("viservo.direct_cmd_vel_smoothing.max_accel_y",
                        p.direct_cmd_vel_smoothing.max_accel_y);
    this->get_parameter("viservo.direct_cmd_vel_smoothing.max_domega",
                        p.direct_cmd_vel_smoothing.max_domega);
    auto& smoothing = p.direct_cmd_vel_smoothing;
    smoothing.tau_sec = std::max(0.0, smoothing.tau_sec);
    smoothing.dt_cap_sec = std::max(0.0, smoothing.dt_cap_sec);
    smoothing.max_accel_x = std::max(0.0, smoothing.max_accel_x);
    smoothing.max_accel_y = std::max(0.0, smoothing.max_accel_y);
    smoothing.max_domega = std::max(0.0, smoothing.max_domega);
    this->get_parameter("viservo.cmd_vel_linear_deadband", p.cmd_vel_linear_deadband);
    this->get_parameter("viservo.cmd_vel_angular_deadband", p.cmd_vel_angular_deadband);
    p.cmd_vel_linear_deadband = std::max(0.0, p.cmd_vel_linear_deadband);
    p.cmd_vel_angular_deadband = std::max(0.0, p.cmd_vel_angular_deadband);
    double wb_dt = -1.0, dt = -1.0;
    this->get_parameter("whole_body_mpc.wb_dt", wb_dt);
    this->get_parameter("dt", dt);
    p.wb_dt = (wb_dt > 0.0) ? wb_dt : ((dt > 0.0) ? dt : 0.01);

    this->get_parameter("chassis_length", p.chassis_length);
    this->get_parameter("chassis_width", p.chassis_width);
    this->get_parameter("wheel_radius", p.wheel_radius);
    this->get_parameter("vx_limit", p.vx_limit);
    this->get_parameter("vy_limit", p.vy_limit);
    this->get_parameter("omega_z_limit", p.omega_z_limit);
    this->get_parameter("omega_z_direction_sign", p.omega_z_direction_sign);
    {
        std::vector<int64_t> signs;
        this->get_parameter("hub_velocity_direction_signs", signs);
        for (size_t i = 0; i < 4 && i < signs.size(); ++i)
            p.hub_velocity_direction_signs[i] = static_cast<int>(signs[i]);
    }
    this->get_parameter("steer_vel_ctrl_kp", p.steer_vel_ctrl_kp);
    this->get_parameter("steer_vel_ctrl_kd", p.steer_vel_ctrl_kd);
    this->get_parameter("steer_max_velocity_rad_s", p.steer_max_velocity_rad_s);
    this->get_parameter("steer_static_hold_error_deadband", p.steer_static_hold_error_deadband);
    this->get_parameter("steer_static_hold_target_delta_threshold", p.steer_static_hold_target_delta_threshold);
    this->get_parameter("steer_joint_limits.LFSteer_Joint.min", p.steer_limits[0].first);
    this->get_parameter("steer_joint_limits.LFSteer_Joint.max", p.steer_limits[0].second);
    this->get_parameter("steer_joint_limits.RFSteer_Joint.min", p.steer_limits[1].first);
    this->get_parameter("steer_joint_limits.RFSteer_Joint.max", p.steer_limits[1].second);
    this->get_parameter("steer_joint_limits.RRSteer_Joint.min", p.steer_limits[2].first);
    this->get_parameter("steer_joint_limits.RRSteer_Joint.max", p.steer_limits[2].second);
    this->get_parameter("steer_joint_limits.LRSteer_Joint.min", p.steer_limits[3].first);
    this->get_parameter("steer_joint_limits.LRSteer_Joint.max", p.steer_limits[3].second);

    for (const auto& joint_name : kRequiredBodyJoints) {
        JointLimitConfig cfg;
        this->get_parameter("whole_body_mpc.joint_limits." + joint_name + ".q_min", cfg.q_min);
        this->get_parameter("whole_body_mpc.joint_limits." + joint_name + ".q_max", cfg.q_max);
        this->get_parameter("whole_body_mpc.joint_limits." + joint_name + ".dq_max", cfg.dq_max);
        this->get_parameter("whole_body_mpc.joint_limits." + joint_name + ".ddq_max", cfg.ddq_max);
        if (std::isfinite(cfg.q_min) && std::isfinite(cfg.q_max) &&
            std::isfinite(cfg.dq_max) && std::isfinite(cfg.ddq_max)) {
            p.body_joint_limit_map[joint_name] = cfg;
        }
    }
    return p;
}
