#include "mpc.h"
#include <rcl_interfaces/msg/parameter_descriptor.hpp>
#include <cmath>
#include <limits>
#include <memory>

void MpcController::applyTopicParameters(const ControllerTopicParams& p) {
    emergency_stop_topic_ = p.emergency_stop;
    controller_stop_request_topic_ = p.controller_stop_request;
    ddr_traj_topic_ = p.ddr_traj;
    wb_traj_topic_ = p.wb_traj;
    wb_ik_override_topic_ = p.wb_ik_override;
    body_state_topic_ = p.body_state;
    gripper_ctrl_topic_ = p.gripper_ctrl;
    odom_topic_ = p.odom;
    fsm_state_topic_ = p.fsm_state;
    sequence_topic_ = p.sequence;
    cmd_vel_stamped_topic_ = p.cmd_vel_stamped;
    body_cmd_topic_ = p.body_cmd;
    ref_path_topic_ = p.ref_path;
    whole_body_base_path_topic_ = p.whole_body_base_path;
    cmd_path_topic_ = p.cmd_path;
    ref_velocity_topic_ = p.ref_velocity;
    real_velocity_topic_ = p.real_velocity;
    mpc_finish_sign_topic_ = p.mpc_finish_sign;
    cmd_vel_topic_ = p.cmd_vel;
    manual_ik_topic_ = p.manual_ik;
    auto_ik_topic_ = p.auto_ik;
    model_ik_topic_ = p.model_ik;
    manual_cmd_vel_topic_ = p.manual_cmd_vel;
    model_cmd_vel_topic_ = p.model_cmd_vel;
    model_chassis_cmd_vel_topic_ = p.model_chassis_cmd_vel;
    auto_cmd_vel_topic_ = p.auto_cmd_vel;
}

void MpcController::loadGripperCommandParams() {
    const auto p = ControllerParameterLoader(*this).loadGripper();
    gripper_joint_commands_ = p.joint_commands;
    const auto& profile = p.profile;
    if (profile != "mapping_only") {
        if (profile != "legacy") {
            RCLCPP_WARN(this->get_logger(),
                        "[gripper command] unknown profile='%s'; falling back to legacy",
                        profile.c_str());
        }
        gripper_profile_ = GripperProfile::kLegacy;
        gripper_mapping_enabled_ = p.mapping_enabled;
        gripper_input_min_ = p.input_min;
        gripper_input_max_ = p.input_max;
        gripper_output_min_ = p.output_min;
        gripper_output_max_ = p.output_max;
        gripper_command_default_velocity_ = p.command_velocity;
        gripper_command_default_effort_ = p.command_effort;
        gripper_command_velocity_.store(gripper_command_default_velocity_, std::memory_order_relaxed);
        gripper_command_effort_.store(gripper_command_default_effort_, std::memory_order_relaxed);

        if (gripper_mapping_enabled_) {
            const double input_span = gripper_input_max_ - gripper_input_min_;
            if (!std::isfinite(input_span) || std::abs(input_span) < 1e-9 ||
                !std::isfinite(gripper_output_min_) || !std::isfinite(gripper_output_max_)) {
                RCLCPP_ERROR(this->get_logger(),
                    "[gripper mapping] invalid range: input=[%.6f, %.6f], output=[%.6f, %.6f]. Mapping disabled.",
                    gripper_input_min_, gripper_input_max_, gripper_output_min_, gripper_output_max_);
                gripper_mapping_enabled_ = false;
            } else {
                RCLCPP_INFO(this->get_logger(),
                    "[gripper mapping] enabled: input=[%.6f, %.6f] -> output=[%.6f, %.6f]",
                    gripper_input_min_, gripper_input_max_, gripper_output_min_, gripper_output_max_);
            }
        }
        RCLCPP_INFO(this->get_logger(), "[gripper command] profile=legacy velocity=%.6f effort=%.6f",
                    gripper_command_default_velocity_, gripper_command_default_effort_);
        return;
    }
    gripper_profile_ = GripperProfile::kMappingOnly;

    gripper_command_max_velocity_ = p.command_max_velocity;
    if (!std::isfinite(gripper_command_max_velocity_) || gripper_command_max_velocity_ <= 0.0) {
        RCLCPP_WARN(
            this->get_logger(),
            "[gripper command] invalid max_velocity=%.6f, falling back to 3*pi opening/s",
            gripper_command_max_velocity_);
        gripper_command_max_velocity_ = 9.42477796076938;
    }

    gripper_position_output_min_ = p.position_output_min;
    gripper_position_output_max_ = p.position_output_max;
    if (!std::isfinite(gripper_position_output_min_) ||
        !std::isfinite(gripper_position_output_max_) ||
        gripper_position_output_min_ < 0.0 ||
        gripper_position_output_min_ >= gripper_position_output_max_ ||
        gripper_position_output_max_ > 1.0) {
        RCLCPP_WARN(this->get_logger(),
                    "[gripper command] invalid position mapping [%.6f, %.6f]; using [0.05, 0.95]",
                    gripper_position_output_min_, gripper_position_output_max_);
        gripper_position_output_min_ = 0.05;
        gripper_position_output_max_ = 0.95;
    }

    RCLCPP_INFO(
        this->get_logger(),
        "[gripper command] profile=mapping_only mapping=[%.4f, %.4f] max_velocity=%.6f opening/s effort=0",
        gripper_position_output_min_,
        gripper_position_output_max_,
        gripper_command_max_velocity_);
}

void MpcController::declareParameters() {
    rcl_interfaces::msg::ParameterDescriptor force_mode_descriptor;
    force_mode_descriptor.read_only = true;
    force_mode_descriptor.description = "Startup selection for teleop force, WB jerk MPC and torque feedforward";
    this->declare_parameter("force_mode", false, force_mode_descriptor);
    rcl_interfaces::msg::ParameterDescriptor distillation_descriptor;
    distillation_descriptor.read_only = true;
    distillation_descriptor.description = "Upper-body acceleration interface: off, teacher or policy";
    this->declare_parameter<std::string>("distillation.mode", "off", distillation_descriptor);
    rcl_interfaces::msg::ParameterDescriptor shared_parallelism_descriptor;
    shared_parallelism_descriptor.read_only = true;
    shared_parallelism_descriptor.description = "Startup joint MPC parallelism including the publish thread";
    this->declare_parameter("shared_trajectory.parallelism", int64_t{1}, shared_parallelism_descriptor);
    rcl_interfaces::msg::ParameterDescriptor forcectrl_descriptor;
    forcectrl_descriptor.read_only = true;
    forcectrl_descriptor.description = "When false, bypass forcectrl and publish zero effort for every joint";
    this->declare_parameter("forcectrl_processor.enabled", true, forcectrl_descriptor);
    rcl_interfaces::msg::ParameterDescriptor waist_velocity_descriptor;
    waist_velocity_descriptor.read_only = true;
    waist_velocity_descriptor.description = "Divide body_state Waist2/3 feedback velocities by 101 at controller ingress";
    this->declare_parameter("waist_velocity_reduction_enabled", false, waist_velocity_descriptor);
    rcl_interfaces::msg::ParameterDescriptor wb_time_descriptor;
    wb_time_descriptor.read_only = true;
    wb_time_descriptor.description = "Startup WB jerk point-time policy; first point is immediate";
    this->declare_parameter("whole_body_mpc.jerk_mpc.use_trajectory_time_intervals", true, wb_time_descriptor);
    this->declare_parameter("whole_body_mpc.jerk_mpc.default_point_dt_sec", 1.0 / 30.0, wb_time_descriptor);
    this->declare_parameter("whole_body_mpc.jerk_mpc.min_point_dt_sec", 0.001, wb_time_descriptor);
    this->declare_parameter("whole_body_mpc.jerk_mpc.max_point_dt_sec", 1.0, wb_time_descriptor);
    // Topic and QoS parameters are declared together with the rest of the
    // contract; the constructor only consumes the typed snapshot.
    this->declare_parameter("viservo.manual_ik_topic", "manual_ik_cmd");
    this->declare_parameter("viservo.auto_ik_topic", "/auto/ik_joint_trajectory/cmd");
    this->declare_parameter("viservo.model_ik_topic", "/model/ik_joint_trajectory_cmd");
    this->declare_parameter("viservo.manual_cmd_vel_topic", "manual_cmd_vel");
    this->declare_parameter("viservo.model_cmd_vel_topic", "/model/cmd_vel_viservo");
    rcl_interfaces::msg::ParameterDescriptor model_chassis_descriptor;
    model_chassis_descriptor.read_only = true;
    model_chassis_descriptor.description = "MODEL 底盘速度入口、接收端静默超时（秒）和速度死区（m/s、rad/s）";
    this->declare_parameter("model_chassis.cmd_vel_topic", "/model/cmd_vel", model_chassis_descriptor);
    this->declare_parameter("model_chassis.cmd_timeout_sec", 0.2, model_chassis_descriptor);
    this->declare_parameter("model_chassis.cmd_vel_linear_deadband", 0.01, model_chassis_descriptor);
    this->declare_parameter("model_chassis.cmd_vel_angular_deadband", 0.05, model_chassis_descriptor);
    this->declare_parameter("viservo.auto_cmd_vel_topic", "/auto/cmd_vel_viservo");
    this->declare_parameter("wheel_odom.wheel_odom_topic", "/wheel_odom");
    this->declare_parameter("wheel_odom.wheel_velocity_topic", "/wheel_velocity");
    this->declare_parameter("wheel_odom.wheel_odom_path_topic", "/wheel_odom_path");
    this->declare_parameter("du_threshold", -1.0);
    this->declare_parameter("dt", -1.0);
    this->declare_parameter("whole_body_mpc.wb_dt", -1.0);
    this->declare_parameter("max_iter", -1);
    this->declare_parameter("predict_steps", -1);
    this->declare_parameter("whole_body_mpc.wb_predict_steps", -1);
    this->declare_parameter("max_omega_mpc", -1.0);
    this->declare_parameter("max_domega_mpc", -1.0);
    this->declare_parameter("max_vel_mpc", -1.0);
    this->declare_parameter("min_vel_mpc", -1.0);
    this->declare_parameter("max_acc_mpc", -1.0);
    this->declare_parameter("delay_num", -1);
    this->declare_parameter("osqp_solve_rate_limit", 100.0);
    this->declare_parameter("publish_rate", 200.0);
    this->declare_parameter("max_mpc_time", 10.0);
    this->declare_parameter("whole_body_mpc.wb_max_mpc_time", -1.0);
    this->declare_parameter("whole_body_mpc.wb_max_iter", -1);
    this->declare_parameter("whole_body_mpc.wb_du_threshold", -1.0);
    this->declare_parameter("whole_body_mpc.wb_finish_sign_time_offset", 1.0);
    this->declare_parameter("whole_body_mpc.wb_state_transition_time_offset", 1.0);
    this->declare_parameter("whole_body_mpc.wb_deadzone_scale_switch_time_offset", 1.0);
    this->declare_parameter("whole_body_mpc.wb_max_accel_x", 0.3);
    this->declare_parameter("whole_body_mpc.wb_max_accel_y", 0.3);
    this->declare_parameter("whole_body_mpc.wb_max_domega", 0.15);
    this->declare_parameter("whole_body_mpc.wb_vx_limit", 1.5);
    this->declare_parameter("whole_body_mpc.wb_vy_limit", 1.5);
    this->declare_parameter("whole_body_mpc.wb_omega_z_limit", 2.5);
    this->declare_parameter("whole_body_mpc.direct_cmd_vel_smoothing.enabled", false);
    this->declare_parameter("whole_body_mpc.direct_cmd_vel_smoothing.tau_sec", 0.25);
    this->declare_parameter("whole_body_mpc.direct_cmd_vel_smoothing.dt_cap_sec", 0.05);
    this->declare_parameter("whole_body_mpc.direct_cmd_vel_smoothing.max_accel_x", 0.25);
    this->declare_parameter("whole_body_mpc.direct_cmd_vel_smoothing.max_accel_y", 0.25);
    this->declare_parameter("whole_body_mpc.direct_cmd_vel_smoothing.max_domega", 0.20);
    this->declare_parameter("whole_body_mpc.cmd_vel_linear_deadband", 0.0);
    this->declare_parameter("whole_body_mpc.cmd_vel_angular_deadband", 0.0);
    this->declare_parameter("whole_body_mpc.relative_mode.enabled", false);
    this->declare_parameter("matrix_q", std::vector<double>());
    this->declare_parameter("matrix_r", std::vector<double>());
    this->declare_parameter("matrix_rd", std::vector<double>());
    this->declare_parameter("state_seq_res", 1.0);
    this->declare_parameter("Integral_appr_resInt", 10);
    this->declare_parameter("body_velocity_feedback_kp", 3.0);
    this->declare_parameter("body_velocity_feedback_kd", 0.0);

    this->declare_parameter("chassis_length", 0.35);
    this->declare_parameter("chassis_width", 0.33);
    this->declare_parameter("wheel_radius", 0.075);
    this->declare_parameter("vx_limit", 0.5);
    this->declare_parameter("vy_limit", 0.5);
    this->declare_parameter("omega_z_limit", 1.5);
    this->declare_parameter("omega_z_direction_sign", 1);
    this->declare_parameter("hub_velocity_direction_signs", std::vector<int64_t>{1, -1, -1, 1});
    this->declare_parameter("steer_vel_ctrl_kp", 6.0);
    this->declare_parameter("steer_vel_ctrl_kd", 0.5);
    this->declare_parameter("steer_max_velocity_rad_s", 6.283);
    this->declare_parameter("steer_static_hold_error_deadband", 0.001);
    this->declare_parameter("steer_static_hold_target_delta_threshold", 0.000001);
    this->declare_parameter("pure_rotation_steer_lock_enabled", false);
    this->declare_parameter("chassis_goal_deadzone_radius_xy", 0.02);
    this->declare_parameter("chassis_goal_deadzone_yaw_deg", 5.0);
    this->declare_parameter("upper_body_velocity_deadzone", 0.02);
    this->declare_parameter("last_body_point_trust_delay_sec", 0.3);
    this->declare_parameter("model_x_steer.enabled", false);
    this->declare_parameter("steer_joint_limits.LFSteer_Joint.min", -2.3);
    this->declare_parameter("steer_joint_limits.LFSteer_Joint.max", 2.3);
    this->declare_parameter("steer_joint_limits.RFSteer_Joint.min", -2.3);
    this->declare_parameter("steer_joint_limits.RFSteer_Joint.max", 2.3);
    this->declare_parameter("steer_joint_limits.RRSteer_Joint.min", -2.3);
    this->declare_parameter("steer_joint_limits.RRSteer_Joint.max", 2.3);
    this->declare_parameter("steer_joint_limits.LRSteer_Joint.min", -2.3);
    this->declare_parameter("steer_joint_limits.LRSteer_Joint.max", 2.3);
    this->declare_parameter("whole_body_mpc.chassis.matrix_q", std::vector<double>{});
    this->declare_parameter("whole_body_mpc.chassis.matrix_r", std::vector<double>{});
    this->declare_parameter("whole_body_mpc.chassis.matrix_rd", std::vector<double>{});
    this->declare_parameter("whole_body_mpc.arm.matrix_q", std::vector<double>{});
    this->declare_parameter("whole_body_mpc.arm.matrix_q_terminal", std::vector<double>{});
    this->declare_parameter("whole_body_mpc.arm.matrix_r", std::vector<double>{});
    this->declare_parameter("whole_body_mpc.arm.matrix_rd", std::vector<double>{});
    // Gripper independent weights (default values for backward compatibility)
    this->declare_parameter("whole_body_mpc.gripper.matrix_q", std::vector<double>{10.0});
    this->declare_parameter("whole_body_mpc.gripper.matrix_r", std::vector<double>{1.5});
    this->declare_parameter("whole_body_mpc.gripper.matrix_rd", std::vector<double>{0.05});
    this->declare_parameter("whole_body_mpc.gripper.matrix_q_terminal", std::vector<double>{50.0});
    this->declare_parameter("whole_body_mpc.gripper.enable_staged_weights", true);
    this->declare_parameter("whole_body_mpc.gripper.stage_boundaries", std::vector<int64_t>{10, 20});
    this->declare_parameter("whole_body_mpc.gripper.matrix_q_stage_0", std::vector<double>{1000000.0});
    this->declare_parameter("whole_body_mpc.gripper.matrix_q_stage_1", std::vector<double>{1000000.0});
    this->declare_parameter("whole_body_mpc.gripper.matrix_q_stage_2", std::vector<double>{1000000.0});
    this->declare_parameter("whole_body_mpc.gripper_lookahead_steps", 0);
    this->declare_parameter("whole_body_mpc.immediate_control.enabled", false);
    this->declare_parameter("whole_body_mpc.immediate_control.trajectory_lookahead_points", 0);
    this->declare_parameter("whole_body_mpc.immediate_control.wb_plan_extra_lookahead_steps", 0);
    this->declare_parameter("whole_body_mpc.gripper_profile", std::string("legacy"));
    // Legacy gripper parameters. They remain declared so old MZ2603 YAML files
    // can be loaded without changing their parameter names.
    this->declare_parameter("whole_body_mpc.gripper_mapping.enabled", false);
    this->declare_parameter("whole_body_mpc.gripper_mapping.input_min", 0.0);
    this->declare_parameter("whole_body_mpc.gripper_mapping.input_max", 1.0);
    this->declare_parameter("whole_body_mpc.gripper_mapping.output_min", 0.0);
    this->declare_parameter("whole_body_mpc.gripper_mapping.output_max", 1.0);
    this->declare_parameter("whole_body_mpc.gripper_command.velocity", 90.0);
    this->declare_parameter("whole_body_mpc.gripper_command.effort", 1.0);
    for (const auto* side : {"left", "right"}) {
        const std::string prefix = std::string("whole_body_mpc.gripper_command.") + side + ".";
        this->declare_parameter(prefix + "velocity",
            this->get_parameter("whole_body_mpc.gripper_command.velocity").as_double());
        this->declare_parameter(prefix + "effort",
            this->get_parameter("whole_body_mpc.gripper_command.effort").as_double());
    }
    // mapping_only gripper parameters.
    this->declare_parameter("whole_body_mpc.gripper_command.max_velocity", 9.42477796076938);
    this->declare_parameter("whole_body_mpc.gripper_command.position_mapping.output_min", 0.05);
    this->declare_parameter("whole_body_mpc.gripper_command.position_mapping.output_max", 0.95);
    this->declare_parameter("emergency_stop_topic", "/planner/emergency_stop");
    this->declare_parameter("controller_stop_request_topic", "/controller_stop_request");
    this->declare_parameter("traj_topic", "traj");
    this->declare_parameter("ddi_traj_stale.enabled", true);
    this->declare_parameter("ddi_traj_stale.threshold_ms", 300);
    this->declare_parameter("ddi_traj_stale.report_interval_sec", 120);
    this->declare_parameter("wb_traj_topic", "/mpc_trajectory");
    this->declare_parameter("wb_ik_override_topic", "ik_joint_trajectory_cmd_wb");
    this->declare_parameter("body_state_topic", "/body_state");
    this->declare_parameter("gripper_ctrl_topic", "/mpc_gripper_ctrl");
    this->declare_parameter("odom_topic", "odom");
    this->declare_parameter("fsm_state_topic", "/fsm_state");
    this->declare_parameter("sequence_topic", "/mpc/sequence");
    this->declare_parameter("cmd_vel_stamped_topic", "cmd_vel_stamped");
    this->declare_parameter("body_cmd_topic", "/body_cmd");
    this->declare_parameter("ref_path_topic", "/mpc/Ref_path");
    this->declare_parameter("whole_body_base_path_topic", "/mpc/whole_body_base_path");
    this->declare_parameter("cmd_path_topic", "/mpc/cmd_path");
    this->declare_parameter("ref_velocity_topic", "/mpc/Ref_velocity");
    this->declare_parameter("real_velocity_topic", "/mpc/Real_velocity");
    this->declare_parameter("mpc_finish_sign_topic", "/mpc_finish_sign");
    this->declare_parameter("cmd_vel_topic", "cmd_vel");
    this->declare_parameter(
        "whole_body_mpc.trajectory_position_clamp.use_comm_proxy_limits", false);
    this->declare_parameter(
        "urdf_path", "/robot/config/robot_description.urdf");
    const double nan = std::numeric_limits<double>::quiet_NaN();
    for (const auto& joint_name : kRequiredBodyJoints) {
        this->declare_parameter("whole_body_mpc.joint_limits." + joint_name + ".q_min", nan);
        this->declare_parameter("whole_body_mpc.joint_limits." + joint_name + ".q_max", nan);
        this->declare_parameter("whole_body_mpc.joint_limits." + joint_name + ".dq_max", nan);
        this->declare_parameter("whole_body_mpc.joint_limits." + joint_name + ".ddq_max", nan);
        this->declare_parameter(
            "whole_body_mpc.trajectory_position_clamp.delta." +
                joint_name + ".lower",
            nan);
        this->declare_parameter(
            "whole_body_mpc.trajectory_position_clamp.delta." +
                joint_name + ".upper",
            nan);
    }

    // VISERVO parameters
    this->declare_parameter("viservo.body_velocity_feedback_kp", 3.0);
    this->declare_parameter("viservo.body_velocity_feedback_kd", 0.0);
    this->declare_parameter("viservo.chassis_cmd_timeout_sec", 1.0);
    this->declare_parameter("viservo.direct_cmd_vel_smoothing.enabled", false);
    this->declare_parameter("viservo.direct_cmd_vel_smoothing.tau_sec", 0.25);
    this->declare_parameter("viservo.direct_cmd_vel_smoothing.dt_cap_sec", 0.05);
    this->declare_parameter("viservo.direct_cmd_vel_smoothing.max_accel_x", 0.25);
    this->declare_parameter("viservo.direct_cmd_vel_smoothing.max_accel_y", 0.25);
    this->declare_parameter("viservo.direct_cmd_vel_smoothing.max_domega", 0.20);
    this->declare_parameter("viservo.cmd_vel_linear_deadband", 0.0);
    this->declare_parameter("viservo.cmd_vel_angular_deadband", 0.0);
    this->declare_parameter("viservo.cmd_vel_topic", "cmd_vel_controller");

    this->declare_parameter("body_state_qos_reliable", false);
    this->declare_parameter("auto_ik_qos_reliable", false);
}
