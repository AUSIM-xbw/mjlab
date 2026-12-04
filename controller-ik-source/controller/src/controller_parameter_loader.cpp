#include "controller_parameter_loader.h"
#include <vector>
#include <cmath>
#include <stdexcept>
ControllerTopicParams ControllerParameterLoader::loadTopics() const {
    ControllerTopicParams p;
    node_.get_parameter("emergency_stop_topic", p.emergency_stop);
    node_.get_parameter("controller_stop_request_topic", p.controller_stop_request);
    node_.get_parameter("cmd_vel_topic", p.cmd_vel);
    node_.get_parameter("odom_topic", p.odom);
    node_.get_parameter("traj_topic", p.ddr_traj);
    node_.get_parameter("wb_traj_topic", p.wb_traj);
    node_.get_parameter("wb_ik_override_topic", p.wb_ik_override);
    node_.get_parameter("body_state_topic", p.body_state);
    node_.get_parameter("gripper_ctrl_topic", p.gripper_ctrl);
    node_.get_parameter("fsm_state_topic", p.fsm_state);
    node_.get_parameter("sequence_topic", p.sequence);
    node_.get_parameter("cmd_vel_stamped_topic", p.cmd_vel_stamped);
    node_.get_parameter("body_cmd_topic", p.body_cmd);
    node_.get_parameter("ref_path_topic", p.ref_path);
    node_.get_parameter("whole_body_base_path_topic", p.whole_body_base_path);
    node_.get_parameter("cmd_path_topic", p.cmd_path);
    node_.get_parameter("ref_velocity_topic", p.ref_velocity);
    node_.get_parameter("real_velocity_topic", p.real_velocity);
    node_.get_parameter("mpc_finish_sign_topic", p.mpc_finish_sign);
    node_.get_parameter("viservo.manual_ik_topic", p.manual_ik);
    node_.get_parameter("viservo.auto_ik_topic", p.auto_ik);
    node_.get_parameter("viservo.model_ik_topic", p.model_ik);
    node_.get_parameter("viservo.manual_cmd_vel_topic", p.manual_cmd_vel);
    node_.get_parameter("viservo.model_cmd_vel_topic", p.model_cmd_vel);
    node_.get_parameter("model_chassis.cmd_vel_topic", p.model_chassis_cmd_vel);
    node_.get_parameter("viservo.auto_cmd_vel_topic", p.auto_cmd_vel);
    node_.get_parameter("wheel_odom.wheel_odom_topic", p.wheel_odom);
    node_.get_parameter("wheel_odom.wheel_velocity_topic", p.wheel_velocity);
    node_.get_parameter("wheel_odom.wheel_odom_path_topic", p.wheel_odom_path);
    return p;
}

ControllerQosParams ControllerParameterLoader::loadQos() const {
    ControllerQosParams p;
    node_.get_parameter("body_state_qos_reliable", p.body_state_reliable);
    node_.get_parameter("auto_ik_qos_reliable", p.auto_ik_reliable);
    return p;
}

ControllerDdiParams ControllerParameterLoader::loadDdi() const {
    ControllerDdiParams p;
    p.traj_stale_enabled = node_.get_parameter("ddi_traj_stale.enabled").as_bool();
    p.traj_stale_threshold_ms = node_.get_parameter("ddi_traj_stale.threshold_ms").as_int();
    p.traj_stale_report_interval_sec =
        node_.get_parameter("ddi_traj_stale.report_interval_sec").as_int();
    return p;
}

GripperParameterValues ControllerParameterLoader::loadGripper() const {
    GripperParameterValues p;
    node_.get_parameter("whole_body_mpc.gripper_profile", p.profile);
    node_.get_parameter("whole_body_mpc.gripper_mapping.enabled", p.mapping_enabled);
    node_.get_parameter("whole_body_mpc.gripper_mapping.input_min", p.input_min);
    node_.get_parameter("whole_body_mpc.gripper_mapping.input_max", p.input_max);
    node_.get_parameter("whole_body_mpc.gripper_mapping.output_min", p.output_min);
    node_.get_parameter("whole_body_mpc.gripper_mapping.output_max", p.output_max);
    node_.get_parameter("whole_body_mpc.gripper_command.velocity", p.command_velocity);
    node_.get_parameter("whole_body_mpc.gripper_command.effort", p.command_effort);
    for (std::size_t i = 0; i < p.joint_commands.size(); ++i) {
        auto& command = p.joint_commands[i];
        command = {p.command_velocity, p.command_effort};
        const std::string prefix = std::string("whole_body_mpc.gripper_command.") +
            (i == 0 ? "left." : "right.");
        node_.get_parameter(prefix + "velocity", command.velocity);
        node_.get_parameter(prefix + "effort", command.effort);
        if (!std::isfinite(command.velocity) || command.velocity < 0 ||
            !std::isfinite(command.effort))
            throw std::invalid_argument("invalid gripper command: " + prefix);
    }
    node_.get_parameter("whole_body_mpc.gripper_command.max_velocity", p.command_max_velocity);
    node_.get_parameter("whole_body_mpc.gripper_command.position_mapping.output_min", p.position_output_min);
    node_.get_parameter("whole_body_mpc.gripper_command.position_mapping.output_max", p.position_output_max);
    return p;
}
