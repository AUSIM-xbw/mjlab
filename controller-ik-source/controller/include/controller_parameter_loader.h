#ifndef MPC_CONTROLLER_PARAMETER_LOADER_H
#define MPC_CONTROLLER_PARAMETER_LOADER_H

#include <array>
#include <cstdint>
#include <string>

#include <rclcpp/rclcpp.hpp>
#include "gripper_command.h"

// Configuration values that are consumed directly by MpcController when it
// wires subscriptions and publishers.  Keeping these values in a value object
// makes parameter I/O a construction-time concern and leaves the controller
// free of repeated get_parameter calls.
struct ControllerTopicParams {
    std::string emergency_stop;
    std::string controller_stop_request;
    std::string cmd_vel;
    std::string odom;
    std::string ddr_traj;
    std::string wb_traj;
    std::string wb_ik_override;
    std::string body_state;
    std::string gripper_ctrl;
    std::string fsm_state;
    std::string sequence;
    std::string cmd_vel_stamped;
    std::string body_cmd;
    std::string ref_path;
    std::string whole_body_base_path;
    std::string cmd_path;
    std::string ref_velocity;
    std::string real_velocity;
    std::string mpc_finish_sign;
    std::string manual_ik;
    std::string auto_ik;
    std::string model_ik;
    std::string manual_cmd_vel;
    std::string model_cmd_vel;
    std::string model_chassis_cmd_vel;
    std::string auto_cmd_vel;
    std::string wheel_odom;
    std::string wheel_velocity;
    std::string wheel_odom_path;
};

struct ControllerQosParams {
    bool body_state_reliable = false;
    bool auto_ik_reliable = false;
};

struct GripperParameterValues {
    std::string profile = "legacy";
    bool mapping_enabled = false;
    double input_min = 0.0;
    double input_max = 1.0;
    double output_min = 0.0;
    double output_max = 1.0;
    double command_velocity = 90.0;
    double command_effort = 1.0;
    std::array<GripperCommandValues, 2> joint_commands;
    double command_max_velocity = 9.42477796076938;
    double position_output_min = 0.05;
    double position_output_max = 0.95;
};

// Add parameters for future DDI monitors here alongside trajectory staleness.
struct ControllerDdiParams {
    bool traj_stale_enabled = true;
    std::int64_t traj_stale_threshold_ms = 300;
    std::int64_t traj_stale_report_interval_sec = 120;
};

class ControllerParameterLoader {
public:
    explicit ControllerParameterLoader(rclcpp::Node& node) : node_(node) {}

    ControllerTopicParams loadTopics() const;
    ControllerQosParams loadQos() const;
    ControllerDdiParams loadDdi() const;
    GripperParameterValues loadGripper() const;

private:
    rclcpp::Node& node_;
};

#endif
