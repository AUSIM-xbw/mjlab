#pragma once
#include <string>
#include <vector>
#include <map>
#include <unordered_map>
namespace embodied_robot_deploy {
struct InputSourceConfig {
    std::string name;
    std::string target_pose_topic;
    std::string target_gripper_topic;
    double base_x_jacobian_scale = 0.05;
    double base_y_jacobian_scale = 0.05;
    double base_yaw_jacobian_scale = 0.05;
    // Per-joint scale as written in YAML (keyed by URDF joint name). Kept as names
    // because the robot model is not loaded yet when the config is parsed.
    std::map<std::string, double> joint_jacobian_scale_by_name;
    // Same values resolved to active-joint column order. Filled once the robot model
    // is available; empty means every joint is unscaled.
    std::vector<double> joint_jacobian_scale;
    double safety_distance = 0.04;
    bool enable_self_collision = true;
    bool enable_environment_collision = false;
    double velocity_gain = 1.0;
    // Refinement-loop gain handed to WholeBodyIKOptions::iteration_step_scale. It is
    // applied INSIDE the solver, ahead of every clamp, so it speeds convergence up
    // without ever publishing an out-of-limit command. Unlike velocity_gain (which
    // multiplies after the clamps -- see the warning in parse_source) this is the
    // knob to raise when the hand converges too slowly.
    double iteration_step_scale = 1.0;
    bool enable_iterative_refinement = true;
    int refinement_iterations = 30;
    double max_iteration_time_ms = 1500.0;
    double collision_avoidance_weight = 1.0;
    double tracking_weight = 2.0;
    double reference_weight = 1.0;
    bool keep_unspecified_hand_at_current_pose = false;
    bool publish_iteration_trajectory = false;
    int publish_last_m_points = 0;  // <=0 means publish all points
    // Chassis velocity window shift: when >= 0, the published chassis velocity
    // block is taken from iterations [chassis_vel_start_iter, +window) instead of
    // from the trailing window the positions and arms come from. The filter ramps
    // DOWN across the horizon (q_b starts at the measured pose every cycle and
    // closes the gap over the 30 fake steps), so the trailing window carries the
    // decayed tail -- 9..36% of the peak demand on the mocap bags, below what the
    // chassis needs to move at all. -1 = unset, i.e. take the chassis velocity
    // from the same iterations as everything else (previous behavior, bit for bit).
    int chassis_vel_start_iter = -1;
    // Target-velocity feedforward (see WholeBodyIKOptions::feedforward_lead_time_s).
    // 0 disables it and leaves the solve bit-identical to before.
    double feedforward_lead_time_s = 0.0;
    // Clamp on the differentiated target speed, applied before the low-pass so a
    // step in the target stream cannot push a full-amplitude spike into the solve.
    double feedforward_max_linear_mps = 1.0;
    double feedforward_max_angular_radps = 3.0;
    // Low-pass on the differentiated target velocity. 1.0 = no filtering.
    double feedforward_filter_alpha = 0.5;
};

// Resolve the YAML joint-name -> scale map onto active-joint column order. Runs after
// the robot model exists, since column order comes from GetActiveJointNames().
std::vector<double> ResolveJointJacobianScale(
    const std::vector<std::string>& active_joint_names,
    const std::map<std::string, double>& scale_by_name,
    const std::string& source_name);
}
