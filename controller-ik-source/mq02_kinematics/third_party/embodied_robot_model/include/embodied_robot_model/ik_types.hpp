#pragma once

#include "embodied_robot_model/robot_state.hpp"
#include "embodied_robot_model/robot_types.hpp"

#include <Eigen/Dense>
#include <Eigen/Geometry>

#include <cstddef>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace embodied_robot_model {

struct TaskProperty {
    Eigen::VectorXd qvel = Eigen::VectorXd();
    Eigen::MatrixXd jacobian = Eigen::MatrixXd();
    double weight = 1.0;
};

struct EndEffectorPose {
    std::string link_name;
    Eigen::Vector3d position = Eigen::Vector3d::Zero();
    Eigen::Matrix3d orientation = Eigen::Matrix3d::Identity();
};

// World-frame end-effector twist, the velocity counterpart of EndEffectorPose.
// Consumed by the tracking task as a feedforward when
// WholeBodyIKOptions::feedforward_lead_time_s is non-zero.
struct EndEffectorVelocity {
    std::string link_name;
    Eigen::Vector3d linear = Eigen::Vector3d::Zero();   // world frame [m/s]
    Eigen::Vector3d angular = Eigen::Vector3d::Zero();  // world frame [rad/s]
};

struct WholeBodyIKOptions {
    bool enable_chassis = true;
    bool enable_left_arm = true;
    bool enable_right_arm = true;
    // Reference-task joint mask. An empty mask lets WholeBodyIK use the robot YAML config.
    std::vector<bool> enable_waist_list;
    // Physical velocity is the scaled-coordinate velocity multiplied by this value.
    // Values below one make the corresponding base Jacobian columns less favorable.
    double base_x_jacobian_scale = 1.0;
    double base_y_jacobian_scale = 1.0;
    double base_yaw_jacobian_scale = 1.0;
    // Per-joint counterpart of the base scales above, parallel to
    // RobotModel::GetActiveJointNames(). An empty vector leaves every joint unscaled.
    // Values below one make the corresponding joint's Jacobian columns less
    // favorable, so the compound-task solve prefers moving other joints instead.
    // The scale is a metric applied to every task alike, so it also weakens how
    // strongly the reference task pulls that joint back to reference_state.
    std::vector<double> joint_jacobian_scale;
    WholeBodyIKCommandLimits command_limits;

    // Refinement-loop gain: multiplies the merged task command inside
    // SolveTasksWithJointLimits, after the compound-task solve and BEFORE
    // VelocityScale and the joint-limit active set. Because it sits ahead of both
    // clamps, the returned command still satisfies every velocity limit by
    // construction -- raising this cannot publish an over-limit command, it only
    // makes the solve reach the limit surface sooner. The loop is otherwise unit
    // gain (tracking_task hands the pseudo-inverse the raw pose error), which is
    // why the 30-iteration rollout converges geometrically at a rate set purely by
    // the step size. 1.0 (the default) reproduces the unit-gain solve bit for bit.
    // Gains below one are rejected: making the loop lazier is what the jacobian
    // scales are for. An upper bound is a deployment policy, not a solver
    // constraint, so the deploy node enforces its own.
    double iteration_step_scale = 1.0;

    // Task weights (higher = more influence)
    double collision_avoidance_weight = 1.0;
    double tracking_weight = 2.0;
    double reference_weight = 1.0;

    // Target-velocity feedforward lead time [s]. When non-zero, the tracking task
    // adds feedforward_lead_time_s * target_velocity to the pose error it hands the
    // pseudo-inverse, i.e. it aims at where the target will be that many seconds
    // from now instead of where it is now. A pure proportional tracking loop can
    // only move by first accumulating error, so against a target moving at v it
    // settles at a standing offset; the feedforward cancels exactly that component.
    // Set it to the measured steady-state lag, |ee_error| / |target_velocity| under
    // a constant-velocity target. Zero (the default) disables the feedforward.
    double feedforward_lead_time_s = 0.0;

    // When true, the reference task also drives base_yaw so the chassis turns to
    // face the midpoint of the two hand targets. Requires chassis_reference_yaw to
    // be set for the current cycle (see below) and enable_chassis.
    bool chassis_yaw_follow_hand_midpoint = false;
    // Realtime base-pose reference task. The XY target is map-frame while base
    // velocity coordinates are body-frame, so ReferenceTask rotates the map error
    // into the current chassis frame. The optional target keeps an absent reference
    // distinct from a valid map origin target.
    bool chassis_xy_follow_reference = false;
    std::optional<Eigen::Vector2d> chassis_reference_position;
    // Enables chassis_reference_yaw when it originated from the realtime reference
    // topic rather than the hand-midpoint heuristic above.
    bool chassis_yaw_follow_reference = false;
    // Ground-plane yaw (rad, map frame) that the chassis yaw should follow. The
    // target producer computes it each cycle from the midpoint of the two hand
    // targets and the current base position, so the solver stays decoupled from
    // the input coordinate convention. Only consumed when either yaw-follow flag
    // above is true and the value is present.
    std::optional<double> chassis_reference_yaw;

    Eigen::VectorXd MakeVelocityCoordinateScale(const Eigen::Index joint_count) const
    {
        const Eigen::Index chassis_size = enable_chassis ? 6 : 0;
        Eigen::VectorXd scale = Eigen::VectorXd::Ones(chassis_size + joint_count);
        if (enable_chassis) {
            scale(0) = base_x_jacobian_scale;
            scale(1) = base_y_jacobian_scale;
            scale(5) = base_yaw_jacobian_scale;
        }
        if (!joint_jacobian_scale.empty()) {
            if (static_cast<Eigen::Index>(joint_jacobian_scale.size()) != joint_count) {
                throw std::invalid_argument(
                    "joint_jacobian_scale must have one entry per active joint");
            }
            for (Eigen::Index index = 0; index < joint_count; ++index) {
                scale(chassis_size + index) =
                    joint_jacobian_scale[static_cast<std::size_t>(index)];
            }
        }
        return scale;
    }
};

struct WholeBodyIKRequest {
    RobotState current_state;
    std::vector<EndEffectorPose> target_poses;
    // Optional target twists, matched to target_poses by link_name. An entry with no
    // matching pose is ignored, and a pose with no matching velocity simply gets no
    // feedforward, so a partially populated list is harmless. Empty disables the
    // feedforward even when options.feedforward_lead_time_s is non-zero.
    std::vector<EndEffectorVelocity> target_velocities;
    RobotState reference_state;
    WholeBodyIKOptions options;
    double time_step = 1.0;
};

struct SelfCollisionContactDiagnostic {
    std::string link_a;
    std::size_t sphere_a = 0;
    Eigen::Vector3d center_a_world_m = Eigen::Vector3d::Zero();
    double radius_a_m = 0.0;
    std::string link_b;
    std::size_t sphere_b = 0;
    Eigen::Vector3d center_b_world_m = Eigen::Vector3d::Zero();
    double radius_b_m = 0.0;
    double center_distance_m = 0.0;
    double surface_clearance_m = 0.0;
    double penetration_m = 0.0;
    double desired_normal_velocity_mps = 0.0;
    Eigen::VectorXd isolated_qvel = Eigen::VectorXd();
};

struct WholeBodyIKTaskDiagnostics {
    Eigen::VectorXd qvel_collision_avoid = Eigen::VectorXd();
    Eigen::VectorXd qvel_track = Eigen::VectorXd();
    Eigen::VectorXd qvel_reference = Eigen::VectorXd();
    std::vector<SelfCollisionContactDiagnostic> self_collision_contacts;
};

struct WholeBodyIKResult {
    RobotState state;
    Eigen::VectorXd qvel_cmd = Eigen::VectorXd();
    WholeBodyIKTaskDiagnostics task_diagnostics;
};

}  // namespace embodied_robot_model
