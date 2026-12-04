#include "postprocess/wbc/wbc_postprocess.h"
#include <algorithm>
#include <cmath>
#include <unordered_map>
#include <unordered_set>
#ifndef MORPHILOG_MODULE
#define MORPHILOG_MODULE "whole_body_ik_deploy_node"
#endif
#include "log_manager.h"
namespace embodied_robot_deploy {
using embodied_robot_model::EndEffectorPose;
using embodied_robot_model::RobotState;

rclcpp::Duration AbsolutePointTime(const int64_t base_nanoseconds, const double offset_sec)
{
    const int64_t total =
        base_nanoseconds + static_cast<int64_t>(std::llround(offset_sec * 1.0e9));
    return rclcpp::Duration(std::chrono::nanoseconds(total));
}

// Reads back what AbsolutePointTime wrote, for use as a re-timing anchor.
int64_t PointTimeNanoseconds(const builtin_interfaces::msg::Duration& time)
{
    return static_cast<int64_t>(time.sec) * 1000000000LL +
           static_cast<int64_t>(time.nanosec);
}

// The same, for a header stamp: the message field is sec/nanosec, not rclcpp::Time.
int64_t StampNanoseconds(const builtin_interfaces::msg::Time& stamp)
{
    return static_cast<int64_t>(stamp.sec) * 1000000000LL +
           static_cast<int64_t>(stamp.nanosec);
}

// MPC output: fixed 22 joints in order from bag
const std::vector<std::string> kMpcJointNames = {
    "base_x_joint", "base_y_joint", "base_yaw_joint",
    "Waist1_Joint", "Waist2_Joint", "Waist3_Joint",
    "Larm1_Joint", "Larm2_Joint", "Larm3_Joint", "Larm4_Joint",
    "Larm5_Joint", "Larm6_Joint", "Larm7_Joint",
    "Rarm1_Joint", "Rarm2_Joint", "Rarm3_Joint", "Rarm4_Joint",
    "Rarm5_Joint", "Rarm6_Joint", "Rarm7_Joint",
    "Lgripper_Joint", "Rgripper_Joint"
};

// Alternative MPC joint names: base_x/y/yaw replaced by rm_ctrn_cmd_vel_x/y/yaw.
// Same 22-joint layout; only the first three names differ. Used when
// use_rm_ctrn_base_joints=true. The rm_ctrn base "joints" carry:
//   position = wheel-center pose in map (same as base_x/y/yaw would)
//   velocity = body-frame wheel-center velocity (= /cmd_vel_viservo values),
//              always published regardless of publish_velocity.
const std::vector<std::string> kMpcJointNamesRmCtrn = {
    "rm_ctrn_cmd_vel_x", "rm_ctrn_cmd_vel_y", "rm_ctrn_cmd_vel_yaw",
    "Waist1_Joint", "Waist2_Joint", "Waist3_Joint",
    "Larm1_Joint", "Larm2_Joint", "Larm3_Joint", "Larm4_Joint",
    "Larm5_Joint", "Larm6_Joint", "Larm7_Joint",
    "Rarm1_Joint", "Rarm2_Joint", "Rarm3_Joint", "Rarm4_Joint",
    "Rarm5_Joint", "Rarm6_Joint", "Rarm7_Joint",
    "Lgripper_Joint", "Rgripper_Joint"
};

// Grippers are passed through to the MPC trajectory, outside the IK state.
constexpr double kGripperVelocity = 90.0;
constexpr double kGripperEffort   = 0.015;

void WbcPostprocess::UpdateTimeFromStart(
    trajectory_msgs::msg::JointTrajectory& traj,
    int64_t first_point_nanoseconds) const
{
    for (size_t i = 0; i < traj.points.size(); ++i) {
        traj.points[i].time_from_start = AbsolutePointTime(
            first_point_nanoseconds, static_cast<double>(i) * options_.exec_step_s);
    }
}

void WbcPostprocess::SmoothTrajectoryAcceleration(
    trajectory_msgs::msg::JointTrajectory& traj) const
{
    if (traj.points.size() < 2) {
        return;  // nothing to smooth
    }

    // Remember the absolute time of the first point so we preserve the trajectory's
    // timing anchor after insertions. It is already absolute (see
    // AbsolutePointTime), so it is carried as integer nanoseconds rather than
    // through a double.
    const int64_t first_offset = PointTimeNanoseconds(traj.points[0].time_from_start);

    std::vector<trajectory_msgs::msg::JointTrajectoryPoint> points = traj.points;

    for (int iter = 0; iter < options_.smoothing_max_iterations; ++iter) {
        // ---- Pass 1: collect indices of intervals [i, i+1] that violate limits ----
        std::vector<size_t> violations;
        const size_t n = points.size();

        for (size_t i = 0; i + 1 < n; ++i) {
            const auto& p0 = points[i];
            const auto& p1 = points[i + 1];

            // If velocities are missing we cannot check acceleration; skip.
            if (p0.velocities.size() < 22 || p1.velocities.size() < 22) {
                continue;
            }

            for (size_t j = 0; j < 22; ++j) {
                const double dv = p1.velocities[j] - p0.velocities[j];
                const double accel = dv / options_.exec_step_s;
                if (std::abs(accel) > options_.acceleration_limits[j]) {
                    violations.push_back(i);
                    break;  // this interval is already marked; move to next
                }
            }
        }

        if (violations.empty()) {
            LOG_INFO("Traj smoothing converged in %d round(s), %zu points total",
                     iter, points.size());
            break;
        }

        // ---- Pass 2: insert midpoint for each violating interval ----
        // violations is sorted ascending (we iterate i in order), so we insert
        // in one forward pass with an offset counter.
        std::vector<trajectory_msgs::msg::JointTrajectoryPoint> new_points;
        new_points.reserve(points.size() + violations.size());

        // Convert violations to an unordered_set for O(1) lookup.
        std::unordered_set<size_t> viol_set(violations.begin(), violations.end());

        for (size_t i = 0; i < points.size(); ++i) {
            new_points.push_back(points[i]);

            if (i + 1 < points.size() && viol_set.count(i)) {
                // Insert midpoint between points[i] and points[i+1]
                trajectory_msgs::msg::JointTrajectoryPoint mid;
                mid.positions.resize(22, 0.0);
                mid.velocities.resize(22, 0.0);
                // accelerations intentionally left empty (not used by downstream)

                for (size_t j = 0; j < 22; ++j) {
                    mid.positions[j] = 0.5 * (points[i].positions[j] +
                                               points[i + 1].positions[j]);
                    if (points[i].velocities.size() >= 22 &&
                        points[i + 1].velocities.size() >= 22) {
                        mid.velocities[j] = 0.5 * (points[i].velocities[j] +
                                                    points[i + 1].velocities[j]);
                    }
                }
                // time_from_start will be recalculated after the loop
                new_points.push_back(std::move(mid));
            }
        }

        points = std::move(new_points);

        if (iter < 5 || (iter + 1) % 10 == 0) {
            LOG_INFO("Traj smoothing round %d: %zu violation(s) → inserted midpoints, "
                     "total %zu points",
                     iter + 1, violations.size(), points.size());
        }
    }

    // Check if we exhausted iterations without convergence
    {
        bool still_violated = false;
        const size_t n = points.size();
        for (size_t i = 0; i + 1 < n && !still_violated; ++i) {
            if (points[i].velocities.size() < 22 || points[i + 1].velocities.size() < 22) {
                continue;
            }
            for (size_t j = 0; j < 22; ++j) {
                const double accel =
                    (points[i + 1].velocities[j] - points[i].velocities[j]) / options_.exec_step_s;
                if (std::abs(accel) > options_.acceleration_limits[j]) {
                    still_violated = true;
                    break;
                }
            }
        }
        if (still_violated) {
            LOG_WARN("Traj smoothing did NOT converge after %d rounds (%zu points); "
                     "publishing anyway",
                     options_.smoothing_max_iterations, points.size());
        }
    }

    traj.points = std::move(points);
    UpdateTimeFromStart(traj, first_offset);
}

std::optional<trajectory_msgs::msg::JointTrajectory> WbcPostprocess::hold(
    const RobotState& state, const Eigen::Vector2d& gripper,
    const builtin_interfaces::msg::Time& stamp) const
{
    const auto& urdf_names = options_.joint_names;
    std::unordered_map<std::string, std::size_t> urdf_idx_map;
    urdf_idx_map.reserve(urdf_names.size());
    for (std::size_t i = 0; i < urdf_names.size(); ++i) {
        urdf_idx_map.emplace(urdf_names[i], i);
    }

    trajectory_msgs::msg::JointTrajectory msg;
    msg.header.stamp = stamp;
    msg.header.frame_id = options_.map_frame_id;
    msg.joint_names = options_.use_rm_ctrn_base_joints ? kMpcJointNamesRmCtrn : kMpcJointNames;

    trajectory_msgs::msg::JointTrajectoryPoint pt;
    pt.positions.resize(22, 0.0);
    if (options_.publish_velocity || options_.use_rm_ctrn_base_joints) {
        // Default-constructed zeros; the whole point of this frame is a stop.
        pt.velocities.assign(22, 0.0);
    }

    for (std::size_t mpc_idx = 3; mpc_idx < 20; ++mpc_idx) {
        const std::string& joint_name = kMpcJointNames[mpc_idx];
        const auto it = urdf_idx_map.find(joint_name);
        if (it == urdf_idx_map.end()) {
            LOG_FATAL("hold frame: MPC joint %s not found in active joints",
                      joint_name.c_str());
            return std::nullopt;
        }
        pt.positions[mpc_idx] = state.qpos(static_cast<Eigen::Index>(it->second));
    }
    pt.positions[20] = gripper(0);
    pt.positions[21] = gripper(1);

    const double yaw = std::atan2(state.base_rot(1, 0), state.base_rot(0, 0));
    pt.positions[0] = state.base_pos.x() + std::cos(yaw) * options_.base_link_to_vehicle_x;
    pt.positions[1] = state.base_pos.y() + std::sin(yaw) * options_.base_link_to_vehicle_x;
    pt.positions[2] = yaw;

    // Absolute, not zero: the validator rejects a zero point time outright
    // (nonzero_absolute_point_time_required), so a hold frame stamped at the
    // epoch would be dropped instead of held.
    pt.time_from_start = AbsolutePointTime(StampNanoseconds(msg.header.stamp), 0.0);
    msg.points.push_back(std::move(pt));
    return msg;
}

WbcOutputPlan WbcPostprocess::prepare(const ik::JacobianOutput& value, const InputSourceConfig& source,
    const RobotState& state_snapshot, const std::vector<EndEffectorPose>& targets_snapshot,
    const Eigen::Vector2d& gripper_snapshot, const builtin_interfaces::msg::Time& stamp) const
{
    const auto* active_cfg = &source;
    const auto* output = &value;
    const auto& result = output->selected;
    struct IterationSnapshot { Eigen::VectorXd qvel_cmd; RobotState state; };
    std::vector<IterationSnapshot> iteration_snapshots;
    if (active_cfg->publish_iteration_trajectory) {
        for (const auto& iteration : output->iterations) {
            iteration_snapshots.push_back({iteration.velocity, iteration.state});
        }
    }
    const auto& iteration_base_vel = output->base_velocities;
    // 4. Build MPC output (22 joints)
    trajectory_msgs::msg::JointTrajectory mpc_msg;
    mpc_msg.header.stamp = stamp;
    // Every point below is timed on this same clock; header.stamp is publication
    // metadata only and must not be folded in again (see AbsolutePointTime).
    const int64_t publish_base_nanoseconds = StampNanoseconds(mpc_msg.header.stamp);
    mpc_msg.header.frame_id = options_.map_frame_id;
    // rm_ctrn branch: base_x/y/yaw → rm_ctrn_cmd_vel_x/y/yaw (same 22-joint count)
    mpc_msg.joint_names = options_.use_rm_ctrn_base_joints ? kMpcJointNamesRmCtrn : kMpcJointNames;

    // Build urdf_name -> index map (used for all points)
    const auto& urdf_names = options_.joint_names;
    std::unordered_map<std::string, std::size_t> urdf_idx_map;
    for (std::size_t i = 0; i < urdf_names.size(); ++i) {
        urdf_idx_map.emplace(urdf_names[i], i);
    }

    // A2: detect disabled arms (all-NaN input → not in targets_snapshot).
    // Disabled arm joints are frozen at measured state_snapshot.qpos, velocity = 0.
    const bool left_arm_disabled = std::none_of(
        targets_snapshot.begin(), targets_snapshot.end(),
        [&](const EndEffectorPose& t) { return t.link_name == options_.left_end_effector_link; });
    const bool right_arm_disabled = std::none_of(
        targets_snapshot.begin(), targets_snapshot.end(),
        [&](const EndEffectorPose& t) { return t.link_name == options_.right_end_effector_link; });

    // rm_ctrn chassis velocity block: body-frame wheel-center velocity, identical to
    // /cmd_vel_viservo (ω×r transform + deadzone). Shared by build_point and by the
    // chassis_vel_start_iter override below, so both apply the same transform.
    auto write_rm_ctrn_base_velocity = [this](
        trajectory_msgs::msg::JointTrajectoryPoint& pt,
        const double vx_base, const double vy_base, const double w) {
        // Rigid body velocity: v_wheel = v_base + ω × r  (body frame)
        //   ω × [rx,0,0] = [0, w*rx, 0]  → vwx = vx, vwy = vy + w*rx
        const double vwx = vx_base;
        const double vwy = vy_base + w * options_.base_link_to_vehicle_x;
        auto dz = [this](double v) {
            return std::abs(v) < options_.cmd_vel_deadzone ? 0.0 : v;
        };
        pt.velocities[0] = dz(vwx);  // rm_ctrn_cmd_vel_x  = /cmd_vel_viservo linear.x
        pt.velocities[1] = dz(vwy);  // rm_ctrn_cmd_vel_y  = /cmd_vel_viservo linear.y
        pt.velocities[2] = dz(w);    // rm_ctrn_cmd_vel_yaw= /cmd_vel_viservo angular.z
    };

    // Lambda to build a single trajectory point from state and velocity.
    // absolute_point_time selects the time_from_start contract: /mpc_trajectory is
    // played on an absolute timeline and needs it; /full_wbc_mpc_trajectory is a
    // rollout-relative diagnostic whose consumers expect the old convention, so it
    // keeps the plain offset.
    auto build_point = [&](const RobotState& state, const Eigen::VectorXd& qvel_cmd,
                           double time_offset_sec, bool absolute_point_time)
        -> trajectory_msgs::msg::JointTrajectoryPoint {
        trajectory_msgs::msg::JointTrajectoryPoint pt;
        pt.positions.resize(22, 0.0);
        // rm_ctrn base joints always carry velocity → allocate velocities whenever
        // publish_velocity is on OR rm_ctrn mode is on.
        if (options_.publish_velocity || options_.use_rm_ctrn_base_joints) {
            pt.velocities.resize(22, 0.0);
        }

        // Fill body joints (Waist1-3, Larm1-7, Rarm1-7)
        // mpc_idx 3-5 : Waist1-3  (always from IK)
        // mpc_idx 6-12: Larm1-7   (frozen at measured if left_arm_disabled)
        // mpc_idx 13-19: Rarm1-7  (frozen at measured if right_arm_disabled)
        for (std::size_t mpc_idx = 3; mpc_idx < 20; ++mpc_idx) {
            const std::string& joint_name = kMpcJointNames[mpc_idx];
            auto it = urdf_idx_map.find(joint_name);
            if (it == urdf_idx_map.end()) {
                LOG_FATAL("MPC joint %s not found in active joints", joint_name.c_str());
                return pt;
            }
            const std::size_t urdf_idx = it->second;

            // A2: disabled arm → freeze at current measured position, zero velocity
            const bool arm_disabled =
                (mpc_idx >= 6 && mpc_idx <= 12 && left_arm_disabled) ||
                (mpc_idx >= 13 && mpc_idx <= 19 && right_arm_disabled);
            if (arm_disabled) {
                pt.positions[mpc_idx] =
                    state_snapshot.qpos(static_cast<Eigen::Index>(urdf_idx));
                // velocity stays 0 (already initialized)
            } else {
                pt.positions[mpc_idx] = state.qpos(static_cast<Eigen::Index>(urdf_idx));
                if (options_.publish_velocity) {
                    pt.velocities[mpc_idx] =
                        qvel_cmd(6 + static_cast<Eigen::Index>(urdf_idx));
                }
            }
        }

        // Gripper
        pt.positions[20] = gripper_snapshot(0);
        pt.positions[21] = gripper_snapshot(1);
        if (options_.publish_velocity) {
            pt.velocities[20] = kGripperVelocity;
            pt.velocities[21] = kGripperVelocity;
        }

        // Base: transform to wheel center (map frame)
        const double yaw = std::atan2(state.base_rot(1, 0), state.base_rot(0, 0));
        const double cos_yaw = std::cos(yaw);
        const double sin_yaw = std::sin(yaw);

        // Position
        const double wheel_x = state.base_pos.x() + cos_yaw * options_.base_link_to_vehicle_x;
        const double wheel_y = state.base_pos.y() + sin_yaw * options_.base_link_to_vehicle_x;
        pt.positions[0] = wheel_x;
        pt.positions[1] = wheel_y;
        pt.positions[2] = yaw;

        // Base velocity
        if (options_.use_rm_ctrn_base_joints) {
            // ALWAYS filled, independent of options_.publish_velocity (which only gates the
            // arm/waist entries above).
            write_rm_ctrn_base_velocity(pt, qvel_cmd(0), qvel_cmd(1), qvel_cmd(5));
        } else if (options_.publish_velocity) {
            // Original base_x/y/yaw velocity: wheel-center velocity rotated to MAP frame
            const double vx_base = qvel_cmd(0);
            const double vy_base = qvel_cmd(1);
            const double w = qvel_cmd(5);

            // Rigid body velocity: v_vehicle = v_base + ω × r
            // In 2D: ω × [rx, 0, 0] = [0, w*rx, 0]
            // options_.base_link_to_vehicle_x = -0.04 → wheel center is 4cm BEHIND base_link
            const double v_wheel_local_x = vx_base;
            const double v_wheel_local_y = vy_base + w * options_.base_link_to_vehicle_x;

            pt.velocities[0] = cos_yaw * v_wheel_local_x - sin_yaw * v_wheel_local_y;
            pt.velocities[1] = sin_yaw * v_wheel_local_x + cos_yaw * v_wheel_local_y;
            pt.velocities[2] = w;
        }

        // Absolute source time: the downstream plays these against the wall
        // clock, so offset 0 here is "now" (see AbsolutePointTime). The caller
        // decides the origin and the contract, which is why neither is derived
        // from the point index here.
        if (absolute_point_time) {
            pt.time_from_start =
                AbsolutePointTime(publish_base_nanoseconds, time_offset_sec);
        } else {
            pt.time_from_start = rclcpp::Duration::from_seconds(time_offset_sec);
        }

        return pt;
    };

    // Publish either iteration trajectory or single final point
    if (active_cfg->publish_iteration_trajectory && !iteration_snapshots.empty()) {
        // publish_last_m_points <=0 (or >= total) means publish all points.
        const size_t total_points = iteration_snapshots.size();
        size_t start_index = 0;
        if (active_cfg->publish_last_m_points > 0 &&
            static_cast<size_t>(active_cfg->publish_last_m_points) < total_points) {
            start_index = total_points - static_cast<size_t>(active_cfg->publish_last_m_points);
        }

        // Publish the selected iteration results as trajectory.
        // The downstream plays these on an absolute timeline (cursor at
        // wall - playback_delay_sec), so the FIRST published point has to land on
        // the publish instant: the delay is sized for the publish->consume
        // latency, not for a preview horizon. Hence the offset is measured from
        // start_index, not from iteration 0 -- anchoring it at the rollout's
        // horizon (19*dt = 0.38 s) would make every batch due 0.445 s after it was
        // sent, while a new batch arrives every ~39 ms. The point *contents* are
        // still the trailing window; only the time they claim changes.
        for (size_t i = start_index; i < total_points; ++i) {
            const auto& snapshot = iteration_snapshots[i];
            const double time_offset =
                options_.exec_step_s * static_cast<double>(i - start_index);
            auto point = build_point(snapshot.state, snapshot.qvel_cmd, time_offset, true);
            // Chassis velocity window shift: window point k carries the chassis
            // velocity of iteration N+k instead of iteration i. Positions and
            // timestamps are deliberately untouched -- they stay the trailing
            // window's, only the velocity block moves.
            if (options_.use_rm_ctrn_base_joints && active_cfg->chassis_vel_start_iter >= 0) {
                const std::size_t source_index =
                    static_cast<std::size_t>(active_cfg->chassis_vel_start_iter) +
                    (i - start_index);
                if (source_index < iteration_base_vel.size()) {
                    const Eigen::Vector3d& v = iteration_base_vel[source_index];
                    write_rm_ctrn_base_velocity(point, v(0), v(1), v(2));
                }
            }
            mpc_msg.points.push_back(point);
        }
        LOG_INFO("Publishing iteration trajectory with %zu points (of %zu total)",
                 total_points - start_index, total_points);
    } else {
        // Publish only final result (single point)
        auto point = build_point(result.state, result.qvel_cmd, 0.0, true);
        // Same window shift on the single-point path. Here publish_last_m_points
        // does not take part: the window is one point wide, so N alone names the
        // iteration whose chassis velocity is published.
        if (options_.use_rm_ctrn_base_joints && active_cfg->chassis_vel_start_iter >= 0 &&
            static_cast<std::size_t>(active_cfg->chassis_vel_start_iter) <
                iteration_base_vel.size()) {
            const Eigen::Vector3d& v =
                iteration_base_vel[static_cast<std::size_t>(
                    active_cfg->chassis_vel_start_iter)];
            write_rm_ctrn_base_velocity(point, v(0), v(1), v(2));
        }
        mpc_msg.points.push_back(point);
    }

    // Acceleration-based smoothing post-process (insert midpoints until all
    // inter-frame accelerations satisfy limits). Only active for >=2 points.
    if (options_.enable_trajectory_smoothing) {
        SmoothTrajectoryAcceleration(mpc_msg);
    }

    WbcOutputPlan plan;
    // Same trajectory untrimmed: every refinement iteration, in order, so point i
    // is iteration i and time_from_start is (i+1)*time_step. Deliberately NOT run
    // through SmoothTrajectoryAcceleration — that inserts midpoints and would break
    // the 1:1 mapping between point index and iteration index. Shares mpc_msg's
    // stamp so consumers can align the two trajectories.
    // Also deliberately NOT run through the chassis_vel_start_iter shift: this
    // topic's contract is point i == iteration i, which is what makes it the
    // diagnostic view of the per-iteration chassis demand.
    if (active_cfg->publish_iteration_trajectory && !iteration_snapshots.empty()) {
        trajectory_msgs::msg::JointTrajectory full_msg;
        full_msg.header = mpc_msg.header;
        full_msg.joint_names = mpc_msg.joint_names;
        full_msg.points.reserve(iteration_snapshots.size());
        for (std::size_t i = 0; i < iteration_snapshots.size(); ++i) {
            const auto& snapshot = iteration_snapshots[i];
            full_msg.points.push_back(build_point(
                snapshot.state, snapshot.qvel_cmd, options_.exec_step_s * (i + 1), false));
        }
        plan.diagnostic = std::move(full_msg);
    }
    plan.command = std::move(mpc_msg);
    return plan;
}
}
