#include "embodied_robot_model/whole_body_ik.hpp"

#include "embodied_robot_model/nullspace_solver.hpp"
#include "embodied_robot_model/reference_task.hpp"
#include "embodied_robot_model/tracking_task.hpp"
#include "embodied_robot_model/utility.hpp"

#include <Eigen/Geometry>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifdef MORPHILOG_MODULE
#include "log_manager.h"
#endif

namespace embodied_robot_model {

namespace {

constexpr Eigen::Index kChassisVelocitySize = 6;
constexpr double kReferenceJointLimitMargin = 0.05;

bool HasTaskVelocity(const TaskProperty& task)
{
    return task.qvel.size() > 0;
}

Eigen::Index CommandSize(const RobotState& state, const WholeBodyIKOptions& options)
{
    return options.enable_chassis
        ? kChassisVelocitySize + state.qpos.size()
        : state.qpos.size();
}

void ValidatePositiveLimit(const double value, const char* name)
{
    if (!std::isfinite(value) || value <= 0.0) {
        throw std::invalid_argument(std::string(name) + " must be finite and positive");
    }
}

void ValidateCommandLimits(const WholeBodyIKCommandLimits& limits)
{
    ValidatePositiveLimit(
        limits.max_base_linear_velocity_mps, "max_base_linear_velocity_mps");
    ValidatePositiveLimit(
        limits.max_base_angular_velocity_radps, "max_base_angular_velocity_radps");
    // Acceleration limiting removed: base acceleration limits are no longer
    // validated or used.
}

void ValidateSolveOptions(
    const WholeBodyIKOptions& options,
    const std::vector<JointLimit>& joint_limits,
    const Eigen::Index joint_count,
    const double time_step)
{
    ValidateCommandLimits(options.command_limits);
    if (joint_limits.size() != static_cast<std::size_t>(joint_count)) {
        throw std::invalid_argument("WholeBodyIK joint limit dimension mismatch");
    }
    for (const JointLimit& limit : joint_limits) {
        ValidatePositiveLimit(limit.max_velocity_radps, "maxVelocityRadps");
        // Acceleration limiting removed: per-joint acceleration is no longer
        // validated or used.
    }
    ValidatePositiveLimit(options.base_x_jacobian_scale, "base_x_jacobian_scale");
    ValidatePositiveLimit(options.base_y_jacobian_scale, "base_y_jacobian_scale");
    ValidatePositiveLimit(options.base_yaw_jacobian_scale, "base_yaw_jacobian_scale");
    if (!options.joint_jacobian_scale.empty()) {
        if (options.joint_jacobian_scale.size() != static_cast<std::size_t>(joint_count)) {
            throw std::invalid_argument("joint_jacobian_scale dimension mismatch");
        }
        for (const double scale : options.joint_jacobian_scale) {
            ValidatePositiveLimit(scale, "joint_jacobian_scale");
        }
    }
    if (!std::isfinite(time_step) || time_step <= 0.0) {
        throw std::invalid_argument("WholeBodyIK time_step must be finite and positive");
    }
    if (!std::isfinite(options.feedforward_lead_time_s) ||
        options.feedforward_lead_time_s < 0.0) {
        throw std::invalid_argument(
            "feedforward_lead_time_s must be finite and non-negative");
    }
    // Only the degenerate direction is refused here. How much loop gain the
    // hardware can take is a deployment property, so the upper bound belongs to
    // the caller, not to the solver.
    if (!std::isfinite(options.iteration_step_scale) ||
        options.iteration_step_scale < 1.0) {
        throw std::invalid_argument(
            "iteration_step_scale must be finite and >= 1.0");
    }
}

double LimitScale(const double magnitude, const double limit)
{
    return magnitude > limit ? limit / magnitude : 1.0;
}


double VelocityScale(
    const Eigen::VectorXd& command,
    const WholeBodyIKOptions& options,
    const std::vector<JointLimit>& joint_limits)
{
    const WholeBodyIKCommandLimits& limits = options.command_limits;
    double scale = 1.0;
    Eigen::Index joint_start = 0;
    if (options.enable_chassis) {
        scale = std::min(
            scale,
            LimitScale(command.segment<3>(0).norm(),
                       limits.max_base_linear_velocity_mps));
        scale = std::min(
            scale,
            LimitScale(command.segment<3>(3).norm(),
                       limits.max_base_angular_velocity_radps));
        joint_start = kChassisVelocitySize;
    }
    for (Eigen::Index index = 0;
         index < static_cast<Eigen::Index>(joint_limits.size());
         ++index) {
        scale = std::min(
            scale,
            LimitScale(
                std::abs(command(joint_start + index)),
                joint_limits[static_cast<std::size_t>(index)].max_velocity_radps));
    }
    return scale;
}

Eigen::VectorXd ApplyCommandLimits(
    const Eigen::VectorXd& command,
    const RobotState& current_state,
    const WholeBodyIKOptions& options,
    const std::vector<JointLimit>& joint_limits,
    const double time_step)
{
    if (!command.allFinite()) {
        throw std::runtime_error("WholeBodyIK command contains non-finite values");
    }

    // Acceleration limiting removed: no longer scale the whole qvel_cmd based
    // on the per-cycle velocity delta. Only velocity (and position) limits apply.
    return command * VelocityScale(command, options, joint_limits);
}

void AppendTaskIfPresent(
    std::vector<TaskProperty>& tasks,
    TaskProperty task)
{
    if (HasTaskVelocity(task)) {
        tasks.push_back(std::move(task));
    }
}

void RecordTaskVelocity(
    const TaskProperty& task,
    const Eigen::Index command_size,
    Eigen::VectorXd& diagnostic_qvel)
{
    if (!HasTaskVelocity(task)) {
        return;
    }
    if (task.qvel.size() != command_size) {
        throw std::runtime_error("WholeBodyIK task diagnostic dimension mismatch");
    }
    diagnostic_qvel = task.qvel;
}

RobotState ClampReferenceStateToJointLimits(
    const RobotModel& robot_model,
    RobotState reference_state)
{
    const auto& limits = robot_model.GetActiveJointLimits();
    if (limits.size() != static_cast<std::size_t>(reference_state.qpos.size())) {
        throw std::invalid_argument("Reference state joint limit dimension mismatch");
    }

    for (Eigen::Index index = 0; index < reference_state.qpos.size(); ++index) {
        const JointLimit& limit =
            limits[static_cast<std::size_t>(index)];
        if (!limit.has_position_limits) {
            continue;
        }
        const double margin = std::min(
            kReferenceJointLimitMargin, 0.5 * (limit.upper - limit.lower));
        reference_state.qpos(index) = std::clamp(
            reference_state.qpos(index),
            limit.lower + margin,
            limit.upper - margin);
    }
    return reference_state;
}

std::vector<Eigen::Index> FindBlockedJoints(
    const RobotModel& robot_model,
    const RobotState& current_state,
    const Eigen::VectorXd& command,
    const WholeBodyIKOptions& options,
    const double time_step)
{
    const Eigen::Index offset = options.enable_chassis ? kChassisVelocitySize : 0;
    const auto& limits = robot_model.GetActiveJointLimits();
    std::vector<Eigen::Index> blocked;
    for (Eigen::Index i = 0; i < current_state.qpos.size(); ++i) {
        const JointLimit& limit = limits[static_cast<std::size_t>(i)];
        if (!limit.has_position_limits) {
            continue;
        }
        const double qpos = current_state.qpos(i);
        const double candidate = qpos + command(offset + i) * time_step;
        const bool beyond_upper = candidate > limit.upper;
        const bool beyond_lower = candidate < limit.lower;
        if (!beyond_upper && !beyond_lower) {
            continue;
        }
        // "Candidate is out of range" only means "hold this joint" when the step
        // would leave it at least as far outside as it already is. A joint that is
        // ALREADY outside its limit -- a stale limit, a calibration offset, or a
        // transient overshoot -- satisfies the plain test for every achievable
        // velocity, because coming back inside in a single step would need
        // |excess| / time_step, orders of magnitude past max_velocity_radps. Such a
        // joint was therefore pinned at zero velocity forever and silently lost its
        // degree of freedom (measured on recorded runs: Waist2 pinned in 94.5% of a
        // bag, Larm4 in 50.5%). Let a step that reduces the violation through, and
        // let ClampCommandToJointLimits() stop it exactly on the boundary instead.
        if (beyond_upper && candidate >= qpos) {
            blocked.push_back(i);
            continue;
        }
        if (beyond_lower && candidate <= qpos) {
            blocked.push_back(i);
            continue;
        }
    }
    return blocked;
}

// Legal states remain inside the range. An existing violation may hold or shrink
// at the solved velocity, capped by vmax; recovery can require several cycles.
// Never synthesize recovery on a zero or constrained command after task solving.
Eigen::VectorXd ClampCommandToJointLimits(
    const RobotModel& robot_model,
    const RobotState& current_state,
    const WholeBodyIKOptions& options,
    Eigen::VectorXd command,
    const double time_step)
{
    const Eigen::Index offset = options.enable_chassis ? kChassisVelocitySize : 0;
    const auto& limits = robot_model.GetActiveJointLimits();
    for (Eigen::Index i = 0; i < current_state.qpos.size(); ++i) {
        const JointLimit& limit = limits[static_cast<std::size_t>(i)];
        if (!limit.has_position_limits) {
            continue;
        }
        const double qpos = current_state.qpos(i);
        const double max_step = limit.max_velocity_radps * time_step;
        // Extending only to the current position permits hold/recovery without
        // manufacturing a recovery velocity that bypasses task constraints.
        const double clamped = std::clamp(
            qpos + command(offset + i) * time_step,
            std::min(qpos, limit.lower), std::max(qpos, limit.upper));
        // Bound the step, not the command: for a joint that is outside the limit the
        // step that reaches the boundary is |excess|, which on its own would be a
        // velocity far above max_velocity_radps. Capping the step makes such a joint
        // walk back at its own speed limit over a few cycles instead of snapping.
        command(offset + i) =
            std::clamp(clamped - qpos, -max_step, max_step) / time_step;
    }
    return command;
}

TaskProperty MakeJointLimitTask(
    const Eigen::Index command_size,
    const WholeBodyIKOptions& options,
    const std::vector<Eigen::Index>& blocked_joints)
{
    TaskProperty task;
    task.qvel = Eigen::VectorXd::Zero(command_size);
    task.jacobian = Eigen::MatrixXd::Zero(
        static_cast<Eigen::Index>(blocked_joints.size()), command_size);
    const Eigen::Index offset = options.enable_chassis ? kChassisVelocitySize : 0;
    for (Eigen::Index row = 0;
         row < static_cast<Eigen::Index>(blocked_joints.size());
         ++row) {
        task.jacobian(row, offset + blocked_joints[static_cast<std::size_t>(row)]) =
            1.0;
    }
    return task;
}

Eigen::VectorXd SolveTasksWithJointLimits(
    const RobotModel& robot_model,
    const RobotState& current_state,
    const std::vector<TaskProperty>& tasks,
    const WholeBodyIKOptions& options,
    const double time_step,
    const Eigen::Index command_size)
{
    const Eigen::VectorXd velocity_coordinate_scale =
        options.MakeVelocityCoordinateScale(current_state.qpos.size());
    Eigen::VectorXd command =
        NullspaceSolver().CompoundTask(tasks, velocity_coordinate_scale);
    // Loop gain, applied BEFORE any clamp. VelocityScale below shrinks the whole
    // command along one ray until the worst coordinate sits on its limit, so
    // scaling here cannot produce an over-limit command -- it only lets the solve
    // reach the limit surface sooner. Putting it after the clamps (as the deploy
    // node's velocity_gain does) is what breaks that invariant. FindBlockedJoints
    // likewise has to see the command that will actually run, or its one-step
    // reachability test is answering a question nobody asked.
    command *= options.iteration_step_scale;
    Eigen::VectorXd limited =
        ApplyCommandLimits(
            command,
            current_state,
            options,
            robot_model.GetActiveJointLimits(),
            time_step);
    std::vector<Eigen::Index> blocked_joints;
    const Eigen::Index joint_offset =
        options.enable_chassis ? kChassisVelocitySize : 0;

    int recompute_round = 0;
    while (true) {
        const std::vector<Eigen::Index> violations = FindBlockedJoints(
            robot_model, current_state, limited, options, time_step);

#ifdef MORPHILOG_MODULE
        if (!violations.empty() || !blocked_joints.empty()) {
            std::string viol_str;
            for (auto j : violations) {
                if (!viol_str.empty()) viol_str += ",";
                viol_str += std::to_string(j);
            }
            std::string blocked_str;
            for (auto j : blocked_joints) {
                if (!blocked_str.empty()) blocked_str += ",";
                blocked_str += std::to_string(j);
            }
            LOG_INFO("SolveTasksWithJointLimits round=%d violations=[%s] blocked=[%s]",
                      recompute_round, viol_str.c_str(), blocked_str.c_str());
        }
#endif

        bool added_joint = false;
        for (const Eigen::Index joint : violations) {
            if (std::find(
                    blocked_joints.begin(), blocked_joints.end(), joint) ==
                blocked_joints.end()) {
                blocked_joints.push_back(joint);
                added_joint = true;
            }
        }
        if (violations.empty()) {
            return ClampCommandToJointLimits(
                robot_model, current_state, options, std::move(limited), time_step);
        }
        if (!added_joint) {
            return ClampCommandToJointLimits(
                robot_model, current_state, options, std::move(limited), time_step);
        }

#ifdef MORPHILOG_MODULE
        LOG_INFO("SolveTasksWithJointLimits: recomputing with %zu blocked joints",
                  blocked_joints.size());
#endif
        recompute_round++;

        std::vector<TaskProperty> constrained_tasks = tasks;
        constrained_tasks.insert(
            constrained_tasks.begin(),
            MakeJointLimitTask(command_size, options, blocked_joints));
        command = NullspaceSolver().CompoundTask(
            constrained_tasks, velocity_coordinate_scale);
        command *= options.iteration_step_scale;
        limited = ApplyCommandLimits(
            command,
            current_state,
            options,
            robot_model.GetActiveJointLimits(),
            time_step);

        // Position limits are safety constraints. Acceleration limiting must not
        // reintroduce an outward velocity after the active-set solve fixed the
        // corresponding joint velocity to zero.
        for (const Eigen::Index joint : blocked_joints) {
            limited(joint_offset + joint) = 0.0;
        }
    }
}

RobotState IntegrateState(
    const RobotModel& robot_model,
    const RobotState& current_state,
    const Eigen::VectorXd& qvel_cmd,
    const WholeBodyIKOptions& options,
    const double time_step)
{
    RobotState next_state = current_state;
    next_state.qvel = Eigen::VectorXd::Zero(current_state.qpos.size());
    next_state.base_lin_vel = Eigen::Vector3d::Zero();
    next_state.base_ang_vel = Eigen::Vector3d::Zero();

    if (options.enable_chassis) {
        if (qvel_cmd.size() != kChassisVelocitySize + current_state.qpos.size()) {
            throw std::invalid_argument("WholeBodyIK full command dimension mismatch");
        }

        next_state.base_lin_vel = qvel_cmd.segment<3>(0);
        next_state.base_ang_vel = qvel_cmd.segment<3>(3);
        next_state.qvel = qvel_cmd.tail(current_state.qpos.size());
        next_state.base_pos +=
            current_state.base_rot * next_state.base_lin_vel * time_step;

        const double angle = next_state.base_ang_vel.norm() * time_step;
        if (angle > 1.0e-12) {
            const Eigen::Vector3d axis = next_state.base_ang_vel.normalized();
            next_state.base_rot =
                current_state.base_rot *
                Eigen::AngleAxisd(angle, axis).toRotationMatrix();
        }
    } else {
        if (qvel_cmd.size() != current_state.qpos.size()) {
            throw std::invalid_argument("WholeBodyIK joint command dimension mismatch");
        }
        next_state.qvel = qvel_cmd;
    }

    const std::vector<JointLimit>& limits =
        robot_model.GetActiveJointLimits();
    if (limits.size() != static_cast<std::size_t>(current_state.qpos.size())) {
        throw std::runtime_error("RobotModel joint limit dimension mismatch");
    }

    next_state.qpos = current_state.qpos;
    for (Eigen::Index i = 0; i < current_state.qpos.size(); ++i) {
        const double candidate = current_state.qpos(i) + next_state.qvel(i) * time_step;
        const JointLimit& limit = limits[static_cast<std::size_t>(i)];
        // A bounded inward command can require several steps to recover from an
        // existing violation. Do not discard it merely because this step remains
        // outside. Holding and outward steps retain the original stop semantics.
        const bool recovering =
            (current_state.qpos(i) > limit.upper && candidate < current_state.qpos(i) &&
             candidate >= limit.lower) ||
            (current_state.qpos(i) < limit.lower && candidate > current_state.qpos(i) &&
             candidate <= limit.upper);
        if (limit.has_position_limits && !recovering &&
            (candidate > limit.upper || candidate < limit.lower)) {
            next_state.qvel(i) = 0.0;
            continue;
        }
        next_state.qpos(i) = candidate;
    }
    return next_state;
}

}  // namespace

WholeBodyIK::WholeBodyIK(const RobotModelOptions& options)
    : robot_model_(options)
    , collision_task_(robot_model_)
{
}

const RobotModel& WholeBodyIK::GetRobotModel() const
{
    return robot_model_;
}

RobotModel& WholeBodyIK::GetRobotModel()
{
    return robot_model_;
}

void WholeBodyIK::SetESDFMap(const ESDFMap* esdf_map)
{
    collision_task_.SetESDFMap(esdf_map);
}

WholeBodyIKResult WholeBodyIK::Solve(
    const WholeBodyIKRequest& request,
    const CollisionAvoidanceOptions& collision_options)
{
    ValidateSolveOptions(
        request.options,
        robot_model_.GetActiveJointLimits(),
        request.current_state.qpos.size(),
        request.time_step);
    const Eigen::Index command_size = CommandSize(request.current_state, request.options);
    RobotState current_state = request.current_state;
    if (current_state.qvel.size() == 0 && current_state.qpos.size() > 0) {
        current_state.qvel = Eigen::VectorXd::Zero(current_state.qpos.size());
    }
    std::vector<TaskProperty> tasks;
    tasks.reserve(3);
    WholeBodyIKTaskDiagnostics diagnostics;
    diagnostics.qvel_collision_avoid = Eigen::VectorXd::Zero(command_size);
    diagnostics.qvel_track = Eigen::VectorXd::Zero(command_size);
    diagnostics.qvel_reference = Eigen::VectorXd::Zero(command_size);

    const RobotKinematicsSnapshot kinematics =
        robot_model_.ComputeKinematics(current_state);
    std::vector<TaskProperty> collision_tasks =
        collision_task_.Compute(kinematics, request.options, collision_options);
    for (TaskProperty& task : collision_tasks) {
        task.weight = request.options.collision_avoidance_weight;
        task.qvel *= task.weight;
        RecordTaskVelocity(task, command_size, diagnostics.qvel_collision_avoid);
        AppendTaskIfPresent(tasks, std::move(task));
    }
    diagnostics.self_collision_contacts =
        collision_task_.GetLastSelfCollisionDiagnostics();

    TrackingTask tracking_task(robot_model_);
    TaskProperty tracking = tracking_task.Track(
        kinematics,
        request.target_poses,
        request.options,
        request.target_velocities);
    tracking.weight = request.options.tracking_weight;
    tracking.qvel *= tracking.weight;
    RecordTaskVelocity(tracking, command_size, diagnostics.qvel_track);
    AppendTaskIfPresent(tasks, std::move(tracking));

    if (request.reference_state.qpos.size() > 0) {
        ReferenceTask reference_task;
        const RobotState safe_reference_state =
            ClampReferenceStateToJointLimits(robot_model_, request.reference_state);
        WholeBodyIKOptions reference_options = request.options;
        if (reference_options.enable_waist_list.empty()) {
            reference_options.enable_waist_list =
                robot_model_.GetReferenceJointEnabledMask();
        }
        TaskProperty reference = reference_task.Compute(
            current_state,
            safe_reference_state,
            reference_options);
        reference.weight = request.options.reference_weight;
        reference.qvel *= reference.weight;
        RecordTaskVelocity(reference, command_size, diagnostics.qvel_reference);
        AppendTaskIfPresent(tasks, std::move(reference));
    }

    WholeBodyIKResult result;
    result.task_diagnostics = std::move(diagnostics);
    if (tasks.empty()) {
        result.qvel_cmd = ApplyCommandLimits(
            Eigen::VectorXd::Zero(command_size),
            current_state,
            request.options,
            robot_model_.GetActiveJointLimits(),
            request.time_step);
    } else {
        result.qvel_cmd = SolveTasksWithJointLimits(
            robot_model_,
            current_state,
            tasks,
            request.options,
            request.time_step,
            command_size);
    }
    if (request.options.enable_chassis) {
        ApplyPlanarChassisConstraint(result.qvel_cmd);
    }
    result.state =
        IntegrateState(
            robot_model_,
            current_state,
            result.qvel_cmd,
            request.options,
            request.time_step);
    return result;
}

}  // namespace embodied_robot_model
