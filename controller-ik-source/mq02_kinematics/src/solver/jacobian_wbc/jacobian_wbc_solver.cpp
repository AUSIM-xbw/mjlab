#include "solver/jacobian_wbc/jacobian_wbc_solver.h"

#include <cmath>
#include <chrono>

namespace ik {
using namespace embodied_robot_model;
namespace {
void positive(double value, const char* name)
{
    if (!std::isfinite(value) || value <= 0.0) throw std::invalid_argument(name);
}
}  // namespace

InitResult JacobianWbcSolver::initialize(const SolverInit& request)
{
    const auto options = std::dynamic_pointer_cast<const JacobianOptions>(request.options);
    if (!options) throw std::invalid_argument("Jacobian options required");
    if (options->iterations < 1 || options->alternate_period < 1) {
        throw std::invalid_argument("iterations and alternate_period must be positive");
    }
    positive(options->integration_dt, "integration_dt must be finite and positive");
    positive(options->lazy_base_dt, "lazy_base_dt must be finite and positive");
    positive(options->velocity_gain, "velocity_gain must be finite and positive");
    if (!std::isfinite(options->drift_correction_gain) || options->drift_correction_gain < 0.0 ||
        options->drift_correction_gain > 1.0) throw std::invalid_argument("invalid drift correction gain");
    LazyBaseFilter validation;
    validation.Configure(options->lazy_options);
    auto model = std::make_unique<WholeBodyIK>(options->model);
    options_ = *options;
    model_ = std::move(model);
    clearSession({"init"});
    SolverCapabilities capabilities;
    capabilities.backend = Backend::Jacobian;
    capabilities.requirements.id = request.id;
    capabilities.input_schemas = {"jacobian_cartesian_tasks"};
    capabilities.waist_types = {"model_defined"};
    capabilities.periodic_step = true;
    auto description = std::make_shared<JacobianModelDescription>();
    const auto& robot = model_->GetRobotModel();
    description->joint_names = robot.GetActiveJointNames();
    description->body_state_names = robot.GetActiveJointBodyStateNames();
    description->reference_state = robot.MakeReferenceState();
    description->zero_state = robot.MakeZeroState();
    return {SolverStatus::Ready, capabilities, {}, description};
}

ResetResult JacobianWbcSolver::clearSession(const ResetContext&)
{
    reset_pending_ = true;
    reset_proposal_.reset();
    if (model_) model_->SetESDFMap(nullptr);
    return {SolverStatus::Ready, {}};
}

SolverResult JacobianWbcSolver::solve(const PreparedFrame& frame, const SolverContext& context)
{
    const auto input = std::dynamic_pointer_cast<const JacobianInput>(frame.payload);
    if (!input) throw std::invalid_argument("Jacobian input required");
    const auto previous = std::dynamic_pointer_cast<const JacobianState>(context.published);
    if (context.published && !previous) throw std::invalid_argument("Jacobian history required");
    if (reset_pending_ && context.published && context.published == reset_proposal_) {
        reset_pending_ = false;
        reset_proposal_.reset();
    }
    auto request = input->request;
    positive(request.time_step, "request time_step must be finite and positive");
    const auto joint_count = static_cast<Eigen::Index>(model_->GetRobotModel().GetActiveJointNames().size());
    const auto& measured = request.current_state;
    if (measured.qpos.size() != joint_count || measured.qvel.size() != joint_count ||
        !measured.qpos.allFinite() || !measured.qvel.allFinite() || !measured.base_pos.allFinite() ||
        !measured.base_rot.allFinite() || !measured.base_lin_vel.allFinite() || !measured.base_ang_vel.allFinite() ||
        request.target_poses.empty()) throw std::invalid_argument("invalid complete WBC input state or empty targets");
    if (input->chassis_target && (!options_.lazy_base || !input->chassis_target->allFinite())) {
        throw std::invalid_argument("explicit chassis target requires lazy base and finite x/y/yaw");
    }
    // Hold the shared snapshot throughout all iterations. Clear the raw borrowed
    // pointer on every exit, including exceptions, before the snapshot can die.
    model_->SetESDFMap(input->environment.get());
    struct Unbind {
        WholeBodyIK& model;
        ~Unbind() { model.SetESDFMap(nullptr); }
    } unbind{*model_};
    auto collision = input->collision;
    if (!input->environment) collision.enable_environment = false;
    request.options.command_limits = model_->GetRobotModel().GetCommandLimits();
    const bool chassis_enabled = request.options.enable_chassis;
    LazyBaseFilter filter;
    filter.Configure(options_.lazy_options);
    auto proposal = std::make_shared<JacobianState>();
    if (options_.lazy_base) {
        const double yaw = std::atan2(measured.base_rot(1, 0), measured.base_rot(0, 0));
        if (options_.persist_lazy_base && previous && previous->lazy_base && !reset_pending_) {
            filter.RestoreState(*previous->lazy_base);
            filter.NudgeFilteredPoseToward(measured.base_pos.x(), measured.base_pos.y(), yaw,
                                          options_.drift_correction_gain);
        } else filter.InitFrom(measured.base_pos.x(), measured.base_pos.y(), yaw);
    }
    auto output = std::make_shared<JacobianOutput>();
    RobotState state = measured;
    for (int iter = 0; iter < options_.iterations; ++iter) {
        const bool full_body = chassis_enabled && !input->chassis_target &&
            (!options_.lazy_base || !options_.alternate ||
             ((iter / options_.alternate_period) % 2 == 0));
        request.options.enable_chassis = full_body;
        request.current_state = state;
        const auto started = std::chrono::steady_clock::now();
        auto solved = model_->Solve(request, collision);
        const double solve_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - started).count();
        output->total_solve_ms += solve_ms;
        const Eigen::VectorXd velocity = solved.qvel_cmd * options_.velocity_gain;
        const Eigen::Index offset = full_body ? 6 : 0;
        if (velocity.size() != offset + joint_count || !velocity.allFinite()) {
            throw std::runtime_error("WBC returned invalid velocity");
        }
        Eigen::VectorXd snapshot = Eigen::VectorXd::Zero(6 + joint_count);
        if (options_.lazy_base && chassis_enabled) {
            const auto filtered = input->chassis_target
                ? filter.UpdateTarget((*input->chassis_target)[0], (*input->chassis_target)[1],
                                      (*input->chassis_target)[2], options_.lazy_base_dt)
                : filter.Update(full_body ? velocity[0] : 0.0, full_body ? velocity[1] : 0.0,
                                full_body ? velocity[5] : 0.0, options_.lazy_base_dt);
            if (options_.persist_lazy_base && iter == 0) proposal->lazy_base = filter.SaveState();
            state.base_pos = Eigen::Vector3d(filtered.world_x, filtered.world_y, state.base_pos.z());
            state.base_rot = Eigen::AngleAxisd(filtered.world_yaw, Eigen::Vector3d::UnitZ()).toRotationMatrix();
            snapshot[0] = filtered.body_vx;
            snapshot[1] = filtered.body_vy;
            snapshot[5] = filtered.body_wz;
            state.base_lin_vel = Eigen::Vector3d(filtered.body_vx, filtered.body_vy,
                                                 full_body ? velocity[2] : 0.0);
            state.base_ang_vel = Eigen::Vector3d(0.0, 0.0, filtered.body_wz);
        } else if (full_body) {
            state.base_pos += state.base_rot * velocity.head<3>() * options_.integration_dt;
            const Eigen::Vector3d angular = velocity.segment<3>(3);
            const double angle = angular.norm() * options_.integration_dt;
            if (angle > 1e-9) state.base_rot *= Eigen::AngleAxisd(angle, angular.normalized()).toRotationMatrix();
            snapshot.head<6>() = velocity.head<6>();
            state.base_lin_vel = velocity.head<3>();
            state.base_ang_vel = angular;
        } else {
            state.base_lin_vel.setZero();
            state.base_ang_vel.setZero();
        }
        state.qpos += velocity.tail(joint_count) * options_.integration_dt;
        state.qvel = velocity.tail(joint_count);
        snapshot.tail(joint_count) = state.qvel;
        if (!state.qpos.allFinite() || !state.base_pos.allFinite() || !state.base_rot.allFinite()) {
            throw std::runtime_error("non-finite integrated WBC state");
        }
        output->iterations.push_back({state, snapshot, solve_ms});
        output->base_velocities.emplace_back(snapshot[0], snapshot[1], snapshot[5]);
        output->selected = std::move(solved);
        output->selected.state = state;
        output->selected.qvel_cmd = snapshot;
    }
    SolverResult result;
    result.status = SolverStatus::Ready;
    result.output = output;
    result.proposed_state = proposal;
    if (reset_pending_) reset_proposal_ = proposal;
    return result;
}

}  // namespace ik
