#include "solver/skeleton_wbc/skeleton_wbc_solver.h"

namespace ik {

InitResult SkeletonWbcSolver::initialize(const SolverInit& request)
{
    const auto options = std::dynamic_pointer_cast<const SkeletonOptions>(request.options);
    if (!options) throw std::invalid_argument("skeleton options required");
    if (!std::isfinite(options->solve_options.theta_step) || options->solve_options.theta_step <= 0.0f) {
        throw std::invalid_argument("skeleton theta_step must be finite and positive");
    }
    if (options->solve_options.mode != analytic_ik_service::RetargetSolverMode::Theta &&
        options->solve_options.mode != analytic_ik_service::RetargetSolverMode::ChassisWaist) {
        throw std::invalid_argument("unsupported Skeleton solver mode");
    }
    auto model = std::make_unique<WholeBodyKinematic>(YAML::Clone(options->config));
    if (model->pWaistKine->waistType != WaistType::kLift) {
        throw std::invalid_argument("Skeleton backend supports lift waist only");
    }
    if (options->reset_home) {
        model->pWaistKine->validateCommandPosition(*options->reset_home, "reset_home_waist_qpos");
    }
    model_ = std::move(model);
    options_ = options->solve_options;
    mapping_ = options->mapping;
    clearSession({"init"});
    SolverCapabilities capabilities;
    capabilities.backend = Backend::Skeleton;
    capabilities.requirements.id = request.id;
    capabilities.input_schemas = {"skeleton_mapped"};
    if (mapping_) capabilities.input_schemas.push_back("human_motion_capture");
    capabilities.waist_types = {"lift"};
    auto description = std::make_shared<WaistIoDescription>();
    description->lift = true;
    description->direction = model_->pWaistKine->waistJointDirection;
    description->output_sign = model_->pWaistKine->waistJointOutputSign;
    return {SolverStatus::Ready, capabilities, {}, description};
}

ResetResult SkeletonWbcSolver::clearSession(const ResetContext&)
{
    reset_pending_ = true;
    reset_proposal_.reset();
    mapper_.reset();
    if (mapping_) {
        auto mapper = std::make_unique<analytic_ik_service::Human2RobotRetarget>();
        const auto result = mapper->initialize(*mapping_);
        if (!result.ok) throw std::invalid_argument(result.message);
        mapper_ = std::move(mapper);
    }
    return {SolverStatus::Ready, {}};
}

SolverResult SkeletonWbcSolver::solve(const PreparedFrame& frame, const SolverContext& context)
{
    const auto input = std::dynamic_pointer_cast<const SkeletonInput>(frame.payload);
    if (!input || input->human.has_value() == input->mapped.has_value()) {
        throw std::invalid_argument("exactly one human or mapped Skeleton input required");
    }
    auto previous = std::dynamic_pointer_cast<const SkeletonState>(context.published);
    if (context.published && !previous) throw std::invalid_argument("Skeleton history required");
    if (reset_pending_ && context.published && context.published == reset_proposal_) {
        reset_pending_ = false;
        reset_proposal_.reset();
    }
    auto state = std::make_shared<SkeletonState>();
    if (previous && !reset_pending_) *state = *previous;
    human2robot::AnalyticIKInput target;
    auto output = std::make_shared<SkeletonOutput>();
    if (input->mapped) target = *input->mapped;
    else {
        if (!mapper_) throw std::invalid_argument("human mapping was not configured");
        const auto mapped = mapper_->retarget(*input->human, input->measured_odom);
        if (!mapped.ikInput) {
            SolverResult result;
            result.status = SolverStatus::InvalidInput;
            const auto& errors = mapped.diagnostics.errors;
            result.message = errors.empty() ? "human mapping did not produce an IK input"
                : errors.front().context + ": " + errors.front().message;
            return result;
        }
        target = *mapped.ikInput;
        output->constraints = mapped.robotConstraints;
    }
    output->solution = analytic_ik_service::solveRetargetFrame(*model_, target, options_, state->retarget);
    SolverResult result;
    result.output = output;
    if (!output->solution.valid) {
        result.status = SolverStatus::Failed;
        result.message = output->solution.error;
        return result;
    }
    state->retarget.commit(output->solution);  // proposal copy only
    result.status = SolverStatus::Ready;
    result.proposed_state = state;
    if (reset_pending_) reset_proposal_ = state;
    return result;
}

}  // namespace ik
