#include "solver/analytic_ik/hotel/hotel_analytic_solver.h"
#include "common/robot_model/transform_utils.h"

#include <cmath>
#include <limits>

namespace ik {
namespace {
constexpr Preprocess::TimeNs kInitialAge = 200000000;
constexpr Preprocess::TimeNs kResyncAge = 100000000;
constexpr float kThetaStep = 0.05f;

bool complete(const AnalyticFeedback& feedback)
{
    return feedback.qpos.size() == 17 && feedback.qpos.allFinite();
}
bool fresh(const AnalyticFeedback& feedback, Preprocess::TimeNs now, Preprocess::TimeNs age)
{
    return complete(feedback) && feedback.latest_message_valid &&
        feedback.received_steady_ns >= 0 && now >= feedback.received_steady_ns &&
        now - feedback.received_steady_ns <= age;
}
auto timePoint(Preprocess::TimeNs value)
{
    return std::chrono::steady_clock::time_point(std::chrono::nanoseconds(value));
}
SolverResult failure(SolverStatus status, const std::string& message)
{
    SolverResult result;
    result.status = status;
    result.message = message;
    return result;
}
}  // namespace

InitResult HotelAnalyticSolver::initialize(const SolverInit& request)
{
    const auto options = std::dynamic_pointer_cast<const AnalyticOptions>(request.options);
    if (!options) throw std::invalid_argument("analytic options required");
    // Clone YAML handles before constructing models: the caller can reuse/mutate
    // its config without changing this instance after successful initialization.
    const auto root = YAML::Clone(options->config);
    auto model = std::make_unique<WholeBodyKinematic>(root);
    if (!root[options->general_section]) throw std::invalid_argument("missing general section");
    auto config = loadGeneralConfig(root[options->general_section],
        model->pWaistKine->waistType == WaistType::kRotation);
    const bool passive = config.waist_control_mode_explicit
        ? config.waist_control_mode == "operator_passive" : model->waistIkEnabled();
    const bool hold = config.waist_control_mode_explicit && config.waist_control_mode == "hold";
    if (config.waist_control_mode_explicit && !passive && !hold &&
        config.waist_control_mode != "operator_active") {
        throw std::invalid_argument("unsupported waist_control_mode");
    }
    if (passive && (!model->waistIkEnabled() || config.target_pose_arms_in_arm_base_link)) {
        throw std::invalid_argument("passive IK requires enabled waist sampling and body targets");
    }
    model->pWaistKine->validateCommandPosition(config.reset_home_waist_qpos, "reset_home_waist_qpos");
    for (std::size_t side = 0; side < 2; ++side) {
        const auto calibration = root[side == 0 ? "left_arm" : "right_arm"]["target_pose_link8_T_ee"];
        if (!calibration.IsSequence() || calibration.size() != 4) {
            throw std::invalid_argument("analytic control-point calibration must be a 4x4 matrix");
        }
        Eigen::Matrix4f matrix;
        for (int row = 0; row < 4; ++row) {
            if (!calibration[row].IsSequence() || calibration[row].size() != 4) {
                throw std::invalid_argument("analytic control-point calibration row must have four entries");
            }
            for (int column = 0; column < 4; ++column) matrix(row, column) = calibration[row][column].as<float>();
        }
        if (!matrix.allFinite() || std::abs(matrix.determinant()) < 1e-8f) {
            throw std::invalid_argument("analytic control-point calibration must be finite and invertible");
        }
        wrist_to_control_[side] = matrix.inverse();
    }
    config_ = config;
    model_ = std::move(model);
    passive_ = passive;
    hold_ = hold;
    lift_ = model_->pWaistKine->waistType == WaistType::kLift;
    active_lift_ = lift_ && !hold_ && config_.waist1_mode == Waist1Mode::kActive;
    if (lift_ && !hold_ && !passive_ && config_.waist1_mode == Waist1Mode::kPassive) {
        throw std::invalid_argument("waist1_mode passive requires operator_passive or global hold");
    }
    sample_axes_ = {lift_ ? !hold_ && config_.waist1_mode == Waist1Mode::kPassive
                         : config_.waist1_enabled,
                    config_.waist2_enabled, config_.waist3_enabled};
    const auto& direction = model_->pWaistKine->waistJointDirection;
    const auto& sign = model_->pWaistKine->waistJointOutputSign;
    for (std::size_t i = 0; i < 3; ++i) {
        home_geometry_[i] = config_.reset_home_waist_qpos[i] / direction[i];
        home_publish_[i] = home_geometry_[i] / sign[i];
    }
    attraction_.reset();
    if (config_.attraction_target_waist_explicit) {
        attraction_ = waistCommandToKinematic(config_.attraction_target_waist, direction);
        model_->validateWaistAttractionTarget(*attraction_);
    }
    clearSession({"init"});
    SolverCapabilities capabilities;
    capabilities.backend = Backend::Analytic;
    capabilities.requirements.id = request.id;
    capabilities.input_schemas = {"analytic_calibrated_pose"};
    capabilities.waist_types = {lift_ ? "lift" : "rotation"};
    auto description = std::make_shared<WaistIoDescription>();
    auto geometry = std::make_shared<AnalyticFeedbackGeometry>();
    geometry->waist = model_->pWaistKine->feedbackGeometry();
    geometry->arms = {model_->pLeftArmKine->feedbackGeometry(), model_->pRightArmKine->feedbackGeometry()};
    for (int side=0;side<2;++side)
        geometry->arm_base_to_shoulder[side] = WholeBodyKinematic::armBaseLinkToShoulderTransform(side==0).cast<double>();
    description->feedback_geometry = geometry;

    description->lift = lift_;
    description->direction = model_->pWaistKine->waistJointDirection;
    description->output_sign = model_->pWaistKine->waistJointOutputSign;
    return {SolverStatus::Ready, capabilities, {}, description};
}

ResetResult HotelAnalyticSolver::clearSession(const ResetContext& context)
{
    held_ = {};
    return_gate_.clear();
    resync_.clear();
    initial_sync_ = true;
    reset_seed_.reset();
    sync_proposal_.reset();
    sync_source_.clear();
    if (context.input) {
        const auto input = std::dynamic_pointer_cast<const AnalyticResetInput>(context.input);
        if (!input) throw std::invalid_argument("analytic reset feedback required");
        AnalyticState state;
        if (!seedFromFeedback(input->feedback, input->steady_now_ns, kInitialAge, state,
                              input->home_joints ? &*input->home_joints : nullptr)) {
            return {SolverStatus::WaitingFeedback, "reset theta recovery requires fresh complete feedback"};
        }
        if (input->published_waist_input) {
            for (std::size_t i = 0; i < 3; ++i) {
                const float value = (*input->published_waist_input)[i];
                if (!std::isfinite(value)) throw std::invalid_argument("non-finite reset waist command");
                state.waist[i] = value * model_->pWaistKine->waistJointOutputSign[i]
                    / model_->pWaistKine->waistJointDirection[i];
            }
            state.active_lift_command = (*input->published_waist_input)[0]
                * model_->pWaistKine->waistJointOutputSign[0];
        }
        reset_seed_ = state;
        initial_sync_ = false;
    }
    return {SolverStatus::Ready, {}};
}

bool HotelAnalyticSolver::seedFromFeedback(const AnalyticFeedback& feedback,
    Preprocess::TimeNs now, Preprocess::TimeNs max_age, AnalyticState& state,
    const std::array<Eigen::VectorXf, 2>* home) const
{
    if (!fresh(feedback, now, max_age)) return false;
    Eigen::VectorXf left_joints = home ? (*home)[0] : feedback.qpos.segment(3, 7).eval();
    Eigen::VectorXf right_joints = home ? (*home)[1] : feedback.qpos.segment(10, 7).eval();
    auto left = model_->pLeftArmKine->recoverThetaSeedFromJoint(left_joints);
    auto right = model_->pRightArmKine->recoverThetaSeedFromJoint(right_joints);
    if (home && left.status == ThetaSeedRecoveryStatus::StraightRecovered) {
        left = model_->pLeftArmKine->recoverThetaSeedFromJoint(feedback.qpos.segment(3, 7));
    }
    if (home && right.status == ThetaSeedRecoveryStatus::StraightRecovered) {
        right = model_->pRightArmKine->recoverThetaSeedFromJoint(feedback.qpos.segment(10, 7));
    }
    const auto valid = [](const ThetaSeedRecoveryResult& result) {
        return std::isfinite(result.theta) &&
            (result.status == ThetaSeedRecoveryStatus::Resolved ||
             result.status == ThetaSeedRecoveryStatus::StraightRecovered);
    };
    if (!valid(left) || !valid(right)) return false;
    const auto& params = model_->solverParams();
    state = AnalyticState{};
    state.continuity.maxJointStep = model_->armContinuityMaxJointStep();
    state.theta = {projectEquivalentAngleToRange(left.theta,
        params.recommendedLeftThetaMin, params.recommendedLeftThetaMax),
        projectEquivalentAngleToRange(right.theta,
        params.recommendedRightThetaMin, params.recommendedRightThetaMax)};
    if (!std::isfinite(state.theta[0]) || !std::isfinite(state.theta[1])) return false;
    for (std::size_t i = 0; i < 3; ++i) {
        state.waist[i] = feedback.qpos[i] / model_->pWaistKine->waistJointDirection[i];
    }
    state.seeds_initialized = true;
    state.active_lift_command = feedback.qpos[0];
    return true;
}

SolverResult HotelAnalyticSolver::solve(const PreparedFrame& frame, const SolverContext& context)
{
    const auto input = std::dynamic_pointer_cast<const AnalyticInput>(frame.payload);
    if (!input) return failure(SolverStatus::InvalidInput, "analytic input required");
    const auto previous = std::dynamic_pointer_cast<const AnalyticState>(context.published);
    if (context.published && !previous) return failure(SolverStatus::InvalidInput, "analytic history required");
    if (context.steady_now_ns < 0 || input->received_steady_ns < 0) {
        return failure(SolverStatus::InvalidInput, "negative steady time");
    }
    for (std::size_t i = 0; i < 2; ++i) {
        if (input->enabled[i] && !input->targets[i].allFinite()) {
            return failure(SolverStatus::InvalidInput, "enabled arm target must be finite");
        }
    }
    if ((input->waist_height && !std::isfinite(*input->waist_height)) ||
        (input->waist_orientation_valid && !input->waist_orientation.allFinite())) {
        return failure(SolverStatus::InvalidInput, "waist target must be finite");
    }
    if (sync_proposal_ && context.published == sync_proposal_) {
        initial_sync_ = false;
        reset_seed_.reset();
        resync_[sync_source_] = false;
        sync_proposal_.reset();
    }
    const auto& source = frame.input.ticket.source;
    auto [gate_it, inserted] = return_gate_.try_emplace(source, model_->solverParams().waistIk);
    (void) inserted;
    auto& gate = gate_it->second;
    if (frame.input.events & (Preprocess::InvalidHand | Preprocess::Released | Preprocess::InputClosed)) {
        gate.reset();
    }
    if (passive_) {
        gate.beginTarget(input->enabled, input->interrupted, timePoint(input->received_steady_ns),
            {input->targets[0].block<3, 1>(0, 3), input->targets[1].block<3, 1>(0, 3)},
            model_->waistSelectionHistoryTimeoutSec());
    }
    auto& resync = resync_[source];
    resync = resync || input->resync_required || (frame.input.events & Preprocess::Interrupted);
    const bool any = input->enabled[0] || input->enabled[1];
    if (!any) held_ = {};
    if (!complete(input->feedback)) {
        gate.reset();
        return failure(SolverStatus::WaitingFeedback, "complete body feedback required");
    }

    AnalyticState state = reset_seed_ ? *reset_seed_ : previous ? *previous : AnalyticState{};
    const bool initialize = initial_sync_ || (!reset_seed_ && (!previous || !previous->seeds_initialized));
    const bool synchronize = resync || (initialize && any);
    if (synchronize) {
        if (!seedFromFeedback(input->feedback, context.steady_now_ns,
                              resync ? kResyncAge : kInitialAge, state)) {
            gate.reset();
            return failure(SolverStatus::WaitingFeedback, "fresh valid feedback and both theta seeds required");
        }
        held_ = {};
        gate.reset();
        // Do not mark this synchronized until a proposal is supplied as published
        // history on a later call; dropped/failed sends cannot become references.
    } else if (!previous && !reset_seed_) {
        state.continuity.maxJointStep = model_->armContinuityMaxJointStep();
        for (std::size_t i = 0; i < 3; ++i) {
            state.waist[i] = input->feedback.qpos[i] / model_->pWaistKine->waistJointDirection[i];
        }
        state.active_lift_command = input->feedback.qpos[0];
    }
    auto output = std::make_shared<HotelAnalyticOutput>();
    const auto& direction = model_->pWaistKine->waistJointDirection;
    const auto& sign = model_->pWaistKine->waistJointOutputSign;
    std::array<float, 3> measured;
    for (std::size_t i = 0; i < 3; ++i) measured[i] = input->feedback.qpos[i] / direction[i];
    // Normalize original hand points with the same measured waist as this step.
    // This precedes held-target completion and candidate selection: a failed arm
    // may still provide valid head interest, while a held arm never does.
    std::array<Eigen::Matrix4f, 2> shoulders = {
        Eigen::Matrix4f::Identity(), Eigen::Matrix4f::Identity()};
    if (config_.target_pose_arms_in_arm_base_link) {
        auto waist = measured;
        Eigen::Matrix4f body_t_waist;
        model_->pWaistKine->forward(waist[0], waist[1], waist[2],
            shoulders[0], shoulders[1], body_t_waist);
    }
    for (std::size_t side = 0; side < 2; ++side) {
        if (!input->enabled[side] || !input->targets[side].allFinite() ||
            !input->raw_hand_positions[side].allFinite()) continue;
        Eigen::Matrix4f raw = Eigen::Matrix4f::Identity();
        raw.block<3, 1>(0, 3) = input->raw_hand_positions[side];
        if (config_.target_pose_arms_in_arm_base_link) {
            raw = shoulders[side] * WholeBodyKinematic::armBaseTargetToShoulderTarget(raw, side == 0);
        }
        output->body_hand_positions[side] = raw.block<3, 1>(0, 3);
    }
    output->geometry_waist = measured;
    auto targets = input->targets;
    auto enabled = input->enabled;
    bool held_ready = true;
    if (passive_ && any) {
        for (std::size_t side = 0; side < 2; ++side) {
            if (enabled[side]) { held_[side].reset(); continue; }
            if (!held_[side]) {
                Eigen::Matrix4f target;
                if (fresh(input->feedback, context.steady_now_ns, kInitialAge) &&
                    model_->forwardBodyTargetPose(input->feedback.qpos.segment(3 + 7 * side, 7),
                        side == 0, measured[0], measured[1], measured[2], target)) {
                    held_[side] = target;
                } else {
                    held_ready = false;
                }
            }
            if (held_[side]) {
                targets[side] = *held_[side];
                enabled[side] = true;
                output->held_target[side] = true;
            }
        }
    } else {
        held_ = {};
        if (!passive_) {
            state.waist_history.reset();
            for (auto& item : return_gate_) item.second.reset();
        }
    }
    auto waist = measured;
    if (passive_) {
        for (std::size_t i = 0; i < 3; ++i) waist[i] = sample_axes_[i] ? state.waist[i] : home_geometry_[i];
        if (active_lift_) waist[0] = measured[0];
    } else if (hold_) {
        waist = home_publish_;
    } else {
        if (lift_ && input->waist_height) waist[0] = *input->waist_height;
        if (input->waist_orientation_valid) {
            if (lift_) std::tie(waist[1], waist[2]) = bodyWaistRotationToPitchYaw(input->waist_orientation);
            else {
                float roll;
                std::tie(roll, waist[1], waist[0]) = bodyWaistRotationToRollPitchYaw(input->waist_orientation);
                waist[2] = 0.0f;
            }
        }
    }
    const bool hold_lift = lift_ && (hold_ || config_.waist1_mode == Waist1Mode::kHold ||
                                    config_.waist1_mode == Waist1Mode::kDisabled);
    for (std::size_t i = 0; i < 3; ++i) {
        const bool fixed = i == 0 ? (lift_ ? hold_lift : !sample_axes_[0]) : !sample_axes_[i];
        if (fixed) waist[i] = passive_ ? home_geometry_[i] : home_publish_[i];
        output->waist_valid[i] = hold_ || (i == 0 && lift_ ? !active_lift_ || input->waist_height.has_value()
            : passive_ || !sample_axes_[i] || input->waist_orientation_valid);
    }
    if (passive_) state.waist_history.beginTarget(enabled, timePoint(context.steady_now_ns),
                                                  model_->waistSelectionHistoryTimeoutSec());
    if (passive_ && (!any || !held_ready)) {
        output->waist_frozen = true;
        enabled = input->enabled;
        output->held_target = {};
        gate.reset();
    }
    const std::array<Eigen::VectorXf, 2> feedback_joints = {
        input->feedback.qpos.segment(3, 7), input->feedback.qpos.segment(10, 7)};
    state.continuity.beginTarget(enabled, feedback_joints[0], feedback_joints[1]);
    output->joints = feedback_joints;
    const auto old_theta = state.theta;
    std::pair<bool, bool> success;
    if (passive_ && any && held_ready) {
        success = model_->solveWithWaistSampling(state.continuity,
            output->joints[0], output->joints[1], targets[0], targets[1], enabled[0], enabled[1],
            lift_ ? waist[0] : waist[2], waist[1], lift_ ? waist[2] : waist[0],
            state.theta[0], state.theta[1], kThetaStep, output->waist_result,
            &sample_axes_, &state.waist_history, home_geometry_[0],
            attraction_ ? &*attraction_ : nullptr, &gate);
        output->arms = output->waist_result.armDetail;
        waist = {output->waist_result.waist1, output->waist_result.waist2, output->waist_result.waist3};
    } else {
        const auto geometry = passive_ ? waist : measured;
        success = model_->solveWithThetaSampling(state.continuity,
            output->joints[0], output->joints[1], targets[0], targets[1], enabled[0], enabled[1],
            geometry[0], geometry[1], geometry[2], state.theta[0], state.theta[1], kThetaStep,
            &output->arms, config_.target_pose_arms_in_arm_base_link);
    }
    output->enabled = enabled;
    output->publishable = {enabled[0] && success.first, enabled[1] && success.second};
    output->reported_success = {success.first && !output->arms.leftHeld && !output->arms.leftTargetLimited,
        success.second && !output->arms.rightHeld && !output->arms.rightTargetLimited};
    const std::array<bool, 2> held_command = {output->arms.leftHeld, output->arms.rightHeld};
    for (std::size_t side = 0; side < 2; ++side) {
        if (!output->publishable[side] || held_command[side]) state.theta[side] = old_theta[side];
    }
    if (passive_) model_->pWaistKine->clampJoints(waist[0], waist[1], waist[2]);
    else model_->pWaistKine->clampPublishInput(waist[0], waist[1], waist[2]);
    output->waist_publish_input = waist;
    if (passive_) {
        output->geometry_waist = waist;
        passiveWaistKinematicToPublishInput(waist, sign, output->waist_publish_input);
    }
    if (passive_ && active_lift_) {
        const bool freeze = any && !held_ready;
        output->waist_publish_input[0] = freeze ? state.active_lift_command / sign[0]
            : input->waist_height.value_or(state.active_lift_command / sign[0]);
        model_->pWaistKine->clampPublishInput(output->waist_publish_input[0],
            output->waist_publish_input[1], output->waist_publish_input[2]);
    }
    for (std::size_t side = 0; side < 2; ++side) {
        if (!output->publishable[side]) continue;
        Eigen::Matrix4f actual;
        Eigen::Matrix4f target = targets[side];
        bool available;
        if (config_.target_pose_arms_in_arm_base_link) {
            const auto& arm = side == 0 ? model_->pLeftArmKine : model_->pRightArmKine;
            available = arm->forwardTargetPose(output->joints[side], actual);
            target = WholeBodyKinematic::armBaseTargetToShoulderTarget(target, side == 0);
        } else {
            available = model_->forwardBodyTargetPose(output->joints[side], side == 0,
                output->geometry_waist[0], output->geometry_waist[1], output->geometry_waist[2], actual);
        }
        if (available) output->error[side] = controlPointError(actual, target, wrist_to_control_[side]);
    }
    state.continuity.recordPublished(enabled, output->publishable, output->joints[0], output->joints[1]);
    if (active_lift_ && input->waist_height) state.active_lift_command = output->waist_publish_input[0] * sign[0];
    if (passive_) {
        auto prior_waist = state.waist;
        if (active_lift_) prior_waist[0] = waist[0];
        state.waist_history.recordPublished(prior_waist, waist, output->waist_result,
            output->waist_frozen || !output->waist_result.solved);
        state.waist = waist;
        if (output->waist_frozen || !output->waist_result.solved) gate.reset();
    }
    const float nan = std::numeric_limits<float>::quiet_NaN();
    for (std::size_t side = 0; side < 2; ++side) {
        if (!output->publishable[side]) output->joints[side].setConstant(nan);
    }
    SolverResult result;
    result.status = SolverStatus::Ready;
    result.output = output;
    result.proposed_state = std::make_shared<AnalyticState>(std::move(state));
    if (synchronize || reset_seed_) {
        sync_proposal_ = result.proposed_state;
        sync_source_ = source;
    }
    return result;
}

}  // namespace ik
