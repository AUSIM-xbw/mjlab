#include "solver/analytic_ik/express/express_analytic_solver.h"
#include "common/robot_model/transform_utils.h"
#include <algorithm>
#include <cmath>
namespace ik {
namespace {
constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();
bool complete(const AnalyticFeedback& f) { return f.qpos.size() == 17 && f.qpos.allFinite(); }
bool fresh(const AnalyticFeedback& f, Preprocess::TimeNs now, Preprocess::TimeNs age) {
    return complete(f) && f.latest_message_valid && f.received_steady_ns >= 0 &&
        now >= f.received_steady_ns && now - f.received_steady_ns <= age;
}
SolverResult failure(SolverStatus status, const std::string& message) {
    SolverResult result; result.status = status; result.message = message; return result;
}
Eigen::Vector3f eulerZYX(const Eigen::Matrix4f& t) {
    const auto r = t.block<3, 3>(0, 0);
    return {std::atan2(r(1, 0), r(0, 0)), std::atan2(-r(2, 0), std::hypot(r(0, 0), r(1, 0))),
            std::atan2(r(2, 1), r(2, 2))};
}
}
bool ExpressAnalyticSolver::measuredWrists(const AnalyticFeedback& feedback, Preprocess::TimeNs now, std::array<Eigen::Vector3f, 2> &positions) const {
    if (!fresh(feedback, now, 100000000)) return false;
    Eigen::Vector3f waist = feedback.qpos.head<3>().cwiseQuotient(direction_);
    Eigen::Matrix4f shoulders[2], body;
    model_->pWaistKine->forward(waist[0], waist[1], waist[2], shoulders[0], shoulders[1], body);
    for (int side = 0; side < 2; ++side) {
        const auto* arm = side ? model_->pRightArmKine.get() : model_->pLeftArmKine.get();
        Eigen::Vector3f elbow, wrist;
        if (!arm->forwardLinkPositions(feedback.qpos.segment(3 + 7 * side, 7), elbow, wrist))
            return false;
        positions[side] = shoulders[side].block<3,3>(0,0) * wrist + shoulders[side].block<3,1>(0,3);
        if (!positions[side].allFinite()) return false;
    }
    return true;
}
bool ExpressAnalyticSolver::measuredTargets(const AnalyticFeedback& feedback, std::array<Eigen::Matrix4f, 2> &t) const {
    if (!complete(feedback))
        return false;
    Eigen::Vector3f waist = feedback.qpos.head<3>().cwiseQuotient(direction_);
    Eigen::Matrix4f body;
    model_->pWaistKine->forward(waist[0], waist[1], waist[2], t[0], t[1], body);
    for (int side = 0; side < 2; ++side) {
        Eigen::Matrix4f local;
        auto *arm = side ? model_->pRightArmKine.get() : model_->pLeftArmKine.get();
        if (!arm->forwardTargetPose(feedback.qpos.segment(3 + 7 * side, 7), local))
            return false;
        t[side] = t[side] * local;
    }
    return true;
}
bool ExpressAnalyticSolver::seed(const AnalyticFeedback& feedback, Preprocess::TimeNs now, ExpressState::Source &s) const {
    if (!fresh(feedback, now, 100000000))
        return false;
    auto next = s.theta;
    for (int side = 0; side < 2; ++side) {
        Eigen::Matrix4f local;
        auto *arm = side ? model_->pRightArmKine.get() : model_->pLeftArmKine.get();
        Eigen::VectorXf q = feedback.qpos.segment(3 + 7 * side, 7);
        if (!arm->forwardTargetPose(q, local) || !arm->estimateThetaFromJoint(local, q, next[side]))
            return false;
    }
    s.q = feedback.qpos;
    s.theta = next;
    s.waist_motion.reset();
    s.seeded = true;
    s.held = {false, false};
    return true;
}
SolverResult ExpressAnalyticSolver::solve(const PreparedFrame& frame, const SolverContext& context) {
    const auto payload = std::dynamic_pointer_cast<const AnalyticInput>(frame.payload);
    if (!payload) return failure(SolverStatus::InvalidInput, "analytic input required");
    const auto& p = *payload;
    auto& requested_resync = resync_serial_[frame.input.ticket.source];
    if (p.resync_required || (frame.input.events & Preprocess::Interrupted)) ++requested_resync;
    if (!complete(p.feedback)) return failure(SolverStatus::WaitingFeedback, "complete feedback required");
    if (context.steady_now_ns < 0 || p.received_steady_ns < 0)
        return failure(SolverStatus::InvalidInput, "negative steady time");
    for (int side = 0; side < 2; ++side)
        if (p.enabled[side] && !p.targets[side].allFinite())
            return failure(SolverStatus::InvalidInput, "nonfinite arm target");
    if ((p.waist_orientation_valid && !p.waist_orientation.allFinite()) ||
        (p.waist_height && !std::isfinite(*p.waist_height)))
        return failure(SolverStatus::InvalidInput, "nonfinite waist target");
    const auto previous = std::dynamic_pointer_cast<const ExpressState>(context.published);
    if (context.published && !previous) return failure(SolverStatus::InvalidInput, "express history required");
    auto next = std::make_shared<ExpressState>(previous && previous->session == session_ ? *previous : ExpressState{});
    next->session = session_;
    if (previous && previous->session == session_) reset_seed_.reset();
    auto& s = next->sources[frame.input.ticket.source];
    if (!s.seeded && reset_seed_) s = *reset_seed_;
    if ((s.resync_serial != requested_resync || !s.seeded) &&
        !seed(p.feedback, context.steady_now_ns, s))
        return failure(SolverStatus::WaitingFeedback, "fresh theta seed required");
    // This serial is only acknowledged through published history. A failed
    // seed or send cannot consume an interruption event and reuse old anchors.
    s.resync_serial = requested_resync;
    Eigen::Vector3f waist = s.q.head<3>().cwiseQuotient(direction_);
    const bool rotation = model_->pWaistKine->isRotationWaist();
    std::array<bool, 3> axes = {rotation ? cfg_.waist1_enabled
                                         : cfg_.waist1_mode == Waist1Mode::kPassive,
                                cfg_.waist2_enabled, cfg_.waist3_enabled};
    const bool passive = cfg_.waist_control_mode == "operator_passive";
    std::array<bool, 3> commanded{};
    Eigen::Vector3f candidate_waist = waist;
    Eigen::Vector3f target_angles = p.waist_orientation_valid ? eulerZYX(p.waist_orientation) : waist;
    if (!rotation && p.waist_orientation_valid) {
        float pitch, yaw;
        std::tie(pitch, yaw) = bodyWaistRotationToPitchYaw(p.waist_orientation);
        target_angles = {p.waist_height.value_or(0), pitch, yaw};
    }
    for (int i = 0; i < 3; ++i) {
        bool hold = cfg_.waist_control_mode == "hold" || !axes[i];
        if (i == 0 && !rotation)
            hold = cfg_.waist_control_mode == "hold" || cfg_.waist1_mode == Waist1Mode::kHold ||
                   cfg_.waist1_mode == Waist1Mode::kDisabled;
        bool active = cfg_.waist_control_mode == "operator_active";
        if (i == 0 && !rotation)
            active = cfg_.waist_control_mode != "hold" && cfg_.waist1_mode == Waist1Mode::kActive;
        const bool valid = i == 0 && !rotation ? p.waist_height.has_value() : p.waist_orientation_valid;
        if (hold) {
            candidate_waist[i] = home_waist_[i] / output_sign_[i] / direction_[i];
            commanded[i] = true;
            axes[i] = false;
        } else if (active && valid) {
            candidate_waist[i] = i == 0 && !rotation ? *p.waist_height : target_angles[i];
            commanded[i] = true;
            axes[i] = false;
        } else if (active) {
            axes[i] = false;
        }
        candidate_waist[i] = std::clamp(candidate_waist[i], lower_[i], upper_[i]);
    }
    const bool any = p.enabled[0] || p.enabled[1];
    const bool sample = passive && any && (axes[0] || axes[1] || axes[2]);
    express_core::whole_body::WholeBodySamplingInput input;
    input.height = candidate_waist[0];
    input.pitch = candidate_waist[1];
    input.yaw = candidate_waist[2];
    const auto& motionConfig=model_->pWaistKine->getWaistMotionConfig();
    // Preserve the original sec + nanosec conversion order. Converting the
    // complete int64 nanosecond stamp first loses different low bits at Unix
    // epoch magnitudes and changes the acceleration cost's finite difference.
    auto source_seconds = frame.input.source_stamp_ns / 1000000000;
    auto source_nanoseconds = frame.input.source_stamp_ns % 1000000000;
    if (source_nanoseconds < 0) { --source_seconds; source_nanoseconds += 1000000000; }
    const double motionStamp = double(source_seconds) + double(source_nanoseconds) * 1e-9;
    if (sample && motionConfig.enabled)
        input.waist_motion=s.waist_motion.prepare(motionStamp,candidate_waist,motionConfig);
    else s.waist_motion.reset();
    input.theta = s.theta;
    input.enabled = p.enabled;
    input.attraction_enabled = p.enabled;
    if (model_->pWaistKine->yawTargetFromHandMidpoint() &&
        model_->pWaistKine->yawMidpointUsesMeasuredWrists() && p.enabled[0] && p.enabled[1]) {
        std::array<Eigen::Vector3f, 2> wrists;
        if (measuredWrists(p.feedback, context.steady_now_ns, wrists)) input.measured_wrist_positions = wrists;
    }
    input.targets = {p.targets[0], p.targets[1]};
    for (int side = 0; side < 2; ++side)
        input.joints[side] = s.q.segment(3 + 7 * side, 7);
    bool held[2] = {false, false};
    if (sample) {
        std::array<Eigen::Matrix4f, 2> measured;
        for (int side = 0; side < 2; ++side) {
            if (p.enabled[side]) {
                s.held[side] = false;
                continue;
            }
            if (!s.held[side]) {
                if (!fresh(p.feedback, context.steady_now_ns, 100000000) || !measuredTargets(p.feedback, measured)) {
                    return failure(SolverStatus::WaitingFeedback, "fresh held-arm feedback required");
                }
                s.held_targets[side] = measured[side];
                s.held[side] = true;
            }
            input.enabled[side] = true;
            input.targets[side] = s.held_targets[side];
            held[side] = true;
        }
    } else
        s.held = {false, false};
    express_core::whole_body::WholeBodySamplingResult result;
    if (any) {
        if (sample) {
            // Only narrow allowed axes for this call; restore model bounds on every exit.
            struct Limits {
                express_core::WaistKinematic &w;
                Eigen::Vector3f lo, hi;
                Limits(express_core::WaistKinematic &waist, const Eigen::Vector3f &lower, const Eigen::Vector3f &upper)
                    : w(waist), lo(lower), hi(upper) {}
                ~Limits() { w.setRuntimeWaistLimits(lo[0], hi[0], lo[1], hi[1], lo[2], hi[2]); }
            } guard{*model_->pWaistKine, lower_, upper_};
            auto lo = lower_, hi = upper_;
            for (int i = 0; i < 3; ++i)
                if (!axes[i])
                    lo[i] = hi[i] = candidate_waist[i];
            if (!model_->pWaistKine->setRuntimeWaistLimits(lo[0], hi[0], lo[1], hi[1], lo[2], hi[2]))
                throw std::runtime_error("invalid per-call waist limits");
            result = express_core::whole_body::solveWholeBodySampling(*model_, input, theta_step_);
        } else {
            express_core::whole_body::WaistSample body;
            body.height = input.height;
            body.pitch = input.pitch;
            body.yaw = input.yaw;
            result = express_core::whole_body::solveThetaSamplingAtBody(*model_, input, body, theta_step_);
        }
    }
    // All collision checks use the delivered feedback. No live reread or
    // generation/time cancellation is permitted after Solver.step starts.
    Eigen::VectorXf out = Eigen::VectorXf::Constant(17, kNaN);
    bool ok = any && result.config_valid && result.selected;
    if (ok && !sample && (p.enabled[0] != p.enabled[1])) {
        if (!fresh(p.feedback, context.steady_now_ns, 200000000))
            ok = false;
        else {
            auto c = result.candidate;
            Eigen::Matrix4f shoulders[2], body, gripper[2];
            Eigen::Vector3f elbow[2];
            model_->pWaistKine->forward(c.sample.height, c.sample.pitch, c.sample.yaw, shoulders[0],
                                       shoulders[1], body);
            for (int side = 0; side < 2; ++side) {
                Eigen::VectorXf q = p.enabled[side]
                                        ? (side ? c.right_joint_cmd : c.left_joint_cmd)
                                        : Eigen::VectorXf(p.feedback.qpos.segment(3 + 7 * side, 7));
                auto *arm = side ? model_->pRightArmKine.get() : model_->pLeftArmKine.get();
                Eigen::Matrix4f local;
                if (!arm->forwardTargetPose(q, local, &elbow[side])) {
                    ok = false;
                    break;
                }
                gripper[side] = shoulders[side] * local;
                elbow[side] = shoulders[side].block<3, 3>(0, 0) * elbow[side] +
                              shoulders[side].block<3, 1>(0, 3);
            }
            if (ok)
                ok = model_->pCollisionChecker->checkArmPairCollisionWithGrippers(
                    gripper[0], elbow[0], gripper[1], elbow[1]);
        }
    }

    if (ok) {
        const auto &c = result.candidate;
        candidate_waist = {c.sample.height, c.sample.pitch, c.sample.yaw};
        if (sample && motionConfig.enabled)
            s.waist_motion.accept(motionStamp,{input.height,input.pitch,input.yaw},candidate_waist,motionConfig);
        s.q.head<3>() = candidate_waist.cwiseProduct(direction_);
        s.q.segment(3, 7) = c.left_joint_cmd;
        s.q.segment(10, 7) = c.right_joint_cmd;
        s.theta = {c.left_theta, c.right_theta};
        for (int side = 0; side < 2; ++side)
            if (p.enabled[side] || held[side])
                out.segment(3 + 7 * side, 7) = s.q.segment(3 + 7 * side, 7);
    }
    // Never move a sampled body after a failed joint/collision solve.
    if (ok || !any)
        for (int i = 0; i < 3; ++i)
            if (commanded[i] || (sample && axes[i]))
                out[i] = candidate_waist[i] * direction_[i];
    if (!any)
        s.q.head<3>() = candidate_waist.cwiseProduct(direction_);
    auto output = std::make_shared<ExpressOutput>();
    output->diagnostic = result;
    output->body_hand_positions = p.raw_hand_positions;
    for (int side = 0; side < 2; ++side) {
        output->joints[side] = out.segment(3 + 7 * side, 7);
        output->enabled[side] = p.enabled[side] || held[side];
        output->held_target[side] = held[side];
        output->publishable[side] = ok && output->enabled[side];
        output->reported_success[side] = ok && p.enabled[side];
    }
    for (int i = 0; i < 3; ++i) {
        output->geometry_waist[i] = candidate_waist[i];
        output->waist_publish_input[i] = out[i] / direction_[i];
        output->waist_valid[i] = std::isfinite(out[i]);
    }
    SolverResult answer;
    answer.status = SolverStatus::Ready;
    answer.output = output;
    answer.proposed_state = next;
    return answer;
}

InitResult ExpressAnalyticSolver::initialize(const SolverInit& request) {
    const auto options = std::dynamic_pointer_cast<const AnalyticOptions>(request.options);
    if (!options) throw std::invalid_argument("analytic options required");
    const auto root = YAML::Clone(options->config);
    auto model = std::make_unique<express_core::WholeBodyKinematic>(root);
    if (!model->pWaistKine->isRotationWaist())
        throw std::invalid_argument("express implementation requires rotation waist");
    cfg_ = loadGeneralConfig(root[options->general_section], true);
    if (cfg_.target_pose_arms_in_arm_base_link)
        throw std::invalid_argument("express requires body-frame targets");
    if (cfg_.waist_control_mode != "hold" && cfg_.waist_control_mode != "operator_active" &&
        cfg_.waist_control_mode != "operator_passive") throw std::invalid_argument("invalid waist_control_mode");
    if (cfg_.ik_joint_cmd_topic == cfg_.body_state_topic)
        throw std::invalid_argument("IK output must not overwrite body_state");
    for (const char* section : {"left_arm", "right_arm", "waist_shoulder"}) {
        const auto node = root[section]["target_pose_link8_T_ee"];
        if (!node.IsSequence() || node.size() != 4)
            throw std::invalid_argument("target_pose_link8_T_ee requires 4x4 matrix");
        Eigen::Matrix4f transform;
        for (int row = 0; row < 4; ++row) {
            if (!node[row].IsSequence() || node[row].size() != 4)
                throw std::invalid_argument("target_pose_link8_T_ee requires 4x4 matrix");
            for (int col = 0; col < 4; ++col) transform(row, col) = node[row][col].as<float>();
        }
        if (!transform.allFinite() || !transform.row(3).isApprox(Eigen::RowVector4f(0, 0, 0, 1)) ||
            !(transform.block<3, 3>(0, 0).transpose() * transform.block<3, 3>(0, 0)).isApprox(Eigen::Matrix3f::Identity(), 1e-4f))
            throw std::invalid_argument("invalid target transform");
    }
    model_ = std::move(model);
    auto& waist = *model_->pWaistKine;
    lower_ = {waist.getHeightLowerBound(), waist.getPitchLowerBound(), waist.getYawLowerBound()};
    upper_ = {waist.getHeightUpperBound(), waist.getPitchUpperBound(), waist.getYawUpperBound()};
    auto description = std::make_shared<WaistIoDescription>();
    auto geometry = std::make_shared<AnalyticFeedbackGeometry>();
    geometry->waist = model_->pWaistKine->feedbackGeometry();
    geometry->arms = {model_->pLeftArmKine->feedbackGeometry(), model_->pRightArmKine->feedbackGeometry()};
    description->feedback_geometry = geometry;

    description->lift = false;
    // Pose commands preserve the consumed source stamp on both output topics.
    description->pose_trajectory_offset_ns = 0;
    for (int i = 0; i < 3; ++i) {
        direction_[i] = waist.waistJointDirection.at(i);
        const auto signs = root["waist_shoulder"]["waist_joint_output_sign"];
        output_sign_[i] = signs ? signs[i].as<float>() : 1;
        home_waist_[i] = cfg_.reset_home_waist_qpos[i];
        if (std::abs(direction_[i]) != 1 || std::abs(output_sign_[i]) != 1)
            throw std::invalid_argument("waist direction/output sign must be +/-1");
        const float home = home_waist_[i] / direction_[i] / output_sign_[i];
        if (!std::isfinite(home) || home < lower_[i] - 1e-5 || home > upper_[i] + 1e-5)
            throw std::invalid_argument("reset waist outside model bounds");
        const float initial = cfg_.waist_joint_cmd[i] / direction_[i] / output_sign_[i];
        if (cfg_.initial_at_qpos && (!std::isfinite(initial) || initial < lower_[i] - 1e-5 || initial > upper_[i] + 1e-5))
            throw std::invalid_argument("initial waist outside model bounds");
        description->direction.push_back(int(direction_[i]));
        description->output_sign.push_back(int(output_sign_[i]));
    }
    for (int side = 0; side < 2; ++side) {
        const auto arm = root[side ? "right_arm" : "left_arm"];
        const auto& home = side ? cfg_.reset_home_right_qpos : cfg_.reset_home_left_qpos;
        const auto& initial = side ? cfg_.right_joint_cmd : cfg_.left_joint_cmd;
        for (int i = 0; i < 7; ++i) {
            const float lo = arm["joint_lower_bound"][i].as<float>() * M_PI / 180;
            const float hi = arm["joint_upper_bound"][i].as<float>() * M_PI / 180;
            if (!std::isfinite(home[i]) || home[i] < lo-1e-5 || home[i] > hi+1e-5)
                throw std::invalid_argument("reset arm outside model bounds");
            if (cfg_.initial_at_qpos && (!std::isfinite(initial[i]) || initial[i] < lo-1e-5 || initial[i] > hi+1e-5))
                throw std::invalid_argument("initial arm outside model bounds");
        }
    }
    const auto params = root["wbs_solver"]["solver_params"];
    theta_step_ = params["theta_step_rad"] ? params["theta_step_rad"].as<double>() : .05;
    if (!std::isfinite(theta_step_) || theta_step_ <= 0) throw std::invalid_argument("invalid theta_step_rad");
    waist.fixRuntimeChassis();
    clearSession({"init"});
    SolverCapabilities capabilities;
    capabilities.backend = Backend::Analytic;
    capabilities.requirements.id = request.id;
    capabilities.input_schemas = {"analytic_calibrated_pose"};
    capabilities.waist_types = {"rotation"};
    return {SolverStatus::Ready, capabilities, {}, description};
}
ResetResult ExpressAnalyticSolver::clearSession(const ResetContext& context) {
    ++session_;
    resync_serial_.clear();
    reset_seed_.reset();
    if (context.input) {
        const auto input = std::dynamic_pointer_cast<const AnalyticResetInput>(context.input);
        if (!input) throw std::invalid_argument("analytic reset input required");
        ExpressState::Source state;
        // Express historically reseeds both theta and reference from measured
        // feedback after physical reset; never fabricate feedback from home.
        if (!seed(input->feedback, input->steady_now_ns, state))
            return {SolverStatus::WaitingFeedback, "fresh express reset feedback required"};
        reset_seed_ = std::move(state);
    }
    return {SolverStatus::Ready, {}};
}
}
