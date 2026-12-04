#include "solver/analytic_ik/hotel/hotel_analytic_solver.h"
#include "solver/analytic_ik/analytic_types.h"
#include "solver/skeleton_wbc/skeleton_wbc_solver.h"
#include "solver/jacobian_wbc/jacobian_wbc_solver.h"

#include <future>
#include <iostream>
#include <stdexcept>

namespace {
using namespace ik;
void require(bool condition, const std::string& message)
{
    if (!condition) throw std::runtime_error(message);
}
YAML::Node config()
{
    return YAML::LoadFile(std::string(PROJECT_SOURCE_DIR) +
        "/config/MZ2501_V1.2/analytic_ik_service_node.yaml");
}
struct Fixture {
    YAML::Node root = config();
    WholeBodyKinematic model{root};
    std::shared_ptr<AnalyticInput> input = std::make_shared<AnalyticInput>();
    Fixture()
    {
        const auto general = loadGeneralConfig(root["general_config"]);
        input->feedback.qpos.resize(17);
        for (int i = 0; i < 3; ++i) input->feedback.qpos[i] = general.reset_home_waist_qpos[i];
        for (int i = 0; i < 7; ++i) {
            input->feedback.qpos[3 + i] = general.reset_home_left_qpos[i];
            input->feedback.qpos[10 + i] = general.reset_home_right_qpos[i];
        }
        input->feedback.received_steady_ns = 1000000000;
        input->feedback.latest_message_valid = true;
        input->received_steady_ns = 1000000000;
        input->enabled = {true, true};
        for (std::size_t side = 0; side < 2; ++side) {
            auto waist = waistCommandToKinematic(general.reset_home_waist_qpos,
                model.pWaistKine->waistJointDirection);
            require(model.forwardBodyTargetPose(input->feedback.qpos.segment(3 + 7 * side, 7),
                side == 0, waist[0], waist[1], waist[2], input->targets[side]), "fixture FK failed");
        }
    }
    PreparedFrame frame() const
    {
        PreparedFrame frame;
        frame.input.ticket = {1, "model", 1, 1, 0};
        frame.input.fsm = Preprocess::FsmState::Model;
        // Deliberately in the past. No solver output-clock or generation gate.
        frame.input.selected_at_ns = 100;
        frame.input.targets.push_back({100, {}});
        frame.payload = input;
        return frame;
    }
};

void analyticContracts()
{
    Fixture f;
    f.root["general_config"]["waist_control_mode"] = "hold";
    auto options = std::make_shared<AnalyticOptions>();
    options->config = f.root;
    HotelAnalyticSolver solver;
    SolverContext context{1000000000, nullptr};
    require(solver.step(f.frame(), context).status == SolverStatus::NotInitialized, "step before init");
    require(solver.init({"analytic", options}).status == SolverStatus::Ready, "analytic init");
    auto first = solver.step(f.frame(), context);
    require(first.status == SolverStatus::Ready, "analytic first: " + first.message);
    auto output = std::dynamic_pointer_cast<const AnalyticOutput>(first.output);
    auto proposal = std::dynamic_pointer_cast<const AnalyticState>(first.proposed_state);
    require(output && proposal && proposal->seeds_initialized, "analytic result/state missing");
    require(output->publishable[0] && output->publishable[1], "home target should be publishable");
    require(output->error[0] && output->error[1] && output->error[0]->position_m < 1e-5f &&
        output->error[1]->position_m < 1e-5f, "home control-point residual incorrect");
    require(!context.published, "step committed history");
    recordPublication(first, false, context.published);
    require(!context.published, "failed publication committed history");
    recordPublication(first, true, context.published);
    require(context.published == first.proposed_state, "publication did not commit proposal");

    // Compare the migrated non-passive path against the real old entry point.
    f.input->targets[0](0, 3) += 0.002f;
    auto frame = f.frame();
    frame.input.ticket.generation = 99;
    frame.input.ticket.epoch = 88;
    auto next = solver.step(frame, context);
    require(next.status == SolverStatus::Ready, "new input failed: " + next.message);
    auto actual = std::dynamic_pointer_cast<const AnalyticOutput>(next.output);
    ArmCommandContinuity continuity = proposal->continuity;
    Eigen::VectorXf left = f.input->feedback.qpos.segment(3, 7);
    Eigen::VectorXf right = f.input->feedback.qpos.segment(10, 7);
    continuity.beginTarget({true, true}, left, right);
    auto theta = proposal->theta;
    WholeBodySolveResult detail;
    auto expected = f.model.solveWithThetaSampling(continuity, left, right,
        f.input->targets[0], f.input->targets[1], true, true,
        proposal->waist[0], proposal->waist[1], proposal->waist[2],
        theta[0], theta[1], 0.05f, &detail);
    require(actual->publishable == std::array<bool, 2>{expected.first, expected.second}, "analytic validity differs");
    if (expected.first) require(actual->joints[0].isApprox(left, 1e-6f), "analytic left differs from old solver");
    if (expected.second) require(actual->joints[1].isApprox(right, 1e-6f), "analytic right differs from old solver");
    require(next.ticket.generation == 99 && next.ticket.epoch == 88, "metadata not carried");
    require(context.published == first.proposed_state, "unpublished next result changed reference");

    solver.reset({"FSM changed"});
    context.steady_now_ns = 1300000000;
    require(solver.step(frame, context).status == SolverStatus::WaitingFeedback, "reset reused stale history");
    f.input->feedback.received_steady_ns = context.steady_now_ns;
    auto reset_result = solver.step(frame, context);
    require(reset_result.status == SolverStatus::Ready, "reset failed to recover fresh feedback");
    recordPublication(reset_result, true, context.published);
    f.input->resync_required = true;
    context.steady_now_ns += 100000001;
    require(solver.step(frame, context).status == SolverStatus::WaitingFeedback, "resync accepted >100ms feedback");
    f.input->resync_required = false;
    require(solver.step(frame, context).status == SolverStatus::WaitingFeedback, "resync latch overwritten");
    f.input->feedback.received_steady_ns = context.steady_now_ns;
    require(solver.step(frame, context).status == SolverStatus::Ready, "resync recovery failed");
}

void analyticResetContracts()
{
    Fixture f;
    auto options = std::make_shared<AnalyticOptions>();
    options->config = f.root;
    std::unique_ptr<Solver> solver = std::make_unique<HotelAnalyticSolver>();
    require(solver->init({"reset", options}).status == SolverStatus::Ready, "reset init");
    SolverContext context{1000000000, nullptr};
    auto first = solver->step(f.frame(), context);
    require(first.status == SolverStatus::Ready, "reset initial solve");
    recordPublication(first, true, context.published);
    auto reset = std::make_shared<AnalyticResetInput>();
    reset->feedback = f.input->feedback;
    reset->steady_now_ns = 1300000000;
    reset->home_joints = std::array<Eigen::VectorXf, 2>{
        f.input->feedback.qpos.segment(3, 7), f.input->feedback.qpos.segment(10, 7)};
    require(solver->reset({"physical home", reset}).status == SolverStatus::WaitingFeedback,
        "reset accepted stale home feedback");
    reset->feedback.received_steady_ns = reset->steady_now_ns;
    reset->feedback.latest_message_valid = false;
    require(solver->reset({"physical home", reset}).status == SolverStatus::WaitingFeedback,
        "reset accepted invalid latest feedback");
    reset->feedback.latest_message_valid = true;
    reset->published_waist_input = std::array<float, 3>{0.16f, -0.01f, -0.01f};
    require(solver->reset({"physical home", reset}).status == SolverStatus::Ready,
        "waiting reset disabled solver or failed fresh home recovery");
    // A physical reset supplies the centre even if the caller still has the
    // pre-reset publication. No arm target means no waist sampling this round.
    context.steady_now_ns = reset->steady_now_ns;
    f.input->enabled = {false, false};
    auto recovered = solver->step(f.frame(), context);
    const auto output = std::dynamic_pointer_cast<const AnalyticOutput>(recovered.output);
    const auto state = std::dynamic_pointer_cast<const AnalyticState>(recovered.proposed_state);
    require(output && state && state->seeds_initialized, "reset seeds lost on first step");
    require(std::abs(state->waist[1] - 0.01f) < 1e-6f &&
        std::abs(state->waist[2] - 0.01f) < 1e-6f, "reset centre reused pre-reset history");
    require(!output->publishable[0] && !output->publishable[1] &&
        !output->joints[0].allFinite() && !output->joints[1].allFinite(), "disabled arms emitted commands");
    require(output->reported_success[0] && output->reported_success[1],
        "disabled-arm legacy ik_result contract changed");
    recordPublication(recovered, false, context.published);
    auto retry = solver->step(f.frame(), context);
    const auto retry_state = std::dynamic_pointer_cast<const AnalyticState>(retry.proposed_state);
    require(retry_state && retry_state->theta == state->theta && retry_state->waist == state->waist,
        "failed send consumed reset seed/centre");
    recordPublication(retry, true, context.published);
}

void deliveredFrameSurvivesReplacement()
{
    Fixture f;
    f.root["general_config"]["waist_control_mode"] = "hold";
    auto options = std::make_shared<AnalyticOptions>();
    options->config = f.root;
    HotelAnalyticSolver solver;
    auto init = solver.init({"analytic", options});
    require(init.status == SolverStatus::Ready, "handoff init");
    Preprocess::SourceConfig source;
    source.id = "model";
    source.frame_capacity = 2;
    source.item_capacity = 2;
    source.objects = {{"left", {"body"}, Preprocess::Pose}};
    source.modes = {Preprocess::ControlMode::Eef};
    Preprocess preprocessing({{source}, {}, {init.capabilities.requirements}});
    preprocessing.bindPublisher("model", "producer");
    preprocessing.setFsmState(Preprocess::FsmState::Model);
    const auto ingress = preprocessing.captureIngress("model", "producer");
    Preprocess::TargetObject object;
    object.name = "left";
    object.frame_id = "body";
    object.pose = std::array<double, 7>{0.4, 0.2, 0.6, 0, 0, 0, 1};
    Preprocess::TargetBatch batch;
    batch.sequence = 1;
    batch.items = {{100, object}};
    require(preprocessing.pushTarget(ingress, batch) == Preprocess::Status::Accepted, "first input rejected");
    auto prepared = preprocessing.takePrepared("model", "analytic", 100, 1000000000);
    require(prepared.status == Preprocess::Status::Ready, "handoff failed");
    PreparedFrame frame{prepared.frame, f.input};
    batch.sequence = 2;
    batch.items[0].stamp_ns = 200;
    require(preprocessing.pushTarget(ingress, batch) == Preprocess::Status::Accepted, "replacement rejected");
    preprocessing.setFsmState(Preprocess::FsmState::Teleop);
    require(!preprocessing.isCurrent(frame.input.ticket), "fixture did not invalidate cache identity");
    const auto result = solver.step(frame, {1000000000, nullptr});
    require(result.status == SolverStatus::Ready && result.anchor_stamp_ns == 100,
        "delivered input was canceled/retimed after cache replacement or FSM change");
    std::shared_ptr<const SolverState> history;
    recordPublication(result, true, history);
    require(history && preprocessing.release(frame.input.ticket), "completed handoff did not release/commit");
}

void heldContracts()
{
    Fixture f;
    auto options = std::make_shared<AnalyticOptions>();
    options->config = f.root;
    HotelAnalyticSolver solver;
    require(solver.init({"passive", options}).status == SolverStatus::Ready, "passive init");
    SolverContext context{1000000000, nullptr};
    f.input->enabled = {true, false};
    auto result = solver.step(f.frame(), context);
    require(result.status == SolverStatus::Ready, "held first: " + result.message);
    auto output = std::dynamic_pointer_cast<const AnalyticOutput>(result.output);
    require(output->held_target[1] && output->enabled[1], "right held target not established");
    recordPublication(result, true, context.published);
    context.steady_now_ns += 300000000;
    result = solver.step(f.frame(), context);
    output = std::dynamic_pointer_cast<const AnalyticOutput>(result.output);
    require(output && output->held_target[1] && !output->waist_frozen, "existing held target incorrectly aged out");
    f.input->enabled = {false, false};
    result = solver.step(f.frame(), context);
    output = std::dynamic_pointer_cast<const AnalyticOutput>(result.output);
    require(output && !output->enabled[0] && !output->enabled[1], "disabled arms were filled");
    f.input->enabled = {true, false};
    result = solver.step(f.frame(), context);
    output = std::dynamic_pointer_cast<const AnalyticOutput>(result.output);
    require(output && output->waist_frozen && !output->held_target[1], "stale feedback rebuilt held target");
}

void modelDescriptionAndHeadCoordinates()
{
    Fixture f;
    f.root["general_config"]["waist_control_mode"] = "operator_active";
    f.root["general_config"]["waist1_mode"] = "active";
    f.root["general_config"]["target_pose_arms_in_arm_base_link"] = true;
    auto options = std::make_shared<AnalyticOptions>();
    options->config = f.root;
    auto solver = std::make_unique<HotelAnalyticSolver>();
    const auto initialized = solver->init({"head_geometry", options});
    require(initialized.status == SolverStatus::Ready, initialized.message);
    auto description = std::dynamic_pointer_cast<const WaistIoDescription>(initialized.model_description);
    require(description && description->lift &&
        description->direction == f.model.pWaistKine->waistJointDirection &&
        description->output_sign == f.model.pWaistKine->waistJointOutputSign,
        "analytic init must export the actual model's I/O values");
    const auto saved_signs = description->output_sign;
    std::array<float, 3> waist{0.16f, 0.1f, 0.2f};
    for (std::size_t i = 0; i < 3; ++i) f.input->feedback.qpos[i] = waist[i] * description->direction[i];
    Eigen::Matrix4f left, right, body;
    f.model.pWaistKine->forward(waist[0], waist[1], waist[2], left, right, body);
    f.input->raw_hand_positions[0] = Eigen::Vector3f(0.4f, 0.3f, 0.65f);
    f.input->raw_hand_positions[1] = Eigen::Vector3f(0.4f, -0.3f, 0.65f);
    f.input->enabled = {true, false};
    // An unreachable arm still supplies head interest. The disabled side must
    // never become a head target merely because its raw coordinates are finite.
    f.input->targets[0].block<3, 1>(0, 3).setConstant(10.0f);
    auto result = solver->step(f.frame(), {1000000000, nullptr});
    auto output = std::dynamic_pointer_cast<const AnalyticOutput>(result.output);
    require(result.status == SolverStatus::Ready && output, "head coordinates step: " + result.message);
    Eigen::Matrix4f raw = Eigen::Matrix4f::Identity();
    raw.block<3, 1>(0, 3) = f.input->raw_hand_positions[0];
    const Eigen::Matrix4f expected = left * WholeBodyKinematic::armBaseTargetToShoulderTarget(raw, true);
    require(output->body_hand_positions[0].isApprox(expected.block<3, 1>(0, 3), 1e-6f) &&
        !output->reported_success[0] && !output->body_hand_positions[1].allFinite(),
        "head coordinates must use measured waist and original operator validity, independent of IK success");
    solver->reset({"description lifetime"});
    options->config["waist_shoulder"]["waist_joint_output_sign"][2] = -saved_signs[2];
    const auto reinitialized = solver->init({"new_model", options});
    require(reinitialized.status == SolverStatus::Ready, reinitialized.message);
    const auto next = std::dynamic_pointer_cast<const WaistIoDescription>(reinitialized.model_description);
    require(next && next->output_sign[2] == -saved_signs[2], "reinit description not refreshed");
    solver.reset();
    require(description->output_sign == saved_signs, "old description aliased model state or lifetime");
}

void independentModels()
{
    Fixture f;
    auto changed = YAML::Clone(f.root);
    changed["solver_params"]["solver_params"]["shoulder_joint_weight"] = 12.0f;
    changed["solver_params"]["solver_params"]["waist_ik"]["return_gate"]["enabled"] = false;
    const auto before = f.model.solverParams();
    WholeBodyKinematic other(changed);
    require(f.model.solverParams().shoulderJointWeight == before.shoulderJointWeight &&
        f.model.waistReturnGateEnabled() == before.waistIk.returnGateEnabled, "model configuration leaked");
    require(other.solverParams().shoulderJointWeight == 12.0f, "second model not configured");
    WaistReturnGateHistory gate(f.model.solverParams().waistIk);
    other.loadSolverParams(changed["solver_params"]);
    require(f.model.solverParams().shoulderJointWeight == before.shoulderJointWeight, "reload leaked");
    auto evaluate = [](YAML::Node root, std::shared_ptr<AnalyticInput> input) {
        root["general_config"]["waist_control_mode"] = "hold";
        auto options = std::make_shared<AnalyticOptions>();
        options->config = root;
        HotelAnalyticSolver solver;
        require(solver.init({"isolated", options}).status == SolverStatus::Ready, "isolated init");
        PreparedFrame frame;
        frame.input.ticket.source = "isolated";
        frame.payload = input;
        auto result = solver.step(frame, {1000000000, nullptr});
        require(result.status == SolverStatus::Ready, "isolated solve");
        return std::dynamic_pointer_cast<const AnalyticOutput>(result.output)->joints[0];
    };
    const auto expected_a = evaluate(YAML::Clone(f.root), f.input);
    const auto expected_b = evaluate(YAML::Clone(changed), f.input);
    auto a = std::async(std::launch::async, evaluate, YAML::Clone(f.root), f.input);
    auto b = std::async(std::launch::async, evaluate, YAML::Clone(changed), f.input);
    require(a.get().isApprox(expected_a, 1e-6f) && b.get().isApprox(expected_b, 1e-6f),
        "concurrent model configurations changed numerical outputs");
}

void skeletonContracts()
{
    Fixture f;
    auto options = std::make_shared<SkeletonOptions>();
    options->config = f.root;
    SkeletonWbcSolver solver;
    const auto initialized = solver.init({"skeleton", options});
    require(initialized.status == SolverStatus::Ready, "Skeleton init");
    const auto description = std::dynamic_pointer_cast<const WaistIoDescription>(initialized.model_description);
    require(description && description->lift && description->direction == f.model.pWaistKine->waistJointDirection &&
        description->output_sign == f.model.pWaistKine->waistJointOutputSign, "Skeleton I/O description missing");
    auto input = std::make_shared<SkeletonInput>();
    human2robot::AnalyticIKInput mapped;
    mapped.enabled.left = true;
    mapped.enabled.right = true;
    mapped.leftAnalyticEE = f.input->targets[0];
    mapped.rightAnalyticEE = f.input->targets[1];
    mapped.waistHeight = f.input->feedback.qpos[0];
    mapped.waistPitch = 0.0f;
    mapped.waistYaw = 0.0f;
    mapped.leftTheta = f.model.pLeftArmKine->recoverThetaSeedFromJoint(f.input->feedback.qpos.segment(3, 7)).theta;
    mapped.rightTheta = f.model.pRightArmKine->recoverThetaSeedFromJoint(f.input->feedback.qpos.segment(10, 7)).theta;
    input->mapped = mapped;
    auto frame = f.frame();
    frame.payload = input;
    auto result = solver.step(frame, {});
    const auto output = std::dynamic_pointer_cast<const SkeletonOutput>(result.output);
    const auto expected = analytic_ik_service::solveRetargetFrame(f.model, mapped, options->solve_options, {});
    require(output && result.status == SolverStatus::Ready && expected.valid, "Skeleton solve: " + result.message);
    require(output->solution.left.isApprox(expected.left, 1e-6f) &&
        output->solution.right.isApprox(expected.right, 1e-6f), "Skeleton changed Free selection");
    SolverContext context;
    recordPublication(result, false, context.published);
    require(!context.published, "Skeleton committed failed publication");
    recordPublication(result, true, context.published);
    input->mapped->enabled.left = false;
    auto disabled = solver.step(frame, context);
    auto disabled_state = std::dynamic_pointer_cast<const SkeletonState>(disabled.proposed_state);
    auto previous = std::dynamic_pointer_cast<const SkeletonState>(context.published);
    require(disabled_state && disabled_state->retarget.left_reference.isApprox(previous->retarget.left_reference),
        "Skeleton NaN output corrupted reference");
}

void jacobianContracts()
{
    using namespace embodied_robot_model;
    auto options = std::make_shared<JacobianOptions>();
    options->model = {std::string(PROJECT_SOURCE_DIR) + "/test/fixtures/wbc_mz2501_v1_2.urdf",
        std::string(PROJECT_SOURCE_DIR) + "/config/MZ2501_V1.2/analytic_ik_service_node.yaml"};
    options->iterations = 2;
    JacobianWbcSolver solver;
    auto init = solver.init({"jacobian", options});
    require(init.status == SolverStatus::Ready, "Jacobian init: " + init.message);
    WholeBodyIK baseline(options->model);
    const auto& model = baseline.GetRobotModel();
    const auto description = std::dynamic_pointer_cast<const JacobianModelDescription>(init.model_description);
    require(description && description->joint_names == model.GetActiveJointNames() &&
        description->body_state_names == model.GetActiveJointBodyStateNames() &&
        description->reference_state.qpos.isApprox(model.MakeReferenceState().qpos) &&
        description->zero_state.qpos.isApprox(model.MakeZeroState().qpos),
        "Jacobian init metadata/default states differ from the actual solver model");
    auto input = std::make_shared<JacobianInput>();
    input->request.current_state = description->reference_state;
    if (input->request.current_state.qpos.size() == 0) input->request.current_state = description->zero_state;
    input->request.reference_state = input->request.current_state;
    input->request.time_step = options->integration_dt;
    input->request.options.enable_chassis = false;
    input->request.options.command_limits = model.GetCommandLimits();
    input->collision.enable_self_collision = false;
    input->collision.enable_environment = false;
    auto links = model.GetEndEffectorLinks();
    require(!links.empty(), "WBC model missing end effectors");
    const auto pose = model.GetLinkPoseInWorld(links.front().link_name, input->request.current_state);
    EndEffectorPose target;
    target.link_name = links.front().link_name;
    target.position = pose.translation() + Eigen::Vector3d(0.001, 0.0, 0.0);
    target.orientation = pose.rotation();
    input->request.target_poses = {target};
    PreparedFrame frame;
    frame.payload = input;
    frame.input.targets.push_back({1, {}});
    auto actual = solver.step(frame, {999999999, nullptr});
    require(actual.status == SolverStatus::Ready, "Jacobian solve: " + actual.message);
    auto output = std::dynamic_pointer_cast<const JacobianOutput>(actual.output);
    require(output && output->iterations.size() == 2, "WBC diagnostic rollout missing");
    auto expected_request = input->request;
    for (int i = 0; i < 2; ++i) {
        auto expected = baseline.Solve(expected_request, input->collision);
        expected_request.current_state.qpos += expected.qvel_cmd * options->integration_dt;
        expected_request.current_state.qvel = expected.qvel_cmd;
        require(output->iterations[i].state.qpos.isApprox(expected_request.current_state.qpos, 1e-11),
            "WBC cumulative integration changed");
    }
    require(output->selected.state.qpos.isApprox(output->iterations.back().state.qpos, 1e-12),
        "WBC selected point is not final integrated state");
    require(output->selected.qvel_cmd.head(6).isZero(), "fixed-base WBC generated base velocity");
    auto lazy = std::make_shared<JacobianOptions>(*options);
    lazy->lazy_base = true;
    lazy->persist_lazy_base = true;
    lazy->iterations = 3;
    input->request.options.enable_chassis = true;
    input->chassis_target = Eigen::Vector3d(0.5, 0.0, 0.0);
    require(solver.init({"lazy", lazy}).status == SolverStatus::Ready, "lazy init");
    const auto multi = solver.step(frame, {});
    require(multi.status == SolverStatus::Ready, "lazy solve: " + multi.message);
    const auto state = std::dynamic_pointer_cast<const JacobianState>(multi.proposed_state);
    lazy->iterations = 1;
    JacobianWbcSolver single;
    require(single.init({"lazy_one", lazy}).status == SolverStatus::Ready, "lazy one init");
    const auto one = single.step(frame, {});
    const auto one_state = std::dynamic_pointer_cast<const JacobianState>(one.proposed_state);
    require(state && one_state && state->lazy_base && one_state->lazy_base &&
        state->lazy_base->filtered_x == one_state->lazy_base->filtered_x &&
        state->lazy_base->filtered_vx == one_state->lazy_base->filtered_vx,
        "lazy base committed last preview iteration instead of first realtime step");
    SolverContext lazy_context;
    recordPublication(multi, true, lazy_context.published);
    solver.reset({"new session"});
    const auto reset = solver.step(frame, lazy_context);
    const auto reset_output = std::dynamic_pointer_cast<const JacobianOutput>(reset.output);
    const auto multi_output = std::dynamic_pointer_cast<const JacobianOutput>(multi.output);
    require(reset_output && reset_output->selected.state.base_pos.isApprox(multi_output->selected.state.base_pos, 1e-12),
        "reset reused old lazy base state");
    auto invalid = std::make_shared<JacobianOptions>(*options);
    invalid->integration_dt = 0.0;
    require(solver.init({"bad", invalid}).status == SolverStatus::InvalidInput, "bad WBC dt accepted");
    require(solver.step(frame, {}).status == SolverStatus::NotInitialized, "failed init left runnable backend");
}
}  // namespace

int main()
{
    try {
        independentModels();
        analyticContracts();
        modelDescriptionAndHeadCoordinates();
        analyticResetContracts();
        heldContracts();
        deliveredFrameSurvivesReplacement();
        skeletonContracts();
        jacobianContracts();
        std::cerr << "Solver backend contracts passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
