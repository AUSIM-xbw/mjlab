#include "hotel_fixture.h"
#include "solver/analytic_ik/hotel/core/kinematic.h"
#include "solver/analytic_ik/hotel/core/kinematic_utils.h"

#include <fstream>
#include <sstream>

#include <chrono>
#include <cmath>
#include <iostream>
#include <stdexcept>

namespace {
void require(bool value, const char* message)
{
    if (!value) throw std::runtime_error(message);
}

YAML::Node config()
{
    auto root = loadHotelYaml(std::string(PROJECT_SOURCE_DIR) +
        "/config/MZ2501_V1.2/analytic_ik_service_node.yaml");
    auto w = root["solver_params"]["solver_params"]["waist_ik"];
    // Historical solver-only fixtures have no operator reception history.
    // Gate contracts below explicitly enable it with their own input histories.
    w["return_gate"]["enabled"] = false;
    // Pin the historical posture and six-probe scoring independently of
    // deployment tuning; checkProductionResetHome loads the unmodified YAML.
    w["max_samples_per_cycle"] = 6;
    w["zero_return_confirm_sec"] = 0.30;
    w["smooth_mean_weight"] = 0.25;
    w["smooth_delta_weight"] = 0.5;
    w["smooth_return_reward"] = 0.5;
    w["smooth_return_hysteresis"] = 0.05;
    w["smooth_refine_samples"] = 3;
    w["zero_improve_epsilon"] = 0.005;
    w["zero_weight_waist2"] = 2.0;
    w["zero_weight_waist3"] = 2.0;
    root["general_config"]["reset_home_left_qpos"] = std::vector<float>{
        0.21953869f, 0.01621246f, 0.06809425f, -0.53807163f,
        -0.06923771f, -0.02269745f, 0.31681538f};
    root["general_config"]["reset_home_right_qpos"] = std::vector<float>{
        -0.21953869f, -0.01621246f, -0.06809425f, -0.53807163f,
        0.06923771f, 0.02269745f, 0.31681538f};
    return root;
}

// Exercise the deployment home directly: a static FK target after reset must
// not trigger passive waist recovery. Historical fixtures below stay separate.
void checkProductionResetHome()
{
    const auto root = loadHotelYaml(std::string(PROJECT_SOURCE_DIR) +
        "/config/MZ2501_V1.2/analytic_ik_service_node.yaml");
    WholeBodyKinematic model(root);
    const auto general = root["general_config"];
    const auto params = root["solver_params"]["solver_params"];
    const auto direction = root["waist_shoulder"]["waist_joint_direction"];
    std::array<float, 3> center{}, attraction{};
    for (int axis = 0; axis < 3; ++axis) {
        center[axis] = general["reset_home_waist_qpos"][axis].as<float>() /
            direction[axis].as<float>();
        attraction[axis] = general["attraction_target_waist" +
            std::to_string(axis + 1)].as<float>() / direction[axis].as<float>();
    }
    const auto home = center;
    const std::array<bool, 3> enabled{false, true, true};
    Eigen::VectorXf joints[2];
    Eigen::Matrix4f targets[2];
    float seeds[2];
    for (int side = 0; side < 2; ++side) {
        const auto values = general[side == 0 ?
            "reset_home_left_qpos" : "reset_home_right_qpos"];
        joints[side].resize(7);
        for (int j = 0; j < 7; ++j) joints[side][j] = values[j].as<float>();
        require(model.forwardBodyTargetPose(joints[side], side == 0,
            center[0], center[1], center[2], targets[side]), "reset home FK failed");
        const auto* arm = side == 0 ? model.pLeftArmKine.get() : model.pRightArmKine.get();
        const auto seed = arm->recoverThetaSeedFromJoint(joints[side]);
        const std::string prefix = side == 0 ? "recommended_left_theta_" :
            "recommended_right_theta_";
        seeds[side] = projectEquivalentAngleToRange(seed.theta,
            params[prefix + "min"].as<float>(), params[prefix + "max"].as<float>());
        require(std::isfinite(seeds[side]), "reset home seed recovery failed");
    }
    ArmCommandContinuity arms;
    arms.maxJointStep = params["arm_continuity_max_joint_step"].as<float>();
    arms.beginTarget({true, true}, joints[0], joints[1]);
    WaistSelectionHistory history;
    for (int frame = 0; frame < 120; ++frame) {
        history.beginTarget({true, true}, std::chrono::steady_clock::time_point{} +
            std::chrono::milliseconds(frame * 20), 0.2);
        WaistIkResult result;
        model.solveWithWaistSampling(arms, joints[0], joints[1], targets[0], targets[1],
            true, true, center[0], center[1], center[2], seeds[0], seeds[1], 0.05f,
            result, &enabled, &history, home[0], &attraction);
        require(!result.waistMoved && result.waist1 == home[0] &&
            result.waist2 == home[1] && result.waist3 == home[2],
            "production reset home triggered passive waist movement");
        require(result.solved && result.exact && result.armDetail.leftTargetReached &&
            result.armDetail.rightTargetReached && !result.armDetail.leftReachClamped &&
            !result.armDetail.rightReachClamped && !result.armDetail.leftHeld &&
            !result.armDetail.rightHeld, "production reset home lost original target");
        history.recordPublished(center, home, result, false);
        arms.recordPublished({true, true}, {true, true}, joints[0], joints[1]);
    }
}

void checkInvalidConfig()
{
    // Removed selectors must fail even when their value names the surviving
    // algorithm; otherwise stale deployment YAML would silently stay accepted.
    for (const char* version : {"MZ2501_V1.2", "MZ2603_V1.0"}) {
        for (const char* value : {"joint_smooth_return", "stable_zero_then_motion",
                "zero_then_minimum_motion", "minimum_motion_then_zero", "unknown"}) {
            auto root = loadHotelYaml(std::string(PROJECT_SOURCE_DIR) +
                "/config/" + version + "/analytic_ik_service_node.yaml");
            root["solver_params"]["solver_params"]["waist_ik"]
                ["passive_preference"] = value;
            WholeBodyKinematic rejected(root);
            require(!rejected.waistIkEnabled(), "removed preference was accepted");
        }
        for (const char* key : {"zero_cost_equivalence", "motion_tie_epsilon"}) {
            auto root = loadHotelYaml(std::string(PROJECT_SOURCE_DIR) +
                "/config/" + version + "/analytic_ik_service_node.yaml");
            root["solver_params"]["solver_params"]["waist_ik"][key] = 0.005;
            WholeBodyKinematic rejected(root);
            require(!rejected.waistIkEnabled(), "removed ranking parameter was accepted");
        }
        for (const char* key : {"zero_return_confirm_sec", "smooth_mean_weight",
                "smooth_delta_weight", "smooth_return_reward",
                "smooth_return_hysteresis", "smooth_refine_samples"}) {
            auto root = loadHotelYaml(std::string(PROJECT_SOURCE_DIR) +
                "/config/" + version + "/analytic_ik_service_node.yaml");
            root["solver_params"]["solver_params"]["waist_ik"].remove(key);
            WholeBodyKinematic rejected(root);
            require(!rejected.waistIkEnabled(), "missing smooth parameter was accepted");
        }
        auto noSlots = loadHotelYaml(std::string(PROJECT_SOURCE_DIR) +
            "/config/" + version + "/analytic_ik_service_node.yaml");
        auto waist = noSlots["solver_params"]["solver_params"]["waist_ik"];
        for (int axis = 1; axis <= 3; ++axis) {
            waist.remove("sample_range_waist" + std::to_string(axis));
            waist.remove("sample_step_waist" + std::to_string(axis));
        }
        WholeBodyKinematic rejected(noSlots);
        require(!rejected.waistIkEnabled(), "legacy non-slot configuration was accepted");
    }
    for (const char* key : {"zero_return_confirm_sec", "smooth_mean_weight",
             "smooth_delta_weight", "smooth_return_reward", "smooth_return_hysteresis",
             "smooth_refine_samples"}) {
        for (int variant = 0; variant < 4; ++variant) {
            auto root = config();
            auto w = root["solver_params"]["solver_params"]["waist_ik"];
            if (variant == 0) w.remove(key);
            if (variant == 1) w[key] = -1;
            if (variant == 2) w[key] = "not-a-number";
            if (variant == 3) w[key] = std::numeric_limits<double>::quiet_NaN();
            WholeBodyKinematic model(root);
            require(!model.waistIkEnabled(), "invalid smoothing configuration enabled solver");
        }
    }
    for (const char* key : {"max_samples_per_cycle", "sample_step_waist2", "zero_cost_equivalence"}) {
        auto malformed = config();
        malformed["solver_params"]["solver_params"]["waist_ik"][key] = "bad";
        WholeBodyKinematic rejected(malformed);
        require(!rejected.waistIkEnabled(), "legacy YAML catch swallowed smooth configuration error");
    }
    auto root = config();
    root["solver_params"]["solver_params"]["waist_ik"]["smooth_refine_samples"] = 4;
    WholeBodyKinematic model(root);
    require(!model.waistIkEnabled(), "unbounded refinement enabled solver");
}

// Gate history uses body-frame wrist points; a moving reference shoulder must
// never turn a stationary target into operator withdrawal.
void checkReturnGateHistory()
{
    auto root = config();
    auto gate = root["solver_params"]["solver_params"]["waist_ik"]["return_gate"];
    gate["enabled"] = true;
    gate["retract_window_frames"] = 4;
    gate["retract_noise_tolerance_m"] = 0.0005;
    gate["retract_min_distance_m"] = 0.010;
    gate["retract_max_wait_frames"] = 8;
    WholeBodyKinematic model(root);
    require(model.waistReturnGateEnabled(), "return gate did not enable");
    WaistReturnGateHistory history(model.solverParams().waistIk);
    const auto start = std::chrono::steady_clock::time_point{};
    std::array<Eigen::Vector3f, 2> shoulders{Eigen::Vector3f::Zero(), Eigen::Vector3f::Zero()};
    auto step = [&](int frame, float left, float right,
                    std::array<bool, 2> active = {true, true},
                    std::array<bool, 2> interrupted = {false, false}) {
        history.beginTarget(active, interrupted, start + std::chrono::milliseconds(frame * 20),
            {Eigen::Vector3f(left, 0, 0), Eigen::Vector3f(right, 0, 0)}, 0.2);
        const bool result = history.evaluate(shoulders);
        const auto counts = history.continuousFrames();
        require(history.evaluate(shoulders) == result && history.continuousFrames() == counts,
            "repeated solve advanced return gate history");
        return result;
    };
    for (int i = 0; i < 30; ++i) {
        shoulders[0].z() = 0.001f * i;
        require(!step(i, 0.5f + (i % 2) * 0.0001f, 0.5f),
            "static/noisy target or lift motion opened return gate");
    }
    shoulders[0].setZero();
    history.reset();
    for (int i = 0; i < 4; ++i) {
        require(step(i, 0.5f, 0.5f - i * 0.004f) == (i == 3),
            "any-arm fast withdrawal did not open at full window");
    }
    require(!step(4, 0.5f, 0.55f), "outward reversal retained withdrawal permission");
    history.reset();
    const std::array<float, 4> noisy_inward{0.5f, 0.494f, 0.4943f, 0.488f};
    for (int i = 0; i < 4; ++i) {
        require(step(i, 0.5f, noisy_inward[i]) == (i == 3),
            "small outward noise rejected otherwise continuous withdrawal");
    }
    require(!step(4, 0.5f, 0.4886f),
        "outward step beyond noise tolerance retained withdrawal permission");
    history.reset();
    for (int i = 0; i < 8; ++i) {
        require(step(i, 0.5f, 0.5f - i * 0.001f) == (i == 7),
            "slow withdrawal did not use continuous-frame fallback");
    }
    for (int i = 8; i < 12; ++i) step(i, 0.5f, 0.493f);
    require(history.continuousFrames()[1] == 0, "stop kept accumulating slow withdrawal");
    require(!step(12, 0.5f, 0.48f, {true, true}, {false, true}),
        "latched disable did not clear right history");
    require(history.sampleCounts()[1] == 1, "re-enable reused old target samples");
    step(13, 0.5f, 0.47f, {true, false});
    require(history.sampleCounts()[1] == 0, "held arm was counted as operator withdrawal");
    step(100, 0.5f, 0.46f);
    require(history.sampleCounts()[0] == 1 && history.sampleCounts()[1] == 1,
        "target gap retained old history");
    WaistReturnGateHistory other_source;
    require(other_source.sampleCounts()[0] == 0, "source histories are not independent");
    history.reset();
    require(history.sampleCounts()[0] == 0 && history.continuousFrames()[1] == 0,
        "reset retained gate history");
    gate["enabled"] = false;
    WholeBodyKinematic disabled(root);
    require(model.waistReturnGateEnabled(), "another model changed return gate configuration");
    history.configure(disabled.solverParams().waistIk);
    step(101, 0.5f, 0.45f);
    require(history.sampleCounts()[0] == 0 && !disabled.waistReturnGateEnabled(),
        "disabled gate cached target history");
}

void checkReturnGateConfig()
{
    for (const char* key : {"retract_window_frames", "retract_noise_tolerance_m",
                           "retract_min_distance_m", "retract_max_wait_frames"}) {
        auto root = config();
        auto gate = root["solver_params"]["solver_params"]["waist_ik"]["return_gate"];
        gate["enabled"] = true;
        gate["retract_window_frames"] = 8;
        gate["retract_noise_tolerance_m"] = 0.0005;
        gate["retract_min_distance_m"] = 0.010;
        gate["retract_max_wait_frames"] = 50;
        gate.remove(key);
        WholeBodyKinematic missing(root);
        require(!missing.waistIkEnabled(), "enabled gate accepted missing parameter");
        gate[key] = -1;
        WholeBodyKinematic invalid(root);
        require(!invalid.waistIkEnabled(), "enabled gate accepted invalid parameter");
    }
    auto root = config();
    root["solver_params"]["solver_params"]["waist_ik"].remove("return_gate");
    WholeBodyKinematic missing(root);
    require(missing.waistIkEnabled() && !missing.waistReturnGateEnabled(),
        "missing gate changed default behavior");
}

// Exercise the actual sampler boundary: permission must affect only optional
// return, while shell checks include held arms and retain measured active lift.
void checkReturnGateSelection()
{
    auto root = config();
    auto w = root["solver_params"]["solver_params"]["waist_ik"];
    w["zero_return_confirm_sec"] = 0.0;
    w["zero_return_confirm_frames"] = 1;
    auto gate = w["return_gate"];
    gate["enabled"] = true;
    gate["retract_window_frames"] = 4;
    gate["retract_noise_tolerance_m"] = 0.0005;
    gate["retract_min_distance_m"] = 0.010;
    gate["retract_max_wait_frames"] = 8;
    const std::array<bool, 3> sampled{false, true, true};
    const std::array<float, 3> attraction{0.16f, 0.0f, 0.0f};
    Eigen::VectorXf initial[2];
    for (int side = 0; side < 2; ++side) {
        initial[side].resize(7);
        const auto q = root["general_config"][side == 0 ?
            "reset_home_left_qpos" : "reset_home_right_qpos"];
        for (int j = 0; j < 7; ++j) initial[side][j] = q[j].as<float>();
        initial[side][3] = -0.9f;
    }
    auto run = [&](const std::array<float, 3>& center,
                   const std::array<Eigen::Matrix4f, 2>& targets,
                   std::array<bool, 2> valid = {true, true}) {
        WholeBodyKinematic model(root);
        ArmCommandContinuity arms;
        arms.maxJointStep = 0.1f;
        arms.beginTarget(valid, initial[0], initial[1]);
        Eigen::VectorXf q[2]{initial[0], initial[1]};
        float seeds[2]{};
        for (int side = 0; side < 2; ++side) {
            const auto* arm = side == 0 ? model.pLeftArmKine.get() : model.pRightArmKine.get();
            Eigen::Matrix4f local;
            require(arm->forwardTargetPose(q[side], local) &&
                arm->estimateThetaFromJoint(local, q[side], seeds[side]), "gate seed fixture failed");
        }
        WaistSelectionHistory history;
        history.beginTarget(valid, std::chrono::steady_clock::time_point{}, 0.2);
        WaistIkResult result;
        model.solveWithWaistSampling(arms, q[0], q[1], targets[0], targets[1],
            valid[0], valid[1], center[0], center[1], center[2], seeds[0], seeds[1],
            0.05f, result, &sampled, &history, attraction[0], &attraction);
        return std::make_tuple(result, q[0], q[1]);
    };
    auto targetsAt = [&](const std::array<float, 3>& center) {
        WholeBodyKinematic model(root);
        std::array<Eigen::Matrix4f, 2> targets;
        for (int side = 0; side < 2; ++side) {
            require(model.forwardBodyTargetPose(initial[side], side == 0,
                center[0], center[1], center[2], targets[side]), "gate FK fixture failed");
        }
        return targets;
    };
    const std::array<float, 3> low{0.04f, 0.0f, 0.0f};
    auto targets = targetsAt(low);
    auto result = std::get<0>(run(low, targets));
    require(result.returnGateEnabled && result.returnGateGeometry && result.returnGateAllowed,
        "active lift reference did not use measured height");
    // Keep the wrist fixed in body coordinates and move only measured lift.
    // At low lift the shoulder-to-wrist norm is exactly 0.5 m; raising lift
    // by 0.23 m makes it sqrt(0.4^2 + 0.53^2), outside the 0.555 m shell.
    auto shell_targets = targets;
    {
        WholeBodyKinematic geometry(root);
        Eigen::Matrix4f shoulders[2], waist;
        auto measured = low;
        geometry.pWaistKine->forward(measured[0], measured[1], measured[2],
            shoulders[0], shoulders[1], waist);
        for (int side = 0; side < 2; ++side) {
            shell_targets[side].block<3, 1>(0, 3) =
                shoulders[side].block<3, 1>(0, 3) + Eigen::Vector3f(0.4f, 0.0f, -0.3f);
        }
    }
    require(std::get<0>(run(low, shell_targets)).returnGateGeometry &&
        !std::get<0>(run({0.27f, 0.0f, 0.0f}, shell_targets)).returnGateGeometry,
        "B ignored measured active lift or substituted attraction height");
    targets[1](0, 3) += 10.0f;
    result = std::get<0>(run(low, targets));
    require(!result.returnGateGeometry && !result.returnGateAllowed && !result.centerExact,
        "held-arm shell failure did not close B");
    require(std::get<0>(run(low, targets, {true, false})).returnGateGeometry,
        "inactive arm incorrectly vetoed shell check");
    // Compare the same recovery snapshot with and without the gate, including
    // arm commands and sample budget, not just whether either path moved.
    const auto recovery = run(low, targets);
    gate["enabled"] = false;
    const auto legacy = run(low, targets);
    require(std::get<0>(recovery).waist1 == std::get<0>(legacy).waist1 &&
        std::get<0>(recovery).waist2 == std::get<0>(legacy).waist2 &&
        std::get<0>(recovery).waist3 == std::get<0>(legacy).waist3 &&
        std::get<0>(recovery).evaluatedSamples == std::get<0>(legacy).evaluatedSamples &&
        std::get<1>(recovery).isApprox(std::get<1>(legacy), 0.0f) &&
        std::get<2>(recovery).isApprox(std::get<2>(legacy), 0.0f),
        "return gate changed nonexact recovery");
    w.remove("return_gate");
    const auto absent = run(low, targets);
    require(std::get<0>(absent).evaluatedSamples == std::get<0>(legacy).evaluatedSamples &&
        std::get<1>(absent).isApprox(std::get<1>(legacy), 0.0f) &&
        std::get<2>(absent).isApprox(std::get<2>(legacy), 0.0f),
        "disabled gate differs from absent configuration");
    w["return_gate"] = gate;
    w["return_gate"]["enabled"] = true;
    // Published exact pose reconstructed from the 23.01767 s fridge recording.
    // FK constructs the two fixed targets; the zero-waist geometry is far out
    // of reach while this bent-waist center is safe and exactly solvable.
    initial[0] << -0.2426798344f, -0.03921603039f, 0.644766748f,
        -1.344398022f, 0.09017314762f, 0.2157523185f, -0.8751111627f;
    initial[1] << 0.9163196683f, -0.5018416047f, -0.02563489974f,
        -0.6152240634f, 0.1755557209f, 0.1234317198f, -0.961304605f;
    const std::array<float, 3> bent{0.04847725f, 1.087502122f, 0.679065645f};
    result = std::get<0>(run(bent, targetsAt(bent)));
    require(result.centerExact && !result.returnGateAllowed,
        "fridge fixture did not cover exact center outside zero shell");
    require(!result.waistMoved && result.evaluatedSamples == 1 && result.exact,
        "closed gate sampled optional return or lost center exactness");
}

void checkHistory()
{
    WaistSelectionHistory h;
    WaistIkResult r;
    r.smoothSelection = r.exact = r.centerExact = r.solved = true;
    r.smoothMask[3] = true;
    r.smoothDelta[3] = 0.02f;
    const auto start = std::chrono::steady_clock::time_point{};
    h.beginTarget({true, false}, start, 0.2);
    h.recordPublished({}, {}, r, false);
    h.beginTarget({true, false}, start + std::chrono::milliseconds(20), 0.2);
    require(h.predictedDelta()[3] == 0.0f, "first frame invented interval history");
    h.recordPublished({}, {}, r, false);
    h.beginTarget({true, false}, start + std::chrono::milliseconds(60), 0.2);
    require(std::abs(h.predictedDelta()[3] - 0.04f) < 1e-7f,
            "variable-period prediction did not scale previous increment");
    require(std::abs(h.stableDuration() - 0.06) < 1e-9, "confirmation used frame count as time");
    const auto saved = h.predictedDelta();
    require(saved == h.predictedDelta(), "read-only score consumed history");
    r.smoothDelta[3] = 0.0f;
    h.recordPublished({}, {}, r, false);
    h.beginTarget({true, false}, start + std::chrono::milliseconds(80), 0.2);
    require(h.predictedDelta()[3] == 0.0f, "published hold retained old velocity");
    r.centerExact = false;
    h.recordPublished({}, {}, r, false);
    require(h.stableDuration() == 0.0 && h.exactCenterFrames == 0,
            "recovery did not invalidate return confirmation");
    h.recordPublished({}, {}, r, true);
    require(!h.deltaMask()[3], "freeze retained rejected motion history");
    r.centerExact = true;
    h.beginTarget({true, false}, start + std::chrono::milliseconds(100), 0.2);
    h.recordPublished({}, {}, r, false);
    h.beginTarget({false, true}, start + std::chrono::milliseconds(120), 0.2);
    require(h.exactCenterFrames == 0, "operator hand switch kept confirmation");
    h.recordPublished({}, {}, r, false);
    h.beginTarget({false, true}, start + std::chrono::milliseconds(321), 0.2);
    require(h.exactCenterFrames == 0 && !h.deltaMask()[3], "target gap kept smooth history");
}

// Contract tests use the production FK to measure held-target invariance. They are
// not an independent geometry oracle; the existing URDF-chain tests cover geometry.
void checkHeldSequence(bool heldLeft, int budget, bool tightContinuity = false, bool sampleHeight = false)
{
    auto root = config();
    root["solver_params"]["solver_params"]["waist_ik"]["max_samples_per_cycle"] = budget;
    if (tightContinuity) {
        auto w = root["solver_params"]["solver_params"]["waist_ik"];
        // The coarse-grid fixture requires an off-center point one 0.04 rad
        // step away. Production ranges may be narrower than this test grid.
        w["sample_range_waist2"] = 0.04;
        w["sample_range_waist3"] = 0.04;
        w["sample_step_waist2"] = 0.04;
        w["sample_step_waist3"] = 0.04;
        w["zero_improve_epsilon"] = 0.001;
    }
    WholeBodyKinematic model(root);
    require(model.waistIkEnabled(), "valid smooth config was disabled");
    ArmCommandContinuity arms;
    arms.maxJointStep = tightContinuity ? 0.01f : 0.1f;
    Eigen::VectorXf joints[2];
    float seeds[2];
    Eigen::Matrix4f targets[2];
    std::array<float, 3> center{sampleHeight ? 0.18f : 0.16f, 0.20f, -0.10f};
    const std::array<float, 3> attraction{0.16f, 0.0f, 0.0f};
    const std::array<bool, 3> enabled{sampleHeight, true, true};
    for (int side = 0; side < 2; ++side) {
        joints[side].resize(7);
        const auto values = root["general_config"][side == 0 ?
            "reset_home_left_qpos" : "reset_home_right_qpos"];
        for (int j = 0; j < 7; ++j) joints[side][j] = values[j].as<float>();
        joints[side][3] = -0.9f;
        arms.reference[side] = joints[side];
        require(model.forwardBodyTargetPose(joints[side], side == 0,
            center[0], center[1], center[2], targets[side]), "fixture FK failed");
        const auto* arm = side == 0 ? model.pLeftArmKine.get() : model.pRightArmKine.get();
        Eigen::Matrix4f local;
        require(arm->forwardTargetPose(joints[side], local) &&
            arm->estimateThetaFromJoint(local, joints[side], seeds[side]), "fixture seed failed");
    }
    WaistSelectionHistory history;
    bool moved = false, refined = false, centerRefined = false;
    for (int frame = 0; frame < 50; ++frame) {
        const auto now = std::chrono::steady_clock::time_point{} + std::chrono::milliseconds(frame * 20);
        history.beginTarget({true, true}, now, 0.2);
        const auto oldDirection = history.direction;
        const int oldFrames = history.exactCenterFrames;
        WaistIkResult result;
        model.solveWithWaistSampling(arms, joints[0], joints[1], targets[0], targets[1],
            true, true, center[0], center[1], center[2], seeds[0], seeds[1], 0.05f,
            result, &enabled, &history, 0.16f, &attraction);
        require(history.direction == oldDirection && history.exactCenterFrames == oldFrames,
            "trial changed publication history");
        require(result.exact && result.armDetail.leftTargetReached && result.armDetail.rightTargetReached &&
            !result.armDetail.leftReachClamped && !result.armDetail.rightReachClamped,
            "fixed-target return lost actual target reachability");
        require(result.evaluatedSamples <= budget + 1, "refinement exceeded shared probe budget");
        require(result.smoothMask[0] == sampleHeight, "height mode not respected by motion history");
        if (frame < 15) require(!result.waistMoved && result.zeroReturnPending,
            "return started before 300 ms of published exact centers");
        moved = moved || result.waistMoved;
        refined = refined || result.refinementSamples > 0;
        centerRefined = centerRefined || (result.refinedFromCenter && result.waistMoved);
        const std::array<float, 3> published{result.waist1, result.waist2, result.waist3};
        for (int side = 0; side < 2; ++side) {
            require((joints[side] - arms.reference[side]).cwiseAbs().maxCoeff() <= arms.maxJointStep + 1e-6f,
                "joint score bypassed continuity limit");
            Eigen::Matrix4f actual;
            require(model.forwardBodyTargetPose(joints[side], side == 0,
                published[0], published[1], published[2], actual), "output FK failed");
            require((actual.block<3, 1>(0, 3) - targets[side].block<3, 1>(0, 3)).norm() < 1e-5f &&
                Eigen::Quaternionf(actual.block<3, 3>(0, 0)).angularDistance(
                    Eigen::Quaternionf(targets[side].block<3, 3>(0, 0))) < 1e-4f,
                "published waist/arm combination moved held target");
        }
        history.recordPublished(center, published, result, false);
        arms.recordPublished({true, true}, {true, true}, joints[0], joints[1]);
        center = published;
    }
    if (budget >= 6) require(moved && refined, "smoothing achieved invariance by permanent hold");
    if (budget == 0) require(!moved, "zero budget moved waist");
    if (tightContinuity) require(centerRefined, "no coarse exact solution: center refinement never advanced");
    // An unreachable operator goal must retain ordinary recovery semantics;
    // target provenance cannot introduce an extra whole-body rejection.
    targets[heldLeft ? 1 : 0](0, 3) += 10.0f;
    WaistIkResult recovery;
    const auto success = model.solveWithWaistSampling(arms, joints[0], joints[1],
        targets[0], targets[1], true, true, center[0], center[1], center[2],
        seeds[0], seeds[1], 0.05f, recovery, &enabled, &history, 0.16f, &attraction);
    require(!recovery.exact, "unreachable operator target was marked reached");
    for (int side = 0; side < 2; ++side) {
        if (side == 0 ? success.first : success.second) {
            require(joints[side].allFinite() &&
                (joints[side] - arms.reference[side]).cwiseAbs().maxCoeff() <=
                    arms.maxJointStep + 1e-6f,
                "unreachable recovery bypassed command continuity");
        }
    }
    history.recordPublished(center, center, recovery, true);
    require(history.exactCenterFrames == 0 && !history.deltaMask()[3],
        "explicit freeze must discard trial smoothing state");
}
// Twenty locally reconstructed plateau frames from the 2026-10-27 return bag.
// Feedback remains external input; this checks missed search directions, not a
// closed-loop robot trajectory. Held targets use the previous command FK here.
void checkRecordedReturnPlateaus()
{
    auto root = config();
    WholeBodyKinematic model(root);
    const auto dirs = model.pWaistKine->waistJointDirection;
    std::ifstream input(std::string(PROJECT_SOURCE_DIR) +
        "/test/fixtures/passive_return_plateaus_1027.csv");
    require(input.good(), "missing return plateau fixture");
    auto timePoint = [](double seconds) {
        return std::chrono::steady_clock::time_point(
            std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                std::chrono::duration<double>(seconds)));
    };
    int count = 0;
    std::string line;
    while (std::getline(input, line)) {
        std::replace(line.begin(), line.end(), ',', ' ');
        std::istringstream stream(line);
        std::vector<double> values;
        std::string field;
        while (stream >> field) values.push_back(std::stod(field));
        require(values.size() == 94, "invalid plateau fixture row");
        auto joint = [&](int start) {
            Eigen::VectorXf q(7);
            for (int j = 0; j < 7; ++j) q[j] = values[start + j];
            return q;
        };
        const std::array<bool, 2> op{std::isfinite(values[3]), std::isfinite(values[10])};
        const std::array<bool, 3> enabled{false, true, true};
        const std::array<float, 3> center{0.26f,
            float(values[42] / dirs[1]), float(values[43] / dirs[2])};
        const std::array<float, 3> attraction{0.26f, 0.0f, 0.0f};
        ArmCommandContinuity arms;
        arms.maxJointStep = 0.1f;
        arms.reference = {joint(44), joint(51)};
        Eigen::Matrix4f target[2];
        float seeds[2];
        for (int side = 0; side < 2; ++side) {
            if (op[side]) {
                const int start = 3 + 7 * side;
                Eigen::Matrix4f pose = Eigen::Matrix4f::Identity(), offset;
                pose.block<3, 1>(0, 3) = Eigen::Vector3f(values[start], values[start + 1], values[start + 2]);
                pose.block<3, 3>(0, 0) = Eigen::Quaternionf(values[start + 6],
                    values[start + 3], values[start + 4], values[start + 5]).normalized().toRotationMatrix();
                const auto node = root[side == 0 ? "left_arm" : "right_arm"]["target_pose_link8_T_ee"];
                for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) offset(i, j) = node[i][j].as<float>();
                target[side] = pose * offset;
            } else {
                require(model.forwardBodyTargetPose(arms.reference[side], side == 0,
                    center[0], center[1], center[2], target[side]), "plateau held FK failed");
            }
            const auto* arm = side == 0 ? model.pLeftArmKine.get() : model.pRightArmKine.get();
            const auto seed = arm->recoverThetaSeedFromJoint(arms.reference[side]);
            seeds[side] = projectEquivalentAngleToRange(seed.theta,
                side == 0 ? -0.1f : 1.47f, side == 0 ? float(M_PI_2) : float(M_PI));
        }
        WaistSelectionHistory history;
        WaistIkResult previous;
        previous.smoothSelection = previous.exact = previous.centerExact = previous.solved = true;
        for (int k = 0; k < 18; ++k) {
            history.beginTarget({true, true}, timePoint(values[1] - 0.4 + 0.02 * k), 0.2);
            history.recordPublished(center, center, previous, false);
        }
        history.beginTarget({true, true}, timePoint(values[76]), 0.2);
        history.recordPublished(center, center, previous, false);
        for (int j = 1; j < 17; ++j) {
            previous.smoothDelta[j] = values[41 + j] - values[77 + j];
            previous.smoothMask[j] = true;
        }
        history.beginTarget({true, true}, timePoint(values[75]), 0.2);
        history.recordPublished(center, center, previous, false);
        history.beginTarget({true, true}, timePoint(values[1]), 0.2);
        Eigen::VectorXf joints[2]{joint(27), joint(34)};
        WaistIkResult result;
        model.solveWithWaistSampling(arms, joints[0], joints[1], target[0], target[1],
            true, true, center[0], center[1], center[2], seeds[0], seeds[1], 0.05f,
            result, &enabled, &history, 0.26f, &attraction);
        require(result.centerExact && result.exact && result.waistMoved &&
            result.refinementSamples > 0, "verified return plateau still holds despite fine progress");
        require(result.evaluatedSamples <= 7, "plateau return exceeded six non-center probes");
        require(std::hypot(center[1], center[2]) - std::hypot(result.waist2, result.waist3) > 0.005f,
            "plateau return bypassed original progress gate");
        const float gain = std::hypot(center[1], center[2]) - std::hypot(result.waist2, result.waist3);
        require(result.smoothCost - 0.5f * std::min(gain / 0.005f, 2.0f) <=
            result.centerSmoothCost - 0.05f, "plateau return bypassed original joint score");
        require(result.armDetail.leftExact && result.armDetail.rightExact &&
            !result.armDetail.leftReachClamped && !result.armDetail.rightReachClamped,
            "plateau return relaxed exact/unclamped contract");
        for (int side = 0; side < 2; ++side) {
            require((joints[side] - arms.reference[side]).cwiseAbs().maxCoeff() <= 0.1f + 1e-6f,
                "plateau return bypassed arm continuity");
            Eigen::Matrix4f actual;
            require(model.forwardBodyTargetPose(joints[side], side == 0,
                result.waist1, result.waist2, result.waist3, actual), "plateau result FK failed");
            require((actual.block<3, 1>(0, 3) - target[side].block<3, 1>(0, 3)).norm() < 1e-5f &&
                Eigen::Quaternionf(actual.block<3, 3>(0, 0)).angularDistance(
                    Eigen::Quaternionf(target[side].block<3, 3>(0, 0))) < 1e-4f,
                "plateau return moved original control point");
        }
        ++count;
    }
    require(count == 20, "incomplete return plateau fixture");
}
}  // namespace

int main(int argc, char** argv)
{
    try {
        checkProductionResetHome();
        if (argc == 2 && std::string(argv[1]) == "--reset-home") return 0;
        checkInvalidConfig();
        checkReturnGateConfig();
        checkReturnGateHistory();
        checkReturnGateSelection();
        checkHistory();
        checkRecordedReturnPlateaus();
        checkHeldSequence(false, 6, true);
        checkHeldSequence(false, 6, false, true);
        for (const bool heldLeft : {false, true}) {
            for (const int budget : {0, 1, 3, 6}) checkHeldSequence(heldLeft, budget);
        }
        std::cout << "passive joint smoothing contracts passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
