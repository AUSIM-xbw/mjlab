#include "hotel_fixture.h"
#include "solver/analytic_ik/hotel/core/kinematic.h"

#include <array>
#include <cmath>
#include <iostream>
#include <iomanip>
#include <stdexcept>
#include <string>

namespace {

void require(bool condition, const std::string& message)
{
    if (!condition) {
        throw std::runtime_error(message);
    }
}

// These are tracking-contract fixtures, not an independent geometry oracle.
// Preserve each robot's geometry and use a bent home elbow to avoid the known
// MZ2501 reset pose lying 18 um outside the configured reach margin. MZ2603 uses
// an explicit bent fixture so local zero-home reset experiments do not turn
// preexisting tracking tests into unintended seed-singularity tests.
Eigen::VectorXf referenceJoint(const YAML::Node& config, bool left)
{
    if (config["waist_shoulder"]["waist_type"].as<std::string>() == "rotation") {
        Eigen::VectorXf joint(7);
        if (left) {
            joint << 0.09f, 0.18f, 0.16f, -1.67f, -1.60f, 0.17f, -0.13f;
        } else {
            joint << -0.09f, -0.18f, -0.16f, 1.67f, 1.60f, -0.17f, -0.13f;
        }
        return joint;
    }
    const auto values = config["general_config"]
        [left ? "reset_home_left_qpos" : "reset_home_right_qpos"];
    Eigen::VectorXf joint(7);
    for (int index = 0; index < 7; ++index) {
        joint[index] = values[index].as<float>();
    }
    if (config["waist_shoulder"]["waist_type"].as<std::string>() == "lift") {
        joint[3] = -0.9f;
    }
    return joint;
}

Eigen::Matrix4f bodyTarget(WholeBodyKinematic& model,
                           const Eigen::VectorXf& joint, bool left,
                           const std::array<float, 3>& waist)
{
    Eigen::Matrix4f target;
    require(model.forwardBodyTargetPose(joint, left, waist[0], waist[1],
                                       waist[2], target), "fixture FK failed");
    return target;
}

// Evaluate the original target-pose control point rather than the analytic wrist.
float trackingCost(const YAML::Node& config, const Eigen::Matrix4f& actual,
                   const Eigen::Matrix4f& goal, bool left)
{
    const auto arm = config[left ? "left_arm" : "right_arm"];
    Eigen::Matrix4f offset;
    for (int row = 0; row < 4; ++row) {
        for (int col = 0; col < 4; ++col) {
            offset(row, col) = arm["target_pose_link8_T_ee"][row][col].as<float>();
        }
    }
    const Eigen::Matrix4f actual_link = actual * offset.inverse();
    const Eigen::Matrix4f goal_link = goal * offset.inverse();
    const float angle = Eigen::AngleAxisf(goal_link.block<3, 3>(0, 0).transpose() *
        actual_link.block<3, 3>(0, 0)).angle();
    return arm["approximate_ik"]["position_weight"].as<float>() *
        (actual_link.block<3, 1>(0, 3) - goal_link.block<3, 1>(0, 3)).squaredNorm() +
        arm["approximate_ik"]["orientation_weight"].as<float>() * angle * angle;
}

float thetaFromJoint(WholeBodyKinematic& model,
                     const Eigen::VectorXf& joint, bool left)
{
    auto* arm = left ? model.pLeftArmKine.get() : model.pRightArmKine.get();
    Eigen::Matrix4f target;
    float theta = 0.0f;
    require(arm->forwardTargetPose(joint, target) &&
                arm->estimateThetaFromJoint(target, joint, theta),
            "fixture theta reconstruction failed");
    return theta;
}

// Each scenario uses the same required command-history contract as production.
void checkTracking(const std::string& version, bool held_right = false)
{
    YAML::Node config = loadHotelYaml(std::string(PROJECT_SOURCE_DIR) +
        "/config/" + version + "/analytic_ik_service_node.yaml");
    for (const char* side : {"left_arm", "right_arm"}) {
        require(std::abs(config[side]["approximate_ik"]["orientation_weight"]
                             .as<float>() - 0.2f) < 1e-7f,
                version + ": production orientation weight must enable pose tracking");
    }
    WholeBodyKinematic model(config);
    require(std::abs(model.armContinuityMaxJointStep() - 0.1f) < 1e-7f,
            version + ": production configuration must enable arm continuity");
    const bool lift = config["waist_shoulder"]["waist_type"].as<std::string>() == "lift";
    const std::array<float, 3> center{lift ? 0.16f : 0.0f, 0.0f, 0.0f};
    const std::array<float, 3> attraction = center;
    const std::array<bool, 3> enabled{true, true, true};
    ArmCommandContinuity history;
    history.maxJointStep = model.armContinuityMaxJointStep();
    history.reference[0] = referenceJoint(config, true);
    history.reference[1] = referenceJoint(config, false);
    const auto reference_before = history.reference;
    Eigen::VectorXf left = history.reference[0];
    Eigen::VectorXf right = history.reference[1];
    Eigen::VectorXf left_goal_joint = left;
    Eigen::VectorXf right_goal_joint = right;
    left_goal_joint[4] += held_right ? 0.03f : 0.4f;
    if (!held_right) {
        right_goal_joint[4] -= 0.4f;
    }
    const auto left_goal = bodyTarget(model, left_goal_joint, true, center);
    const auto right_goal = bodyTarget(model, right_goal_joint, false, center);
    const float before = trackingCost(config, bodyTarget(model, left, true, center),
                                     left_goal, true) +
        trackingCost(config, bodyTarget(model, right, false, center), right_goal, false);
    float left_seed = thetaFromJoint(model, left, true);
    float right_seed = thetaFromJoint(model, right, false);
    // The solve buffers may come from feedback and differ from the last command.
    // The per-publication bound must remain anchored to history, not these values.
    if (!held_right) {
        left[4] += 0.25f;
        right[4] -= 0.25f;
    }
    WaistSelectionHistory waist_history;
    WaistIkResult result;
    const auto success = model.solveWithWaistSampling(
        history, left, right, left_goal, right_goal, true, true,
        lift ? center[0] : center[2], center[1], lift ? center[2] : center[0],
        left_seed, right_seed, 0.05f, result, &enabled, &waist_history,
        center[0], &attraction
    );
    const float step = std::max((left - reference_before[0]).cwiseAbs().maxCoeff(),
                                (right - reference_before[1]).cwiseAbs().maxCoeff());
    const std::array<float, 3> output_waist{result.waist1, result.waist2, result.waist3};
    const float after = trackingCost(config, bodyTarget(model, left, true, output_waist),
                                    left_goal, true) +
        trackingCost(config, bodyTarget(model, right, false, output_waist),
                     right_goal, false);
    std::cout << version << " passive max step=" << step << " cost=" << before
              << " -> " << after << " solved=" << result.solved
              << " held-right=" << held_right << '\n';
    require(success.first && success.second && result.solved && left.allFinite() &&
                right.allFinite(), version + ": passive tracking must publish finite arms");
    require(step <= 0.100001f && step > 1e-5f,
            version + ": passive tracking must advance within publication step bound");
    require(after < before - 1e-6f,
            version + ": passive tracking must improve original control-point error");
    if (held_right) {
        const auto actual = bodyTarget(model, right, false, output_waist);
        require((actual - right_goal).cwiseAbs().maxCoeff() < 2e-4f,
                version + ": held arm must preserve its body pose, not just publish finite q");
    }
    for (int side = 0; side < 2; ++side) {
        require((history.reference[side].array() == reference_before[side].array()).all(),
                version + ": solver probes must not commit publication history");
    }
}

// A released hand contributes one feedback-FK target H. Exercise bounded
// recovery toward an operator goal beyond one command step with H fixed; the
// ROS integration test separately compares the two actual target-source paths.
void checkAnchoredRecovery(const std::string& version, bool held_left)
{
    const auto config = loadHotelYaml(std::string(PROJECT_SOURCE_DIR) +
        "/config/" + version + "/analytic_ik_service_node.yaml");
    WholeBodyKinematic model(config);
    const bool lift = config["waist_shoulder"]["waist_type"].as<std::string>() == "lift";
    const std::array<float, 3> center{lift ? 0.16f : 0.0f, 0.0f, 0.0f};
    const std::array<bool, 3> enabled{true, true, true};
    ArmCommandContinuity history;
    history.maxJointStep = model.armContinuityMaxJointStep();
    history.reference = {referenceJoint(config, true), referenceJoint(config, false)};
    const int active = held_left ? 1 : 0;
    auto goal_joint = history.reference;
    goal_joint[active][4] += active == 0 ? 0.4f : -0.4f;
    const std::array<Eigen::Matrix4f, 2> targets{
        bodyTarget(model, goal_joint[0], true, center),
        bodyTarget(model, goal_joint[1], false, center)};
    auto joints = history.reference;
    std::array<float, 2> seeds{
        thetaFromJoint(model, joints[0], true), thetaFromJoint(model, joints[1], false)};
    auto waist = center;
    WaistSelectionHistory waist_history;
    const float before = trackingCost(config, bodyTarget(model, joints[active],
        active == 0, waist), targets[active], active == 0);
    float after = before;
    int longest_hold = 0, holds = 0;
    for (int frame = 0; frame < 12; ++frame) {
        waist_history.beginTarget({true, true},
            std::chrono::steady_clock::time_point{} +
                std::chrono::milliseconds(frame * 20), 0.2);
        WaistIkResult result;
        const auto success = model.solveWithWaistSampling(history, joints[0], joints[1],
            targets[0], targets[1], true, true,
            lift ? waist[0] : waist[2], waist[1], lift ? waist[2] : waist[0],
            seeds[0], seeds[1], 0.05f, result, &enabled,
            &waist_history, center[0], &center);
        require(result.solved && success.first && success.second,
            version + ": FK-anchored recovery must retain publishable arms");
        float max_step = 0.0f;
        for (int side = 0; side < 2; ++side) {
            require(joints[side].allFinite(), version + ": nonfinite recovery command");
            max_step = std::max(max_step,
                (joints[side] - history.reference[side]).cwiseAbs().maxCoeff());
        }
        require(max_step <= history.maxJointStep + 1e-6f,
            version + ": anchored recovery bypassed continuity");
        const std::array<float, 3> published{result.waist1, result.waist2, result.waist3};
        after = trackingCost(config, bodyTarget(model, joints[active],
            active == 0, published), targets[active], active == 0);
        // Settled-target holds are expected; count only stalls before recovery.
        holds = max_step < 1e-6f && after > 1e-6f ? holds + 1 : 0;
        longest_hold = std::max(longest_hold, holds);
        // H is fixed across frames. This reachable fixture should retain its pose
        // while the operator arm recovers through multiple bounded commands.
        const int held = 1 - active;
        require(trackingCost(config, bodyTarget(model, joints[held], held == 0,
            published), targets[held], held == 0) < 1e-6f,
            version + ": fixed FK target drifted during bounded recovery");
        history.recordPublished({true, true}, {success.first, success.second},
            joints[0], joints[1]);
        waist_history.recordPublished(waist, published, result, false);
        waist = published;
    }
    std::cout << version << " anchored held_left=" << held_left << " cost="
              << before << " -> " << after << " longest_hold=" << longest_hold << '\n';
    require(after < before * 0.05f,
        version + ": fixed-H recovery made insufficient operator progress");
}

// Reaching a fixed target numerically must still allow time-confirmed smooth
// waist return. Every probe uses the same publication snapshot;
// only this simulated publisher advances the two caller-owned histories.
void checkZeroReturn(const std::string& version, bool held_right)
{
    YAML::Node config = loadHotelYaml(std::string(PROJECT_SOURCE_DIR) +
        "/config/" + version + "/analytic_ik_service_node.yaml");
    for (const char* side : {"left_arm", "right_arm"}) {
        require(std::abs(config[side]["approximate_ik"]["orientation_weight"]
                             .as<float>() - 0.2f) < 1e-7f,
                version + ": production orientation weight must enable pose tracking");
    }
    // This regression verifies the six-probe contract independently of local
    // production tuning; the solver must respect the fixture's explicit budget.
    config["solver_params"]["solver_params"]["waist_ik"]["max_samples_per_cycle"] = 6;
    WholeBodyKinematic model(config);
    require(std::abs(model.armContinuityMaxJointStep() - 0.1f) < 1e-7f,
            version + ": production configuration must enable arm continuity");
    const bool lift = config["waist_shoulder"]["waist_type"].as<std::string>() == "lift";
    std::array<float, 3> center{lift ? 0.16f : 0.0f, 0.12f, 0.08f};
    const std::array<float, 3> attraction{lift ? 0.16f : 0.0f, 0.0f, 0.0f};
    const std::array<bool, 3> enabled{false, true, true};
    ArmCommandContinuity history;
    history.maxJointStep = model.armContinuityMaxJointStep();
    history.reference[0] = referenceJoint(config, true);
    history.reference[1] = referenceJoint(config, false);
    const auto left_goal = bodyTarget(model, history.reference[0], true, center);
    const auto right_goal = bodyTarget(model, history.reference[1], false, center);
    float left_seed = thetaFromJoint(model, history.reference[0], true);
    float right_seed = thetaFromJoint(model, history.reference[1], false);
    WaistSelectionHistory waist_history;
    bool moved = false;
    // Use deterministic 20 ms targets: the time gate needs 300 ms, independently
    // of the three-frame gate. Geometry and continuity assertions remain unchanged.
    for (int frame = 0; frame < 50; ++frame) {
        waist_history.beginTarget({true, true},
            std::chrono::steady_clock::time_point{} +
                std::chrono::milliseconds(frame * 20), 0.2);
        Eigen::VectorXf left = history.reference[0];
        Eigen::VectorXf right = history.reference[1];
        const auto reference_before = history.reference;
        const auto direction_before = waist_history.direction;
        const auto confirmation_before = waist_history.exactCenterFrames;
        WaistIkResult result;
        const auto success = model.solveWithWaistSampling(
            history, left, right, left_goal, right_goal, true, true,
            lift ? center[0] : center[2], center[1], lift ? center[2] : center[0],
            left_seed, right_seed, 0.05f, result, &enabled, &waist_history,
            attraction[0], &attraction);
        const float step = std::max((left - reference_before[0]).cwiseAbs().maxCoeff(),
                                    (right - reference_before[1]).cwiseAbs().maxCoeff());
        const std::array<float, 3> published{result.waist1, result.waist2, result.waist3};
        std::cout << version << " return frame=" << frame << " held=" << held_right
                  << " step=" << step << " exact=" << result.exact
                  << " centerExact=" << result.centerExact
                  << " moved=" << result.waistMoved << '\n';
        require(success.first && success.second && result.solved &&
                    step <= 0.100001f, version + ": waist return must remain continuous");
        require(result.centerExact, version + ": reached center must count for confirmation");
        require(result.evaluatedSamples <= 7,
                version + ": continuity must preserve non-center probe budget");
        if (frame < 15) {
            require(!result.waistMoved && result.zeroReturnPending,
                    version + ": waist attraction must wait for 300 ms of exact publications");
        }
        require(waist_history.direction == direction_before &&
                    waist_history.exactCenterFrames == confirmation_before,
                version + ": probes must not advance waist history");
        for (int side = 0; side < 2; ++side) {
            require((history.reference[side].array() == reference_before[side].array()).all(),
                    version + ": probes must not advance arm history");
        }
        if (held_right) {
            require((bodyTarget(model, right, false, published) - right_goal)
                        .cwiseAbs().maxCoeff() < 2e-4f,
                    version + ": moving waist must exactly compensate the held arm");
        }
        moved = moved || result.waistMoved;
        history.recordPublished({true, true}, {success.first, success.second}, left, right);
        waist_history.recordPublished(center, published, result, false);
        center = published;
    }
    require(moved, version + ": continuous arm tracking must not starve waist return");
}

// The reset regression starts from real straight feedback, never from the
// virtual elbow used only to recover seeds. Require FK progress across frames
// so a finite but permanently held command cannot masquerade as recovery.
void checkStraightResetProgress(const std::array<float, 3>& initial_waist)
{
    YAML::Node config = loadHotelYaml(std::string(PROJECT_SOURCE_DIR) +
        "/config/MZ2603_V1.0/analytic_ik_service_node.yaml");
    // This fixture explicitly models the corrected -122..+7 degree limit;
    // unrelated local test/home settings must not decide whether zero is legal.
    config["left_arm"]["joint_upper_bound"][3] = 7.0f;
    WholeBodyKinematic model(config);
    ArmCommandContinuity history;
    history.maxJointStep = model.armContinuityMaxJointStep();
    history.reference = {Eigen::VectorXf::Zero(7), Eigen::VectorXf::Zero(7)};
    const auto left_recovery = model.pLeftArmKine->recoverThetaSeedFromJoint(
        history.reference[0]);
    const auto right_recovery = model.pRightArmKine->recoverThetaSeedFromJoint(
        history.reference[1]);
    require(left_recovery.status == ThetaSeedRecoveryStatus::StraightRecovered &&
                right_recovery.status == ThetaSeedRecoveryStatus::StraightRecovered,
            "straight reset fixture must recover both seeds from feedback");
    float left_seed = left_recovery.theta;
    float right_seed = right_recovery.theta;
    Eigen::VectorXf left_goal_joint = history.reference[0];
    Eigen::VectorXf right_goal_joint = history.reference[1];
    left_goal_joint[3] = -0.7f;
    right_goal_joint[3] = 0.7f;
    const auto left_goal = bodyTarget(model, left_goal_joint, true, initial_waist);
    const auto right_goal = bodyTarget(model, right_goal_joint, false, initial_waist);
    const auto cost = [&](const Eigen::VectorXf& left, const Eigen::VectorXf& right,
                          const std::array<float, 3>& waist) {
        return trackingCost(config, bodyTarget(model, left, true, waist), left_goal, true) +
            trackingCost(config, bodyTarget(model, right, false, waist), right_goal, false);
    };
    std::array<float, 3> waist = initial_waist;
    const std::array<bool, 3> enabled{true, true, true};
    WaistSelectionHistory waist_history;
    const float initial_cost = cost(history.reference[0], history.reference[1], waist);
    float final_cost = initial_cost;
    int holding_frames = 0;
    int longest_hold = 0;
    int first_progress = -1;
    for (int frame = 0; frame < 12; ++frame) {
        Eigen::VectorXf left = history.reference[0];
        Eigen::VectorXf right = history.reference[1];
        WaistIkResult result;
        const auto success = model.solveWithWaistSampling(
            history, left, right, left_goal, right_goal, true, true,
            waist[2], waist[1], waist[0], left_seed, right_seed, 0.05f,
            result, &enabled, &waist_history, initial_waist[0], &initial_waist);
        require(success.first && success.second && result.solved &&
                    left.allFinite() && right.allFinite(),
                "straight reset recovery must retain safe publishable arms");
        const float step = std::max((left - history.reference[0]).cwiseAbs().maxCoeff(),
                                   (right - history.reference[1]).cwiseAbs().maxCoeff());
        require(step <= history.maxJointStep + 1e-6f,
                "virtual elbow must never replace the real publication reference");
        holding_frames = step < 1e-6f ? holding_frames + 1 : 0;
        longest_hold = std::max(longest_hold, holding_frames);
        const std::array<float, 3> published{result.waist1, result.waist2, result.waist3};
        final_cost = cost(left, right, published);
        if (first_progress < 0 && final_cost < initial_cost - 1e-5f) {
            first_progress = frame;
        }
        history.recordPublished({true, true}, {success.first, success.second}, left, right);
        waist_history.recordPublished(waist, published, result, false);
        waist = published;
    }
    std::cout << "straight reset waist=" << initial_waist[0] << ',' << initial_waist[1]
              << ',' << initial_waist[2] << " cost=" << initial_cost << " -> "
              << final_cost << " first_progress=" << first_progress
              << " longest_hold=" << longest_hold << '\n';
    require(first_progress >= 0 && final_cost < initial_cost * 0.5f,
            "recovered seeds must produce sustained FK improvement, not just finite holds");
    require(std::abs(history.reference[0][3]) > 0.05f &&
                std::abs(history.reference[1][3]) > 0.05f,
            "both arms must actually bend away from the reset singularity");
}

// Export the exact production FK target for ROS entry-path comparisons. The
// Python test still uses an independent URDF chain to verify output geometry;
// sharing this target only removes differing FK approximations from its inputs.
void exportBodyTargets(const std::string& path)
{
    const auto config = loadHotelYaml(path);
    WholeBodyKinematic model(config);
    std::array<float, 3> joints;
    for (float& value : joints) require(bool(std::cin >> value), "missing waist feedback");
    for (int axis = 0; axis < 3; ++axis) {
        joints[axis] /= model.pWaistKine->waistJointDirection[axis];
    }
    std::cout << std::setprecision(9);
    for (int side = 0; side < 2; ++side) {
        Eigen::VectorXf arm(7);
        for (int j = 0; j < 7; ++j) require(bool(std::cin >> arm[j]), "missing arm feedback");
        const auto target = bodyTarget(model, arm, side == 0, joints);
        Eigen::Matrix4f offset;
        const auto values = config[side == 0 ? "left_arm" : "right_arm"]["target_pose_link8_T_ee"];
        for (int row = 0; row < 4; ++row) {
            for (int col = 0; col < 4; ++col) offset(row, col) = values[row][col].as<float>();
        }
        const Eigen::Matrix4f upstream = target * offset.inverse();
        for (int row = 0; row < 4; ++row) {
            for (int col = 0; col < 4; ++col) std::cout << upstream(row, col) << ' ';
        }
    }
    std::cout << '\n';
}

}  // namespace

int main(int argc, char** argv)
{
    if (argc == 3 && std::string(argv[1]) == "--body-fk") {
        try {
            exportBodyTargets(argv[2]);
            return 0;
        } catch (const std::exception& error) {
            std::cerr << error.what() << '\n';
            return 1;
        }
    }
    bool passed = true;
    try {
        checkStraightResetProgress({0.0f, 0.0f, 0.0f});
        checkStraightResetProgress({0.08f, 0.1f, -0.05f});
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        passed = false;
    }
    for (const char* version : {"MZ2603_V1.0", "MZ2501_V1.0", "MZ2501_V1.1",
                                "MZ2501_V1.2"}) {
        try {
            checkAnchoredRecovery(version, false);
            checkAnchoredRecovery(version, true);
            checkTracking(version);
            checkTracking(version, true);
            checkZeroReturn(version, false);
            checkZeroReturn(version, true);
        } catch (const std::exception& error) {
            std::cerr << "FAIL: " << error.what() << '\n';
            passed = false;
        }
    }
    return passed ? 0 : 1;
}
