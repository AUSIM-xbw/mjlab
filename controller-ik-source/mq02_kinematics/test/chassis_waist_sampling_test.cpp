#ifndef MORPHILOG_MODULE
#define MORPHILOG_MODULE "mq02_kinematics"
#endif
#include "log_manager.h"

#include "common/config/analytic_ik_config.h"
#include "common/robot_model/global_params.h"
#include "solver/analytic_ik/hotel/core/kinematic.h"

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>

namespace {

bool expect(bool condition, const char* message)
{
    if (!condition) {
        std::fprintf(stderr, "[FAIL] %s\n", message);
        return false;
    }
    return true;
}

YAML::Node makeConfig()
{
    const std::string path = std::string(PROJECT_SOURCE_DIR) +
        "/config/MZ2501_V1.0/analytic_ik_service_node.yaml";
    YAML::Node config = loadAnalyticIkConfig(path);
    YAML::Node search = config["solver_params"]["solver_params"]["chassis_waist_ik"];
    search["base_x_range_m"] = 0.15f;
    search["base_x_step_m"] = 0.05f;
    search["base_y_range_m"] = 0.15f;
    search["base_y_step_m"] = 0.05f;
    search["base_yaw_range_rad"] = 0.0f;
    search["base_yaw_step_rad"] = 0.1f;
    search["waist_height_range_m"] = 0.0f;
    search["waist_height_step_m"] = 0.01f;
    search.remove("waist_pitch_min_rad");
    search.remove("waist_pitch_max_rad");
    search["waist_pitch_range_rad"] = 0.0f;
    search["waist_pitch_step_rad"] = 0.1f;
    search["waist_yaw_range_rad"] = 0.0f;
    search["waist_yaw_step_rad"] = 0.1f;
    search["max_geometry_candidates"] = 100;
    search["max_ik_candidates"] = 100;
    search["temporal_smoothing_alpha"] = 0.10f;
    return config;
}

Eigen::Matrix4f bodyTshoulder(WholeBodyKinematic& wholeBody, float pitch = 0.0f)
{
    float height = 0.16f;
    float yaw = 0.0f;
    Eigen::Matrix4f left = Eigen::Matrix4f::Identity();
    Eigen::Matrix4f right = Eigen::Matrix4f::Identity();
    Eigen::Matrix4f waist = Eigen::Matrix4f::Identity();
    wholeBody.pWaistKine->forward(height, pitch, yaw, left, right, waist);
    return left;
}

bool runSearchChecks()
{
    YAML::Node config = makeConfig();
    WholeBodyKinematic wholeBody(config);

    Eigen::VectorXf known(7);
    known << 0.21953869f, 0.01621246f, 0.06809425f, -0.70f,
        -0.06923771f, -0.02269745f, 0.31681538f;
    Eigen::Matrix4f shoulderTtarget = Eigen::Matrix4f::Identity();
    bool passed = expect(
        wholeBody.pLeftArmKine->forwardTargetPose(known, shoulderTtarget),
        "known left-arm pose must have a valid analytic FK target");
    float fixedTheta = 0.0f;
    passed = expect(
        wholeBody.pLeftArmKine->estimateThetaFromJoint(shoulderTtarget, known, fixedTheta),
        "known left-arm pose must yield a fixed theta") && passed;

    const Eigen::Matrix4f centerTarget = bodyTshoulder(wholeBody) * shoulderTtarget;
    ChassisWaistIkInput centerInput;
    centerInput.waistHeight = 0.16f;
    centerInput.leftTheta = fixedTheta;
    centerInput.rightTheta = static_cast<float>(M_PI) - fixedTheta;
    centerInput.worldTLeftTarget = centerTarget;

    Eigen::VectorXf left = known;
    Eigen::VectorXf right = Eigen::VectorXf::Zero(SIZE_RIGHT_ARM);
    ChassisWaistIkResult centerResult;
    const auto centerSuccess = wholeBody.solveWithChassisWaistSampling(
        left, right, centerInput, true, false, centerResult);
    passed = expect(centerSuccess.first && centerResult.solved && centerResult.exact,
        "center target must remain a strict exact solution") && passed;
    passed = expect(!centerResult.chassisMoved && !centerResult.waistMoved,
        "an exact center target must not move chassis or waist") && passed;

    ChassisWaistIkInput positivePitchInput = centerInput;
    positivePitchInput.waistPitch = 0.10f;
    float positiveHeight = positivePitchInput.waistHeight;
    float positivePitch = positivePitchInput.waistPitch;
    float positiveYaw = positivePitchInput.waistYaw;
    Eigen::Matrix4f positiveLeftShoulder = Eigen::Matrix4f::Identity();
    Eigen::Matrix4f positiveRightShoulder = Eigen::Matrix4f::Identity();
    Eigen::Matrix4f positiveWaist = Eigen::Matrix4f::Identity();
    wholeBody.pWaistKine->forward(
        positiveHeight,
        positivePitch,
        positiveYaw,
        positiveLeftShoulder,
        positiveRightShoulder,
        positiveWaist);
    positivePitchInput.worldTLeftTarget = positiveLeftShoulder * shoulderTtarget;
    left = known;
    right.setZero();
    ChassisWaistIkResult positivePitchResult;
    const auto positivePitchSuccess = wholeBody.solveWithChassisWaistSampling(
        left, right, positivePitchInput, true, false, positivePitchResult);
    passed = expect(positivePitchSuccess.first && positivePitchResult.solved &&
                        positivePitchResult.exact,
        "relative pitch range must retain a strict exact solution") && passed;
    passed = expect(std::fabs(positivePitchResult.waistPitch - 0.10f) <= 1e-7f,
        "relative pitch range must preserve an exact positive input center") && passed;

    // Waist2's hard limit is model calibration, not a solver constant. The unified IK
    // YAML declares pitch bounds in joint space and the parser divides by
    // waist_joint_direction before taking min/max, so derive the expected clamp the
    // same way rather than hard-coding one model's number.
    const double direction =
        config["waist_shoulder"]["waist_joint_direction"][1].as<double>();
    const double pitchLower =
        config["waist_shoulder"]["pitch"]["lower_bound"].as<double>();
    const double pitchUpper =
        config["waist_shoulder"]["pitch"]["upper_bound"].as<double>();
    const float expectedPitchUpper = static_cast<float>(
        std::max(pitchLower / direction, pitchUpper / direction));

    float clampedHeight = centerInput.waistHeight;
    float clampedPitch = -0.10f;
    float clampedYaw = centerInput.waistYaw;
    wholeBody.pWaistKine->clampJoints(clampedHeight, clampedPitch, clampedYaw);
    passed = expect(std::fabs(clampedPitch) <= 1e-7f,
        "MZ2501 Waist2 hard limit must reject negative/backward pitch") && passed;
    clampedPitch = 2.0f;
    wholeBody.pWaistKine->clampJoints(clampedHeight, clampedPitch, clampedYaw);
    passed = expect(std::fabs(clampedPitch - expectedPitchUpper) <= 1e-6f,
        "MZ2501 Waist2 hard limit must clamp at the configured upper bound") && passed;

    // With a nearby previous body state, retain the earliest exact point on the path to the
    // independently selected center. This spreads the correction over multiple frames without
    // changing the fixed target or degrading the strict-exact tier.
    ChassisWaistIkInput temporalInput = centerInput;
    temporalInput.hasPreviousBodyState = true;
    temporalInput.previousChassis.x = 0.01f;
    temporalInput.previousWaistHeight = centerInput.waistHeight;
    temporalInput.previousWaistPitch = centerInput.waistPitch;
    temporalInput.previousWaistYaw = centerInput.waistYaw;
    left = known;
    right.setZero();
    ChassisWaistIkResult temporalResult;
    const auto temporalSuccess = wholeBody.solveWithChassisWaistSampling(
        left, right, temporalInput, true, false, temporalResult);
    passed = expect(temporalSuccess.first && temporalResult.solved && temporalResult.exact,
        "temporal transition must preserve a strict exact solution") && passed;
    passed = expect(temporalResult.temporallySmoothed &&
                        std::fabs(temporalResult.smoothingAlphaUsed - 0.10f) <= 1e-6f,
        "temporal transition must accept the configured first smoothing step") && passed;
    passed = expect(temporalResult.chassis.x > 0.0f &&
                        temporalResult.chassis.x < temporalInput.previousChassis.x,
        "temporal transition must move partway from the previous state to the center") && passed;

    // Translate the world target in the same horizontal direction as the current arm extension.
    // At the input base this pushes the target beyond the arm's outer reach; moving the base by the
    // same sampled translation restores the exact FK target while theta and target stay unchanged.
    const Eigen::Vector3f extension =
        centerTarget.block<3, 1>(0, 3) - bodyTshoulder(wholeBody).block<3, 1>(0, 3);
    const float tx = extension.x() >= 0.0f ? 0.15f : -0.15f;
    const float ty = extension.y() >= 0.0f ? 0.15f : -0.15f;
    ChassisWaistIkInput shiftedInput = centerInput;
    shiftedInput.worldTLeftTarget = Translation(tx, ty, 0.0f) * centerTarget;
    const Eigen::Matrix4f targetSnapshot = shiftedInput.worldTLeftTarget;
    const float thetaSnapshot = shiftedInput.leftTheta;

    left = known;
    right.setZero();
    ChassisWaistIkResult shiftedResult;
    const auto shiftedSuccess = wholeBody.solveWithChassisWaistSampling(
        left, right, shiftedInput, true, false, shiftedResult);
    passed = expect(shiftedSuccess.first && shiftedResult.solved && shiftedResult.exact,
        "chassis sampling must recover a strict exact solution") && passed;
    passed = expect(shiftedResult.centerReachDeficit > 1e-4f,
        "shifted target must be unreachable at the input center") && passed;
    passed = expect(shiftedResult.selectedReachDeficit <= 1e-6f,
        "selected chassis candidate must remove the reach deficit") && passed;
    passed = expect(shiftedResult.chassisMoved && !shiftedResult.waistMoved,
        "base-only test must move the chassis and keep waist fixed") && passed;
    passed = expect(std::fabs(shiftedInput.leftTheta - thetaSnapshot) <= 1e-7f,
        "chassis/waist search must not change theta") && passed;
    passed = expect(
        shiftedInput.worldTLeftTarget.isApprox(targetSnapshot, 1e-7f),
        "chassis/waist search must not change the world target") && passed;
    passed = expect(shiftedResult.evaluatedIkCandidates >= 2,
        "search diagnostics must include probe and commit calls") && passed;

    // The production pitch range is relative to the input rather than an absolute interval.
    // With all other dimensions fixed, +/-30 degrees at 5-degree increments must yield the
    // input center plus six candidates on each side, regardless of the non-zero input value.
    YAML::Node relativePitchConfig = makeConfig();
    YAML::Node relativePitchSearch =
        relativePitchConfig["solver_params"]["solver_params"]["chassis_waist_ik"];
    relativePitchSearch["base_x_range_m"] = 0.0f;
    relativePitchSearch["base_y_range_m"] = 0.0f;
    relativePitchSearch["waist_pitch_range_rad"] = 0.523598776f;
    relativePitchSearch["waist_pitch_step_rad"] = 0.087266463f;
    WholeBodyKinematic relativePitchBody(relativePitchConfig);
    ChassisWaistIkInput relativePitchInput = centerInput;
    relativePitchInput.waistPitch = 0.80f;
    relativePitchInput.worldTLeftTarget =
        bodyTshoulder(relativePitchBody, relativePitchInput.waistPitch) * shoulderTtarget;
    left = known;
    right.setZero();
    ChassisWaistIkResult relativePitchResult;
    const auto relativePitchSuccess = relativePitchBody.solveWithChassisWaistSampling(
        left, right, relativePitchInput, true, false, relativePitchResult);
    passed = expect(relativePitchSuccess.first && relativePitchResult.solved &&
                        relativePitchResult.exact,
        "input-centered pitch search must retain its exact center") && passed;
    passed = expect(relativePitchResult.geometryCandidates == 13,
        "+/-30 degree pitch search at 5-degree steps must generate 13 candidates") && passed;
    passed = expect(std::fabs(relativePitchResult.waistPitch - 0.80f) <= 1e-7f,
        "relative pitch search must remain centered on the non-zero input") && passed;
    return passed;
}

}  // namespace

int main()
{
    return runSearchChecks() ? 0 : 1;
}
