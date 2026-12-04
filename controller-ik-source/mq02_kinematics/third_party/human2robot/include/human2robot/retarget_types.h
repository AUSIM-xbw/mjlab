#pragma once
#include <Eigen/Core>
#include <array>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace human2robot {
// Explicit activation, independent of whether a coordinate happens to exist.
// Defaults preserve the original dual-arm/offline API contract.
struct ArmEnableMask {
    bool left = true;
    bool right = true;
    bool any() const { return left || right; }
};
// All input/output poses are T_world_coordinate, in metres. Angles are radians.
struct HumanMotionCaptureData {
    ArmEnableMask enabled;
    std::unordered_map<std::string, Eigen::Matrix4d> coordinates;
};
// Ground-plane base pose in robot_world. When supplied it replaces the pose
// derived from the hip, so a base driven outside this chain (e.g. by a joystick)
// still gets a truthful yaw for the waist decomposition and a truthful pose for
// the arm targets. Absent reproduces the original hip-derived behaviour.
struct BasePose {
    double x = 0.0, y = 0.0, yaw = 0.0;
};
struct RobotCoordinateFrame {
    // Stage 1 targets: T_robotWorld_robotKeyPoint, not FK of solved robotState.
    std::unordered_map<std::string, Eigen::Matrix4d> coordinates;
};
struct RobotConstraints {
    ArmEnableMask enabled;
    Eigen::Matrix4d leftEE = Eigen::Matrix4d::Identity();
    Eigen::Matrix4d rightEE = Eigen::Matrix4d::Identity();
    double leftTheta = 0, rightTheta = 0;
    double waistHeight = 0, waistPitch = 0, waistYaw = 0;
    double chassisX = 0, chassisY = 0, chassisYaw = 0;
};
struct AnalyticIKInput {
    ArmEnableMask enabled;
    // World-frame analytic EE targets, after exactly one EE->analyticEE calibration.
    // Chassis pose is position=(chassisX,chassisY,0), orientation=Rz(chassisYaw).
    Eigen::Matrix4f leftAnalyticEE = Eigen::Matrix4f::Identity();
    Eigen::Matrix4f rightAnalyticEE = Eigen::Matrix4f::Identity();
    float leftTheta = 0, rightTheta = 0;
    float waistHeight = 0, waistPitch = 0, waistYaw = 0;
    float chassisX = 0, chassisY = 0, chassisYaw = 0;
};
struct RetargetIssue { std::string context, message; };
struct RetargetDiagnostics {
    std::vector<RetargetIssue> errors;
    // Meaningful only when complete constraints are present; no clipping.
    std::array<bool, 3> waistWithinLimits{false, false, false};
    std::array<bool, 2> thetaWithinRecommendedRange{false, false};
};
struct RetargetResult {
    // buildConstraint() provides stages 1/2; external solveWithThetaSampling
    // supplies the joint angles that define the final robotState (stage 3).
    std::optional<RobotCoordinateFrame> robotFrame;
    std::optional<RobotConstraints> robotConstraints;
    std::optional<AnalyticIKInput> ikInput;
    RetargetDiagnostics diagnostics;
};
} // namespace human2robot
