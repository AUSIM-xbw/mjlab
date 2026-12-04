#include "common/constraints/arm67_joint_limit.hpp"
#include "common/robot_model/transform_utils.h"
#include <cmath>
#include <iostream>
#include <stdexcept>

namespace {
constexpr double kPi = 3.14159265358979323846;
constexpr double kDegToRad = kPi / 180;
constexpr float kTolerance = 1e-6F;
constexpr double kMaxQ6Deg = 45;
constexpr double kReferenceStraightLimitDeg = 89.97;
constexpr double kReferenceBentLimitDeg = 49.022433233;

void Require(bool condition, const char* reason) {
    if (!condition) throw std::runtime_error(reason);
}

void TestCoupledJointLimitSymmetryAndUnits() {
    const auto straight = mq03::GetArm7BoundsFromArm6Deg(0);
    const auto bent = mq03::GetArm7BoundsFromArm6Deg(kMaxQ6Deg);
    Require(std::abs(straight.upper_deg - kReferenceStraightLimitDeg) < kTolerance, "straight reference");
    Require(std::abs(bent.upper_deg - kReferenceBentLimitDeg) < kTolerance, "bent reference");
    double previous_upper = straight.upper_deg;
    for (double angle = 0; angle <= kMaxQ6Deg; angle += 0.5) {
        const auto positive = mq03::GetArm7BoundsFromArm6Deg(angle);
        const auto negative = mq03::GetArm7BoundsFromArm6Deg(-angle);
        const auto radians = mq03::GetArm7BoundsFromArm6Rad(angle * kDegToRad);
        Require(positive.upper_deg <= previous_upper, "monotonic bend limit");
        Require(positive.lower_deg == -positive.upper_deg, "symmetric joint7 limit");
        Require(positive.upper_deg == negative.upper_deg, "symmetric joint6 input");
        Require(std::abs(radians.upper_rad - positive.upper_deg * kDegToRad) < kTolerance, "radian units");
        previous_upper = positive.upper_deg;
    }
    Require(mq03::GetArm7BoundsFromArm6Deg(kMaxQ6Deg + 1).upper_deg == bent.upper_deg, "clamp excessive bend");
}

void TestPoseVectorNormalizesRotationAndPreservesGripper() {
    Eigen::VectorXf input(8);
    input << 2, 0, 0, 0, 1, -1, 1, 0.5;
    const auto [pose, gripper] = vectorToPoseMatrix(input);
    Require(pose.block<3, 3>(0, 0).isApprox(Eigen::Matrix3f::Identity(), kTolerance), "quaternion normalization");
    Require(pose.block<3, 1>(0, 3).isApprox(Eigen::Vector3f(1, -1, 1), kTolerance), "translation ordering");
    Require(gripper == input(7), "gripper channel");
    bool rejected = false;
    try { vectorToPoseMatrix(Eigen::VectorXf::Zero(7)); }
    catch (const std::invalid_argument& error) { rejected = !std::string(error.what()).empty(); }
    Require(rejected, "invalid vector dimension rejection");
}

void TestRotationWaistDecompositionUsesPhysicalAxisOrder() {
    constexpr float kRoll = 0.2F, kPitch = -0.3F, kYaw = 0.4F;
    Eigen::Matrix4f pose = Eigen::Matrix4f::Identity();
    pose.block<3, 3>(0, 0) = (Eigen::AngleAxisf(kYaw, Eigen::Vector3f::UnitZ()) *
        Eigen::AngleAxisf(kPitch, Eigen::Vector3f::UnitY()) *
        Eigen::AngleAxisf(kRoll, Eigen::Vector3f::UnitX())).toRotationMatrix();
    const auto [roll, pitch, yaw] = bodyWaistRotationToRollPitchYaw(pose);
    Require(std::abs(roll - kRoll) < kTolerance, "roll physical axis");
    Require(std::abs(pitch - kPitch) < kTolerance, "pitch physical axis");
    Require(std::abs(yaw - kYaw) < kTolerance, "yaw physical axis");
}
}  // namespace

int main() {
    try {
        TestCoupledJointLimitSymmetryAndUnits();
        TestPoseVectorNormalizesRotationAndPreservesGripper();
        TestRotationWaistDecompositionUsesPhysicalAxisOrder();
        std::cout << "3 geometry boundary cases passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "geometry_boundary_test: " << error.what() << '\n';
        return 1;
    }
}
