// Imported from br_feature_demo_express@db58fd554e5a6343b50ee88fbf15e32221aaa81c.
#include "whole_body_manipulability.h"
#include "kinematic.h"
#include "kinematic_waist.h"
#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <limits>
#include <array>

namespace ik::express_core {
namespace whole_body {

namespace {

constexpr float kPositionScale = 0.01f;
constexpr float kOrientationScale = 0.05f;
constexpr float kArmJointScale = 0.05f;
constexpr float kFiniteDifferenceStep = 1e-3f;
constexpr float kMinNormalizedSpan = 1e-6f;
constexpr float kSigmaFloor = 1e-4f;

struct TaskPoses {
    std::array<Eigen::Matrix4f, 2> body_t_targets;
    std::array<Eigen::Matrix4f, 2> body_t_shoulders;
    std::size_t count = 0;
};

float finiteDifferenceStep(float variable_scale)
{
    const float abs_scale = std::fabs(variable_scale);
    if (abs_scale <= 0.0f) {
        return kFiniteDifferenceStep;
    }
    return std::min(kFiniteDifferenceStep, 0.25f * abs_scale);
}

float axisScale(const WaistSamplingAxis& axis)
{
    const float step = std::fabs(axis.search_step);
    return step > 0.0f ? step : kFiniteDifferenceStep;
}

float clampAxis(float value, const WaistSamplingAxis& axis)
{
    return std::max(axis.lower_bound, std::min(axis.upper_bound, value));
}

bool computeTaskPoses(
    WaistKinematic& waist_kinematic,
    const SingleArmKinematic& left_arm_kinematic,
    const SingleArmKinematic& right_arm_kinematic,
    const WholeBodyManipulabilityInput& input,
    TaskPoses& poses,
    const std::array<Eigen::Matrix4f, 2>* fixed_shoulders = nullptr)
{
    poses.count = 0;
    if (!input.enable_left && !input.enable_right) {
        return false;
    }

    if (fixed_shoulders) {
        poses.body_t_shoulders = *fixed_shoulders;
    } else {
        float base_x = input.sample.base_x;
        float base_y = input.sample.base_y;
        float base_yaw = input.sample.base_yaw;
        float height = input.sample.height;
        float pitch = input.sample.pitch;
        float yaw = input.sample.yaw;
        Eigen::Matrix4f left_body_t_shoulder = Eigen::Matrix4f::Identity();
        Eigen::Matrix4f right_body_t_shoulder = Eigen::Matrix4f::Identity();
        Eigen::Matrix4f body_t_waist = Eigen::Matrix4f::Identity();
        waist_kinematic.forward(
            base_x,
            base_y,
            base_yaw,
            height,
            pitch,
            yaw,
            left_body_t_shoulder,
            right_body_t_shoulder,
            body_t_waist);
        poses.body_t_shoulders = {left_body_t_shoulder, right_body_t_shoulder};
    }

    if (input.enable_left) {
        Eigen::Matrix4f left_shoulder_t_target = Eigen::Matrix4f::Identity();
        if (!left_arm_kinematic.forwardTargetPose(input.left_joint_cmd, left_shoulder_t_target)) {
            return false;
        }
        poses.body_t_targets[poses.count++] = poses.body_t_shoulders[0] * left_shoulder_t_target;
    }

    if (input.enable_right) {
        Eigen::Matrix4f right_shoulder_t_target = Eigen::Matrix4f::Identity();
        if (!right_arm_kinematic.forwardTargetPose(input.right_joint_cmd, right_shoulder_t_target)) {
            return false;
        }
        poses.body_t_targets[poses.count++] = poses.body_t_shoulders[1] * right_shoulder_t_target;
    }

    return true;
}

Eigen::Vector3f rotationVectorFromTo(
    const Eigen::Matrix3f& from,
    const Eigen::Matrix3f& to)
{
    const Eigen::Matrix3f rotation_delta = from.transpose() * to;
    Eigen::AngleAxisf angle_axis(rotation_delta);
    if (!std::isfinite(angle_axis.angle()) || std::fabs(angle_axis.angle()) < 1e-8f) {
        return Eigen::Vector3f::Zero();
    }
    return angle_axis.axis() * angle_axis.angle();
}

bool fillJacobianColumn(
    WaistKinematic& waist_kinematic,
    const SingleArmKinematic& left_arm_kinematic,
    const SingleArmKinematic& right_arm_kinematic,
    const WholeBodyManipulabilityInput& plus_input,
    const WholeBodyManipulabilityInput& minus_input,
    float normalized_span,
    Eigen::MatrixXf& jacobian,
    int column,
    const std::array<Eigen::Matrix4f, 2>* fixed_shoulders = nullptr)
{
    if (normalized_span <= kMinNormalizedSpan) {
        jacobian.col(column).setZero();
        return true;
    }

    TaskPoses plus_poses;
    TaskPoses minus_poses;
    if (!computeTaskPoses(
            waist_kinematic,
            left_arm_kinematic,
            right_arm_kinematic,
            plus_input,
            plus_poses,
            fixed_shoulders) ||
        !computeTaskPoses(
            waist_kinematic,
            left_arm_kinematic,
            right_arm_kinematic,
            minus_input,
            minus_poses,
            fixed_shoulders)) {
        return false;
    }

    if (plus_poses.count != minus_poses.count) {
        return false;
    }

    int row = 0;
    for (std::size_t i = 0; i < plus_poses.count; ++i) {
        const Eigen::Matrix4f& plus_pose = plus_poses.body_t_targets[i];
        const Eigen::Matrix4f& minus_pose = minus_poses.body_t_targets[i];

        const Eigen::Vector3f position_delta =
            plus_pose.block<3, 1>(0, 3) - minus_pose.block<3, 1>(0, 3);
        const Eigen::Vector3f orientation_delta = rotationVectorFromTo(
            minus_pose.block<3, 3>(0, 0),
            plus_pose.block<3, 3>(0, 0));

        jacobian.block<3, 1>(row, column) =
            (position_delta / kPositionScale) / normalized_span;
        jacobian.block<3, 1>(row + 3, column) =
            (orientation_delta / kOrientationScale) / normalized_span;
        row += 6;
    }

    return jacobian.col(column).allFinite();
}

bool addWaistColumn(
    WaistKinematic& waist_kinematic,
    const SingleArmKinematic& left_arm_kinematic,
    const SingleArmKinematic& right_arm_kinematic,
    WholeBodyManipulabilityInput& plus_input,
    WholeBodyManipulabilityInput& minus_input,
    float WaistSample::* field,
    const WaistSamplingAxis& axis,
    Eigen::MatrixXf& jacobian,
    int& column)
{
    const float value = plus_input.sample.*field;
    const float variable_scale = axisScale(axis);
    const float perturb = finiteDifferenceStep(variable_scale);
    const float plus_value = clampAxis(value + perturb, axis);
    const float minus_value = clampAxis(value - perturb, axis);
    const float normalized_span = (plus_value - minus_value) / variable_scale;

    plus_input.sample.*field = plus_value;
    minus_input.sample.*field = minus_value;

    const bool ok = fillJacobianColumn(
        waist_kinematic,
        left_arm_kinematic,
        right_arm_kinematic,
        plus_input,
        minus_input,
        normalized_span,
        jacobian,
        column);
    plus_input.sample.*field = value;
    minus_input.sample.*field = value;
    ++column;
    return ok;
}

bool addArmColumn(
    WaistKinematic& waist_kinematic,
    const SingleArmKinematic& left_arm_kinematic,
    const SingleArmKinematic& right_arm_kinematic,
    WholeBodyManipulabilityInput& plus_input,
    WholeBodyManipulabilityInput& minus_input,
    bool is_left_arm,
    Eigen::Index joint_index,
    Eigen::MatrixXf& jacobian,
    int& column,
    const std::array<Eigen::Matrix4f, 2>& fixed_shoulders)
{
    const float perturb = finiteDifferenceStep(kArmJointScale);
    const float normalized_span = (2.0f * perturb) / kArmJointScale;

    Eigen::VectorXf& plus_joint =
        is_left_arm ? plus_input.left_joint_cmd : plus_input.right_joint_cmd;
    Eigen::VectorXf& minus_joint =
        is_left_arm ? minus_input.left_joint_cmd : minus_input.right_joint_cmd;
    if (joint_index < 0 || joint_index >= plus_joint.size() || joint_index >= minus_joint.size()) {
        return false;
    }

    const float value = plus_joint(joint_index);
    plus_joint(joint_index) += perturb;
    minus_joint(joint_index) -= perturb;

    const bool ok = fillJacobianColumn(
        waist_kinematic,
        left_arm_kinematic,
        right_arm_kinematic,
        plus_input,
        minus_input,
        normalized_span,
        jacobian,
        column,
        &fixed_shoulders);
    // Restore the original bits; subtracting the perturbation can round.
    plus_joint(joint_index) = value;
    minus_joint(joint_index) = value;
    ++column;
    return ok;
}

float manipulabilityScore(const Eigen::MatrixXf& jacobian)
{
    if (jacobian.rows() == 0 || jacobian.cols() == 0 || !jacobian.allFinite()) {
        return std::numeric_limits<float>::quiet_NaN();
    }

    // Scratch belongs to the calling thread, never a candidate or model. Each
    // compute overwrites it; separate task sizes avoid reallocating when hand
    // masks alternate. No references escape this non-reentrant leaf function.
    thread_local Eigen::JacobiSVD<Eigen::MatrixXf> single_arm_svd;
    thread_local Eigen::JacobiSVD<Eigen::MatrixXf> dual_arm_svd;
    auto& svd = jacobian.rows() == 12 ? dual_arm_svd : single_arm_svd;
    svd.compute(jacobian, 0);
    const auto& singular_values = svd.singularValues();
    if (singular_values.size() == 0 || !singular_values.allFinite()) {
        return std::numeric_limits<float>::quiet_NaN();
    }

    float log_sum = 0.0f;
    for (Eigen::Index i = 0; i < singular_values.size(); ++i) {
        log_sum += std::log(std::max(singular_values(i), kSigmaFloor));
    }
    return std::exp(log_sum / static_cast<float>(singular_values.size()));
}

}  // namespace

Eigen::MatrixXf computeWholeBodyTaskJacobian(
    WaistKinematic& waist_kinematic,
    const SingleArmKinematic& left_arm_kinematic,
    const SingleArmKinematic& right_arm_kinematic,
    const WholeBodyManipulabilityInput& input)
{
    TaskPoses baseline_poses;
    if (!computeTaskPoses(
            waist_kinematic,
            left_arm_kinematic,
            right_arm_kinematic,
            input,
            baseline_poses)) {
        return {};
    }

    const int row_count = static_cast<int>(baseline_poses.count * 6);
    const int column_count =
        3 +
        (input.enable_left ? static_cast<int>(input.left_joint_cmd.size()) : 0) +
        (input.enable_right ? static_cast<int>(input.right_joint_cmd.size()) : 0);
    if (row_count <= 0 || column_count <= 0) {
        return {};
    }

    Eigen::MatrixXf jacobian(row_count, column_count);
    jacobian.setZero();

    // Request-local buffers: every column restores its perturbed scalar.
    WholeBodyManipulabilityInput plus_input = input;
    WholeBodyManipulabilityInput minus_input = input;
    int column = 0;
    bool ok = true;
    ok = addWaistColumn(
        waist_kinematic,
        left_arm_kinematic,
        right_arm_kinematic,
        plus_input,
        minus_input,
        &WaistSample::height,
        input.height_axis,
        jacobian,
        column) && ok;
    ok = addWaistColumn(
        waist_kinematic,
        left_arm_kinematic,
        right_arm_kinematic,
        plus_input,
        minus_input,
        &WaistSample::pitch,
        input.pitch_axis,
        jacobian,
        column) && ok;
    ok = addWaistColumn(
        waist_kinematic,
        left_arm_kinematic,
        right_arm_kinematic,
        plus_input,
        minus_input,
        &WaistSample::yaw,
        input.yaw_axis,
        jacobian,
        column) && ok;

    // Arm perturbations keep the body sample unchanged. Reuse only this
    // call's baseline transforms; waist perturbations still recompute them.
    if (input.enable_left) {
        for (Eigen::Index i = 0; i < input.left_joint_cmd.size(); ++i) {
            ok = addArmColumn(
                waist_kinematic,
                left_arm_kinematic,
                right_arm_kinematic,
                plus_input,
                minus_input,
                true,
                i,
                jacobian,
                column,
                baseline_poses.body_t_shoulders) && ok;
        }
    }

    if (input.enable_right) {
        for (Eigen::Index i = 0; i < input.right_joint_cmd.size(); ++i) {
            ok = addArmColumn(
                waist_kinematic,
                left_arm_kinematic,
                right_arm_kinematic,
                plus_input,
                minus_input,
                false,
                i,
                jacobian,
                column,
                baseline_poses.body_t_shoulders) && ok;
        }
    }

    if (!ok || column != column_count) {
        return {};
    }

    return jacobian;
}

float computeWholeBodyManipulabilityScore(
    WaistKinematic& waist,
    const SingleArmKinematic& left,
    const SingleArmKinematic& right,
    const WholeBodyManipulabilityInput& input)
{
    return manipulabilityScore(computeWholeBodyTaskJacobian(waist, left, right, input));
}

float computeWholeBodyManipulabilityFromJacobians(
    const Eigen::MatrixXf& left, const Eigen::MatrixXf& right,
    bool enableLeft, bool enableRight)
{
    if ((enableLeft && (left.rows() != 6 || left.cols() < 3 || !left.allFinite())) ||
        (enableRight && (right.rows() != 6 || right.cols() < 3 || !right.allFinite())))
        return std::numeric_limits<float>::quiet_NaN();
    if (!enableLeft) return enableRight ? manipulabilityScore(right) : std::numeric_limits<float>::quiet_NaN();
    if (!enableRight) return manipulabilityScore(left);
    const Eigen::Index leftArms = left.cols() - 3, rightArms = right.cols() - 3;
    thread_local Eigen::MatrixXf combined;
    combined.setZero(12, 3 + leftArms + rightArms);
    combined.block(0, 0, 6, 3) = left.leftCols(3);
    combined.block(6, 0, 6, 3) = right.leftCols(3);
    combined.block(0, 3, 6, leftArms) = left.rightCols(leftArms);
    combined.block(6, 3 + leftArms, 6, rightArms) = right.rightCols(rightArms);
    return manipulabilityScore(combined);
}

}  // namespace whole_body
}  // namespace ik::express_core
