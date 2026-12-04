// Imported from br_feature_demo_express@db58fd554e5a6343b50ee88fbf15e32221aaa81c.
#pragma once
#include "waist_sampling_utils.h"
#include <Eigen/Core>

namespace ik::express_core {
class SingleArmKinematic;
class WaistKinematic;

namespace whole_body {

struct WholeBodyManipulabilityInput {
    WaistSample sample;
    Eigen::VectorXf left_joint_cmd;
    Eigen::VectorXf right_joint_cmd;
    bool enable_left = false;
    bool enable_right = false;
    WaistSamplingAxis height_axis;
    WaistSamplingAxis pitch_axis;
    WaistSamplingAxis yaw_axis;
};

// Returns a search-step-normalized manipulability score for candidate ranking.
// Base affects FK through input.sample, but only waist and enabled arm joints
// become Jacobian columns.
float computeWholeBodyManipulabilityScore(
    WaistKinematic& waist_kinematic,
    const SingleArmKinematic& left_arm_kinematic,
    const SingleArmKinematic& right_arm_kinematic,
    const WholeBodyManipulabilityInput& input);

// Same finite-difference Jacobian used by the scalar entry point. Single-arm
// blocks can be cached for a fixed body sample and combined without changing
// the shared-waist columns or the full two-arm SVD metric.
Eigen::MatrixXf computeWholeBodyTaskJacobian(
    WaistKinematic& waist_kinematic,
    const SingleArmKinematic& left_arm_kinematic,
    const SingleArmKinematic& right_arm_kinematic,
    const WholeBodyManipulabilityInput& input);

float computeWholeBodyManipulabilityFromJacobians(
    const Eigen::MatrixXf& left, const Eigen::MatrixXf& right,
    bool enable_left, bool enable_right);

}  // namespace whole_body
}  // namespace ik::express_core
