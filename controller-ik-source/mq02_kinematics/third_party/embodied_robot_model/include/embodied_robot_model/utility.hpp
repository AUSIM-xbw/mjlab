#pragma once

#include "embodied_robot_model/robot_state.hpp"

#include <Eigen/Dense>

namespace embodied_robot_model {

inline constexpr double kDefaultDampedLeastSquaresDamping = 0.05;
inline constexpr double kDefaultPseudoInverseRelativeTolerance = 1.0e-4;

void EnsureUtilityObjectLinked();
void ValidateStateDimensions(
    const RobotState& state,
    Eigen::Index expected_joint_count);
Eigen::MatrixXd TruncatedSvdPseudoInverse(
    const Eigen::MatrixXd& matrix,
    double relative_tolerance = kDefaultPseudoInverseRelativeTolerance);
Eigen::MatrixXd DampedLeastSquaresPseudoInverse(
    const Eigen::MatrixXd& matrix,
    double damping = kDefaultDampedLeastSquaresDamping);
void ApplyPlanarChassisConstraint(Eigen::MatrixXd& jacobian);
void ApplyPlanarChassisConstraint(Eigen::VectorXd& velocity_command);

}  // namespace embodied_robot_model
