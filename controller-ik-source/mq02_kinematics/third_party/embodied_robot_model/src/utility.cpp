#include "embodied_robot_model/utility.hpp"

#include <Eigen/SVD>

#include <algorithm>
#include <cmath>
#include <sstream>
#include <stdexcept>

namespace embodied_robot_model {

namespace {

constexpr Eigen::Index kChassisVelocitySize = 6;
constexpr Eigen::Index kBaseZVelocityIndex = 2;
constexpr Eigen::Index kBaseRollVelocityIndex = 3;
constexpr Eigen::Index kBasePitchVelocityIndex = 4;
constexpr double kAbsoluteSingularValueTolerance = 1.0e-12;

void ValidateFiniteMatrix(const Eigen::MatrixXd& matrix, const char* operation)
{
    if (!matrix.allFinite()) {
        throw std::invalid_argument(
            std::string(operation) + " input matrix must contain only finite values");
    }
}

Eigen::MatrixXd AssemblePseudoInverse(
    const Eigen::JacobiSVD<Eigen::MatrixXd>& svd,
    const Eigen::VectorXd& inverted_singular_values,
    const Eigen::Index rows,
    const Eigen::Index cols)
{
    Eigen::MatrixXd sigma_inverse = Eigen::MatrixXd::Zero(cols, rows);
    for (Eigen::Index i = 0; i < inverted_singular_values.size(); ++i) {
        sigma_inverse(i, i) = inverted_singular_values(i);
    }

    Eigen::MatrixXd result =
        svd.matrixV() * sigma_inverse * svd.matrixU().transpose();
    if (!result.allFinite()) {
        throw std::runtime_error("Pseudo-inverse calculation produced non-finite values");
    }
    return result;
}

}  // namespace

void EnsureUtilityObjectLinked() {}

void ValidateStateDimensions(
    const RobotState& state,
    const Eigen::Index expected_joint_count)
{
    if (state.qpos.size() != expected_joint_count) {
        std::ostringstream oss;
        oss << "Expected qpos size " << expected_joint_count
            << ", got " << state.qpos.size();
        throw std::invalid_argument(oss.str());
    }

    if (state.qvel.size() != expected_joint_count) {
        std::ostringstream oss;
        oss << "Expected qvel size " << expected_joint_count
            << ", got " << state.qvel.size();
        throw std::invalid_argument(oss.str());
    }
}

Eigen::MatrixXd TruncatedSvdPseudoInverse(
    const Eigen::MatrixXd& matrix,
    const double relative_tolerance)
{
    if (matrix.size() == 0) {
        return Eigen::MatrixXd::Zero(matrix.cols(), matrix.rows());
    }
    if (!std::isfinite(relative_tolerance) || relative_tolerance < 0.0) {
        throw std::invalid_argument("relative_tolerance must be finite and non-negative");
    }
    ValidateFiniteMatrix(matrix, "Truncated SVD pseudo-inverse");

    const Eigen::JacobiSVD<Eigen::MatrixXd> svd(
        matrix,
        Eigen::ComputeFullU | Eigen::ComputeFullV);

    const double max_singular_value = svd.singularValues().array().abs().maxCoeff();
    const double relative_cutoff =
        relative_tolerance *
        static_cast<double>(std::max(matrix.rows(), matrix.cols())) *
        max_singular_value;
    const double tolerance =
        std::max(kAbsoluteSingularValueTolerance, relative_cutoff);

    Eigen::VectorXd inverted = svd.singularValues();
    for (Eigen::Index i = 0; i < inverted.size(); ++i) {
        inverted(i) = inverted(i) > tolerance ? 1.0 / inverted(i) : 0.0;
    }

    return AssemblePseudoInverse(svd, inverted, matrix.rows(), matrix.cols());
}

Eigen::MatrixXd DampedLeastSquaresPseudoInverse(
    const Eigen::MatrixXd& matrix,
    const double damping)
{
    if (matrix.size() == 0) {
        return Eigen::MatrixXd::Zero(matrix.cols(), matrix.rows());
    }
    if (!std::isfinite(damping) || damping < 0.0) {
        throw std::invalid_argument("damping must be finite and non-negative");
    }
    ValidateFiniteMatrix(matrix, "Damped least-squares pseudo-inverse");
    if (damping == 0.0) {
        return TruncatedSvdPseudoInverse(matrix);
    }

    const Eigen::JacobiSVD<Eigen::MatrixXd> svd(
        matrix,
        Eigen::ComputeFullU | Eigen::ComputeFullV);

    const double damping_squared = damping * damping;
    Eigen::VectorXd damped = svd.singularValues();
    for (Eigen::Index i = 0; i < damped.size(); ++i) {
        const double singular_value = damped(i);
        if (singular_value <= kAbsoluteSingularValueTolerance) {
            damped(i) = 0.0;
        } else {
            damped(i) =
                singular_value / (singular_value * singular_value + damping_squared);
        }
    }

    return AssemblePseudoInverse(svd, damped, matrix.rows(), matrix.cols());
}

void ApplyPlanarChassisConstraint(Eigen::MatrixXd& jacobian)
{
    if (jacobian.cols() < kChassisVelocitySize) {
        return;
    }

    jacobian.col(kBaseZVelocityIndex).setZero();
    jacobian.col(kBaseRollVelocityIndex).setZero();
    jacobian.col(kBasePitchVelocityIndex).setZero();
}

void ApplyPlanarChassisConstraint(Eigen::VectorXd& velocity_command)
{
    if (velocity_command.size() < kChassisVelocitySize) {
        return;
    }

    velocity_command(kBaseZVelocityIndex) = 0.0;
    velocity_command(kBaseRollVelocityIndex) = 0.0;
    velocity_command(kBasePitchVelocityIndex) = 0.0;
}

}  // namespace embodied_robot_model
