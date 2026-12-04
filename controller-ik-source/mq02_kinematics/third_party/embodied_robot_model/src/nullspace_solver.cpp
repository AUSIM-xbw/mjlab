#include "embodied_robot_model/nullspace_solver.hpp"

#include "embodied_robot_model/utility.hpp"

#include <Eigen/SVD>

#include <algorithm>
#include <stdexcept>

namespace embodied_robot_model {

namespace {

constexpr double kAbsoluteJacobianTolerance = 1.0e-12;

void ValidateTask(const TaskProperty& task, const Eigen::Index velocity_size)
{
    if (task.qvel.size() != velocity_size) {
        throw std::invalid_argument("Task qvel dimension mismatch");
    }
    if (task.jacobian.cols() != velocity_size) {
        throw std::invalid_argument("Task jacobian column count mismatch");
    }
    if (task.jacobian.rows() == 0) {
        throw std::invalid_argument("Task jacobian must have at least one row");
    }
    if (!task.qvel.allFinite() || !task.jacobian.allFinite()) {
        throw std::invalid_argument("Task must contain only finite values");
    }
}

void ValidateVelocityCoordinateScale(
    const Eigen::VectorXd& velocity_coordinate_scale,
    const Eigen::Index velocity_size)
{
    if (velocity_coordinate_scale.size() != velocity_size) {
        throw std::invalid_argument("Velocity coordinate scale dimension mismatch");
    }
    if (!velocity_coordinate_scale.allFinite() ||
        (velocity_coordinate_scale.array() <= 0.0).any()) {
        throw std::invalid_argument(
            "Velocity coordinate scale must contain only finite positive values");
    }
}

Eigen::MatrixXd AppendJacobianRows(
    const Eigen::MatrixXd& accumulated,
    const Eigen::MatrixXd& jacobian)
{
    Eigen::MatrixXd result(accumulated.rows() + jacobian.rows(), jacobian.cols());
    if (accumulated.rows() > 0) {
        result.topRows(accumulated.rows()) = accumulated;
    }
    result.bottomRows(jacobian.rows()) = jacobian;
    return result;
}

TaskProperty TransformTaskToVelocityCoordinates(
    const TaskProperty& task,
    const Eigen::VectorXd& velocity_coordinate_scale)
{
    TaskProperty transformed;
    transformed.qvel = task.qvel.cwiseQuotient(velocity_coordinate_scale);
    transformed.jacobian = task.jacobian * velocity_coordinate_scale.asDiagonal();
    return transformed;
}

Eigen::VectorXd CompoundTaskInVelocityCoordinates(
    const std::vector<TaskProperty>& tasks)
{
    const Eigen::Index velocity_size = tasks.front().qvel.size();
    Eigen::VectorXd qvel_cmd = Eigen::VectorXd::Zero(velocity_size);
    Eigen::MatrixXd nullspace =
        Eigen::MatrixXd::Identity(velocity_size, velocity_size);
    Eigen::MatrixXd accumulated_jacobian(0, velocity_size);

    for (const TaskProperty& task : tasks) {
        ValidateTask(task, velocity_size);

        const Eigen::MatrixXd active_jacobian = task.jacobian * nullspace;
        if (active_jacobian.cwiseAbs().maxCoeff() <=
            kAbsoluteJacobianTolerance) {
            continue;
        }
        const Eigen::VectorXd residual =
            task.jacobian * (task.qvel - qvel_cmd);
        if (!residual.allFinite()) {
            throw std::runtime_error("Nullspace task residual is non-finite");
        }
        const Eigen::VectorXd correction = nullspace *
            DampedLeastSquaresPseudoInverse(active_jacobian) * residual;
        if (!correction.allFinite()) {
            throw std::runtime_error("Nullspace task correction is non-finite");
        }
        qvel_cmd += correction;
        if (!qvel_cmd.allFinite()) {
            throw std::runtime_error("Compound task velocity is non-finite");
        }

        accumulated_jacobian =
            AppendJacobianRows(accumulated_jacobian, task.jacobian);
        const NullspaceSolver solver;
        nullspace = solver.CalNullSpace(accumulated_jacobian);
    }

    return qvel_cmd;
}

}  // namespace

Eigen::MatrixXd NullspaceSolver::CalNullSpace(const Eigen::MatrixXd& jacobian) const
{
    if (!jacobian.allFinite()) {
        throw std::invalid_argument("Nullspace jacobian must contain only finite values");
    }
    if (jacobian.cols() == 0) {
        return Eigen::MatrixXd(0, 0);
    }
    if (jacobian.rows() == 0 || jacobian.size() == 0) {
        return Eigen::MatrixXd::Identity(jacobian.cols(), jacobian.cols());
    }

    const Eigen::JacobiSVD<Eigen::MatrixXd> svd(
        jacobian,
        Eigen::ComputeFullV);
    const double max_singular_value = svd.singularValues().maxCoeff();
    const double relative_cutoff =
        kDefaultPseudoInverseRelativeTolerance *
        static_cast<double>(std::max(jacobian.rows(), jacobian.cols())) *
        max_singular_value;
    const double cutoff =
        std::max(kAbsoluteJacobianTolerance, relative_cutoff);

    Eigen::Index rank = 0;
    for (const double singular_value : svd.singularValues()) {
        if (singular_value > cutoff) {
            ++rank;
        }
    }
    if (rank >= jacobian.cols()) {
        return Eigen::MatrixXd::Zero(jacobian.cols(), jacobian.cols());
    }

    const Eigen::MatrixXd null_basis =
        svd.matrixV().rightCols(jacobian.cols() - rank);
    Eigen::MatrixXd nullspace = null_basis * null_basis.transpose();
    if (!nullspace.allFinite()) {
        throw std::runtime_error("Nullspace calculation produced non-finite values");
    }
    return nullspace;
}

Eigen::VectorXd NullspaceSolver::CompoundTask(
    const std::vector<TaskProperty>& tasks) const
{
    if (tasks.empty()) {
        return Eigen::VectorXd();
    }

    const Eigen::Index velocity_size = tasks.front().qvel.size();
    if (velocity_size == 0) {
        throw std::invalid_argument("Task qvel must not be empty");
    }
    return CompoundTaskInVelocityCoordinates(tasks);
}

Eigen::VectorXd NullspaceSolver::CompoundTask(
    const std::vector<TaskProperty>& tasks,
    const Eigen::VectorXd& velocity_coordinate_scale) const
{
    if (tasks.empty()) {
        return Eigen::VectorXd();
    }

    const Eigen::Index velocity_size = tasks.front().qvel.size();
    if (velocity_size == 0) {
        throw std::invalid_argument("Task qvel must not be empty");
    }
    ValidateVelocityCoordinateScale(velocity_coordinate_scale, velocity_size);
    if (velocity_coordinate_scale.isOnes()) {
        return CompoundTask(tasks);
    }

    std::vector<TaskProperty> transformed_tasks;
    transformed_tasks.reserve(tasks.size());
    for (const TaskProperty& task : tasks) {
        ValidateTask(task, velocity_size);
        transformed_tasks.push_back(
            TransformTaskToVelocityCoordinates(task, velocity_coordinate_scale));
    }
    return velocity_coordinate_scale.asDiagonal() *
           CompoundTaskInVelocityCoordinates(transformed_tasks);
}

}  // namespace embodied_robot_model
