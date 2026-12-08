#include "kinematics/parallel_mechanism_adapter.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <iterator>
#include <stdexcept>

#include <yaml-cpp/yaml.h>
#include <Eigen/LU>

namespace {

YAML::Node required(const YAML::Node& parent, const char* key)
{
    const YAML::Node node = parent[key];
    if (!node || node.IsNull()) {
        throw std::invalid_argument(std::string("missing parallel geometry field '") + key + "'");
    }
    return node;
}

Eigen::Vector3d readVector3(const YAML::Node& node, const std::string& field)
{
    if (node.IsMap()) {
        Eigen::Vector3d value;
        value.x() = required(node, "x").as<double>();
        value.y() = required(node, "y").as<double>();
        value.z() = required(node, "z").as<double>();
        return value;
    }
    if (!node.IsSequence() || node.size() != 3U) {
        throw std::invalid_argument(field + " must contain x/y/z or exactly 3 values");
    }
    Eigen::Vector3d value;
    for (int i = 0; i < 3; ++i) value[i] = node[static_cast<std::size_t>(i)].as<double>();
    return value;
}

Eigen::Vector2d readRequiredVector2(const YAML::Node& node, const std::string& field)
{
    if (node.IsMap()) {
        Eigen::Vector2d value;
        value[0] = required(node, "min").as<double>();
        value[1] = required(node, "max").as<double>();
        return value;
    }
    if (!node.IsSequence() || node.size() != 2U) {
        throw std::invalid_argument(field + " must contain min/max or exactly 2 values");
    }
    Eigen::Vector2d value;
    for (int i = 0; i < 2; ++i) value[i] = node[static_cast<std::size_t>(i)].as<double>();
    return value;
}

template <typename Array, typename Parser>
Array readFixedArray(const YAML::Node& node, const std::string& field, Parser parser)
{
    if (!node.IsSequence() || node.size() != Array{}.size()) {
        throw std::invalid_argument(field + " must contain exactly two entries");
    }
    Array value;
    for (std::size_t i = 0; i < value.size(); ++i) {
        value[i] = parser(node[i], field + "[" + std::to_string(i) + "]");
    }
    return value;
}

std::array<std::string, 2> readNames(const YAML::Node& node, const std::string& field)
{
    return readFixedArray<std::array<std::string, 2>>(node, field,
        [](const YAML::Node& value, const std::string& name) {
            const std::string result = value.as<std::string>();
            if (result.empty()) throw std::invalid_argument(name + " must not be empty");
            return result;
        });
}

parallel_joint_kinematics::ParallelJointConfig loadInlineGeometry(const YAML::Node& root)
{
    using namespace parallel_joint_kinematics;
    if (required(root, "schema_version").as<int>() != 1) {
        throw std::invalid_argument("unsupported parallel geometry schema_version");
    }
    const YAML::Node units = required(root, "units");
    if (required(units, "length").as<std::string>() != "m" ||
        required(units, "angle").as<std::string>() != "rad") {
        throw std::invalid_argument("parallel geometry units must be length=m and angle=rad");
    }

    ParallelJointConfig config;
    config.name = required(root, "name").as<std::string>();
    config.coordinate_names = readNames(required(root, "coordinate_names"), "coordinate_names");
    const YAML::Node coordinate_ranges = required(root, "coordinate_ranges");
    if (coordinate_ranges.IsMap()) {
        config.coordinate_ranges[0] = readRequiredVector2(required(coordinate_ranges, "roll"), "coordinate_ranges.roll");
        config.coordinate_ranges[1] = readRequiredVector2(required(coordinate_ranges, "pitch"), "coordinate_ranges.pitch");
    } else {
        config.coordinate_ranges = readFixedArray<decltype(config.coordinate_ranges)>(
            coordinate_ranges, "coordinate_ranges", readRequiredVector2);
    }
    config.motor_names = readNames(required(root, "motor_names"), "motor_names");
    const auto readPair = [&](const char* key, const std::string& field) {
        const YAML::Node node = required(root, key);
        if (node.IsMap()) {
            std::array<Eigen::Vector3d, 2> value;
            value[0] = readVector3(required(node, "motor0"), field + ".motor0");
            value[1] = readVector3(required(node, "motor1"), field + ".motor1");
            return value;
        }
        return readFixedArray<std::array<Eigen::Vector3d, 2>>(node, field, readVector3);
    };
    config.motor_origins_zero = readPair("motor_origins_zero", "motor_origins_zero");
    config.motor_axes_zero = readPair("motor_axes_zero", "motor_axes_zero");
    config.crank_points_zero = readPair("crank_points_zero", "crank_points_zero");
    config.rod_points_zero = readPair("rod_points_zero", "rod_points_zero");
    config.rod_lengths = readFixedArray<decltype(config.rod_lengths)>(
        required(root, "rod_lengths"), "rod_lengths",
        [](const YAML::Node& value, const std::string&) { return value.as<double>(); });

    const YAML::Node axes = required(root, "platform_axes");
    if (axes.IsMap()) {
        const std::array<const char*, 2> names{{"roll", "pitch"}};
        for (std::size_t i = 0; i < names.size(); ++i) {
            const YAML::Node axis = required(axes, names[i]);
            config.platform_axes[i].name = required(axis, "name").as<std::string>();
            config.platform_axes[i].point = readVector3(required(axis, "point"), std::string("platform_axes.") + names[i] + ".point");
            config.platform_axes[i].direction = readVector3(required(axis, "direction"), std::string("platform_axes.") + names[i] + ".direction");
        }
    } else {
        if (!axes.IsSequence() || axes.size() != 2U) {
            throw std::invalid_argument("platform_axes must contain exactly two entries");
        }
        for (std::size_t i = 0; i < 2; ++i) {
            config.platform_axes[i].name = required(axes[i], "name").as<std::string>();
            config.platform_axes[i].point = readVector3(required(axes[i], "point"), "platform_axes.point");
            config.platform_axes[i].direction = readVector3(required(axes[i], "direction"), "platform_axes.direction");
        }
    }
    config.motor_attachment = attachmentFromString(required(root, "motor_attachment").as<std::string>());
    config.rod_attachment = attachmentFromString(required(root, "rod_attachment").as<std::string>());
    if (root["geometry_tolerance"]) config.geometry_tolerance = root["geometry_tolerance"].as<double>();
    config.validate();
    return config;
}

Eigen::Vector2d readVector2(const YAML::Node& root, const char* key, const Eigen::Vector2d& fallback)
{
    const auto node = root[key];
    if (!node) return fallback;
    if (!node.IsSequence() || node.size() != 2) {
        throw std::invalid_argument(std::string("parallel waist ") + key + " must contain exactly 2 values");
    }
    Eigen::Vector2d value(node[0].as<double>(), node[1].as<double>());
    if (!value.allFinite()) {
        throw std::invalid_argument(std::string("parallel waist ") + key + " must be finite");
    }
    return value;
}

}  // namespace

ParallelMechanismAdapter::ParallelMechanismAdapter(const std::string& geometry_yaml)
    : solver_(geometry_yaml)
{
    const YAML::Node root = YAML::LoadFile(geometry_yaml);
    solver_motor_names_ = readNames(required(root, "motor_names"), "motor_names");
    motor_zero_positions_ = readVector2(root, "motor_zero_positions", motor_zero_positions_);
    motor_direction_ = readVector2(root, "motor_direction", motor_direction_);
    motor_reduction_ratio_ = readVector2(root, "motor_reduction_ratio", motor_reduction_ratio_);
    for (int i = 0; i < 2; ++i) {
        if (std::abs(std::abs(motor_direction_[i]) - 1.0) > 1e-12) {
            throw std::invalid_argument("parallel waist motor_direction values must be +1 or -1");
        }
        if (!(motor_reduction_ratio_[i] > 0.0)) {
            throw std::invalid_argument("parallel waist motor_reduction_ratio values must be positive");
        }
    }
}

ParallelMechanismAdapter::ParallelMechanismAdapter(const YAML::Node& geometry_config)
    : solver_(loadInlineGeometry(geometry_config))
{
    solver_motor_names_ = readNames(required(geometry_config, "motor_names"), "motor_names");
    motor_zero_positions_ = readVector2(geometry_config, "motor_zero_positions", motor_zero_positions_);
    motor_direction_ = readVector2(geometry_config, "motor_direction", motor_direction_);
    motor_reduction_ratio_ = readVector2(geometry_config, "motor_reduction_ratio", motor_reduction_ratio_);
    for (int i = 0; i < 2; ++i) {
        if (std::abs(std::abs(motor_direction_[i]) - 1.0) > 1e-12) {
            throw std::invalid_argument("parallel waist motor_direction values must be +1 or -1");
        }
        if (!(motor_reduction_ratio_[i] > 0.0)) {
            throw std::invalid_argument("parallel waist motor_reduction_ratio values must be positive");
        }
    }
}

void ParallelMechanismAdapter::setActuatorOrder(
    const std::vector<std::string>& actuator_names)
{
    if (actuator_names.size() != actuator_to_solver_index_.size() ||
        actuator_names[0] == actuator_names[1]) {
        throw std::invalid_argument("parallel actuator order must contain two distinct names");
    }
    for (std::size_t output_index = 0; output_index < actuator_names.size(); ++output_index) {
        const auto it = std::find(
            solver_motor_names_.begin(), solver_motor_names_.end(), actuator_names[output_index]);
        if (it == solver_motor_names_.end()) {
            throw std::invalid_argument(
                "parallel actuator '" + actuator_names[output_index] +
                "' is absent from geometry.motor_names");
        }
        actuator_to_solver_index_[output_index] =
            static_cast<int>(std::distance(solver_motor_names_.begin(), it));
    }
}

bool ParallelMechanismAdapter::inverseRollPitch(
    double roll, double pitch, double& waist1, double& waist2, std::string* error)
{
    // Geometry defines coordinates as [roll, pitch]. Return calibrated motor
    // targets in the YAML-configured parallel actuator order.
    const auto result = solver_.previewInverseKinematics(Eigen::Vector2d(roll, pitch));
    if (!result.ok()) {
        if (error) *error = result.message;
        return false;
    }
    const Eigen::Vector2d raw = solverToActuator(result.motor_positions);
    waist1 = raw[0];
    waist2 = raw[1];
    return true;
}

Eigen::Vector2d ParallelMechanismAdapter::actuatorToSolver(
    const Eigen::Vector2d& actuator) const
{
    Eigen::Vector2d raw_solver_order;
    raw_solver_order[actuator_to_solver_index_[0]] = actuator[0];
    raw_solver_order[actuator_to_solver_index_[1]] = actuator[1];
    return motor_direction_.cwiseProduct(raw_solver_order - motor_zero_positions_)
        .cwiseQuotient(motor_reduction_ratio_);
}

Eigen::Vector2d ParallelMechanismAdapter::solverToActuator(
    const Eigen::Vector2d& motor) const
{
    const Eigen::Vector2d raw_solver_order = motor_zero_positions_ +
        motor_direction_.cwiseProduct(motor_reduction_ratio_.cwiseProduct(motor));
    return Eigen::Vector2d(
        raw_solver_order[actuator_to_solver_index_[0]],
        raw_solver_order[actuator_to_solver_index_[1]]);
}

bool ParallelMechanismAdapter::calibratedJacobian(
    const Eigen::Vector2d& structural_position,
    const Eigen::Vector2d& actuator_position,
    Eigen::Matrix2d& jacobian,
    std::string* error)
{
    if (!structural_position.allFinite() || !actuator_position.allFinite()) {
        if (error) *error = "parallel position contains NaN or Inf";
        return false;
    }
    const auto result = solver_.motorJacobian(
        structural_position, actuatorToSolver(actuator_position));
    if (!result.ok() || !result.jacobian.allFinite()) {
        if (error) *error = result.message.empty() ? "motor Jacobian failed" : result.message;
        return false;
    }

    const Eigen::Matrix2d calibrated_solver =
        motor_direction_.cwiseProduct(motor_reduction_ratio_).asDiagonal() *
        result.jacobian;
    for (std::size_t actuator_index = 0; actuator_index < 2; ++actuator_index) {
        jacobian.row(static_cast<Eigen::Index>(actuator_index)) =
            calibrated_solver.row(actuator_to_solver_index_[actuator_index]);
    }
    const Eigen::FullPivLU<Eigen::Matrix2d> decomposition(jacobian);
    if (!jacobian.allFinite() || decomposition.rank() != 2) {
        if (error) *error = "parallel actuator Jacobian is singular";
        return false;
    }
    return true;
}

bool ParallelMechanismAdapter::structuralVelocityToActuator(
    const std::array<double, 2>& structural_position,
    const std::array<double, 2>& structural_velocity,
    std::array<double, 2>& actuator_position,
    std::array<double, 2>& actuator_velocity,
    std::string* error)
{
    double first = 0.0;
    double second = 0.0;
    if (!inverseRollPitch(
            structural_position[0], structural_position[1], first, second, error)) {
        return false;
    }
    actuator_position = {first, second};
    const Eigen::Vector2d velocity(structural_velocity[0], structural_velocity[1]);
    if (!velocity.allFinite()) {
        if (error) *error = "parallel structural velocity contains NaN or Inf";
        return false;
    }
    Eigen::Matrix2d jacobian;
    if (!calibratedJacobian(
            Eigen::Vector2d(structural_position[0], structural_position[1]),
            Eigen::Vector2d(first, second), jacobian, error)) {
        return false;
    }
    const Eigen::Vector2d projected = jacobian * velocity;
    if (!projected.allFinite()) {
        if (error) *error = "parallel actuator velocity is non-finite";
        return false;
    }
    actuator_velocity = {projected[0], projected[1]};
    return true;
}

bool ParallelMechanismAdapter::actuatorVelocityToStructural(
    const std::array<double, 2>& actuator_position,
    const std::array<double, 2>& actuator_velocity,
    std::array<double, 2>& structural_position,
    std::array<double, 2>& structural_velocity,
    std::string* error)
{
    if (!forwardWaist(
            actuator_position[0], actuator_position[1],
            structural_position[0], structural_position[1], error)) {
        return false;
    }
    return actuatorVelocityAtStructuralPosition(
        actuator_position, actuator_velocity, structural_position,
        structural_velocity, error);
}

bool ParallelMechanismAdapter::actuatorStateToStructural(
    const std::array<double, 2>& actuator_position,
    const std::array<double, 2>& actuator_velocity,
    const std::array<double, 2>& actuator_effort,
    std::array<double, 2>& structural_position,
    std::array<double, 2>& structural_velocity,
    std::array<double, 2>& structural_effort,
    std::string* error)
{
    std::array<double, 2> recovered_position{};
    if (!forwardWaist(
            actuator_position[0], actuator_position[1],
            recovered_position[0], recovered_position[1], error)) {
        return false;
    }

    const Eigen::Vector2d velocity(actuator_velocity[0], actuator_velocity[1]);
    const Eigen::Vector2d effort(actuator_effort[0], actuator_effort[1]);
    if (!velocity.allFinite()) {
        if (error) *error = "parallel actuator velocity contains NaN or Inf";
        return false;
    }
    if (!effort.allFinite()) {
        if (error) *error = "parallel actuator effort contains NaN or Inf";
        return false;
    }

    Eigen::Matrix2d jacobian;
    if (!calibratedJacobian(
            Eigen::Vector2d(recovered_position[0], recovered_position[1]),
            Eigen::Vector2d(actuator_position[0], actuator_position[1]),
            jacobian, error)) {
        return false;
    }
    const Eigen::Vector2d projected_velocity = jacobian.fullPivLu().solve(velocity);
    const Eigen::Vector2d projected_effort = jacobian.transpose() * effort;
    if (!projected_velocity.allFinite()) {
        if (error) *error = "parallel structural velocity is non-finite";
        return false;
    }
    if (!projected_effort.allFinite()) {
        if (error) *error = "parallel structural effort is non-finite";
        return false;
    }

    structural_position = recovered_position;
    structural_velocity = {projected_velocity[0], projected_velocity[1]};
    structural_effort = {projected_effort[0], projected_effort[1]};
    return true;
}

bool ParallelMechanismAdapter::actuatorVelocityAtStructuralPosition(
    const std::array<double, 2>& actuator_position,
    const std::array<double, 2>& actuator_velocity,
    const std::array<double, 2>& structural_position,
    std::array<double, 2>& structural_velocity,
    std::string* error)
{
    const Eigen::Vector2d velocity(actuator_velocity[0], actuator_velocity[1]);
    if (!velocity.allFinite()) {
        if (error) *error = "parallel actuator velocity contains NaN or Inf";
        return false;
    }
    Eigen::Matrix2d jacobian;
    if (!calibratedJacobian(
            Eigen::Vector2d(structural_position[0], structural_position[1]),
            Eigen::Vector2d(actuator_position[0], actuator_position[1]),
            jacobian, error)) {
        return false;
    }
    const Eigen::Vector2d projected = jacobian.fullPivLu().solve(velocity);
    if (!projected.allFinite()) {
        if (error) *error = "parallel structural velocity is non-finite";
        return false;
    }
    structural_velocity = {projected[0], projected[1]};
    return true;
}

bool ParallelMechanismAdapter::structuralEffortToActuator(
    const std::array<double, 2>& actuator_position,
    const std::array<double, 2>& structural_effort,
    std::array<double, 2>& structural_position,
    std::array<double, 2>& actuator_effort,
    std::string* error)
{
    if (!forwardWaist(
            actuator_position[0], actuator_position[1],
            structural_position[0], structural_position[1], error)) {
        return false;
    }
    const Eigen::Vector2d effort(structural_effort[0], structural_effort[1]);
    if (!effort.allFinite()) {
        if (error) *error = "parallel structural effort contains NaN or Inf";
        return false;
    }
    Eigen::Matrix2d jacobian;
    if (!calibratedJacobian(
            Eigen::Vector2d(structural_position[0], structural_position[1]),
            Eigen::Vector2d(actuator_position[0], actuator_position[1]),
            jacobian, error)) {
        return false;
    }
    const Eigen::Vector2d projected = jacobian.transpose().fullPivLu().solve(effort);
    if (!projected.allFinite()) {
        if (error) *error = "parallel actuator effort is non-finite";
        return false;
    }
    actuator_effort = {projected[0], projected[1]};
    return true;
}

bool ParallelMechanismAdapter::actuatorEffortToStructural(
    const std::array<double, 2>& actuator_position,
    const std::array<double, 2>& actuator_effort,
    std::array<double, 2>& structural_position,
    std::array<double, 2>& structural_effort,
    std::string* error)
{
    // structural_position is an output of this public API. Always recover it
    // from the supplied actuator state instead of trusting its prior contents.
    if (!forwardWaist(
            actuator_position[0], actuator_position[1],
            structural_position[0], structural_position[1], error)) {
        return false;
    }
    return actuatorEffortAtStructuralPosition(
        actuator_position, actuator_effort, structural_position,
        structural_effort, error);
}

bool ParallelMechanismAdapter::actuatorEffortAtStructuralPosition(
    const std::array<double, 2>& actuator_position,
    const std::array<double, 2>& actuator_effort,
    const std::array<double, 2>& structural_position,
    std::array<double, 2>& structural_effort,
    std::string* error)
{
    if (!std::isfinite(structural_position[0]) ||
        !std::isfinite(structural_position[1])) {
        if (error) *error = "parallel structural position contains NaN or Inf";
        return false;
    }
    const Eigen::Vector2d effort(actuator_effort[0], actuator_effort[1]);
    if (!effort.allFinite()) {
        if (error) *error = "parallel actuator effort contains NaN or Inf";
        return false;
    }
    Eigen::Matrix2d jacobian;
    if (!calibratedJacobian(
            Eigen::Vector2d(structural_position[0], structural_position[1]),
            Eigen::Vector2d(actuator_position[0], actuator_position[1]),
            jacobian, error)) {
        return false;
    }
    const Eigen::Vector2d projected = jacobian.transpose() * effort;
    if (!projected.allFinite()) {
        if (error) *error = "parallel structural effort is non-finite";
        return false;
    }
    structural_effort = {projected[0], projected[1]};
    return true;
}

void ParallelMechanismAdapter::commitInverseTarget(
    double roll,
    double pitch,
    double waist1,
    double waist2)
{
    const Eigen::Vector2d solver_motor = actuatorToSolver(Eigen::Vector2d(waist1, waist2));
    solver_.commitState(Eigen::Vector2d(roll, pitch), solver_motor);
}

bool ParallelMechanismAdapter::forwardWaist(
    double waist1, double waist2, double& roll, double& pitch, std::string* error)
{
    const Eigen::Vector2d solver_motor = actuatorToSolver(Eigen::Vector2d(waist1, waist2));
    const auto result = solver_.forwardKinematics(solver_motor);
    if (!result.ok()) {
        if (error) *error = result.message;
        return false;
    }
    roll = result.coordinates[0];
    pitch = result.coordinates[1];
    return true;
}
