#pragma once

#include <Eigen/Core>
#include <array>
#include <string>
#include <vector>
#include <yaml-cpp/yaml.h>

#include "parallel_joint_kinematics/solver.hpp"

class ParallelMechanismAdapter
{
public:
    explicit ParallelMechanismAdapter(const std::string& geometry_yaml);
    explicit ParallelMechanismAdapter(const YAML::Node& geometry_config);
    void setActuatorOrder(const std::vector<std::string>& actuator_names);

    // External structural semantics: Waist3 is roll, Waist2 is pitch.
    bool inverseRollPitch(double roll, double pitch, double& waist1, double& waist2, std::string* error = nullptr);
    bool structuralVelocityToActuator(
        const std::array<double, 2>& structural_position,
        const std::array<double, 2>& structural_velocity,
        std::array<double, 2>& actuator_position,
        std::array<double, 2>& actuator_velocity,
        std::string* error = nullptr);
    bool actuatorVelocityToStructural(
        const std::array<double, 2>& actuator_position,
        const std::array<double, 2>& actuator_velocity,
        std::array<double, 2>& structural_position,
        std::array<double, 2>& structural_velocity,
        std::string* error = nullptr);
    bool actuatorStateToStructural(
        const std::array<double, 2>& actuator_position,
        const std::array<double, 2>& actuator_velocity,
        const std::array<double, 2>& actuator_effort,
        std::array<double, 2>& structural_position,
        std::array<double, 2>& structural_velocity,
        std::array<double, 2>& structural_effort,
        std::string* error = nullptr);
    // Virtual-work mappings for J = d(q_actuator) / d(q_structural).
    bool structuralEffortToActuator(
        const std::array<double, 2>& actuator_position,
        const std::array<double, 2>& structural_effort,
        std::array<double, 2>& structural_position,
        std::array<double, 2>& actuator_effort,
        std::string* error = nullptr);
    bool actuatorEffortToStructural(
        const std::array<double, 2>& actuator_position,
        const std::array<double, 2>& actuator_effort,
        std::array<double, 2>& structural_position,
        std::array<double, 2>& structural_effort,
        std::string* error = nullptr);
    void commitInverseTarget(double roll, double pitch, double waist1, double waist2);
    bool forwardWaist(double waist1, double waist2, double& roll, double& pitch, std::string* error = nullptr);

private:
    parallel_joint_kinematics::ParallelJointSolver solver_;
    std::array<std::string, 2> solver_motor_names_{};
    // Converts configured actuator output order to the solver motor order.
    std::array<int, 2> actuator_to_solver_index_{{1, 0}};
    // Calibration is expressed in solver motor order.
    // raw = zero + direction * reduction * solver_position
    Eigen::Vector2d motor_zero_positions_{Eigen::Vector2d::Zero()};
    Eigen::Vector2d motor_direction_{Eigen::Vector2d::Ones()};
    Eigen::Vector2d motor_reduction_ratio_{Eigen::Vector2d::Ones()};

    bool calibratedJacobian(
        const Eigen::Vector2d& structural_position,
        const Eigen::Vector2d& actuator_position,
        Eigen::Matrix2d& jacobian,
        std::string* error);
    bool actuatorVelocityAtStructuralPosition(
        const std::array<double, 2>& actuator_position,
        const std::array<double, 2>& actuator_velocity,
        const std::array<double, 2>& structural_position,
        std::array<double, 2>& structural_velocity,
        std::string* error);
    bool actuatorEffortAtStructuralPosition(
        const std::array<double, 2>& actuator_position,
        const std::array<double, 2>& actuator_effort,
        const std::array<double, 2>& structural_position,
        std::array<double, 2>& structural_effort,
        std::string* error);
    Eigen::Vector2d actuatorToSolver(const Eigen::Vector2d& actuator) const;
    Eigen::Vector2d solverToActuator(const Eigen::Vector2d& motor) const;
};
