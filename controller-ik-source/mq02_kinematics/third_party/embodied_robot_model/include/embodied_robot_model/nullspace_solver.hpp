#pragma once

#include "embodied_robot_model/ik_types.hpp"

#include <Eigen/Dense>

#include <vector>

namespace embodied_robot_model {

class NullspaceSolver {
public:
    Eigen::MatrixXd CalNullSpace(const Eigen::MatrixXd& jacobian) const;
    Eigen::VectorXd CompoundTask(const std::vector<TaskProperty>& tasks) const;
    Eigen::VectorXd CompoundTask(
        const std::vector<TaskProperty>& tasks,
        const Eigen::VectorXd& velocity_coordinate_scale) const;
};

}  // namespace embodied_robot_model
