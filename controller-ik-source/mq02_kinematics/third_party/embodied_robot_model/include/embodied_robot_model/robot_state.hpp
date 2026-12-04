#pragma once

#include <Eigen/Dense>

namespace embodied_robot_model {

struct RobotState {
    Eigen::VectorXd qpos = Eigen::VectorXd();
    Eigen::Vector3d base_pos = Eigen::Vector3d::Zero();
    Eigen::Matrix3d base_rot = Eigen::Matrix3d::Identity();
    Eigen::VectorXd qvel = Eigen::VectorXd();
    Eigen::Vector3d base_lin_vel = Eigen::Vector3d::Zero();
    Eigen::Vector3d base_ang_vel = Eigen::Vector3d::Zero();
};

}  // namespace embodied_robot_model
