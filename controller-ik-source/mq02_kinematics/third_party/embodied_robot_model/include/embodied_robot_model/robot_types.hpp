#pragma once

#include <Eigen/Dense>

#include <limits>
#include <string>
#include <vector>

namespace embodied_robot_model {

struct CollisionSphere {
    Eigen::Vector3d center_in_link = Eigen::Vector3d::Zero();
    double radius = 0.0;
};

struct LinkModel {
    std::string link_name;
    std::string parent_joint_name;
    std::string mesh_uri;
    bool is_end_effector = false;
    std::vector<CollisionSphere> collision_spheres;
};

struct JointLimit {
    std::string joint_name;
    double lower = -std::numeric_limits<double>::infinity();
    double upper = std::numeric_limits<double>::infinity();
    double max_velocity_radps = 0.0;
    double max_acceleration_radps2 = 0.0;
    bool has_position_limits = false;
};

struct WholeBodyIKCommandLimits {
    double max_base_linear_velocity_mps = 0.5;
    double max_base_angular_velocity_radps = 1.0;
    double max_base_linear_acceleration_mps2 = 1.0;
    double max_base_angular_acceleration_radps2 = 2.0;
};

struct RobotModelOptions {
    std::string urdf_path;
    std::string config_yaml_path;
};

}  // namespace embodied_robot_model
