#pragma once
#include "human2robot/retarget_types.h"
#include <Eigen/Geometry>
#include <stdexcept>
namespace human2robot::detail {
constexpr double epsilon = 1e-7;
struct Error : std::invalid_argument {
    std::string context;
    Error(std::string where, const std::string& message)
        : std::invalid_argument(where + ": " + message), context(std::move(where)) {}
};
void validatePose(const Eigen::Matrix4d&, const std::string&);
Eigen::Matrix4d inverse(const Eigen::Matrix4d&);
Eigen::Vector3d position(const RobotCoordinateFrame&, const std::string&);
Eigen::Matrix3d torso(const RobotCoordinateFrame&);
Eigen::Matrix3d ry(double);
Eigen::Matrix3d rz(double);
}
