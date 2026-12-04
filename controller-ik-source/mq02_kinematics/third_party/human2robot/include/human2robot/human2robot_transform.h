#pragma once
#include "human2robot/retarget_types.h"
#include <map>
#include <utility>

namespace human2robot {
struct CoordinateTransform {
    std::string robotCoordinateName, humanCoordinateName;
    // World: T_robotWorld_humanWorld. Local: T_robotCoordinate_humanCoordinate.
    // All rotations must be right-handed (determinant +1).
    Eigen::Matrix4d T_robot_human = Eigen::Matrix4d::Identity();
};
class Human2RobotTransform {
public:
    // Invalid configuration/reference throws std::invalid_argument.
    Human2RobotTransform(const std::string& yamlConfigPath,
                         const HumanMotionCaptureData& referenceFrame);
    bool insert(const CoordinateTransform& transform);
    const CoordinateTransform* get(const std::string& robotCoordinateName) const;
    // Exact configured relationship; missing pair throws std::out_of_range.
    const Eigen::Matrix4d& getRobotTransform(const std::string& parentCoordinateName,
                                            const std::string& childCoordinateName) const;
    const RobotCoordinateFrame& referenceFrame() const;
    // Appends errors to diagnostics; leaves output unchanged on failure.
    bool transformFrame(const HumanMotionCaptureData& input, RobotCoordinateFrame& output,
                        RetargetDiagnostics& diagnostics) const;
private:
    friend class Human2RobotRetarget;
    HumanMotionCaptureData humanReference_;
    RobotCoordinateFrame reference_;
    Eigen::Matrix3d referenceTorso_ = Eigen::Matrix3d::Identity();
    std::map<std::string, CoordinateTransform> mappings_;
    std::map<std::string, Eigen::Matrix4d> localInverses_;
    std::map<std::pair<std::string, std::string>, Eigen::Matrix4d> robotTransforms_;
    // XY offset from the ground projection of hip to robot base, expressed in
    // the projected hip frame. A negative X value places the base behind hip.
    Eigen::Vector2d hipProjectionToBaseXY_ = Eigen::Vector2d::Zero();
    std::array<std::array<double, 2>, 3> waistLimits_{};
    std::array<std::array<double, 2>, 2> thetaRanges_{};
};
} // namespace human2robot
