#pragma once
#include "human2robot/human2robot_transform.h"
#include <optional>

namespace human2robot {
class Human2RobotRetarget {
public:
    // measuredBase replaces the hip-derived chassis pose when present. It is
    // applied before the waist constraints, so both the yaw peeled off the
    // torso rotation and the base frame of the arm targets stay consistent.
    Human2RobotRetarget(Human2RobotTransform transform, HumanMotionCaptureData frame,
                        std::optional<BasePose> measuredBase = std::nullopt);
    RetargetResult buildConstraint() const;
private:
    void buildRobotEndEffectorConstraint(const RobotCoordinateFrame&, RobotConstraints&) const;
    void buildChassisConstraint(const RobotCoordinateFrame&, RobotConstraints&) const;
    void buildWaistHeightConstraint(const RobotCoordinateFrame&, RobotConstraints&) const;
    void buildWaistAngleConstraint(const RobotCoordinateFrame&, RobotConstraints&) const;
    Eigen::Matrix3d buildRobotShoulderRotation(const std::string& side,
                                             const RobotConstraints&) const;
    double buildSEWangleConstraint(const RobotCoordinateFrame&, const std::string& side,
                                   const Eigen::Matrix3d& shoulderRotation) const;
    Human2RobotTransform transform_;
    HumanMotionCaptureData frame_;
    std::optional<BasePose> measuredBase_;
};
} // namespace human2robot
