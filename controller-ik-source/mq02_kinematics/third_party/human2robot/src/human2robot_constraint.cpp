#include "human2robot/human2robot_constraint.h"
#include "human2robot/analytic_ik_adapter.h"
#include "geometry.h"

namespace human2robot {
Human2RobotRetarget::Human2RobotRetarget(Human2RobotTransform t, HumanMotionCaptureData f,
                                         std::optional<BasePose> measuredBase)
    : transform_(std::move(t)), frame_(std::move(f)), measuredBase_(measuredBase) {}
void Human2RobotRetarget::buildRobotEndEffectorConstraint(const RobotCoordinateFrame& f, RobotConstraints& c) const {
    if (c.enabled.left) c.leftEE = f.coordinates.at("leftEE");
    if (c.enabled.right) c.rightEE = f.coordinates.at("rightEE");
}
void Human2RobotRetarget::buildChassisConstraint(const RobotCoordinateFrame& f, RobotConstraints& c) const {
    const auto& hip = f.coordinates.at("hip");
    if (std::hypot(hip(0,0), hip(1,0)) <= detail::epsilon)
        throw detail::Error("chassisYaw", "hip forward horizontal projection is degenerate");
    c.chassisYaw = std::atan2(hip(1,0), hip(0,0));
    const double cosine = std::cos(c.chassisYaw), sine = std::sin(c.chassisYaw);
    c.chassisX = hip(0,3) + cosine * transform_.hipProjectionToBaseXY_.x()
                              - sine * transform_.hipProjectionToBaseXY_.y();
    c.chassisY = hip(1,3) + sine * transform_.hipProjectionToBaseXY_.x()
                              + cosine * transform_.hipProjectionToBaseXY_.y();
}
void Human2RobotRetarget::buildWaistHeightConstraint(const RobotCoordinateFrame& f, RobotConstraints& c) const {
    Eigen::Matrix4d base = Eigen::Matrix4d::Identity();
    base.topLeftCorner<3,3>() = detail::rz(c.chassisYaw);
    base(0,3) = c.chassisX; base(1,3) = c.chassisY;
    const Eigen::Matrix4d zero = base * transform_.getRobotTransform("robotBase", "waistZero");
    c.waistHeight = detail::position(f, "hip").z() - zero(2,3);
}
void Human2RobotRetarget::buildWaistAngleConstraint(const RobotCoordinateFrame& f, RobotConstraints& c) const {
    // c.chassisYaw is the base yaw whether it came from the hip or from a
    // measured base pose, so the peel below is correct in both cases.
    const Eigen::Matrix3d r = detail::rz(-c.chassisYaw) * detail::torso(f) * transform_.referenceTorso_.transpose();
    if (std::hypot(r(0,2),r(2,2)) <= detail::epsilon || std::hypot(r(1,0),r(1,1)) <= detail::epsilon)
        throw detail::Error("waistAngles", "waist decomposition is degenerate");
    c.waistPitch = std::atan2(r(0,2),r(2,2)); c.waistYaw = std::atan2(r(1,0),r(1,1));
}
Eigen::Matrix3d Human2RobotRetarget::buildRobotShoulderRotation(const std::string& side, const RobotConstraints& c) const {
    return detail::rz(c.chassisYaw) * detail::ry(c.waistPitch) * detail::rz(c.waistYaw) *
        transform_.getRobotTransform("waist", side + "Shoulder").topLeftCorner<3,3>();
}
double Human2RobotRetarget::buildSEWangleConstraint(const RobotCoordinateFrame& f, const std::string& side,
                                                   const Eigen::Matrix3d& r) const {
    const Eigen::Vector3d shoulder = detail::position(f, side + "Shoulder");
    Eigen::Vector3d n = r.transpose() * (detail::position(f, side + "Wrist") - shoulder);
    const Eigen::Vector3d elbow = r.transpose() * (detail::position(f, side + "Elbow") - shoulder);
    if (!n.allFinite() || n.stableNorm() <= detail::epsilon) throw detail::Error(side + "Theta", "shoulder and wrist coincide");
    n /= n.stableNorm();
    Eigen::Vector3d u = Eigen::Vector3d::UnitZ().cross(n);
    if (u.stableNorm() <= detail::epsilon) u = Eigen::Vector3d::UnitY().cross(n);
    u /= u.stableNorm();
    const Eigen::Vector3d v = n.cross(u);
    Eigen::Vector3d radial = elbow - elbow.dot(n)*n;
    if (!radial.allFinite() || radial.stableNorm() <= detail::epsilon)
        throw detail::Error(side + "Theta", "shoulder, elbow and wrist are collinear");
    radial /= radial.stableNorm();
    return std::atan2(radial.dot(v), radial.dot(u));
}
RetargetResult Human2RobotRetarget::buildConstraint() const {
    RetargetResult result;
    if (!frame_.enabled.any()) return result;
    RobotCoordinateFrame f;
    if (!transform_.transformFrame(frame_, f, result.diagnostics)) return result;
    result.robotFrame = std::move(f);
    try {
        const auto& robot = *result.robotFrame;
        RobotConstraints c;
        c.enabled = frame_.enabled;
        buildRobotEndEffectorConstraint(robot, c);
        buildChassisConstraint(robot, c);
        // Measured base pose wins over the hip-derived one. Applied here, before
        // the waist constraints, so every consumer of c.chassisX/Y/Yaw (the yaw
        // peel, the shoulder frame and the solver's world_base) sees the same
        // base pose. waistHeight is unaffected: the base has no Z.
        if (measuredBase_) {
            c.chassisX = measuredBase_->x;
            c.chassisY = measuredBase_->y;
            c.chassisYaw = measuredBase_->yaw;
        }
        buildWaistHeightConstraint(robot, c);
        buildWaistAngleConstraint(robot, c);
        if (c.enabled.left) c.leftTheta = buildSEWangleConstraint(robot, "left", buildRobotShoulderRotation("left", c));
        if (c.enabled.right) c.rightTheta = buildSEWangleConstraint(robot, "right", buildRobotShoulderRotation("right", c));
        AnalyticIKAdapter adapter(transform_.getRobotTransform("leftEE", "leftAnalyticEE"),
                                  transform_.getRobotTransform("rightEE", "rightAnalyticEE"));
        const auto ik = adapter.toInput(c);
        const std::array<double,3> waist{c.waistHeight,c.waistPitch,c.waistYaw};
        const std::array<double,2> theta{c.leftTheta,c.rightTheta};
        const auto within = [](double v, const std::array<double,2>& range) {
            return v >= range[0] - 1e-6 && v <= range[1] + 1e-6;
        };
        for (std::size_t i=0; i<3; ++i) result.diagnostics.waistWithinLimits[i] = within(waist[i], transform_.waistLimits_[i]);
        result.diagnostics.thetaWithinRecommendedRange[0] = c.enabled.left && within(theta[0], transform_.thetaRanges_[0]);
        result.diagnostics.thetaWithinRecommendedRange[1] = c.enabled.right && within(theta[1], transform_.thetaRanges_[1]);
        result.robotConstraints = c; result.ikInput = ik;
    } catch (const detail::Error& e) {
        result.diagnostics.errors.push_back({e.context, e.what()});
    }
    return result;
}
} // namespace human2robot
