#include "geometry.h"
#include <Eigen/LU>
namespace human2robot::detail {
void validatePose(const Eigen::Matrix4d& t, const std::string& name) {
    if (!t.allFinite()) throw Error(name, "pose contains NaN or infinity");
    if ((t.row(3) - Eigen::RowVector4d(0, 0, 0, 1)).cwiseAbs().maxCoeff() > 1e-10)
        throw Error(name, "invalid homogeneous bottom row");
    const Eigen::Matrix3d r = t.topLeftCorner<3,3>();
    const double det = r.determinant();
    if ((r.transpose()*r - Eigen::Matrix3d::Identity()).cwiseAbs().maxCoeff() > 1e-5 ||
        std::abs(det - 1) > 1e-5)
        throw Error(name, "rotation must be orthonormal and right-handed (determinant +1)");
}
Eigen::Matrix4d inverse(const Eigen::Matrix4d& t) { return t.inverse(); }
Eigen::Vector3d position(const RobotCoordinateFrame& f, const std::string& name) {
    const auto it = f.coordinates.find(name);
    if (it == f.coordinates.end()) throw Error(name, "missing robot coordinate");
    return it->second.topRightCorner<3,1>();
}
Eigen::Matrix3d torso(const RobotCoordinateFrame& f) {
    const Eigen::Vector3d left = position(f, "leftTorsoAnchor");
    const Eigen::Vector3d right = position(f, "rightTorsoAnchor");
    Eigen::Vector3d z = (left + right)*0.5 - position(f, "hip");
    if (!z.allFinite() || z.stableNorm() <= epsilon) throw Error("torso", "degenerate centerline");
    z /= z.stableNorm();
    Eigen::Vector3d y = left - right;
    y -= y.dot(z)*z;
    if (!y.allFinite() || y.stableNorm() <= epsilon) throw Error("torso", "degenerate shoulder line");
    y /= y.stableNorm();
    Eigen::Matrix3d r;
    r.col(0) = y.cross(z).normalized(); r.col(1) = y; r.col(2) = z;
    return r;
}
Eigen::Matrix3d ry(double a) { return Eigen::AngleAxisd(a, Eigen::Vector3d::UnitY()).toRotationMatrix(); }
Eigen::Matrix3d rz(double a) { return Eigen::AngleAxisd(a, Eigen::Vector3d::UnitZ()).toRotationMatrix(); }
}
