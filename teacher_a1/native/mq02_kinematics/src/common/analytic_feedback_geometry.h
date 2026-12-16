#pragma once
#include <Eigen/Geometry>
#include <array>

namespace ik {
// Owned geometric values only: no solver/model pointers, limits or mutable caches.
struct ArmFeedbackGeometry {
    double upper_length = 0, forearm_length = 0;
    Eigen::Vector3d inter_axis = Eigen::Vector3d::Zero();
    Eigen::Matrix<double, 7, 1> canonical_offset = Eigen::Matrix<double, 7, 1>::Zero();
    Eigen::Matrix<double, 7, 1> direction = Eigen::Matrix<double, 7, 1>::Ones();
    std::array<int, 7> order{{0,1,2,3,4,5,6}};
    int elbow_direction = 1;
};
struct WaistFeedbackGeometry {
    bool lift = true;
    double base_x = 0, base_z = 0, pitch_roll_distance = 0;
    std::array<Eigen::Matrix4d, 2> shoulders{{Eigen::Matrix4d::Identity(), Eigen::Matrix4d::Identity()}};
    Eigen::Vector3d direction = Eigen::Vector3d::Ones();
};
struct AnalyticFeedbackGeometry {
    WaistFeedbackGeometry waist;
    std::array<ArmFeedbackGeometry, 2> arms;
    std::array<Eigen::Matrix4d, 2> arm_base_to_shoulder{{Eigen::Matrix4d::Identity(), Eigen::Matrix4d::Identity()}};
};
inline Eigen::Matrix4d feedbackRotation(int axis, double angle) {
    Eigen::Matrix4d t = Eigen::Matrix4d::Identity();
    t.block<3,3>(0,0) = Eigen::AngleAxisd(angle, Eigen::Vector3d::Unit(axis)).toRotationMatrix();
    return t;
}
inline Eigen::Matrix4d feedbackTranslation(double x, double y, double z) {
    Eigen::Matrix4d t = Eigen::Matrix4d::Identity(); t.block<3,1>(0,3) << x,y,z; return t;
}
// Feedback must remain physically measured, including values outside command limits.
inline Eigen::Matrix4d feedbackWaistPose(const WaistFeedbackGeometry& g, const Eigen::Vector3d& physical) {
    const Eigen::Vector3d q = physical.cwiseQuotient(g.direction);
    if (g.lift) return feedbackTranslation(g.base_x,0,g.base_z+q[0]) *
        feedbackRotation(1,q[1]) * feedbackRotation(2,q[2]);
    return feedbackTranslation(g.base_x,0,g.base_z-g.pitch_roll_distance) *
        feedbackRotation(2,q[0]) * feedbackRotation(1,q[1]) *
        feedbackTranslation(0,0,g.pitch_roll_distance) * feedbackRotation(0,q[2]);
}
inline Eigen::Matrix4d feedbackArmPose(const ArmFeedbackGeometry& g, const Eigen::Matrix<double,7,1>& physical) {
    const Eigen::Matrix<double,7,1> q = (physical+g.canonical_offset).cwiseProduct(g.direction);
    const auto& j=g.order;
    return feedbackRotation(2,q[j[0]]) * feedbackTranslation(g.inter_axis.x(),g.inter_axis.y(),g.inter_axis.z()) *
        feedbackRotation(1,q[j[1]]) * feedbackRotation(0,q[j[2]]) * feedbackTranslation(g.upper_length,0,0) *
        feedbackRotation(2,g.elbow_direction*q[j[3]]) * feedbackTranslation(g.forearm_length,0,0) *
        feedbackRotation(0,q[j[4]]) * feedbackRotation(1,q[j[5]]) * feedbackRotation(2,q[j[6]]);
}
}
