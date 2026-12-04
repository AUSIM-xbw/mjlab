#include "human2robot/analytic_ik_adapter.h"
#include "geometry.h"
#include <limits>
namespace human2robot {
namespace {
float checkedFloat(double v) {
    if (!std::isfinite(v) || std::abs(v) > std::numeric_limits<float>::max())
        throw detail::Error("AnalyticIKInput", "value is not representable as finite float");
    return static_cast<float>(v);
}
Eigen::Matrix4f checkedPose(const Eigen::Matrix4d& t, const std::string& name) {
    detail::validatePose(t, name);
    Eigen::Matrix4f out;
    for (int i=0;i<4;++i) for (int j=0;j<4;++j) out(i,j)=checkedFloat(t(i,j));
    return out;
}
}
AnalyticIKAdapter::AnalyticIKAdapter(Eigen::Matrix4d l, Eigen::Matrix4d r)
    : leftEE_T_analyticEE_(std::move(l)), rightEE_T_analyticEE_(std::move(r)) {
    detail::validatePose(leftEE_T_analyticEE_, "leftEE_T_analyticEE");
    detail::validatePose(rightEE_T_analyticEE_, "rightEE_T_analyticEE");
}
AnalyticIKInput AnalyticIKAdapter::toInput(const RobotConstraints& c) const {
    AnalyticIKInput out;
    out.enabled = c.enabled;
    if (c.enabled.left) {
        detail::validatePose(c.leftEE, "leftEE");
        out.leftAnalyticEE = checkedPose(c.leftEE * leftEE_T_analyticEE_, "leftAnalyticEE");
        out.leftTheta = checkedFloat(c.leftTheta);
    }
    if (c.enabled.right) {
        detail::validatePose(c.rightEE, "rightEE");
        out.rightAnalyticEE = checkedPose(c.rightEE * rightEE_T_analyticEE_, "rightAnalyticEE");
        out.rightTheta = checkedFloat(c.rightTheta);
    }
    out.waistHeight=checkedFloat(c.waistHeight); out.waistPitch=checkedFloat(c.waistPitch); out.waistYaw=checkedFloat(c.waistYaw);
    out.chassisX=checkedFloat(c.chassisX); out.chassisY=checkedFloat(c.chassisY); out.chassisYaw=checkedFloat(c.chassisYaw);
    return out;
}
} // namespace human2robot
