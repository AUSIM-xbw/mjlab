#pragma once

#include <Eigen/Core>
#include <cmath>

namespace ik::express_core {

// A vertical plane through this candidate body's shoulder. Its normal uses
// physical body yaw only, not the yaw attraction target or a rolled waist axis.
// The 1 um allowance handles float FK roundoff at the closed half-space boundary.
struct ElbowOutwardDomain {
    Eigen::Vector3f shoulder = Eigen::Vector3f::Zero();
    Eigen::Vector3f outward = Eigen::Vector3f::Zero();
    float center = 0.f;
    float half_range = 0.f;
    bool full_range = false;

    static ElbowOutwardDomain make(const Eigen::Vector3f& shoulder, float bodyYaw,
                                  bool left, float center, float halfRange, bool fullRange) {
        const float sign = left ? 1.f : -1.f;
        return {shoulder, sign * Eigen::Vector3f(-std::sin(bodyYaw), std::cos(bodyYaw), 0.f),
                center, halfRange, fullRange};
    }

    bool containsTheta(float theta) const {
        constexpr float twoPi = 6.28318530717958647692f;
        return std::isfinite(theta) && std::isfinite(center) &&
            (full_range || (std::isfinite(half_range) && half_range >= 0.f &&
             std::fabs(std::remainder(theta - center, twoPi)) <= half_range + 1e-6f));
    }

    bool containsElbow(const Eigen::Vector3f& elbow) const {
        return elbow.allFinite() && shoulder.allFinite() && outward.allFinite() &&
            outward.squaredNorm() > .5f && outward.dot(elbow - shoulder) >= -1e-6f;
    }
};

}  // namespace ik::express_core
