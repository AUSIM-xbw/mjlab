#pragma once

#include <Eigen/Core>
#include <cmath>

namespace ik::express_core {

// Union of the outward half-spaces defined by candidate body heading and by
// the shoulder-to-wrist line. Recompute the latter from paired elbow/wrist
// geometry after clipping or target repair, never from an old requested wrist.
// The 1 um allowance handles float FK roundoff at the closed half-space boundary.
struct ElbowOutwardDomain {
    Eigen::Vector3f shoulder = Eigen::Vector3f::Zero();
    Eigen::Vector3f heading_outward = Eigen::Vector3f::Zero();
    float side_sign = 0.f;
    float center = 0.f;
    float half_range = 0.f;
    bool full_range = false;

    static ElbowOutwardDomain make(const Eigen::Vector3f& shoulder, float bodyYaw, bool left,
                                  float center, float halfRange, bool fullRange) {
        const float sign = left ? 1.f : -1.f;
        return {shoulder, sign * Eigen::Vector3f(-std::sin(bodyYaw), std::cos(bodyYaw), 0.f),
                sign, center, halfRange, fullRange};
    }

    bool containsTheta(float theta) const {
        constexpr float twoPi = 6.28318530717958647692f;
        return std::isfinite(theta) && std::isfinite(center) &&
            (full_range || (std::isfinite(half_range) && half_range >= 0.f &&
             std::fabs(std::remainder(theta - center, twoPi)) <= half_range + 1e-6f));
    }

    bool containsElbow(const Eigen::Vector3f& elbow, const Eigen::Vector3f& wrist) const {
        if (!elbow.allFinite() || !wrist.allFinite() || !shoulder.allFinite() ||
            !heading_outward.allFinite() || heading_outward.squaredNorm() <= .5f ||
            (side_sign != 1.f && side_sign != -1.f)) return false;
        const Eigen::Vector3f fromShoulder = elbow - shoulder;
        const float headingDistance = heading_outward.dot(fromShoulder);
        const bool headingAllowed = std::isfinite(headingDistance) && headingDistance >= -1e-6f;
        const Eigen::Vector3f line = wrist - shoulder;
        const float horizontalLength = line.head<2>().norm();
        // A vertical/coincident shoulder-wrist line cannot define a unique
        // plane. It contributes no allowed region; the independent heading
        // half-space still participates in the union.
        if (!std::isfinite(horizontalLength)) return false;
        if (horizontalLength <= 1e-6f) return headingAllowed;
        const Eigen::Vector3f outward = side_sign *
            Eigen::Vector3f(-line.y(), line.x(), 0.f) / horizontalLength;
        const float distance = outward.dot(fromShoulder);
        return headingAllowed || (std::isfinite(distance) && distance >= -1e-6f);
    }
};

}  // namespace ik::express_core
