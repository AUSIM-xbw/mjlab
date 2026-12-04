#include "common/candidate_evaluator.h"

#include <cmath>

namespace ik {
std::optional<ControlPointError> controlPointError(
    const Eigen::Matrix4f& actual_wrist, const Eigen::Matrix4f& target_wrist,
    const Eigen::Matrix4f& wrist_to_control)
{
    if (!actual_wrist.allFinite() || !target_wrist.allFinite() || !wrist_to_control.allFinite()) {
        return std::nullopt;
    }
    const Eigen::Matrix4f actual = actual_wrist * wrist_to_control;
    const Eigen::Matrix4f target = target_wrist * wrist_to_control;
    ControlPointError error;
    error.position_m = (actual.block<3, 1>(0, 3) - target.block<3, 1>(0, 3)).norm();
    const Eigen::Matrix3f rotation = target.block<3, 3>(0, 0) * actual.block<3, 3>(0, 0).transpose();
    error.orientation_rad = std::abs(Eigen::AngleAxisf(rotation).angle());
    if (!std::isfinite(error.position_m) || !std::isfinite(error.orientation_rad)) return std::nullopt;
    return error;
}
}  // namespace ik
