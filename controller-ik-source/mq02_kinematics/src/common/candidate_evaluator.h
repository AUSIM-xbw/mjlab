#ifndef IK_CANDIDATE_EVALUATOR_H
#define IK_CANDIDATE_EVALUATOR_H

#include <Eigen/Geometry>
#include <optional>

namespace ik {
struct ControlPointError {
    float position_m = 0.0f;
    float orientation_rad = 0.0f;
};

// Both poses use the same analytic wrist frame. Apply the same inverse TCP
// calibration to both; unavailable data must never look like a zero residual.
std::optional<ControlPointError> controlPointError(
    const Eigen::Matrix4f& actual_wrist, const Eigen::Matrix4f& target_wrist,
    const Eigen::Matrix4f& wrist_to_control);
}  // namespace ik
#endif
