#include "solver/analytic_ik/express/core/kinematic.h"

#include <cmath>

using ik::express_core::WholeBodyKinematic;

extern "C" {

void* mz2603_measured_arm_angles_create(const char* yaml_path) {
  try {
    return new WholeBodyKinematic(YAML::LoadFile(yaml_path));
  } catch (...) {
    return nullptr;
  }
}

void mz2603_measured_arm_angles_destroy(void* handle) {
  delete static_cast<WholeBodyKinematic*>(handle);
}

int mz2603_measured_arm_angles_seed(const void* handle, const float* q16,
                                    float* sincos) {
  const auto& model = *static_cast<const WholeBodyKinematic*>(handle);
  for (int side = 0; side < 2; ++side) {
    const auto& arm = side ? model.pRightArmKine : model.pLeftArmKine;
    const Eigen::VectorXf q = Eigen::Map<const Eigen::Vector<float, 7>>(
        q16 + 2 + 7 * side);
    Eigen::Matrix4f local;
    float theta;
    // Same forward-geometry calculation as ExpressAnalyticSolver::seed.
    if (!q.allFinite() || !arm->forwardTargetPose(q, local) ||
        !arm->estimateThetaFromJoint(local, q, theta) ||
        !std::isfinite(theta)) {
      return -1;
    }
    sincos[2 * side] = std::sin(theta);
    sincos[2 * side + 1] = std::cos(theta);
  }
  return 0;
}

}
