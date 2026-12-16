#pragma once

#include "acceleration_executor.h"
#include "distillation_config.hpp"

namespace mz2603_offline {

static_assert(kMpcJoints == MZ2603_EXECUTOR_AXES);

inline void finishAccelerationCommand(fc::TargetFeedforward& force,
                                      fc::transport::JointState& command,
                                      const double* acceleration, double* effort) {
  const std::vector<double> a(acceleration, acceleration + kMpcJoints);
  if (!force.process({command.name, command.position, command.velocity, command.effort},
                     {{command.name, a}, false, std::nullopt}))
    throw std::runtime_error("Production target feedforward rejected the reference");
  std::copy_n(command.effort.begin(), kMpcJoints, effort);
}

}  // namespace mz2603_offline
