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

inline void integrateAccelerationCommand(
    const std::vector<JointMpc>& axes, fc::TargetFeedforward& force,
    const double* q, const double* dq, const double* a, TimeNs start, TimeNs period,
    Mz2603AccelerationCommand& result) {
  fc::transport::JointState command;
  command.name = whole_body::actuatedBodyJointNames();
  command.position.resize(kMpcJoints);
  command.velocity.resize(kMpcJoints);
  command.effort.resize(kMpcJoints);
  for (const auto& joint : axes) {
    const auto axis = joint.axis;
    const auto step = joint.solver.applyAcceleration({start, q[axis], dq[axis]},
                                                     a[axis], joint.bounds, period);
    if (step.status != fc::AccelerationMpcStatus::kSolved)
      throw std::invalid_argument("Cannot integrate " + command.name[axis] + ": " +
                                  step.diagnostics.failure_reason);
    command.position[axis] = step.next.q;
    command.velocity[axis] = step.next.v;
    result.acceleration[axis] = step.acceleration;
  }
  finishAccelerationCommand(force, command, result.acceleration, result.effort);
  std::copy(command.position.begin(), command.position.end(), result.position);
  std::copy(command.velocity.begin(), command.velocity.end(), result.velocity);
}

}  // namespace mz2603_offline
