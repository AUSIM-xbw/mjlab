// Exercise scheduling jitter below the fixed-cadence Python replay interface.
#include "force_control/shared_trajectory.hpp"

#include <stdexcept>
#include <vector>

int main() {
  namespace fc = force_control;
  using Shared = fc::SharedTrajectory;
  fc::TrajectoryConfig config;
  config.control_period_sec = 0.005;
  config.sample_time_mode = "timestamp_buffered";
  fc::GroupConfig arm;
  arm.joints = {"arm"};
  fc::JointMpcConfig axis;
  axis.limits = {6, 60};
  arm.joint_configs = {axis};
  config.active_groups = {arm};
  Shared plan(config, 0.080);
  constexpr fc::TimeNs now = 1'000'000'000, dt = 5'000'000;
  plan.setSource(Shared::Source::Ik, now, now);
  fc::transport::JointState feedback;
  feedback.name = {"arm"};
  feedback.position = {0};
  feedback.velocity = {0};
  plan.observe(feedback, now);
  const auto first = plan.process(now, now);
  const auto start = plan.accelerationSamples().at(0).start.time_ns;
  const std::vector<Shared::ExecutedAcceleration> receipt{
      {"arm", {start + dt, 0.5 * 0.005 * 0.005, 0.005}, 1.0}};
  plan.commitExecutedAcceleration(first.reference.sequence, receipt, true);

  // The scheduler ran again but the reference clock did not advance.
  plan.observe(feedback, now + dt);
  const auto second = plan.process(now, now + dt);
  const auto step = plan.accelerationSamples().at(0);
  if (step.status != Shared::AccelerationStatus::Reused || step.integration_period_ns != 0)
    throw std::runtime_error("Expected reuse of the already-issued endpoint");
  auto forged = receipt;
  forged.front().acceleration = 2;
  try {
    plan.commitExecutedAcceleration(second.reference.sequence, forged, true);
    return 1;
  } catch (const std::invalid_argument&) {
    // A zero-duration replay must preserve the actual previous acceleration.
  }
  plan.commitExecutedAcceleration(second.reference.sequence, receipt, true);
}
