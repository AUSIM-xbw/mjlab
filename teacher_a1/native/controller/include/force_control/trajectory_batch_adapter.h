#pragma once
#include "force_control/trajectory_frames.hpp"
#include "force_control/batch_trajectory.h"
#include <string>

namespace force_control {
struct TimedTrajectoryBatch {
  TimeNs stamp_ns{0};
  std::vector<std::string> names;
  std::vector<std::string> uncontrolled_names;
  // Explicit velocity-only calibration columns; never feed these into MPC.
  std::vector<std::string> calibration_names;
  std::vector<std::vector<double>> calibration_velocities;
  std::vector<TimeNs> times;  // absolute time_from_start; never add header/receipt time
  std::vector<std::vector<double>> positions;
};
// By default NaN position columns mean uncontrolled. Shared execution opts in
// to NaN position + finite velocity as calibration for the canonical 14 arm
// joints only. Other NaN joints remain uncontrolled. A column must keep one mode
// throughout a batch; mixing calibration with position/disabled knots is rejected.
// Inf on a supported column remains an error. An optional whitelist also ignores
// unknown columns. Original names, dimensions and timestamps are still validated.
bool decodeTrajectoryBatch(const transport::JointTrajectory& message,
                           std::size_t max_points, TimedTrajectoryBatch& out,
                           std::string& error,
                           const std::vector<std::string>* supported_joints = nullptr,
                           bool allow_calibration = false);
}  // namespace force_control
