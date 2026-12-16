#pragma once
#include <cmath>
namespace force_control {
struct JointTrackingGains {
  double kp{0.0};  // acceleration-space gain, s^-2
  double kd{0.0};  // acceleration-space gain, s^-1
  double max_command_acceleration{20.0};
  double ki{0.0};  // iq is a sum of position errors per control tick.
  double iq_min{-1.0};
  double iq_max{1.0};

  bool validIntegralParameters() const noexcept {
    return std::isfinite(ki) && ki >= 0.0 && std::isfinite(iq_min) &&
           std::isfinite(iq_max) && iq_min <= iq_max;
  }
};
}  // namespace force_control
