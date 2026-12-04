#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace force_control {
// One immutable command frame with execution interval [begin_ns,end_ns). Position/velocity
// are the desired ENDPOINT for MPC. Velocity-only arm calibration instead uses
// measured position and scheduled velocity at the tick, with zero reference
// acceleration. Acceleration is held over that interval. Times are
// local steady time, not ROS/source-IK time. All arrays use name order. A
// position-only producer may omit velocity or acceleration. The waist
// dynamics inputs use zero for absent derivatives, including NaN slots.
struct ForceControlFrame {
  std::uint64_t epoch{0}, sequence{0};
  std::int64_t begin_ns{0}, end_ns{0};
  std::vector<std::string> name;
  std::vector<double> position, velocity, acceleration;
  // Batch-only: absent names are intentionally uncontrolled, not lost samples.
  bool partial_targets{false};
  bool hasConsistentSizes() const noexcept {
    return !name.empty() && name.size() == position.size() &&
           (velocity.empty() || name.size() == velocity.size()) &&
           (acceleration.empty() || name.size() == acceleration.size());
  }
};
}  // namespace force_control
