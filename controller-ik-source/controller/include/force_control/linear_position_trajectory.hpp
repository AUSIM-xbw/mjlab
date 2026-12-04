#pragma once
#include "force_control/batch_trajectory.h"
#include <optional>

namespace force_control {
// Position commands on an absolute timeline. Due-only packets are delivered on
// the next publication, without fabricating future source timestamps.
class LinearPositionTrajectory {
 public:
  explicit LinearPositionTrajectory(std::size_t capacity = 4096)
      : capacity_(capacity), curve_(capacity, BatchTrajectory::Interpolation::Linear) {}
  bool seed(PositionKnot anchor);
  bool replace(const std::vector<PositionKnot>& knots);
  bool sample(TimeNs time, ReferenceSample& out) const;
  bool commit(TimeNs time);
  TimeNs boundary() const { return curve_.boundary(); }
  TimeNs endTime() const { return target_end_; }
 private:
  std::size_t capacity_;
  BatchTrajectory curve_;
  std::optional<double> due_position_;
  TimeNs target_end_{0};
};
}
