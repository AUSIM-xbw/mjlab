#pragma once
#include "force_control/discrete_trajectory.h"
#include <cstddef>

namespace force_control {
struct SpliceResult {
  bool accepted{false};
  TimeNs boundary_ns{0}, connect_ns{0};
  std::size_t skipped_points{0};
};

// Finite, timestamped batch reference. No limits, ROS, or solver state.
// Explicit zero-velocity terminal hold is part of a finite batch's semantics.
class BatchTrajectory {
 public:
  enum class Interpolation { Cubic, Linear };
  explicit BatchTrajectory(std::size_t capacity = 4096,
                           Interpolation interpolation = Interpolation::Cubic)
      : capacity_(capacity), interpolation_(interpolation) {}
  bool initialize(const std::vector<PositionKnot>& knots, bool terminal_hold = true);
  // Seed a connection from an existing execution state, without inventing IK points.
  bool seed(PositionKnot anchor, double velocity);
  SpliceResult replaceFuture(const std::vector<PositionKnot>& knots, TimeNs threshold,
                            bool terminal_hold = true);
  bool sample(TimeNs time, ReferenceSample& result) const;
  bool freezeThrough(TimeNs time);
  bool advanceTo(TimeNs time);
  bool ready() const { return !segments_.empty(); }
  TimeNs boundary() const { return frozen_end_; }
  TimeNs endTime() const { return terminal_.time_ns; }
  const std::vector<CubicSegment>& segments() const { return segments_; }
 private:
  bool valid(const std::vector<PositionKnot>& knots) const;
  static CubicSegment hermite(PositionKnot a, PositionKnot b, double va, double vb);
  CubicSegment segment(PositionKnot a, PositionKnot b, double va, double vb) const;
  bool append(std::vector<CubicSegment>& segments,
                     const std::vector<PositionKnot>& knots, std::size_t first,
                     PositionKnot anchor, double anchor_v, bool terminal_hold) const;
  std::size_t capacity_;
  Interpolation interpolation_;
  std::vector<CubicSegment> segments_;
  PositionKnot terminal_;
  TimeNs frozen_end_{0}, cursor_{0};
  double terminal_velocity_{0};
  bool terminal_hold_{true};
};
}  // namespace force_control
