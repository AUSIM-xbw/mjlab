#pragma once

#include <array>
#include <cstdint>
#include <deque>
#include <vector>

namespace force_control {

using TimeNs = std::int64_t;

struct ReferenceSample {
  double q{0.0};
  double v{0.0};
};

struct PositionKnot {
  TimeNs time_ns{0};
  double q{0.0};
};

struct CubicSegment {
  TimeNs begin_ns{0};
  TimeNs end_ns{0};
  // Polynomial in seconds relative to begin_ns, not absolute wall-clock time.
  std::array<double, 4> c{};
  ReferenceSample sample(TimeNs time_ns) const;
};

// One joint, no ROS and no motion limits. Legacy: four active knots + pending
// queue. Timestamped: bounded real-node lookahead (capacity + 4), arbitrary
// intervals. Past segments are discarded as playback advances.
class DiscreteTrajectory {
 public:
  explicit DiscreteTrajectory(TimeNs input_period_ns,
                              std::size_t pending_capacity = 16,
                              bool timestamped = false);
  void reset();
  // Legacy: strict uniform clock. Timestamped: strictly increasing real knots,
  // arbitrary intervals >= 1 us, bounded active lookahead, no synthetic knots.
  bool push(PositionKnot knot);
  // Preserve every segment intersecting an already committed control interval.
  bool freezeThrough(TimeNs time_ns);
  // Monotonic playback time; arrival never advances the playback cursor.
  bool advanceTo(TimeNs time_ns);
  bool sample(TimeNs time_ns, ReferenceSample& output) const;
  bool ready() const noexcept { return initialized_; }
  TimeNs beginTime() const;
  TimeNs endTime() const;
  TimeNs inputPeriod() const noexcept { return dt1_ns_; }
  std::vector<PositionKnot> knots() const;
  const std::vector<CubicSegment>& segments() const noexcept { return segments_; }
  std::size_t pendingCount() const noexcept { return pending_.size(); }

 private:
  static CubicSegment hermite(PositionKnot a, PositionKnot b,
                              double va, double vb);
  void initialize();
  void refillAndRebuild();
  TimeNs dt1_ns_;
  std::size_t pending_capacity_;
  std::deque<PositionKnot> knots_;
  std::deque<PositionKnot> pending_;
  std::vector<CubicSegment> segments_;
  TimeNs last_input_ns_{0};
  TimeNs cursor_ns_{0};
  bool has_input_{false};
  bool initialized_{false};
  bool timestamped_{false};
  TimeNs frozen_through_ns_{0};
};

}  // namespace force_control
