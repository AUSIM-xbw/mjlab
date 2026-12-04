#include "force_control/discrete_trajectory.h"

#include <cmath>
#include <algorithm>
#include <limits>
#include <stdexcept>

namespace force_control {
namespace {
double seconds(TimeNs duration) { return static_cast<double>(duration) * 1e-9; }
}

ReferenceSample CubicSegment::sample(TimeNs time_ns) const {
  if (time_ns < begin_ns || time_ns > end_ns) {
    throw std::out_of_range("cubic sample outside its time interval");
  }
  const double s = seconds(time_ns - begin_ns);
  return {((c[3] * s + c[2]) * s + c[1]) * s + c[0],
          (3.0 * c[3] * s + 2.0 * c[2]) * s + c[1]};
}

DiscreteTrajectory::DiscreteTrajectory(TimeNs dt1, std::size_t capacity, bool timestamped)
    : dt1_ns_(dt1), pending_capacity_(capacity), timestamped_(timestamped) {
  if (dt1 <= 0 || dt1 > std::numeric_limits<TimeNs>::max() / 4 ||
      capacity == 0) {
    throw std::invalid_argument("invalid trajectory period/queue capacity");
  }
}

void DiscreteTrajectory::reset() {
  knots_.clear();
  pending_.clear();
  segments_.clear();
  has_input_ = initialized_ = false;
  last_input_ns_ = cursor_ns_ = 0;
  frozen_through_ns_ = 0;
}

bool DiscreteTrajectory::push(PositionKnot knot) {
  if (timestamped_) {
    if (knot.time_ns < 0 || !std::isfinite(knot.q) ||
        (has_input_ && (knot.time_ns <= last_input_ns_ || knot.time_ns-last_input_ns_ < 1000)) ||
        knots_.size() >= pending_capacity_ + 4) return false;
    knots_.push_back(knot);
    if (!initialized_ && knots_.size() == 4) initialize();
    else if (initialized_) refillAndRebuild();
    has_input_ = true;
    last_input_ns_ = knot.time_ns;
    return true;
  }
  if (knot.time_ns < 0 || !std::isfinite(knot.q) ||
      (has_input_ && (last_input_ns_ > std::numeric_limits<TimeNs>::max() - dt1_ns_ ||
                     knot.time_ns != last_input_ns_ + dt1_ns_))) {
    return false;
  }
  if (initialized_) {
    if (pending_.size() >= pending_capacity_) return false;
    pending_.push_back(knot);
    refillAndRebuild();
  } else {
    knots_.push_back(knot);
    if (knots_.size() == 4) initialize();
  }
  has_input_ = true;
  last_input_ns_ = knot.time_ns;
  return true;
}

CubicSegment DiscreteTrajectory::hermite(PositionKnot a, PositionKnot b,
                                         double va, double vb) {
  const double h = seconds(b.time_ns - a.time_ns);
  const double dq = b.q - a.q;
  return {a.time_ns, b.time_ns,
          {a.q, va, 3.0 * dq / (h * h) - (2.0 * va + vb) / h,
           -2.0 * dq / (h * h * h) + (va + vb) / (h * h)}};
}

void DiscreteTrajectory::initialize() {
  const double h = seconds(knots_[1].time_ns - knots_[0].time_ns);
  const double v0 = (knots_[1].q - knots_[0].q) / h;
  const double v1 = (knots_[2].q - knots_[0].q) /
                    seconds(knots_[2].time_ns - knots_[0].time_ns);
  segments_.push_back(hermite(knots_[0], knots_[1], v0, v1));
  initialized_ = true;
  cursor_ns_ = knots_.front().time_ns;
  refillAndRebuild();
}

void DiscreteTrajectory::refillAndRebuild() {
  while (knots_.size() < 4 && !pending_.empty()) {
    knots_.push_back(pending_.front());
    pending_.pop_front();
  }
  if (!initialized_ || segments_.empty()) return;
  // Never reconstruct the first segment: preserve its coefficients bit-for-bit.
  std::size_t keep = 1;
  if (timestamped_) {
    while (keep < segments_.size() && segments_[keep].begin_ns < frozen_through_ns_) ++keep;
  }
  segments_.resize(keep);
  double left_velocity = segments_.back().sample(segments_.back().end_ns).v;
  for (std::size_t i = keep; i + 1 < knots_.size(); ++i) {
    const double right_velocity = i + 2 < knots_.size()
        ? (knots_[i + 2].q - knots_[i].q) / seconds(knots_[i + 2].time_ns - knots_[i].time_ns)
        : (knots_[i + 1].q - knots_[i].q) / seconds(knots_[i + 1].time_ns - knots_[i].time_ns);
    segments_.push_back(
        hermite(knots_[i], knots_[i + 1], left_velocity, right_velocity));
    left_velocity = right_velocity;
  }
}

bool DiscreteTrajectory::freezeThrough(TimeNs time_ns) {
  if (!initialized_ || time_ns < cursor_ns_ || time_ns > endTime()) return false;
  frozen_through_ns_ = std::max(frozen_through_ns_, time_ns);
  return true;
}

bool DiscreteTrajectory::advanceTo(TimeNs time_ns) {
  if (!initialized_ || time_ns < cursor_ns_) return false;
  // Promote the OLD next segment before incorporating newly arrived lookahead.
  // This also handles a dt2 tick crossing several dt1 boundaries.
  do {
    // Cross ALL already-known boundaries before rebuilding. Otherwise dt2>dt1
    // could rebuild a segment that already contains the new playback cursor.
    while (segments_.size() > 1 && time_ns >= segments_.front().end_ns) {
      segments_.erase(segments_.begin());
      knots_.pop_front();
    }
    refillAndRebuild();
  } while (segments_.size() > 1 && time_ns >= segments_.front().end_ns);
  cursor_ns_ = time_ns;
  return time_ns <= endTime();
}

bool DiscreteTrajectory::sample(TimeNs time_ns, ReferenceSample& output) const {
  if (!initialized_) return false;
  for (const auto& segment : segments_) {
    if (time_ns >= segment.begin_ns && time_ns <= segment.end_ns) {
      output = segment.sample(time_ns);
      return std::isfinite(output.q) && std::isfinite(output.v);
    }
  }
  return false;  // Explicitly no extrapolation or synthetic hold-tail samples.
}

TimeNs DiscreteTrajectory::beginTime() const {
  if (!initialized_) throw std::logic_error("trajectory not ready");
  return segments_.front().begin_ns;
}

TimeNs DiscreteTrajectory::endTime() const {
  if (!initialized_) throw std::logic_error("trajectory not ready");
  return segments_.back().end_ns;
}

std::vector<PositionKnot> DiscreteTrajectory::knots() const {
  return {knots_.begin(), knots_.end()};
}
}  // namespace force_control
