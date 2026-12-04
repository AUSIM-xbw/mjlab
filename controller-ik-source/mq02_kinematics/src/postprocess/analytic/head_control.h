#ifndef HEAD_CONTROL_H
#define HEAD_CONTROL_H

#include "common/config/general_config.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <limits>

// Only original operator targets belong here; held-arm FK is never an interest
// point. received_at is the steady-clock arrival time of this exact snapshot.
struct HeadFollowTarget
{
    std::array<double, 2> y = {0.0, 0.0};
    std::array<bool, 2> valid = {false, false};
    std::chrono::steady_clock::time_point received_at;
    bool resync_required = false;
};

// Copyable publication state: compute on a copy, then commit that copy only
// after publishing. No feedback or wall-clock reads occur inside this class.
class HeadController
{
public:
    // Configuring starts at the legal base positions and discards prior sources.
    // Invalid programmatic configurations throw without altering this object.
    void configure(bool compensate, bool follow,
                   const HeadControlConfig& control,
                   const HeadFollowHandConfig& following,
                   double resync_timeout_sec)
    {
        validateHeadControlConfig(control);
        validateHeadFollowHandConfig(following);
        // Validate nominal positions before committing configuration; silently
        // clipping them would hide a tuning error even with following disabled.
        for (double yaw : {following.negative_y_yaw_position,
                           following.positive_y_yaw_position}) {
            if (yaw < control.joint_lower_bound[1] ||
                yaw > control.joint_upper_bound[1]) {
                throw std::invalid_argument(
                    "head_follow_hand yaw positions must be within "
                    "head_control yaw limits");
            }
        }
        if (!std::isfinite(resync_timeout_sec) || resync_timeout_sec <= 0.0) {
            throw std::invalid_argument("head target timeout must be finite and positive");
        }
        *this = HeadController();
        compensate_ = compensate;
        follow_ = follow;
        control_ = control;
        following_ = following;
        resync_timeout_sec_ = resync_timeout_sec;
        positions_ = {control.pitch_base_position, control.yaw_base_position};
    }

    bool followsHand() const { return follow_; }
    bool enabled() const { return compensate_ || follow_; }

    // Reset/seed waiting discards targets without moving the head. Keep the
    // published position and accepted zone, but discard pending confirmations
    // and elapsed slew budget, including an inactive model source. A real reset
    // publication separately clears the accepted zone to center.
    void resetTracking()
    {
        clearSelection();
        have_received_ = false;
        have_published_ = false;
    }

    // waist contains final published pitch/yaw joint values, after all output
    // signs. A null target denotes initialization/reset: clear selection and
    // update the base/compensation history without normal follow rate limiting.
    // In follow mode unknown waist axes and invalid hands preserve last commands.
    std::array<double, 2> positions(
        const std::array<double, 2>& waist, const HeadFollowTarget* target,
        std::chrono::steady_clock::time_point published_at)
    {
        if (!follow_) {
            positions_ = compensate_ ? compensated(waist) : std::array<double, 2>{0.0, 0.0};
            return positions_;
        }
        if (target == nullptr) {
            resetTracking();
            zone_ = 0;
            const auto next = compensated(waist);
            for (std::size_t axis = 0; axis < 2; ++axis) {
                if (std::isfinite(next[axis])) positions_[axis] = next[axis];
            }
            return positions_;
        }

        // Duplicate/reordered arrivals cannot confirm a challenger or grant
        // additional motion. The last accepted arrival remains the time anchor.
        if (have_received_ && target->received_at <= last_received_) {
            challenger_ = -1;
            zone_pending_ = false;
            last_published_ = published_at;
            have_published_ = true;
            return positions_;
        }
        const bool interrupted = target->resync_required ||
            (have_received_ && seconds(target->received_at - last_received_) >
                                   resync_timeout_sec_);
        if (interrupted) {
            clearSelection();
            have_published_ = false;
        }
        last_received_ = target->received_at;
        have_received_ = true;
        std::array<bool, 2> valid = target->valid;
        for (std::size_t side = 0; side < 2; ++side) {
            valid[side] = valid[side] && std::isfinite(target->y[side]);
        }
        if (!valid[0] && !valid[1]) {
            clearSelection();
            // Hold consumes elapsed time; returning hands cannot accumulate a
            // large slew allowance while both hands are inactive.
            last_published_ = published_at;
            have_published_ = true;
            return positions_;
        }

        const int previous_hand = dominant_;
        selectHand(*target, valid);
        // A new hand must establish its own region dwell. Keep the accepted
        // region so a handover cannot bypass region confirmation or create a
        // transient return to center.
        if (previous_hand != dominant_) zone_pending_ = false;
        selectZone(target->y[dominant_], target->received_at);
        auto next = compensated(waist, false);
        if (std::isfinite(next[1])) {
            next[1] = clamp(next[1] + zoneYawOffset(), 1);
            const double dt = have_published_
                ? std::max(0.0, seconds(published_at - last_published_)) : 0.0;
            const double step = following_.yaw_max_velocity * dt;
            positions_[1] += std::clamp(next[1] - positions_[1], -step, step);
        }
        if (std::isfinite(next[0])) positions_[0] = clamp(next[0], 0);
        last_published_ = published_at;
        have_published_ = true;
        return positions_;
    }

private:
    using TimePoint = std::chrono::steady_clock::time_point;

    static double seconds(std::chrono::steady_clock::duration elapsed)
    {
        return std::chrono::duration<double>(elapsed).count();
    }

    double clamp(double position, std::size_t axis) const
    {
        return std::clamp(position,
                          static_cast<double>(control_.joint_lower_bound[axis]),
                          static_cast<double>(control_.joint_upper_bound[axis]));
    }

    // Each axis is independent: an unknown waist value must not invent a zero
    // compensation, nor prevent a finite orthogonal axis from updating.
    std::array<double, 2> compensated(const std::array<double, 2>& waist,
                                     bool apply_bounds = true) const
    {
        std::array<double, 2> result = {control_.pitch_base_position,
                                       control_.yaw_base_position};
        for (std::size_t axis = 0; axis < 2; ++axis) {
            if (compensate_) result[axis] -= waist[axis];
            if (!std::isfinite(result[axis])) {
                result[axis] = std::numeric_limits<double>::quiet_NaN();
            } else if (apply_bounds) {
                result[axis] = clamp(result[axis], axis);
            }
        }
        return result;
    }

    void clearSelection()
    {
        dominant_ = -1;
        challenger_ = -1;
        zone_pending_ = false;
    }

    // Amplitude hysteresis starts a steady-time confirmation, which must remain
    // continuously true on new frames. Losing the selected hand switches at once.
    void selectHand(const HeadFollowTarget& target,
                    const std::array<bool, 2>& valid)
    {
        if (dominant_ < 0 || !valid[dominant_]) {
            dominant_ = valid[0] && (!valid[1] ||
                std::abs(target.y[0]) >= std::abs(target.y[1])) ? 0 : 1;
            challenger_ = -1;
            return;
        }
        const int other = 1 - dominant_;
        if (!valid[other] || std::abs(target.y[other]) <=
                std::abs(target.y[dominant_]) + following_.switch_y_hysteresis) {
            challenger_ = -1;
            return;
        }
        if (challenger_ != other) {
            challenger_ = other;
            challenger_since_ = target.received_at;
        } else if (seconds(target.received_at - challenger_since_) >=
                   following_.switch_confirm_sec) {
            dominant_ = other;
            challenger_ = -1;
        }
    }

    // The two body-frame center boundaries delimit negative, center and positive
    // regions. Cross each boundary by the margin before requesting a change;
    // a large movement may request the opposite region without stopping at zero.
    void selectZone(double y, TimePoint received_at)
    {
        const auto& center = following_.center_y_range;
        int candidate = zone_;
        while (candidate < 1 &&
               y > center[candidate + 1] + following_.zone_y_hysteresis) {
            ++candidate;
        }
        while (candidate > -1 &&
               y < center[candidate] - following_.zone_y_hysteresis) {
            --candidate;
        }
        if (candidate == zone_) {
            zone_pending_ = false;
        } else if (!zone_pending_ || pending_zone_ != candidate) {
            pending_zone_ = candidate;
            zone_since_ = received_at;
            zone_pending_ = true;
        } else if (seconds(received_at - zone_since_) >= following_.zone_confirm_sec) {
            zone_ = candidate;
            zone_pending_ = false;
        }
    }

    // YAML supplies absolute nominal yaw positions. Subtract the shared base
    // here because positions() adds it with the same-frame waist compensation;
    // joint limits only constrain the result and never determine region targets.
    double zoneYawOffset() const
    {
        if (zone_ == 0) return 0.0;
        const double yaw = zone_ < 0 ? following_.negative_y_yaw_position
                                    : following_.positive_y_yaw_position;
        return yaw - control_.yaw_base_position;
    }

    HeadControlConfig control_;
    HeadFollowHandConfig following_;
    bool compensate_ = false;
    bool follow_ = false;
    double resync_timeout_sec_ = 0.3;
    std::array<double, 2> positions_ = {0.0, 0.0};
    int dominant_ = -1;
    int challenger_ = -1;
    // Regions -1/0/1 mean negative Y, center, positive Y.
    // This is a confirmed target region, independent of the slew-limited angle.
    int zone_ = 0;
    int pending_zone_ = 0;
    bool zone_pending_ = false;
    bool have_received_ = false;
    bool have_published_ = false;
    TimePoint challenger_since_;
    TimePoint zone_since_;
    TimePoint last_received_;
    TimePoint last_published_;
};

#endif
