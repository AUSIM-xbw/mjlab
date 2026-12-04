#ifndef CONTROLLER_DDI_MONITORS_H_
#define CONTROLLER_DDI_MONITORS_H_

#include <chrono>
#include <cstdint>
#include <limits>
#include <stdexcept>

// DDI monitors live here; each monitor owns its detection and rate-limit state.
// Header timestamp age is measured in ROS time; reporting is rate-limited using
// a steady clock so wall/ROS clock adjustments do not cause alert storms.
class DdrTrajectoryAgeMonitor {
public:
    using SteadyClock = std::chrono::steady_clock;

    struct Observation {
        enum class StampStatus { Valid, Missing, Future };
        StampStatus status{StampStatus::Missing};
        double age_ms = 0.0;
        bool stale = false;
        bool report = false;
    };

    void configure(std::int64_t threshold_ms, std::chrono::seconds report_interval) {
        if (threshold_ms <= 0 ||
            threshold_ms > std::numeric_limits<std::int64_t>::max() / 1000000LL ||
            report_interval.count() <= 0) {
            throw std::invalid_argument("DDR trajectory age threshold and report interval must be positive");
        }
        threshold_ms_ = threshold_ms;
        report_interval_ = report_interval;
        reported_ = false;
    }

    Observation observe(std::int64_t received_ros_ns, std::int64_t header_ros_ns,
                        SteadyClock::time_point received_steady) {
        if (received_ros_ns <= 0 || header_ros_ns <= 0) {
            return {Observation::StampStatus::Missing};
        }
        if (header_ros_ns > received_ros_ns) {
            return {Observation::StampStatus::Future};
        }

        const auto age_ns = received_ros_ns - header_ros_ns;
        const double age_ms = static_cast<double>(age_ns) / 1000000.0;
        const bool stale = age_ns > threshold_ms_ * 1000000LL;
        const bool report = stale &&
            (!reported_ || received_steady - last_report_ >= report_interval_);
        if (report) {
            last_report_ = received_steady;
            reported_ = true;
        }
        return {Observation::StampStatus::Valid, age_ms, stale, report};
    }

private:
    std::int64_t threshold_ms_ = 300;
    std::chrono::seconds report_interval_{120};
    bool reported_ = false;
    SteadyClock::time_point last_report_{};
};

#endif  // CONTROLLER_DDI_MONITORS_H_
