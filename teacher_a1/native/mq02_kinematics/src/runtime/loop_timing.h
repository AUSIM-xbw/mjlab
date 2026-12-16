#ifndef ANALYTIC_IK_SERVICE_LOOP_TIMING_H
#define ANALYTIC_IK_SERVICE_LOOP_TIMING_H

#include <chrono>
#include <cmath>
#include <stdexcept>
#include <string>

inline std::chrono::nanoseconds mainLoopPeriodFromRate(
    double rate_hz, const char* config_key = "main_loop_rate_hz")
{
    if (!std::isfinite(rate_hz) || rate_hz <= 0.0) {
        throw std::invalid_argument(std::string(config_key) + " must be finite and positive");
    }
    // Reject unrepresentable periods before integer conversion; rounding up avoids
    // shortening a configured cycle or silently turning it into a busy loop.
    const long double period_ns = std::ceil(1.0e9L / rate_hz);
    if (!std::isfinite(period_ns) || rate_hz > 1.0e9 ||
        period_ns >= static_cast<long double>(std::chrono::nanoseconds::max().count())) {
        throw std::invalid_argument(std::string(config_key) + " period must fit in positive nanoseconds");
    }
    return std::chrono::nanoseconds(static_cast<std::chrono::nanoseconds::rep>(period_ns));
}

inline std::chrono::nanoseconds computeLoopSleepDuration(
    const std::chrono::steady_clock::duration elapsed,
    const std::chrono::nanoseconds target_period)
{
    if (elapsed >= target_period) {
        return std::chrono::nanoseconds(0);
    }

    return std::chrono::duration_cast<std::chrono::nanoseconds>(target_period - elapsed);
}

#endif  // ANALYTIC_IK_SERVICE_LOOP_TIMING_H
