#include <chrono>
#include <cstdint>
#include <limits>
#include <stdexcept>

#include <gtest/gtest.h>

#include "controller_ddi_monitors.h"

namespace {
using Monitor = DdrTrajectoryAgeMonitor;
using StampStatus = Monitor::Observation::StampStatus;

TEST(DdrTrajectoryAgeMonitor, OnlyReportsStrictlyAboveThreeHundredMilliseconds) {
    Monitor monitor;
    const auto start = Monitor::SteadyClock::time_point(std::chrono::seconds(100));
    const std::int64_t received = 2'000'000'000LL;

    const auto below = monitor.observe(received, received - 299'000'000LL, start);
    EXPECT_EQ(below.status, StampStatus::Valid);
    EXPECT_FALSE(below.stale);
    EXPECT_FALSE(below.report);

    const auto equal = monitor.observe(received, received - 300'000'000LL, start);
    EXPECT_DOUBLE_EQ(equal.age_ms, 300.0);
    EXPECT_FALSE(equal.stale);
    EXPECT_FALSE(equal.report);

    const auto above = monitor.observe(received, received - 300'000'001LL, start);
    EXPECT_TRUE(above.stale);
    EXPECT_TRUE(above.report);
    EXPECT_GT(above.age_ms, 300.0);
}

TEST(DdrTrajectoryAgeMonitor, RateLimitsUsingSteadyTimeEvenAcrossRecovery) {
    Monitor monitor;
    monitor.configure(300, std::chrono::seconds(120));
    const auto start = Monitor::SteadyClock::time_point(std::chrono::seconds(100));
    const std::int64_t received = 2'000'000'000LL;

    EXPECT_TRUE(monitor.observe(received, received - 301'000'000LL, start).report);
    EXPECT_FALSE(monitor.observe(received, received - 301'000'000LL,
                                start + std::chrono::seconds(119)).report);
    EXPECT_FALSE(monitor.observe(received, received - 10'000'000LL,
                                start + std::chrono::seconds(119)).report);
    EXPECT_FALSE(monitor.observe(received, received - 301'000'000LL,
                                start + std::chrono::seconds(119)).report);
    EXPECT_TRUE(monitor.observe(received, received - 301'000'000LL,
                               start + std::chrono::seconds(120)).report);
}

TEST(DdrTrajectoryAgeMonitor, InvalidOrFutureStampNeverTriggers) {
    Monitor monitor;
    const auto start = Monitor::SteadyClock::time_point(std::chrono::seconds(100));
    const auto missing = monitor.observe(2'000'000'000LL, 0, start);
    EXPECT_EQ(missing.status, StampStatus::Missing);
    EXPECT_FALSE(missing.report);
    const auto unready_clock = monitor.observe(0, 1'000'000'000LL, start);
    EXPECT_EQ(unready_clock.status, StampStatus::Missing);
    const auto future = monitor.observe(2'000'000'000LL, 2'001'000'000LL, start);
    EXPECT_EQ(future.status, StampStatus::Future);
    EXPECT_FALSE(future.report);

    // Invalid samples must not suppress the first real anomaly.
    EXPECT_TRUE(monitor.observe(2'000'000'000LL, 1'699'000'000LL, start).report);
}

TEST(DdrTrajectoryAgeMonitor, ValidatesConfigurationAndResetsLimiter) {
    Monitor monitor;
    EXPECT_THROW(monitor.configure(0, std::chrono::seconds(120)), std::invalid_argument);
    EXPECT_THROW(monitor.configure(300, std::chrono::seconds(0)), std::invalid_argument);
    EXPECT_THROW(monitor.configure(std::numeric_limits<std::int64_t>::max(),
                                   std::chrono::seconds(120)), std::invalid_argument);
    const auto start = Monitor::SteadyClock::time_point(std::chrono::seconds(100));
    EXPECT_TRUE(monitor.observe(2'000'000'000LL, 1'699'000'000LL, start).report);
    monitor.configure(300, std::chrono::seconds(120));
    EXPECT_TRUE(monitor.observe(2'000'000'000LL, 1'699'000'000LL, start).report);
}
}  // namespace
