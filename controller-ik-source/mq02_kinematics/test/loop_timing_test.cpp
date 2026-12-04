#include "runtime/loop_timing.h"

#include <chrono>
#include <cstdio>
#include <initializer_list>
#include <limits>

int main()
{
    using namespace std::chrono;
    bool ok = true;
    const auto check = [&](bool condition, const char* message) {
        if (!condition) std::fprintf(stderr, "%s\n", message);
        ok = condition && ok;
    };
    for (double rate : {50.0, 100.0, 125.0}) {
        const auto period = mainLoopPeriodFromRate(rate);
        check(period == nanoseconds(static_cast<long long>(1.0e9 / rate)),
              "Wrong configured period");
        check(computeLoopSleepDuration(period, period) == nanoseconds(0),
              "Exact period must not sleep");
        check(computeLoopSleepDuration(period + milliseconds(5), period) == nanoseconds(0),
              "Overrun must not sleep or catch up");
        check(computeLoopSleepDuration(microseconds(7250), period) == period - microseconds(7250),
              "Sleep must retain sub-millisecond remainder");
    }
    check(mainLoopPeriodFromRate(60.0) == nanoseconds(16666667),
          "Fractional period must round up to nanoseconds");
    for (double rate : {0.0, -50.0, std::numeric_limits<double>::infinity(),
                        std::numeric_limits<double>::quiet_NaN(), 1.0e10, 1.0e-20}) {
        bool rejected = false;
        try {
            mainLoopPeriodFromRate(rate);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        check(rejected, "Invalid or unrepresentable rate must be rejected");
    }
    return ok ? 0 : 1;
}
