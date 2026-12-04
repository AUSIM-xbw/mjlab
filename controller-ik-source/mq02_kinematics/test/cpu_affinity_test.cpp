#include "runtime/cpu_affinity.h"

#include <cstdio>
#include <future>
#include <thread>

namespace {

// Capture the calling thread's actual mask; failed reads remain distinguishable
// from an empty mask, which cannot represent a runnable thread.
struct AffinitySnapshot {
    cpu_set_t mask;
    bool valid = false;
};

// Return the current mask and a separate success flag without changing affinity.
AffinitySnapshot readCurrentAffinity()
{
    AffinitySnapshot result{};
    CPU_ZERO(&result.mask);
    result.valid = pthread_getaffinity_np(
                       pthread_self(), sizeof(result.mask), &result.mask) == 0;
    return result;
}

// Compare complete masks so an unintended extra or missing CPU fails the test.
bool sameAffinity(const AffinitySnapshot& lhs, const AffinitySnapshot& rhs)
{
    return lhs.valid && rhs.valid && CPU_EQUAL(&lhs.mask, &rhs.mask);
}

// Check the WBC contract independently of the helper's reported success.
bool excludesAnalyticCpus(const AffinitySnapshot& snapshot)
{
    if (!snapshot.valid || CPU_COUNT(&snapshot.mask) == 0) {
        return false;
    }
    for (int cpu = 4; cpu <= 7; ++cpu) {
        if (CPU_ISSET(cpu, &snapshot.mask)) {
            return false;
        }
    }
    return true;
}

// Keep the test process's original affinity even on an early failure. This
// guard belongs to the main thread and never changes another thread's mask.
struct AffinityRestorer {
    cpu_set_t original;
    ~AffinityRestorer()
    {
        if (pthread_setaffinity_np(pthread_self(), sizeof(original), &original) !=
            0) {
            std::fputs("Failed to restore test thread affinity\n", stderr);
        }
    }
};

bool check(bool condition, const char* message)
{
    std::printf("%s: %s\n", condition ? "PASS" : "FAIL", message);
    return condition;
}

}  // namespace

// Exercise the production pthread helpers without ROS: analytic inheritance,
// WBC construction-time inheritance, main-thread restoration, and the WBC
// worker's explicit mask change. Promises establish ordering without sleeps.
// Hosts lacking the complete analytic pool or a separate WBC CPU skip with 77.
int main()
{
    const auto original = readCurrentAffinity();
    if (!original.valid) {
        std::fputs("Cannot query initial thread affinity\n", stderr);
        return 1;
    }
    bool has_other_cpu = false;
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
        const bool analytic = cpu >= analytic_ik_service::ANALYTIC_CPU_FIRST &&
                              cpu <= analytic_ik_service::ANALYTIC_CPU_LAST;
        if (analytic && !CPU_ISSET(cpu, &original.mask)) {
            std::puts("SKIP: initial affinity does not allow all CPUs 4-7");
            return 77;
        }
        has_other_cpu |= !analytic && CPU_ISSET(cpu, &original.mask);
    }
    if (!has_other_cpu) {
        std::puts("SKIP: no separate CPU available for WBC");
        return 77;
    }
    const AffinityRestorer restorer{original.mask};
    if (!check(analytic_ik_service::pinCurrentThreadToAnalyticCpus(),
               "analytic helper applies and verifies CPUs 4-7")) {
        return 1;
    }
    const auto analytic = readCurrentAffinity();
    cpu_set_t expected;
    CPU_ZERO(&expected);
    for (int cpu = 4; cpu <= 7; ++cpu) {
        CPU_SET(cpu, &expected);
    }
    bool passed = check(analytic.valid && CPU_EQUAL(&analytic.mask, &expected),
                        "analytic mask is exactly 4-7");

    AffinitySnapshot inherited{};
    std::thread analytic_child([&inherited]() {
        inherited = readCurrentAffinity();
    });
    analytic_child.join();
    passed &= check(sameAffinity(analytic, inherited),
                    "analytic child inherits the complete pool");

    if (!check(analytic_ik_service::allowCurrentThreadOnOtherCpus(),
               "WBC construction mask excludes analytic CPUs")) {
        return 1;
    }
    const auto construction_mask = readCurrentAffinity();
    passed &= check(excludesAnalyticCpus(construction_mask),
                    "WBC actual mask is nonempty and excludes CPUs 4-7");
    std::promise<AffinitySnapshot> construction_ready;
    auto construction_ready_future = construction_ready.get_future();
    std::promise<void> main_restored;
    auto main_restored_future = main_restored.get_future();
    AffinitySnapshot existing_worker_after_restore{};
    std::thread construction_worker([&]() {
        construction_ready.set_value(readCurrentAffinity());
        main_restored_future.wait();
        existing_worker_after_restore = readCurrentAffinity();
    });
    const auto construction_child = construction_ready_future.get();
    const bool restored = analytic_ik_service::pinCurrentThreadToAnalyticCpus();
    main_restored.set_value();
    construction_worker.join();
    passed &= check(sameAffinity(construction_mask, construction_child),
                    "WBC constructor child inherits the other-CPU mask");
    passed &= check(restored && sameAffinity(analytic, readCurrentAffinity()),
                    "main thread restores the analytic CPU pool");
    passed &= check(sameAffinity(construction_child,
                                 existing_worker_after_restore),
                    "main restoration leaves existing WBC child unchanged");

    AffinitySnapshot worker_inherited{};
    AffinitySnapshot worker_widened{};
    bool worker_changed = false;
    std::thread wbc_worker([&]() {
        worker_inherited = readCurrentAffinity();
        worker_changed = analytic_ik_service::allowCurrentThreadOnOtherCpus();
        worker_widened = readCurrentAffinity();
    });
    wbc_worker.join();
    passed &= check(sameAffinity(analytic, worker_inherited),
                    "WBC worker initially inherits the analytic pool");
    passed &= check(worker_changed &&
                        sameAffinity(construction_mask, worker_widened),
                    "WBC worker explicitly switches to other CPUs");
    passed &= check(sameAffinity(analytic, readCurrentAffinity()),
                    "WBC worker changes leave the main thread unchanged");
    return passed ? 0 : 1;
}
