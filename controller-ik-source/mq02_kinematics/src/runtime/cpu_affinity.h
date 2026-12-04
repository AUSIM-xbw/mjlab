#pragma once

#include <pthread.h>
#include <sched.h>

namespace analytic_ik_service {

inline constexpr int ANALYTIC_CPU_FIRST = 4;
inline constexpr int ANALYTIC_CPU_LAST = 7;
inline constexpr int COMMUNICATION_CPU_FIRST = 0;
inline constexpr int COMMUNICATION_CPU_LAST = 3;

// Restrict only the calling thread to the analytic CPU pool. Children inherit
// this mask; existing threads are unaffected. False means the requested mask
// could not be applied or verified exactly. A failed readback may follow a
// successful change, so failure does not imply rollback to the previous mask.
inline bool pinCurrentThreadToCpuRange(int first, int last)
{
    cpu_set_t requested;
    CPU_ZERO(&requested);
    for (int cpu = first; cpu <= last; ++cpu) {
        CPU_SET(cpu, &requested);
    }
    if (pthread_setaffinity_np(pthread_self(), sizeof(requested), &requested) !=
        0) {
        return false;
    }
    cpu_set_t actual;
    CPU_ZERO(&actual);
    return pthread_getaffinity_np(pthread_self(), sizeof(actual), &actual) == 0 &&
           CPU_EQUAL(&requested, &actual);
}

inline bool pinCurrentThreadToAnalyticCpus()
{
    return pinCurrentThreadToCpuRange(ANALYTIC_CPU_FIRST, ANALYTIC_CPU_LAST);
}

// Allow the calling WBC thread and future children on every available CPU
// outside the analytic pool. The kernel removes offline/cgroup-disallowed CPUs,
// so verification requires a nonempty mask with no analytic CPUs, not equality
// with the request. False reports a set/readback failure without rollback.
inline bool allowCurrentThreadOnOtherCpus()
{
    cpu_set_t requested;
    CPU_ZERO(&requested);
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
        if (cpu < ANALYTIC_CPU_FIRST || cpu > ANALYTIC_CPU_LAST) {
            CPU_SET(cpu, &requested);
        }
    }
    if (pthread_setaffinity_np(pthread_self(), sizeof(requested), &requested) !=
        0) {
        return false;
    }
    cpu_set_t actual;
    CPU_ZERO(&actual);
    if (pthread_getaffinity_np(pthread_self(), sizeof(actual), &actual) != 0 ||
        CPU_COUNT(&actual) == 0) {
        return false;
    }
    for (int cpu = ANALYTIC_CPU_FIRST; cpu <= ANALYTIC_CPU_LAST; ++cpu) {
        if (CPU_ISSET(cpu, &actual)) {
            return false;
        }
    }
    return true;
}

}  // namespace analytic_ik_service
