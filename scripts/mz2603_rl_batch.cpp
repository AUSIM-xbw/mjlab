// Batch calls into the released observer and the constrained acceleration
// executor. Each environment has a private packet cursor, clock and handles.
#include "../controller-ik-source/offline/acceleration_executor.h"
#include <algorithm>
#include <cstdint>
#include <cstdio>

using Observe = void(void*, int, int, const float*, const int64_t*, const int64_t*,
                     const float*, const int32_t*, float*, int32_t*);
constexpr int64_t dt = 5000000;

struct Lane {
  void* observer;
  Mz2603AccelerationExecutor* executor;
  const int64_t *stamp, *arrival;
  const float* packets;
  int32_t count, cursor;
  char error[256];
};

extern "C" size_t rl_lane_size() { return sizeof(Lane); }

// This does not touch reward references. Only events available now enter H50.
extern "C" void rl_observe(Observe* observe, Lane* lanes, int n, const int64_t* steps,
                            const float* measured, float* x, int32_t* flags) {
  for (int j = 0; j < n; ++j) {
    Lane& l = lanes[j];
    int32_t begin = l.cursor;
    while (l.cursor < l.count && l.arrival[l.cursor] <= steps[j] * dt) ++l.cursor;
    int32_t edges[2] = {begin, l.cursor};
    observe(l.observer, 1, 1, measured + 98*j, l.stamp, l.arrival, l.packets,
            edges, x + 512*j, flags + 4*j);
    if (flags[4*j] >= 0) flags[4*j] += begin;
  }
}

extern "C" int rl_execute(decltype(&mz2603_executor_step_report_16) report,
    decltype(&mz2603_executor_error) error, Lane* lanes, int n, int threads,
    const int64_t* steps, const double* actions, const double* previous,
    double* result, int32_t* flags) {
  int failed = 0;
  #pragma omp parallel for num_threads(threads) schedule(static) reduction(+:failed) if(threads>1)
  for (int j = 0; j < n; ++j) {
    int64_t start[16], period[16];
    std::fill_n(start, 16, steps[j] * dt);
    std::fill_n(period, 16, dt);
    const double* q = previous + j*64;
    const double* v = q + 16;
    const double zero[16]{};
    Mz2603AccelerationCommand16 cmd{};
    if (report(lanes[j].executor, q, v, actions + j*16, start, period,
               q, v, zero, start, &cmd, flags + j*16)) {
      std::snprintf(lanes[j].error, sizeof(lanes[j].error), "%s", error());
      ++failed;
      continue;
    }
    double* out = result + j*64;
    std::copy_n(cmd.position, 16, out);
    std::copy_n(cmd.velocity, 16, out + 16);
    std::copy_n(cmd.effort, 16, out + 32);
    std::copy_n(cmd.acceleration, 16, out + 48);
  }
  return failed;
}
