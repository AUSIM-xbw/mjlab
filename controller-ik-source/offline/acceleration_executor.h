#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum { MZ2603_EXECUTOR_AXES = 17, MZ2603_EXECUTOR_AXES_16 = 16 };

typedef struct Mz2603AccelerationCommand {
  double position[MZ2603_EXECUTOR_AXES];
  double velocity[MZ2603_EXECUTOR_AXES];
  double effort[MZ2603_EXECUTOR_AXES];
  double acceleration[MZ2603_EXECUTOR_AXES];
} Mz2603AccelerationCommand;

typedef struct Mz2603AccelerationCommand16 {
  double position[MZ2603_EXECUTOR_AXES_16];
  double velocity[MZ2603_EXECUTOR_AXES_16];
  double effort[MZ2603_EXECUTOR_AXES_16];
  double acceleration[MZ2603_EXECUTOR_AXES_16];
} Mz2603AccelerationCommand16;

typedef struct Mz2603AccelerationExecutor Mz2603AccelerationExecutor;

const char* mz2603_executor_error(void);
const char* mz2603_executor_joint_name(int32_t index);
Mz2603AccelerationExecutor* mz2603_executor_create(
    const char* mpc_yaml, const char* urdf, const double* urdf_limits);
void mz2603_executor_destroy(Mz2603AccelerationExecutor* executor);
int mz2603_executor_reset(Mz2603AccelerationExecutor* executor);

// Fixed 5 ms entry point retained for callers of the original ABI.
int mz2603_executor_body_cmd_from_acceleration(
    Mz2603AccelerationExecutor* executor, const double* a, const double* q,
    const double* dq, Mz2603AccelerationCommand* out);

// Advances one command by dt_ns in 5 ms increments, from 5 ms to 80 ms.
// q/dq seed the waist and arms on the first call after reset. A return of 0
// commits the endpoint and reports the applied a.
int mz2603_executor_body_cmd_from_acceleration_v2(
    Mz2603AccelerationExecutor* executor, const double* a, const double* q,
    const double* dq, int64_t dt_ns, Mz2603AccelerationCommand* out);

// The 16-axis entry points hold Waist3 at zero. All joints follow
// mz2603_executor_joint_name_16. urdf_limits contains 16 lower/upper pairs.
const char* mz2603_executor_joint_name_16(int32_t index);
Mz2603AccelerationExecutor* mz2603_executor_create_16(
    const char* mpc_yaml, const char* urdf, const double* urdf_limits);
int mz2603_executor_body_cmd_from_acceleration_16(
    Mz2603AccelerationExecutor* executor, const double* a, const double* q,
    const double* dq, int64_t dt_ns, Mz2603AccelerationCommand16* out);

#ifdef __cplusplus
}
#endif
