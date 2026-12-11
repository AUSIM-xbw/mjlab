#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum { MZ2603_EXECUTOR_AXES = 17, MZ2603_EXECUTOR_AXES_16 = 16 };

typedef struct Mz2603AccelerationCommand16 {
  double position[MZ2603_EXECUTOR_AXES_16];
  double velocity[MZ2603_EXECUTOR_AXES_16];
  double effort[MZ2603_EXECUTOR_AXES_16];
  double acceleration[MZ2603_EXECUTOR_AXES_16];
  int64_t endpoint_ns[MZ2603_EXECUTOR_AXES_16];
} Mz2603AccelerationCommand16;

typedef struct Mz2603AccelerationExecutor Mz2603AccelerationExecutor;

const char* mz2603_executor_error(void);
int mz2603_executor_abi_version(void);
const char* mz2603_executor_joint_name_16(int32_t index);
Mz2603AccelerationExecutor* mz2603_executor_create_16(
    const char* mpc_yaml, const char* urdf, const double* urdf_limits);
// Opt-in stopping constraints use the effective command bounds in compact order.
Mz2603AccelerationExecutor* mz2603_executor_create_constrained_16(
    const char* mpc_yaml, const char* urdf, const double* urdf_limits,
    const double* effective_limits, double recovery_limit_rad);
void mz2603_executor_destroy(Mz2603AccelerationExecutor* executor);

// Tracking axes integrate the selected acceleration with the original limits.
// For hold/brake/reuse, period_ns is zero and the controller's committed
// candidate endpoint is copied instead. All arrays use the compact 16-axis order.
int mz2603_executor_step_16(Mz2603AccelerationExecutor* executor,
    const double* q,const double* v,const double* a,const int64_t* start_ns,
    const int64_t* period_ns,const double* hold_q,const double* hold_v,
    const double* hold_a,const int64_t* hold_endpoint_ns,
    Mz2603AccelerationCommand16* out);

// Constraint flags: 0 unchanged, 1 limited, 2 bounded position recovery.
// Preview uses the same calculation without changing state or running feedforward.
int mz2603_executor_preview_16(Mz2603AccelerationExecutor* executor,
    const double* q,const double* v,const double* a,const int64_t* start_ns,
    const int64_t* period_ns,Mz2603AccelerationCommand16* out,int32_t* flags);
int mz2603_executor_step_report_16(Mz2603AccelerationExecutor* executor,
    const double* q,const double* v,const double* a,const int64_t* start_ns,
    const int64_t* period_ns,const double* hold_q,const double* hold_v,
    const double* hold_a,const int64_t* hold_endpoint_ns,
    Mz2603AccelerationCommand16* out,int32_t* flags);

#ifdef __cplusplus
}
#endif
