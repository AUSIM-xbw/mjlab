#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
  MZ2603_PREVIEW_TARGET_FRAMES = 5,
  MZ2603_PREVIEW_AXES = 17,
  MZ2603_PREVIEW_BODY = 19,
  MZ2603_PREVIEW_AXES_16 = 16,
};

typedef enum Mz2603PreviewStatus {
  MZ2603_PREVIEW_OK = 0,
  MZ2603_PREVIEW_BRAKING = 1,
  MZ2603_PREVIEW_INVALID_INPUT = 2,
  MZ2603_PREVIEW_TIME_MISMATCH = 3,
  MZ2603_PREVIEW_IK_FAILED = 5,
  MZ2603_PREVIEW_MPC_FAILED = 6,
} Mz2603PreviewStatus;

typedef struct Mz2603PreviewTick {
  double acceleration[MZ2603_PREVIEW_AXES];
  double position_start[MZ2603_PREVIEW_AXES];
  double velocity_start[MZ2603_PREVIEW_AXES];
  double previous_acceleration[MZ2603_PREVIEW_AXES];
  double ik_position[MZ2603_PREVIEW_TARGET_FRAMES][MZ2603_PREVIEW_AXES];
  double ik_elbow_angle[MZ2603_PREVIEW_TARGET_FRAMES][2];
  double ik_residual[MZ2603_PREVIEW_TARGET_FRAMES][2][2];
  int64_t target_stamp_ns[MZ2603_PREVIEW_TARGET_FRAMES];
  int64_t control_start_ns;
  int64_t control_end_ns;
  int64_t failure_stamp_ns;
  int32_t status;
  // 0 not attempted, 1 exact, 2 approximate, 3 failed.
  int32_t ik_result[MZ2603_PREVIEW_TARGET_FRAMES];
  // 1 tracking, 3 braking.
  int32_t mpc_status[MZ2603_PREVIEW_AXES];
  int32_t ik_calls;
  int32_t nominal_valid;
  char reason[160];
} Mz2603PreviewTick;

typedef struct Mz2603PreviewTick16 {
  double acceleration[MZ2603_PREVIEW_AXES_16];
  double position_start[MZ2603_PREVIEW_AXES_16];
  double velocity_start[MZ2603_PREVIEW_AXES_16];
  double previous_acceleration[MZ2603_PREVIEW_AXES_16];
  double ik_position[MZ2603_PREVIEW_TARGET_FRAMES][MZ2603_PREVIEW_AXES_16];
  double ik_elbow_angle[MZ2603_PREVIEW_TARGET_FRAMES][2];
  double ik_residual[MZ2603_PREVIEW_TARGET_FRAMES][2][2];
  int64_t target_stamp_ns[MZ2603_PREVIEW_TARGET_FRAMES];
  int64_t control_start_ns;
  int64_t control_end_ns;
  int64_t failure_stamp_ns;
  int32_t status;
  int32_t ik_result[MZ2603_PREVIEW_TARGET_FRAMES];
  int32_t mpc_status[MZ2603_PREVIEW_AXES_16];
  int32_t ik_calls;
  int32_t nominal_valid;
  char reason[160];
} Mz2603PreviewTick16;

typedef struct Mz2603PreviewTeacher Mz2603PreviewTeacher;

const char* mz2603_preview_error(void);
const char* mz2603_preview_joint_name(int32_t index);
Mz2603PreviewTeacher* mz2603_preview_create_v4(
    const char* ik_yaml, const char* mpc_yaml, const double* urdf_limits);
void mz2603_preview_destroy(Mz2603PreviewTeacher* teacher);
int mz2603_preview_reset(Mz2603PreviewTeacher* teacher);

// Fixed 5 ms entry point retained for callers of the original ABI.
int mz2603_preview_step_v4(Mz2603PreviewTeacher* teacher, int64_t t_ns,
                           const double* q, const double* dq, const double* target_pose,
                           const double* previous_applied_a, Mz2603PreviewTick* out);

// q/dq are the current measurements. Targets are contiguous [5][2][7] xyz/xyzw
// at t and t+20/40/60/80 ms. dt_ns is the upcoming duration in 5 ms increments,
// from 5 ms to 80 ms.
// previous_applied_a[17] covers the preceding interval ending at t. Pass NULL
// on the first call. OK and BRAKING carry one acceleration for [t, t+dt_ns).
int mz2603_preview_step_v5(Mz2603PreviewTeacher* teacher, int64_t t_ns,
                           const double* q, const double* dq, const double* target_pose,
                           const double* previous_applied_a, int64_t dt_ns,
                           Mz2603PreviewTick* out);

// The 16-axis entry points hold Waist3 at zero. q, dq and previous_applied_a
// follow mz2603_preview_joint_name_16. urdf_limits contains 16 lower/upper pairs.
const char* mz2603_preview_joint_name_16(int32_t index);
Mz2603PreviewTeacher* mz2603_preview_create_16(
    const char* ik_yaml, const char* mpc_yaml, const double* urdf_limits);
int mz2603_preview_step_16(Mz2603PreviewTeacher* teacher, int64_t t_ns,
                           const double* q, const double* dq, const double* target_pose,
                           const double* previous_applied_a, int64_t dt_ns,
                           Mz2603PreviewTick16* out);

#ifdef __cplusplus
}
#endif
