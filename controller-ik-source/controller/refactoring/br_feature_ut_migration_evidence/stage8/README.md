# Stage 8 local cumulative acceptance

Date: 2026-09-20 (Asia/Shanghai)

## Local decision

All locally executable cumulative gates pass at `0918-merged@e439d71` plus the
profile-smoke evidence update:

- package CTest: 26/26 targets;
- `colcon test-result`: 139 tests, 0 errors, 0 failures, 0 skipped;
- independent Debug/coverage build: 26/26 targets, with raw line/branch
  measurements in `coverage-summary.md`;
- explicit launch smoke: 4/4 profiles;
- default launch smoke: MZ2603 Force profile selected;
- configuration validation with the fixed MZ2603 URDF: pass;
- prior staged offline CDR evidence for DDR, WB, VISERVO PD, MODEL, relative mode,
  stop and invalid/NaN behavior remains green in stage 0 through stage 5.

The final release gate is **not complete**. The following require target hardware
or a Force-specific captured input and cannot be truthfully closed in this local
workspace:

1. Force typed CDR against `br_feature_ut@1492b8d`.
2. Five alternating real-bag baseline/candidate performance runs.
3. MZ2501 V0.5, MZ2501 V1.2 and MZ2603 board acceptance matrix.
4. Trajectory-only then effort-enabled MZ2603 HIL and rollback drill.
5. Full ASan/UBSan external-boundary run with consistently instrumented ROS and
   Pinocchio dependencies.

Release must remain blocked until these records are attached and the progress
log's final checklist is changed to `DONE` by the executing engineer.

## Rollback order

1. Runtime safety rollback: set MZ2603 `forcectrl_processor.enabled: false` and
   `upper_body_control_mode: pd`.
2. Deployment-default rollback: revert `e439d71` to restore the previous launch
   default while retaining the explicit MZ2603 profile.
3. Feature removal, if required: revert `e8823f3`, `b279b23`, `43c6e29` and
   `913d194` in reverse order after confirming no downstream commits depend on
   them.

Rollback changes must repeat the 26-target CTest and five-profile launch smoke.
