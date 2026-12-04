# Stage 7 sanitizer and performance evidence

Date: 2026-09-19 (Asia/Shanghai)

## ThreadSanitizer

- Built only `force_control_trajectory` and `test_force_trajectory_processor` with
  `-fsanitize=thread -fno-omit-frame-pointer` in
  `/home/echo/workspace/Hotel_dipan/CODE/REAL_Robot/controller_migration_phase7_tsan`.
- Ran `ConcurrentSubmitLifecycleAndProcessTerminatesCleanly`.
- Result: PASS, 1/1 test, no TSan race report, 60 ms test process time.

## AddressSanitizer / UndefinedBehaviorSanitizer

- Full package built successfully with `-fsanitize=address,undefined` in
  `/home/echo/workspace/Hotel_dipan/CODE/REAL_Robot/controller_migration_phase7_asan`.
- `test_force_trajectory_processor`: PASS.
- `test_viservo_force_integration`: PASS.
- The two tests that instantiate external ROS/Pinocchio binaries are not a valid
  ASan gate in the current overlay:
  - `librcutils.so` reports `new-delete-type-mismatch` across the uninstrumented
    ROS allocator boundary.
  - `libpinocchio_parsers.so.4.1.0` reports an Eigen aligned-allocation mismatch
    when called by instrumented headers.
- Both stacks terminate inside prebuilt, uninstrumented dependencies. Rebuild the
  ROS/Pinocchio dependency overlay with the same sanitizer flags before treating
  those two results as an application-code ASan verdict.

## Local timing sample

- The two-joint jerk-limited worker-equivalence test was run in 20 fresh processes.
- Each process executes two processors (1 worker and 2 workers), each for 20
  constrained planning ticks.
- Aggregate: 0.93 s elapsed, 0.63 s user, 0.32 s system, 19,432 KiB max RSS.
- This is a host-side regression sample, not a board deadline/HIL acceptance result.
