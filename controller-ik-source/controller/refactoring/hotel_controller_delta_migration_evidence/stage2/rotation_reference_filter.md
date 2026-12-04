# Stage 2 rotation-reference filter evidence

Date: 2026-09-20 (Asia/Shanghai)

## Design boundary

- `DdrRuntimeData` owns metadata associated with one accepted trajectory.
- `DdrChain` solve-thread state owns and rebuilds the masks each tick.
- `rotation_reference_filter` is a pure component for marker validation, mask
  generation and post-solve matrix filtering.
- Delay-buffer history and the angular row are immutable to the filter.

The time mapping matches `controller@7944c67`: prediction column `step` has
reference time `current_trajectory_time + (step + 1) * dt`; mask index zero
maps to output column `max(0, delay_num)`.

## Unit tests

Target: `test_rotation_reference_filter`; 6/6 cases PASS.

Covered behavior:

- valid and invalid enabled marker values, with disabled stale values ignored;
- exact R1/R2 inclusive boundaries after a delay offset;
- R2 remains active after trajectory duration (grace-period semantics);
- delay greater than the horizon produces empty masks;
- linear-only filtering with delay history and angular commands unchanged;
- a marker-free replacement leaves the output matrix unchanged.

## Component integration

Target: `test_ddr_piecewise_integration`; cumulative 5/5 cases PASS.

New Stage 2 coverage verifies metadata handoff, invalid-marker rejection without
overwriting caller output, and a real `DdrChain` QP solve where an R1 marker
forces linear output to zero. Replacing it with the same trajectory without
markers immediately restores a positive linear command, proving the old mask
is not inherited.

## Production build and cumulative regression

```bash
cmake --build build/mpc_controller --target mpc -j8
ctest --test-dir build/mpc_controller --output-on-failure
colcon test-result --test-result-base build/mpc_controller --verbose
```

- Production target: PASS.
- CTest: 30/30 targets PASS in 9.16 seconds.
- Test result: 173 tests, 0 errors, 0 failures, 0 skipped.

## Recorded and performance gate closure

`test_ddr_rotation_output_integration` deterministically advances a ROS clock
through M, R1, R2, the R2 end boundary and the one-second post-duration grace
period with fixed offset odometry. It also replaces the marked plan with a
marker-free plan. Both registered cases pass.

Five direct runs of the identical R2 scenario produced wall times:

- candidate: `0.60, 0.60, 0.59, 0.59, 0.59` seconds (p95 `0.60`);
- hotel oracle: `0.59, 0.64, 0.63, 0.65, 0.65` seconds (p95 `0.65`).

The candidate has no measured p95 regression. Cumulative regression after the
new IT is 33/33 CTest targets and 183 tests with zero failures/errors/skips.
Stage 2 is complete.
