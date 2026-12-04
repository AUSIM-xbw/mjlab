# Stage 1 piecewise trajectory core evidence

Date: 2026-09-20 (Asia/Shanghai)

## Scope

- Directly restore planner-solved `Trajectory<5, 2>` pieces in `TrajAnal`.
- Decode the `NavPolyTraj` wire representation at a pure validation boundary.
- Select piecewise versus legacy behavior in `DdrChain::validateTraj()`.
- Preserve the previously accepted trajectory and decoder output on malformed input.

Coefficient order was checked against `ddr_nav@8ca9449` and
`controller@7944c67`: piece, row, then column; two rows and six coefficients per
row (`[c5, c4, c3, c2, c1, c0]`).

## Build

```bash
source /opt/ros/jazzy/setup.bash
source install/setup.bash
colcon build --packages-select mpc_controller --event-handlers console_cohesion+
```

Result: PASS; the production `mpc` executable and all test targets linked
against `morphi_msgs@f1e3fb7`.

## Unit tests

Target: `test_piecewise_trajectory`; 5/5 cases PASS.

Covered behavior:

- exact duration and coefficient wire layout;
- malformed payload rejection without changing decoder output;
- direct polynomial restoration without a second MINCO solve;
- invalid replacement does not corrupt the accepted trajectory;
- `[R1 | D1 | M | D2 | R2]` order and zero-velocity/acceleration holds.

## Component integration test

Target: `test_ddr_piecewise_integration`; 3/3 cases PASS.

The test passes a planner-format message through the real `DdrChain`, checks
duration, start time, velocity and integrated pose, and verifies malformed wire
data is rejected. A legacy message with all extension fields left at their
defaults is also accepted through the original knot-solver path.

## Cumulative regression

```bash
ctest --test-dir build/mpc_controller --output-on-failure
colcon test-result --test-result-base build/mpc_controller --verbose
```

- CTest: 29/29 targets PASS in 6.47 seconds.
- Test result: 165 tests, 0 errors, 0 failures, 0 skipped.

## Recorded gate closure

The immutable 0915 fixture (SHA-256
`415afbed251c86de9b8693e0db169ce67c3751287ba0d531c8e99adc7117a8e3`)
is now stored under `test/fixtures/hotel`. The registered
`test_recorded_0915_piecewise_execution` target parsed 42 trajectories (41
piecewise), verified all 987 pieces against their wire polynomials, exercised
each recorded phase through `DdrChain`, and covered the recorded legacy
trajectory. Stage 1 is complete.
