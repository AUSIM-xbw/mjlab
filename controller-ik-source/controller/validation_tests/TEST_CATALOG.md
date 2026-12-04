# Controller validation tests

Controller tests are separate ROS packages and are not built or installed with
the production `mpc_controller` package.

## Unit tests: `mpc_controller_ut`

- `test_traj_anal_copy`: `TrajAnal` copy/move value semantics.
- `test_piecewise_traj_anal`: piecewise polynomial restoration, settling holds,
  and R1/R2 output mask indexing.

## Integration tests: `mpc_controller_it`

- `test_ddr_r2_output_integration`: real `DdrChain`, exported controller core,
  `mpc_base` solver, and plan reader for R1/M/R2 output behavior.
- `test_recorded_0915_piecewise_execution`: all 42 trajectory messages and 987
  pieces frozen from the 0915 bags; verifies phase order, cumulative piece time,
  rebased timestamps, same-time trajectory-derived odometry, actual reference
  publication, and final plan output.
- `test_wb_idle_viservo_zero_transition`: simulates a WB/MODEL X-steer pose
  followed by IDLE and zero-velocity TELEOP/VIservo takeover; verifies that
  both IDLE and VIservo hold the measured steer pose with zero steer/hub
  velocity, without restoring stale VIservo steer targets or chassis motion.

## Build and run

```bash
colcon build --packages-select mpc_controller --cmake-args -DBUILD_TESTING=OFF
colcon build --base-paths src/controller/validation_tests/ut
colcon test --base-paths src/controller/validation_tests/ut --event-handlers console_direct+
colcon build --base-paths src/controller/validation_tests/it
colcon test --base-paths src/controller/validation_tests/it --event-handlers console_direct+
```

The scripts under `validation_tests/manual` are manual/offline diagnostics and
are not part of the automated validation packages.
