# 0915 controller trajectory fixtures

`piecewise_trajectories.csv` freezes every `/planner/traj_poly` message from the
three bags under `src/debug_bag/0915`: 42 trajectories in total, comprising 41
piecewise MINCO messages and one legacy MINCO message.

Regenerate intentionally with:

```bash
source /opt/ros/jazzy/setup.bash
source /home/echo/workspace/Hotel_dipan/CODE/REAL_Robot/zhz_code_0613/install/setup.bash
python3 validation_tests/it/tools/extract_0915_piecewise_fixtures.py \
  /home/echo/workspace/Hotel_dipan/CODE/REAL_Robot/zhz_code_0613/src/debug_bag/0915 \
  validation_tests/it/mpc_controller_it/data/0915/piecewise_trajectories.csv
```

`test_recorded_0915_piecewise_execution` verifies every piece against its raw
polynomial at the cumulative trajectory time, enforces the phase order
`R1 -> D1 -> M -> D2 -> R2` for the phases actually present, then runs each
present phase through the real `DdrChain`, `mpc_base` solver, and plan reader.
This catches the historical error where controller time was reconstructed from
M-only `t_pts` and therefore skipped the R1+D1 prefix.

The test also subscribes to the real `/mpc/Ref_velocity` emitted by
`DdrChain::getRefPoints()`. It compares the position, yaw, velocity, and
acceleration selected by the controller before output masking with the recorded
piecewise polynomial at the same elapsed time. Therefore the R1 linear-velocity
mask cannot hide an internal jump directly to M.

For each solve, synthetic odometry is sampled from the same accepted trajectory
at exactly `now - traj_start_time`. It is never taken from the future horizon;
the controller remains responsible for predicting all later reference steps.

The CSV retains the original bag timestamps for provenance. During execution,
each trajectory's `traj_start_time` is rebased to a deterministic synthetic ROS
time and the controllable ROS clock is set to the same value. Piece durations
and all phase boundaries stay relative to that rebased start, so the message is
fresh without changing any recorded trajectory timing.
