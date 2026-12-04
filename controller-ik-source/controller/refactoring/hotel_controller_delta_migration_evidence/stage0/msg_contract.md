# Stage 0 NavPolyTraj contract evidence

Date: 2026-09-20 (Asia/Shanghai)

## Source

- Workspace: `/home/echo/workspace/Hotel_dipan/CODE/REAL_Robot/controller_reconstruction_0909`
- Repository: `src/msgs/morphi_msgs`
- Branch: `br_develop_hotel`
- Commit: `f1e3fb72d714330a039dfa7f1997333ae31c612d`
- Source `NavPolyTraj.msg` SHA-256:
  `9cc52aea15c128434b3e4001b009343bd01b7149c67d851dab61f87197fa8116`

The source contains the expected fields in contract order:

```text
use_piecewise_minco
piece_durations
piece_coefficients
has_terminal_rotation
terminal_rotation_start_time
has_start_rotation
start_rotation_end_time
```

## Build and generated interface

Command:

```bash
source /opt/ros/jazzy/setup.bash
colcon build --packages-select morphi_msgs --event-handlers console_cohesion+
```

Result: PASS, one package built.

The generated IDL and installed C++ struct contain all seven fields. Scalar
markers default to `false`/`0.0`; duration and coefficient fields are unbounded
double sequences. The installed `.msg` SHA-256 exactly matches the source hash.

After sourcing the workspace, `ros2 interface show morphi_msgs/msg/NavPolyTraj`
shows the same field order and coefficient-layout comments.

## Legacy Controller compatibility

The current Controller does not consume the new fields yet. It was rebuilt and
linked against the new message type support:

```bash
source /opt/ros/jazzy/setup.bash
source install/setup.bash
colcon build --packages-select mpc_controller --event-handlers console_cohesion+
ctest --test-dir build/mpc_controller --output-on-failure
colcon test-result --test-result-base build/mpc_controller --verbose
```

Results:

- Controller build: PASS.
- CTest: 26/26 targets PASS in 7.33 seconds.
- Test-result summary: 157 tests, 0 errors, 0 failures, 0 skipped.

This proves source/build/install consistency and compile-time compatibility. It
does not yet prove Planner publication or Controller piecewise behavior; those
remain explicit Stage 0/1 gates.
