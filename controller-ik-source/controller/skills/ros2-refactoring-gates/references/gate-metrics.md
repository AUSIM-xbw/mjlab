# Gate metrics and project defaults

Confirm thresholds and field extraction against the current implementations of `tools/p1_10_differential_test.py`, `tools/compare_mpc_offline_outputs.py`, and `tools/p1_10_performance_summary.py`. This file is a routing reference, not a substitute for the scripts.

## Gate layers

| Layer | Typical input | Decision role |
|---|---|---|
| UT/CTest | unit fixtures, FourWIS integration, characterization tests | Required code-level gate |
| Synthetic full-node behavior | `wb_full wb_arm wb_hold ddr viservo stop invalid` | Required ROS contract/semantic gate |
| Offline CDR business differential | fixed `.mpcbin` + isolated runner/overlay | Required deterministic cumulative-equivalence gate |
| Real-bag business differential | fixed real-WB archive or approved offline conversion | Required when the bag covers the changed behavior |
| Real-bag performance | same bag, `--performance-only` | Required performance gate; never a business result |
| Online full-length replay | ROS bag/DDS wall clock | Diagnostic only if self-differential is unstable |

## New-test acceptance checklist

For each newly added test, verify all of the following before calling the stage complete:

| Check | Required evidence |
|---|---|
| Contract | Name, responsibility/branch, fixture, expected result, and boundary case recorded |
| Registration | Target appears in `CMakeLists.txt`, has direct dependencies, and is included by `BUILD_TESTING=ON` |
| Isolation | No hidden dependency on prior test order, wall-clock sleep, stale ROS process, or shared mutable fixture |
| Baseline compatibility | Fixed baseline runs the pre-existing suite; characterization tests are additionally applied to baseline or run against its API when needed |
| Candidate coverage | New case passes and full CTest still passes; test count delta is explained |
| Higher-layer need | Wiring/QoS/topic behavior is covered by integration or differential test when UT cannot observe it |
| Evidence | Per-target output, fixture/data hash, result path, and stage matrix entry are archived |

Do not infer branch coverage from a passing end-to-end bag. Conversely, do not infer ROS wiring correctness from a pure UT. Use the smallest test layer that proves the property and add a higher layer only for unproven boundaries.

## Key output topics

Collect all applicable outputs: `/body_cmd`, `/cmd_vel`, `/cmd_vel_stamped`, `/wheel_odom`, `/wheel_velocity`, `/wheel_odom_path`, `/mpc_finish_sign`, `/mpc/Ref_path`, `/mpc/whole_body_base_path`, `/mpc/cmd_path`, `/mpc/Ref_velocity`, `/mpc/Real_velocity`, `/mpc/sequence`. A topic not produced by an input archive is a documented coverage gap, not a zero-difference result.

## Semantic rules and defaults

1. Remove header timestamps before value comparison.
2. Normalize `JointState` as `joint name → position/velocity/effort`, sort names, then compare.
3. Collapse adjacent repeated values only for event-like sequence alignment; do not hide missing events.
4. Pair continuous values by trajectory progress and report paired coverage. Default absolute/relative tolerances are `atol=1e-5`, `rtol=1e-4`.
5. Default count delta is ≤5%; `/mpc/Ref_path` may use ≤10% only where the script defines that override. Default semantic sequence match is ≥98%; scenario-specific overrides must come from the script.

Real-WB reference limits:

| Output | p95 | p99 |
|---|---:|---:|
| `/body_cmd` position | 0.001 | 0.005 |
| `/body_cmd` velocity | 0.02 | 0.15 |
| `/body_cmd` effort | — | 1e-5 |
| `/wheel_odom` pose | 0.001 | 0.002 |
| `/wheel_odom` twist | 0.01 | 0.03 |
| `/wheel_odom` covariance | — | 1e-9 |

For synthetic DDR, use the script's path/reference/velocity thresholds and require paired coverage ≥80% for continuous outputs. Typical scenario overrides are body-command sequence ≥80%, stop velocity ≥95%, and WB reference path ≥80%.

## Performance gates

Sample `/proc/<pid>/stat` every 100 ms during the effective replay window. Aggregate at least five alternating B-C/C-B rounds by median:

| Metric | Gate |
|---|---|
| CPU p50/p95 | candidate ≤ baseline ×1.05 |
| RSS p50/max | candidate ≤ baseline ×1.10 |
| 20 Hz topic period p95 | ≤22 ms |
| 100 Hz wheel topic period p95 | ≤11 ms |
| Deadline miss ratio | ≤0.5% (deadline = target period ×1.10) |

Record raw CSV, per-round JSON, aggregate JSON, process metadata, and the exact effective window. A performance-only exit code cannot certify behavior.
