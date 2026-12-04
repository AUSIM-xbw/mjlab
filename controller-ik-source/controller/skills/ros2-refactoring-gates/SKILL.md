---
name: ros2-refactoring-gates
description: Build, run, compare, and archive repeatable ROS2 refactoring gates for real-time controller nodes, including adding and registering new UT/CTest or integration cases, synthetic integration, fixed offline CDR business differential, real-bag performance, and interrupted-task recovery. Use when starting or resuming a controller refactoring stage, adding regression tests, comparing a fixed cumulative baseline with a candidate, diagnosing flaky online replay, or recording auditable gate evidence without changing production behavior.
---

# ROS2 Refactoring Gates

Use this skill as a gate runner and an evidence ledger. Keep the business contract unchanged, isolate baseline/candidate builds, and make every decision reproducible after context compression or a later session.

## 0. Resume before rerun

Read, in this order:

1. package `CLAUDE.md`;
2. the refactoring plan/progress and latest test/performance report;
3. [`references/gate-metrics.md`](references/gate-metrics.md);
4. [`references/recovery-and-evidence.md`](references/recovery-and-evidence.md) when resuming or when evidence is incomplete.

Inspect `git status`, `git log`, the container/workspace list, and the result directory before running anything. Reuse reports whose input SHA, executable SHA, parameters, command, and gate semantics match; do not rerun expensive gates merely to rediscover an already recorded result.

Maintain two baselines:

- **Fixed cumulative baseline**: the project-approved pre-refactor commit (for P1-10, P1-7 `dae668d`). This is the final equivalence decision.
- **Adjacent attribution baseline**: the last verified stage commit. Use only to locate a newly introduced difference; never replace the fixed baseline with it.

Record the current stage, commit, baseline commits, container/image, workspace paths, input/parameter hashes, completed gates, failed gates, and next command in the progress document before a long run. After context interruption, continue from this ledger.

## 1. Freeze the contract

Before editing, inventory topic names/types/fields, node parameters, state transitions, thread ownership, locks, publish order, expected periods, fallback behavior, and all key outputs. Add characterization UTs for unspecified behavior. Treat a missing output, changed event count, insufficient pairing, or unrecorded replay window as failed/inconclusive—not as a pass.

## 1a. Add a new test case deliberately

When a refactoring exposes a new seam or reveals an untested branch, add the test before changing the implementation where practical. For each new case, write a short contract record containing:

```text
test name/target:
responsibility or branch under test:
fixture/input and why it is deterministic:
expected state transition/output/error:
thread/lock/timing property (if relevant):
covered key topic(s):
negative and boundary cases still missing:
```

Choose the lowest layer that can prove the behavior, then add higher-layer coverage only for wiring and ROS semantics:

- **UT/GTest** for pure transformations, validators, state transitions, numerical guards, fallback plans, and lock/ownership APIs. Inject deterministic clocks or messages; do not start ROS threads unnecessarily.
- **Component/integration test** for publisher/subscriber types, QoS, callback wiring, node lifecycle, and topic ordering. Keep the scenario short and synthetic.
- **Offline CDR differential** for complete-node output equivalence across a recorded or deterministic input sequence, especially outputs not produced by the real bag. Keep the runner/overlay outside production sources.
- **Real-bag integration** for behavior that depends on real message distributions, timing, or sensor interactions. Record absent topics as coverage gaps.
- **Performance gate** only when the new test or refactor can affect scheduling, allocation, locking, or hot-path work; never use a performance test as the functional assertion.

For every added test, update all applicable wiring in the same change: source file, `CMakeLists.txt` target and `add_test`, direct `ament`/ROS/message dependencies, fixture/test data, and the stage test matrix. Build and run the test by its target name first, then run the complete package CTest suite. The fixed baseline normally runs the pre-existing suite while the candidate runs pre-existing plus new cases; record this intentional test-count delta. When a new test is intended to characterize old behavior, temporarily apply the test-only change to the fixed baseline (or run its fixture against the baseline API) and archive that result before judging the refactor.

Assert observable behavior rather than implementation details. Include at least one nominal case, one boundary/empty/NaN/invalid case where meaningful, and one regression case for every bug or semantic risk being addressed. Avoid sleep-based synchronization; use barriers, deterministic virtual time, bounded polling, or explicit executor progress. Keep tests independent, repeatable, and safe to run in parallel unless shared ROS resources require an isolated domain.

After adding tests, report: new target/case count, direct dependencies, fixture provenance/hash, branch or responsibility coverage, full-suite result, and whether the test changes production timing or binary artifacts. A new test that fails on the fixed baseline is a contract discovery or baseline issue and must be resolved before judging the refactor.

## 2. Build isolated artifacts

Use the same reused compile container, image, dependency snapshot, compiler, and `Release` flags for both sides. Build fixed baseline and candidate in separate workspaces/install trees; do not overwrite a verified workspace. Stop only stale processes belonging to this test run, verify the exact PID/target first, and use separate `ROS_DOMAIN_ID`s. Save build logs, exit markers, executable hashes, and parameter hashes.

### 2a. Fast incremental development loop

Do not run a full source upload or `colcon build` for every edit. Keep a persistent candidate workspace in the reused container and synchronize only changed files in a small archive. Preserve the repository prefix in the archive and validate/extract it with `tools/validate_and_extract_delta.py`; the tool rejects unsafe paths, wrong prefixes, and incomplete package shape before writing. For example:

```bash
tar -cf stage_delta.tar controller/package.xml controller/CMakeLists.txt controller/include/mpc.h controller/include/foo.hpp controller/src/foo.cpp controller/test/unit/test_foo.cpp
scp controller/tools/validate_and_extract_delta.py mini@192.168.54.9:/tmp/validate_and_extract_delta.py
scp stage_delta.tar mini@192.168.54.9:/tmp/stage_delta.tar
ssh mini@192.168.54.9 "docker cp /tmp/validate_and_extract_delta.py <full-container-id>:/tmp/validate_and_extract_delta.py"
ssh mini@192.168.54.9 "docker cp /tmp/stage_delta.tar <full-container-id>:/tmp/stage_delta.tar"
ssh mini@192.168.54.9 "docker exec <full-container-id> /bin/bash -c 'python3 /tmp/validate_and_extract_delta.py /tmp/stage_delta.tar /workspace/<persistent-ws>/src/controller && source /opt/ros/humble/setup.bash && source /workspace/ws/install/setup.bash && cmake --build /workspace/<persistent-ws>/build/<pkg> --target <affected-target> -j12'"
```

Use the full container ID and an explicit `/bin/bash -c` for remote commands. This avoids host-shell/Powershell quote re-interpretation and makes the container path unambiguous. Build only affected production/test targets during the edit loop, then run the directly affected CTest target(s). Run the complete CTest suite after a coherent stage is complete; run offline differential and performance gates only at stage closure or when the changed code can affect their contract. Never copy `build/`, `install/`, or a workspace containing `CMakeCache.txt` between machines.

When `ccache` is available, enable it when creating or first configuring a persistent build tree with `-DCMAKE_CXX_COMPILER_LAUNCHER=ccache`; do not switch the generator of an existing tree in the middle of a stage. The current reused tree uses Unix Makefiles and has `ccache` installed but not enabled, so its main speedup currently comes from target-level incremental builds. A future persistent tree may use Ninja, but that is a one-time workspace migration and should not be mixed into a behavior-comparison stage.

## 3. Run gates in this order

Run the cheapest and most deterministic checks first. Do not advance a stage while a required hard gate is missing.

1. **UT/CTest**: build with `-DBUILD_TESTING=ON`, run package CTest, and save `colcon test-result --verbose`. Report both CTest wrappers and underlying GTest cases.
2. **Synthetic online behavior**: run all applicable scenarios (`wb_full`, `wb_arm`, `wb_hold`, `ddr`, `viservo`, `stop`, `invalid`) with the full node and collect every key output.
3. **Offline business differential**: for complete semantic coverage, use a fixed `.mpcbin` CDR archive and an isolated offline overlay/runner. The overlay may add callback seams only in a temporary archive tree; never modify or commit seams to production. Use deterministic DDR/stop archives when wall-clock ROS replay is unstable.
4. **Real-bag business differential**: run the fixed cumulative baseline against the candidate offline or through the project-approved method. Record topics absent from the bag as explicit coverage gaps; do not call them zero-difference.
5. **Performance**: run the real bag separately with `--performance-only`, at least five alternating B-C/C-B rounds. Performance success never implies business success.
6. **Online full-length replay**: retain only as DDS/executor/wall-clock scheduling diagnosis when candidate-vs-candidate self-differential is unstable; it cannot override a passing fixed offline business gate.

Reuse project tools (`tools/p1_10_differential_test.py`, `tools/compare_mpc_offline_outputs.py`, `tools/p1_10_performance_summary.py`, `tools/create_mpc_deterministic_scenarios.py`, and `tools/prepare_mpc_offline_overlay.py`) instead of creating a second comparator.

## 4. Compare outputs semantically

- Remove ROS header timestamps for value comparison.
- Normalize `sensor_msgs/msg/JointState` by joint name, then compare position/velocity/effort; never assume array order is semantic.
- Collapse adjacent repeated normalized values for event-like sequences, but never align away a missing discrete event.
- Align continuous trajectories by trajectory progress when callback phase differs. Report baseline/candidate counts, paired coverage, event time shift, and numeric p95/p99/max.
- Compare the complete key-topic set, not only the refactored algorithm's topic. Use the thresholds in `references/gate-metrics.md`; do not loosen them to hide a regression.

For an unstable online `ddr` or `stop` result, rerun candidate-vs-candidate and reverse startup order to classify harness nondeterminism. Preserve those reports as diagnostics, then use deterministic offline CDR for the business decision.

## 5. Measure performance externally

Sample `/proc/<pid>/stat` and RSS every 100 ms over the effective replay window, excluding warm-up, bag delay, and shutdown. Aggregate at least five alternating rounds by the median of per-round p50/p95/max values. Check CPU, RSS, topic period p50/p95/p99/max, and deadline-miss ratio. There is no permanent production timing instrumentation; do not claim OSQP/solve/publish internal latency unless an explicitly disabled probe was used.

## 6. Classify failures and stop correctly

Classify each failure as build/dependency, UT, semantic behavior, performance, or environment/scheduling. Rerun the same command after an environment repair. If the fixed cumulative baseline fails, bisect from that baseline by stage; do not silently blame or relax the current stage. If adjacent comparison fails but fixed comparison passes, record the new stage as behaviorally equivalent and investigate only for attribution. A hard-gate failure stops the next refactoring stage.

## 7. Archive and commit

Every report must include commit SHAs, command lines, container/image, workspace/install paths, input and parameter hashes, scenario, sample/window metadata, thresholds, raw artifact paths, failures, and a clear gate decision. Hash deterministic inputs, manifests, runners/harnesses, outputs, and reports. Update the plan, progress, gate-design, offline-design, and stage report in the same documentation change. Commit one coherent stage/gate change; never include unrelated untracked diagrams, coverage files, bags, or local notes.

When tests were added, also archive the test contract records, CMake/CTest registration, fixture hashes, baseline-versus-candidate test inventory, and the exact command used to run the new target. Keep test-only changes separate from production refactoring when that makes review and rollback clearer; otherwise explain the coupling in the stage report.

At completion, record the verified commit and remote branch URL. Pushing a feature branch is separate from merging; never create or execute a merge unless explicitly requested.
