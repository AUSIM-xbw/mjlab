# MZ2603 Teacher 2026-12-08

Parent: cce2dc9bb6d1ad94732f50b65002c5765b8eb691. Previous R8 / Stage 3 remain frozen on main. This branch must pass the local Teacher acceptance gate before integration into main.

The migration starts from experiment commit `1329d1e`. The current build, physical
rollouts, ROS replay results, and integration decision are recorded in the
[validation report](VALIDATION.md).

## Confirmed contract (latest user corrections)

- MZ2603 V1.1, 16 controlled axes (arms + waist yaw/pitch; Roll locked).
- 200 Hz Target Pose / event-driven IK / MPC / body_cmd / body_state, 5 ms control period.
- 25 ms playback delay, 15 ms prediction horizon, 10 ms splice threshold; MPC weights 18000, 30, 0.0045, 0.1.
- Both arms J6/J7: trajectory_mpc.common.joints max_velocity 8 rad/s and max_acceleration 80 rad/s². Check effective clamps independently; do not silently change unrelated joint limits.
- Force-control mode: **target_feedforward**, NOT full_dynamics. Retain the native integration and target feedforward execution contract; verify the actual new source's semantics and enabled options.
- All three physical waist motor MIT gains (yaw motor and left/right parallel motors): **Kp=2000, Kd=50**. The new scene.xml sets kp=2000 and kv=50 on exactly those three actuator entries. Verify effective values at runtime and align the real comm_proxy configuration separately; never deploy to a moving robot without its normal safety checks.
- Effective pitch limits [0, 0.8] rad; preserve URDF bytes, existing parallel mechanism, motor strokes, gas spring, and unrelated actuator parameters. Verify physical reachability and stability over the intended pitch range.
- Future Student outputs absolute 16-D acceleration, not acceleration increments. No new policy design or training in this task.
- End-to-end latency target about 50 ms, with accuracy at least matching the newly validated conventional Teacher. The real_200hz.zip reference is for the controller chain/timing, not evidence of a native 200 Hz Pico target acquisition stream.

The staged YAMLs remain separate from the historical native defaults until migration is validated. Teleop input/prediction 5 ms are candidate settings, not proof of actual behavior; verify source scheduling and reference time grids. Preserve the supplied IK YAML's event-driven behavior and 20 ms time-normalization reference constants (do not mechanically replace all 50 Hz/20 ms values).

## Local Codex task: migrate, validate, then integrate

1. Start from this experiment branch, preserving main and all Stage 1–3 reports, archives and release assets. Locate the supplied latest IK/MPC/comm_proxy source/config snapshot (66.43-IK-MPC-comm_proxy-source-and-config-20261208(1).zip), 43_analytic_ik_service_node.yaml, real_200hz.zip, and original 50 Hz real trajectory bags on the local machine. Report missing inputs instead of inventing data.
2. Import the actual new source snapshot, preserve ROS-free adaptation, migrate the native batch-QP, timing, reference and integration implementation, and build both native shared libraries. Use target_feedforward, not a full_dynamics ABI migration. Check source semantics and effective effort, acceleration, velocity and position limits. Verify old native executor compatibility rather than assuming it. Preserve actual execution receipts.
3. Check real controller configuration separately (target_feedforward, both arms J6/J7 at 8/80, waist motor gains 2000/50). Do not change live hardware parameters automatically; prepare/check the config and report the exact changed keys.
4. Compare ROS and ROS-free outputs on the same recorded input, feedback, timestamps, and history: IK/arm-angle, reference grid/q/v, QP status and action, executed q/v/a, effort, missing targets, discontinuities and recovery. Use the recorded 200 Hz controller bag for timing/algorithm checks; identify its actual source and effective config. Recompute joint and Cartesian metrics rather than assuming earlier results are exact or that the bag used the newly corrected gains.
5. Run an independent physical closed loop with synthetic 200 Hz Target Pose constructed from real 50 Hz recordings. Use the existing 5 ms resampling and provenance contract, not old IK or torque labels. Include diverse natural logistics motion, waist motion, near-limit states, fast motion and target dropouts. Use a frozen evaluation subset and the physical feedback produced by each run; no recorded feedback substitution. Preserve raw recordings, timestamps, masks and source session splits.
6. Measure actual topic/control intervals, compute timing, MPC solve status and runtime, reference horizon, speed and acceleration saturation, nominal integration detachment, physical limit excursions, self-contact and recovery. Report IK → body_cmd → body_state delay and error, and both hands' Target Pose → FK(body_state) fitted delay plus source-clock/fixed-50-ms/aligned mean, RMSE and P95 position/orientation errors. Compare against the real 200 Hz controller bag, explicitly noting trajectory and gain/config differences.
7. Existing simulated transport delay is 58 ms on arm/yaw actuator channels. This is historical calibration, not a new 50 ms total delay target. Quantify current delay contributions and any mismatch to real measurements before proposing a separately documented calibration; do not silently tune delays, physics, or gains to force a passing result. Check both parallel motor coordinates and the actual pitch envelope. Record the exact executed configuration and effective asset/library/source hashes.
8. Run relevant Python/native regression tests and full physical acceptance. Write a reproducible report with per-trajectory results, failure cases, command lines, provenance and remaining limitations. Only after the new Teacher is accepted, commit all validated changes and integrate into main (without rewriting history). If a gate fails or inputs are unavailable, keep main unchanged and report the blocker. Do not start Policy training or reuse R8 checkpoints/old Teacher labels under the new contract.

## Prepared resampling

`uv run python scripts/mz2603_resample_200hz.py <input> --out <new-directory>`

Creates synthetic 5 ms input knots with position interpolation, quaternion SLERP, retained raw arrays and a separate provenance record. Does not bridge gaps over 40 ms or missing poses. This is an offline synthetic source, not measured live Pico latency; future raw knots may be used only in offline synthesis, never in online inference. The interpolation core had standalone tests; full mjlab pipeline and the updated effective model still require local validation.

## Native interfaces for the 200 Hz profile

Use this directory's `analytic_ik_service_node.yaml` and `controller.yaml` when
creating `NativeController` and `NativeAccelerationExecutor`. Use the same URDF
for both. The historical 80 ms profile remains available through its own YAMLs.

Each 5 ms decision supplies the latest available measured body state and the
target messages that arrived by that decision. Target stamps retain their
original clock. Express IK admits events individually, and MPC runs with a
25 ms playback offset and a 15 ms preview. The executor consumes the current
16-axis acceleration and the nominal integration state from the teacher
transaction. Apply the returned position, velocity and target feedforward
effort to the plant, and commit the execution receipt before the next teacher
decision. The next measured feedback comes from the plant. The axis order is
defined by `JOINT_NAMES`, with waist yaw and pitch followed by seven joints on
each arm. Roll is held at zero.

For offline synthesis, the replay command above records both original and
interpolated timestamp and validity arrays. It interpolates the rotational
waist quaternion independently of its unused position. When a bag's first
feedback arrives just after its first target, playback waits for that
measurement to initialize. The original message times remain in the archive.
