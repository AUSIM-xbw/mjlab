# Stage 3 canonical pure-rotation core evidence

Date: 2026-09-20 (Asia/Shanghai)

## Architecture

`PureRotationSteerPolicy` is the single implementation of confirmation state,
lock entry, canonical targets and signed hub velocities. `DdrChain` and the
goal-deadzone post-processor each own one instance because both execute in
publish-owned state and may overwrite chassis commands at different points.

The C++ policy is disabled by default. All four supported profiles enable it
explicitly in a separate configuration commit; removing the profile key falls
back to the declared `false` value and existing continuity IK.

## Unit tests

Target: `test_pure_rotation_steer_policy`; 6/6 cases PASS.

Covered behavior:

- frames 1–4 do not override continuity IK;
- the fifth frame emits the canonical finite-joint representation and entry edge;
- the same `1e-6` kinematics deadband is applied before classification;
- translation/static frames reset confirmation;
- omega reversal keeps steer targets and flips hub velocities;
- disabled policy is a no-op and clears confirmation state.

## DDR integration

`test_ddr_piecewise_integration.Recorded0917RotationLocksCanonicalBranch`
reconstructs the fixed 0917 sample:

- feedback: `{0.908, -0.908, 0.908, -0.908}`;
- pre-lock pi-equivalent targets: `{-2.234, -0.908, 0.908, 2.234}`;
- frame 5 targets: `±atan2(0.320, 0.250)`;
- entry steer velocity has no derivative kick;
- all hub velocities retain the expected signed rotation coupling.
- reversing omega on the next frame keeps all four canonical targets and flips
  all four hub velocities.

The fixture source SHA-256 remains
`01915205084d86c5eb79460ff65b780841f07765d841e946de483369a4280bdc`.
The registered integration reads the immutable repository fixture and validates
its single 13-column recorded row before replay.

## Production build and cumulative regression

- Production `mpc` target: PASS.
- CTest: 31/31 targets PASS in 7.12 seconds.
- Test result: 180 tests, 0 errors, 0 failures, 0 skipped.

## Remaining gate

- exercise the goal-deadzone final overwrite path directly;
- verify configuration-off rollback and full recorded oracle differential.
