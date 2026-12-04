# Stage 7 Force migration evidence

Date: 2026-09-20 (Asia/Shanghai)

## Local gate decision

The implementation, component tests, integration tests, profile launch smoke and
package regression gates pass locally. Stage 7 remains `IN_PROGRESS` because the
release plan also requires board HIL, a Force typed differential against
`1492b8d`, and a sanitizer run with ROS/Pinocchio rebuilt using matching flags.

## Commits under test

- `913d194`: isolated force config, trajectory and dynamics libraries.
- `43c6e29`: VISERVO trajectory ownership and final effort integration.
- `b279b23`: worker equivalence, limits and concurrency stress tests.
- `e8823f3`: enable the validated MZ2603 Force profile.
- `e439d71`: switch the independently reversible launch default to MZ2603.

## Deterministic tests

- Full CTest: 26/26 targets, 139 cases, zero failures.
- Force config: 9 cases.
- Force trajectory: 7 cases, including inactive/passthrough, malformed and stale
  input, lifecycle reset, worker equivalence, limits and concurrent lifecycle.
- Force dynamics: 5 cases, including bypass, gravity, partial acceleration and
  per-arm fail-closed behavior.
- VISERVO Force integration: one end-to-end component case.
- ThreadSanitizer: targeted concurrent lifecycle case passes without a race report.

See `ctest-full.txt` and `sanitizer_and_performance.md`.

## Launch/config integration

`profile_smoke.json` records four explicit profiles plus the default launch:

- MZ2501 V0.5/V1.0/V1.2: PD backend, Force effort disabled.
- MZ2603 V1.0: Force backend and Force effort enabled.
- Default launch: resolves to the same validated MZ2603 configuration.

The MZ2603 URDF used for local validation has SHA-256
`bdf74ed74ea132367777cdc83a300ff3e2a66538d780f496ad457107e2ad6d47`;
all 15 required Force joints are present. The known `Head1/2` versus
`Head01/02` naming difference is outside Force ownership and remains documented.

## Remaining external release gates

- Execute trajectory-only and effort-enabled HIL in that order, including stale
  target/body-state fail-closed behavior and rollback.
- Capture a deterministic Force archive/real bag and run the typed differential
  against `br_feature_ut@1492b8d`.
- Rebuild ROS 2 and Pinocchio dependencies with the same ASan/UBSan flags, then
  repeat the external-boundary tests.
- Measure CPU, RSS, publish latency, deadline misses and Force solve p99/max on
  the target board for five alternating baseline/candidate runs.

No local result in this directory is presented as a substitute for those gates.
