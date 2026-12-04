# MZ2603 migration validation — 2026-12-01

Baseline: mjlab `a982b2105607524dd5f3567e12ae6cbc325113de`.
Source: robot-simulation `ed95fa3dfa0e9b8cafef6591f1a3e953113ea2a4`.

## Checks

- Parallel command clipping update: **47 passed** in 13.82 seconds across
  `test_mz2603.py`, `test_mz2603_replay.py`, `test_actuator.py`, and
  `test_auto_reset.py`. Raw waist targets are projected into the complete nominal
  coupled envelope before IK/J, including examples whose raw IK is unreachable
  or changes branch. Tests check outward velocity removal, inward velocity
  preservation, untouched raw targets and actual states, and command pitch upper
  0.55 rad remaining independent of the soft actual-state upper limit. Ordinary
  joint command behavior and partial-reset isolation remain covered. Formatting,
  Ruff and ty passed. The full recorded replay was not rerun.
- Runtime state-stop update: **45 passed** in 13.49 seconds across
  `test_mz2603.py`, `test_mz2603_replay.py`, `test_actuator.py`, and
  `test_auto_reset.py`. Covers out-of-range position target delivery (including
  motor and coupled bounds), ordinary stop velocity directions, coupled state
  projection with independently checked CPU rod position/velocity closure,
  preserved pitch soft upper bound, configurable hard upper bound, corner
  velocities, partial reset isolation, and an actual env rollout driving yaw
  against its stop. `UV_NO_SYNC=1 make check` passed.
- The source-parity numbers and recorded replay below predate runtime state
  projection. They are historical results, not validation of the new stop model
  against hardware; the full recorded replay has not been rerun for this change.
- SMR spring / external DR update: **9 MZ2603 tests passed** in 4.93 seconds, including a 100001-point GPU beta-CDF comparison against SciPy (absolute error <3e-7), actual force evaluation, shared/independent DR, nominal resampling, and partial-reset persistence. Formatting, Ruff and ty passed again.
- `UV_NO_SYNC=1 make check`: formatting, Ruff and ty passed.
- Initial migration focused regression suite: **306 passed**, one upstream Torch JIT deprecation warning, 38.67 seconds.
- The suite covered `test_mz2603`, `test_actuator`, `test_xml_actuator`, `test_entity`, `test_entity_data`, `test_domain_randomization`, `test_builtin_pd_actuator`, `test_actuator_builtin_group`, `test_auto_reset`, `test_sim_data`, `test_differential_ik_action`, `test_raycast_sensor`, `test_tactile_sensor`, and `test_viser_scene`.
- Command: `PYTHONPATH=src uv run --no-sync pytest` followed by those test file paths under `tests/` and `-q`.

Checks ran in this repository's independent environment with MuJoCo 4.0.1, MuJoCo Warp commit `ee10b56502eb4ff22633cad6f098b97a073df580`, Warp 1.19.0, and Torch 2.14.0+cu130.

## Source parity

`scripts/validate_mz2603_migration.py` compared three original CPU RobotEnv instances with three migrated GPU environments for 40 policy steps / 800 physics steps each, including changing targets and feedforward.

This parity check explicitly selects the historical source's 550 N / linear spring configuration. It was rerun after the SMR update and retained the results below. The new default 505.95 N / beta spring intentionally changes physical forces; the source parity figures are not a claim of equality between the two spring laws.

- Maximum position difference: **3.6694747806986783e-7 rad** (tolerance 3e-5).
- Maximum velocity difference: **7.656320813186762e-6 rad/s** (tolerance 1e-3).
- Machine-readable result: [migration_parity.json](migration_parity.json).

## Recorded-command open-loop replay

The position/velocity reporting update reuses the unchanged SMR-spring `trace.npz` and checks its bag hash and joint order. All previously published joint-position, endpoint-pose, and sim-minus-measured joint-velocity statistics remain exactly unchanged. The three velocity RMSE arrays were independently recomputed from the exported CSV. `tests/test_mz2603_replay.py` passed: analytic endpoint linear/angular velocity agrees with centered pose differences (1e-9 m/s and 1e-8 rad/s absolute tolerances) in the fixed base frame.

[41waist_effort/REPORT.md](41waist_effort/REPORT.md) contains the updated SMR-spring joint and endpoint results for 36.940 seconds. Only the initial measured state initializes simulation; later measured samples are used for scoring, never feedback correction. The updated replay uses Torch 2.14.0+cu130; exact spring parameters and runtime metadata are in `41waist_effort/metrics.json`. The original 550 N / linear replay (Torch 2.14.1+cu130) is preserved at [41waist_effort_linear550/REPORT.md](41waist_effort_linear550/REPORT.md).

The endpoint reference is forward kinematics of measured joints under the same model, not independently measured Cartesian ground truth. `/target_pose` ordering and TCP definitions remain unconfirmed and were not assumed. The default spring parameters now match the saved SMR implementation; motor limits, control scheduling and coordinate conversion still follow the migrated mjlab configuration. Parameters were not fitted to this recording, and DR is disabled for accuracy replay.

These are focused compatibility, numerical parity, and replay checks. Full downstream policy training, convergence, and large-batch throughput have not been evaluated.
