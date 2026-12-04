# SMR gas spring alignment and external DR — 2026-12-01

The default spring now uses the saved SMR controller configuration: 1011.9 N total / 505.95 N per strut, beta-CDF engagement with alpha=4.191686553598485 and beta=10.116712843697588, over pitch [0.0003817037133890293, 0.025] rad. Source snapshot hashes are recorded in the robot's `PROVENANCE.json`.

This matches the SMR spring force and engagement law. The physical force acts through the existing gas tendons; recorded feedforward remains unchanged and is not compensated a second time. The 1 ms physics, 200 Hz waist target updates, 120 Nm motor limits and CAD transmission remain the migrated mjlab configuration. This is not a claim of full SMR controller equivalence.

GPU evaluation uses an 8193-point CDF table generated once at initialization. A 100001-point comparison against SciPy passed with absolute error <3e-7; runtime interpolation stays on device. Nine targeted MZ2603 tests passed, including actual spring force, per-environment DR, nominal resampling without drift, and partial reset persistence. Formatting, Ruff and ty passed. Historical source parity was rerun with an explicit 550 N / linear configuration and still passed.

## Recorded-command replay (DR disabled)

Both reports use 36.940 seconds and 1846 measured timestamps. Values below compare simulation with measured joints or their same-model FK, not command tracking.

| Metric | Previous 550 N / linear | SMR 505.95 N / beta |
|---|---:|---:|
| Waist yaw RMSE, degrees | 0.1637 | 0.1633 |
| Waist pitch RMSE, degrees | 0.8148 | 0.8041 |
| Waist pitch P95, degrees | 1.5410 | 1.7875 |
| Waist pitch maximum, degrees | 2.9361 | 3.2058 |
| Waist roll RMSE, degrees | 0.0957 | 0.0957 |
| Left endpoint position RMSE, mm | 10.608 | 11.160 |
| Right endpoint position RMSE, mm | 10.683 | 11.228 |

Spring alignment slightly reduces pitch RMSE, but does not improve every accuracy measure: pitch tail errors and endpoint position RMSE increase. No parameters were fitted to this recording. The old run used Torch 2.14.1+cu130 and the updated run 2.14.0+cu130 with identical pinned physics dependencies, so this table is a comparison of recorded runs, not a fully isolated numerical ablation.

- [Updated complete report](41waist_effort/REPORT.md)
- [Preserved previous report](41waist_effort_linear550/REPORT.md)
- [Architecture and DR usage](../docs/mz2603.md)

## Task-owned spring torque randomization

`gas_spring_force` can be registered as a reset or interval EventTerm. It supports uniform/log-uniform/Gaussian sampling, scaling or adding to nominal force, absolute force samples, shared or independent strut draws, and nonnegative force bounds. Gaussian range parameters are mean and standard deviation; bounds clip samples rather than resampling.

At a fixed pose, scaling both axial forces by the same factor scales the full spring generalized torque by that factor. Independent draws model asymmetric springs. This preserves geometry and the beta engagement curve; it does not inject an unrelated constant joint torque. Sampling remains external to the actuator, and existing numeric buffers update in place without rebuilding simulation.
