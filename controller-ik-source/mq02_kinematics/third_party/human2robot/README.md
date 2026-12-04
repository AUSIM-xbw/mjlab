# Human2RobotRetarget core

Snapshot of the four-module library used by the local human2robot-retarget Skill,
with a local per-arm activation extension. SOURCE.json preserves the original
source location and SHA-256 for every copied file; local_patch records the modified
files and their current hashes. The PICO adapter lives outside this directory.
No BVH/CSV readers or offline executables are required at runtime.

The local extension carries ArmEnableMask through motion, constraints and analytic
input, skipping disabled EE transforms and SEW computation. The default mask enables
both arms, preserving the original dual-arm API behavior and geometric algorithms.
Both-disabled input returns no constraints or IK input. Update provenance whenever
these files change and run both model retarget tests and both sampling-mode node
integration tests; do not overwrite the original source hashes with local hashes.
