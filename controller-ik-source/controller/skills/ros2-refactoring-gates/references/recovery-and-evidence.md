# Recovery and evidence ledger

Use this checklist whenever a context window ends, a remote command is interrupted, or a gate must be resumed.

## Checkpoint fields

Record in the stage progress document:

```text
stage/status:
working commit:
fixed cumulative baseline:
adjacent attribution baseline:
container/image:
baseline workspace/install:
candidate workspace/install:
parameter path + SHA-256:
input bag/archive + SHA-256:
completed gates + report paths:
failed/inconclusive gates + diagnostic paths:
new/changed test targets and cases:
test contract/fixture paths + hashes:
baseline vs candidate test inventory:
next exact command:
last command exit/build marker:
```

## Resume procedure

1. Run `git status`, `git log -5`, and inspect the checkpoint before touching code or starting a container.
2. Verify that report inputs, executable hashes, parameter hashes, and container identity match the checkpoint. If they match, reuse the evidence.
3. Inspect process lists inside the reused container; stop only stale PIDs from the current test run. Never delete the verified container/workspaces to “start clean.”
4. Run only the first missing gate. Do not restart the entire matrix because a later documentation step was interrupted.
5. If a command is still running, poll its exit marker/log rather than launching a duplicate. Preserve partial logs as diagnostic artifacts.
6. After each hard gate, write its result and artifact path immediately. After a failure, write the classification and unchanged rerun command.

## Fast remote build recovery

The compile host may expose several old containers and host-side workspaces. Verify the exact container by full ID, image, status, and bind mount before running a build. A short ID is acceptable for Docker itself, but the full ID is preferred in nested `ssh` commands. Use one explicit `docker exec <id> /bin/bash -c '...'` invocation; avoid nested `bash -lc` plus unescaped pipes or regular-expression arguments because the local shell can consume them before Docker sees them. If the persistent workspace is missing, stop and restore only that workspace from the recorded source archive; do not rebuild or delete the image/container merely to obtain a clean build.

For an interrupted incremental build, inspect the process list and target artifact first. If no build is running and the source delta is already present, rerun only the affected CMake target. A successful target artifact does not replace the required stage gates; record the target result, then continue from the first missing gate in the ledger.

## Archive extraction rule

Use `tools/validate_and_extract_delta.py <archive> <existing-package-dir>` for every source delta. The archive must have exactly the `controller/` repository prefix and must include `package.xml`, `CMakeLists.txt`, and `include/mpc.h`. The tool rejects absolute paths, `..` traversal, non-canonical names, unsupported member types, missing package markers, and a missing extraction target before writing; it verifies the same package markers after extraction. Do not fall back to hand-written `tar --strip-components` variants when this check fails. Resolve the archive contents or target directory first, then rerun the single canonical command.

## Evidence naming

Use one result directory per stage and comparison, for example:

```text
/workspace/p1_10_results/stageN_ctest/
/workspace/p1_10_results/stageN_synthetic_behavior/
/workspace/p1_10_results/stageN_offline_business/
/workspace/p1_10_results/stageN_performance_round1/
```

Keep `build.log`, `build.exit`, `test-result.txt`, `report.json`, raw `.mpcout`/CSV files, `metadata.json`, `sha256.txt`, and a final `gate.exit` or decision field. Hash fixed `.mpcbin` inputs, manifests, runner/harness sources, outputs, and reports.

## Final review

Before committing, verify:

- fixed baseline and adjacent baseline are explicitly labeled;
- business and performance commands were run separately;
- online flaky results are labeled diagnostic, not silently discarded;
- every required output is present or listed as a coverage gap;
- every new test has a contract, registration, fixture hash, and full-suite result;
- baseline/candidate test-count changes are explained;
- plan/progress/gate-design/offline-design/stage report agree;
- `git diff --check` passes and unrelated untracked files are not staged.
