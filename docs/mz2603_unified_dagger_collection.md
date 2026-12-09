# Unified Policy same-visited-state DAgger collection

The launcher collects candidate same-state supervision from frozen Train
stimuli. It runs the normal independent Student policy and native
executor in the physical environment. The Teacher receives the same
measured feedback and raw received target packets at every 5 ms decision.
After the environment steps, the Teacher receives only the applied
Student q/v/a receipt. The adapter verifies that this receipt becomes the
next Teacher nominal q/v and previous acceleration. The Teacher proposal
is saved beside the Student execution so the actor's policy and history
remain independent.

## Inputs and outputs

The command requires the previously frozen source manifest and the
prepared resampling selection, each pinned to its known SHA-256. Every
requested ID must belong to Train and match both manifests. The collector
also checks the original recording and resampled stimulus hashes before
starting the physical world. It uses a joint BC or joint rollout
checkpoint from the Unified Policy contract.

```bash
uv run --with rosbags python scripts/mz2603_collect_unified_dagger.py \
  --frozen "$FROZEN_SOURCES" --frozen-sha256 "$FROZEN_SOURCES_SHA256" \
  --selection "$PREPARED_SELECTION" --selection-sha256 "$PREPARED_SELECTION_SHA256" \
  --ids "$TRAIN_ID" --checkpoint "$JOINT_CHECKPOINT" --native "$NATIVE" \
  --out "$NEW_COLLECTION_DIR"
```

The manifest records the checkpoint, selected raw and resampled inputs,
configuration and native library hashes, file sizes and per-trajectory
quality counts. Trajectory archives keep these fields separate.

- `student_execution.npz` keeps the exact float32 482-value observations,
  Student IK history and predictions, target and decision clocks, modes
  and guards, measured state, body commands, and raw, selected and
  executed acceleration. It provides the original absolute target clocks
  and the relative clocks for the resampled events released to the host.
  The time origin is stored in the archive.
- `teacher_counterfactual.npz` contains the same-visited Teacher proposal,
  per-axis action and tracking masks, raw and exactly timestamp-matched
  reference knots, current IK/elbow masks, and nominal q/v/a audit
  fields. Join by `decision_ns` and `execution_sequence`. The
  `teacher_ik_events.npz` file retains native event IDs, source stamps,
  status, residuals and angle/position values for every received event.

The collection contract is `unified_dagger_same_visited_v1`. Every record
declares `genuinely_executed_teacher=false` and
`eligible_for_teacher_nominal_rollout=false`. A Teacher proposal at each
successive Student state provides a same-state target. The multi-step
rollout trainer requires contemporaneous commands from executed Teacher
rollouts, which have a different dataset contract. Incomplete episodes,
uncommitted terminal steps and engineering smoke runs are marked
ineligible for optimization. The collector runs only inference.

Use `--smoke-ticks 200 --device cpu` for a bounded engineering collection
with 200 decisions per chosen Train trajectory. The engineering cap is
400 decisions. This entrypoint performs raw collection. Recovery event
selection, hand-back and a matched-budget DAgger training study require a
separate round protocol.

The 200-decision verification used frozen Train ID 329 and the 128-update
joint BC checkpoint. The Student ran 132 tracking, 20 braking and 48 hold
decisions. The shadow Teacher committed all 200 transitions and produced
3,184 eligible action-axis labels, 12,288 reference knots and 3,044 IK-axis
labels. Its proposal differed from the actual applied acceleration on
3,179 of the action-axis label samples. Replaying the measured feedback
and arrived targets with an independently initialized Student reproduced
all 200 input vectors, raw actions, modes and native q/v/a receipts
bit-for-bit. The collector rejected a Validation ID and a wrong manifest
checksum, and the executed-Teacher data loader rejected the DAgger file.
The smoke evidence is under
`artifacts/mz2603_unified_200hz/pilot/same-visited-engineering-smoke-v1/`.
