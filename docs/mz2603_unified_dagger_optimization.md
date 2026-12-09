# Unified DAgger same-state supervision

The supervised entrypoint audits a same-visited capture against its frozen
Train membership, preparation manifest, genuine Teacher rehearsal packs
and parent checkpoint. By default it performs a zero-update audit. A
package marked as an engineering smoke can be audited for integrity but
never enters optimization. Validation and Test are outside both source
pools.

```bash
uv run --with rosbags python scripts/mz2603_train_unified_dagger.py \
  --frozen "$FROZEN" --frozen-sha256 "$FROZEN_SHA" \
  --selection "$CAPTURE_SELECTION" --selection-sha256 "$CAPTURE_SELECTION_SHA" \
  --dagger "$CAPTURE_MANIFEST" --dagger-sha256 "$CAPTURE_MANIFEST_SHA" \
  --genuine "$TEACHER_PACK_MANIFEST" --genuine-sha256 "$TEACHER_PACK_MANIFEST_SHA" \
  --rehearsal-ids $TRAIN_IDS --checkpoint "$PARENT_CHECKPOINT" --out "$NEW_AUDIT_DIR"
```

The audit verifies source and archive hashes, exact 5 ms decision/receipt
joins, the Student's actual measured q/v and preceding native applied
q/v/a in the stored observation, and the native Teacher's matching start
and previous acceleration. It reconstructs the Teacher's masks and
reference knots from the recorded native values and matches optional IK
labels to the event that the Student used. Disagreement stops the audit.

For a complete eligible capture, `--optimize --steps N --arm-angles
"$MEASURED_ARM_LIBRARY"` enables two equal-budget arms. Both start from
the checkpoint that actually visited the captured states and run the
same optimizer, number of updates and batch size. The rehearsal-only
arm samples genuine Teacher labels. The mixed arm preserves the common
rehearsal rows and replaces a configured number of positions per batch
with counterfactual rows. Each pool samples its sources uniformly, then
samples eligible decision rows uniformly within the selected source.
The report records configured source probabilities, exact source and
decision indexes, actual exposure, raw losses, gradient norm and
parameter step norm. `--mix-fraction` sets the replacement fraction.

For the genuine rehearsal arm and its common mixed rows, the parent
policy reconstructs the autonomous Kinematic history from each
recording's measured seed while replaying the recorded inputs. For
DAgger rows, the learner uses the exact captured Student observation;
its physical state and past applied command are kept as recorded. Action
loss is enabled only where the same-visited Teacher produced a valid
tracking label. `--auxiliary ik reference` adds the matched native
auxiliary supervision. Each sample is a single decision. The learner
does not integrate across DAgger rows or use their counterfactual actions
as consecutive executed Teacher commands.

The zero-update audit used the engineering capture from frozen Train 329
and genuine rehearsal packs 329 and 334. It verified 200 captured
decisions, including 199 with a valid action label and 3,184 valid action
axis samples. The checks rejected optimization on the engineering capture,
Validation and Test rehearsal IDs, and an incorrect manifest hash. Five
synthetic batches kept the same budget and common rehearsal rows. An
inference-only loss check on 12 captured rows confirmed that masked NaN
targets do not affect the action or auxiliary objectives. The audit is
retained under `artifacts/mz2603_unified_200hz/pilot/same-visited-zero-update-audit-v1/`.
No optimizer update or Stage 8 study was run for this verification.
