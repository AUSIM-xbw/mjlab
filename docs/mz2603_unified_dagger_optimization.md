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

## Executed recovery and tracking-only Control

To supervise an assisted run, replace `--dagger` and
`--dagger-sha256` with `--recovery` and `--recovery-sha256`. This selects
the separate Teacher recovery archive and checks the ownership transitions,
executed axis masks, pre-limiter proposal and applied receipt. Only
Teacher-owned full-period tracking actions with valid reference labels
become targets. The learner receives the archived Student observation and
can optionally supervise its matched IK event and reference. Each accepted
recovery row supplies single-decision supervision. Use the parent
checkpoint SHA from the assisted collection.

The Train 329 assisted run at
`pilot/training/recovery-round1-train329/` supplied 1,068 tracking
decisions and 17,088 pre-limiter action-axis targets. Its two arms each
completed 128 updates. The mixture used 8,192 recovery row visits. Archive
ownership, clock joins and output counts were audited within
`pilot/training/recovery-round1-paired/`.

Both arms completed the same three independent Validation recordings. With
recovery examples, fitted left/right position error changed from 198.05/195.98
to 183.95/191.35 mm. Orientation error increased from 22.68/18.09 to
25.29/20.97 degrees. Nominal limit ticks rose from 4,974 to 7,829 while physical
limit excursions and severe detachment stayed at zero. Each right-hand delay
fit was at the 150 ms search boundary. The single left-hand interior pair
was 143/115 ms. The recovery mix remains a diagnostic result. Raw waves and
the paired report are under `pilot/training/e3-recovery-round1-*`.

In an independent DAgger capture, `--student-tracking-only` selects rows
whose archived Student actually tracked and whose same-visited Teacher
action is valid. `--control-only` freezes Kinematic and Reference in both
arms, with action supervision on the same optimizer budget and matched
rehearsal rows. These options isolate the change in tracking action from
changes in IK admission or reference predictions. The independent E3
comparisons still generate their own physical states and histories.

Use `--reference-only` with `--student-tracking-only` for the matched
Reference experiment. The optimizer learns all four reference nodes through
the existing q, v and validity losses while Kinematic and Control are frozen.
For the same round-two archive, both arms ran 128 updates. Their sampled
indices were byte-identical to the corresponding Control-only arm. Twelve
Reference tensors changed and 33 other state tensors stayed bitwise equal.
The audits are in `pilot/training/dagger-round2-wide-reference-paired/`.

Both Reference arms completed all three independent Validation recordings.
At fitted delay, left/right position MAE was 78.72/77.75 mm for rehearsal
and 81.44/76.54 mm for the mix, with delays of 89/83 and 86/81 ms.
The parent's position MAE was 72.61/79.34 mm with delays 79/82 ms.
The mix increased nominal limit ticks from 652 to 1,130 relative to its
matched rehearsal arm. None had physical limit excursions. Rehearsal and
mix both had zero severe detachment. These measured tradeoffs leave the
Reference-only fit as a diagnostic. Scores and paired provenance are in
`pilot/training/e3-dagger-round2-reference-comparison.{json,md}`.

Round two collected 10,953 decisions across complete frozen Train recordings
713 and 512 under `pilot/training/dagger-round2-wide-tracking/`. The exact
same-state audit admitted 2,256 and 6,278 tracking decisions respectively,
covering 136,544 valid action-axis targets. The paired arms started at
`pilot/training/control-wide-response/checkpoint_0000492.pt` and used the
same five genuine rehearsal sources (325, 449, 697, 910, 1030) for 128
updates of 256 rows each. The mixture replaced 8,192 rehearsal rows with
DAgger visits covering 4,904 distinct captured decisions. In each arm,
33 upstream tensors were bitwise equal to the parent and 12 Control
tensors changed. Source and native asset hashes, actual sample indices,
checkpoints and the freeze audit are under
`pilot/training/dagger-round2-wide-tracking-paired/`.

Both round-two arms and the frozen parent completed all three independent
Validation recordings. At each run's fitted delay, left/right position MAE
was 59.80/55.98 mm for rehearsal and 65.77/65.02 mm for the mix, with
orientation MAE of 8.91/7.72° and 9.16/9.58° respectively. The parent
scored 72.61/79.34 mm and 11.81/9.25°. All side fits had an interior
minimum. The mix had 47 self-collision ticks above 1 mm and 570 nominal
limit ticks above 1 mrad, compared with 125 and 686 for rehearsal. Both
arms had zero physical-limit ticks and severe detachment. The mix improved
contact and nominal excursion counts relative to rehearsal, while rehearsal
had lower pose errors on both hands. These three Pilot recordings do not
determine formal model selection. Per-source results and raw waveform
provenance are under `pilot/training/e3-dagger-round2-wide-comparison.{json,md}`.

At a fixed 50 ms, the mean unsigned gap from the first Reference position
node to the command FK was 60.83/64.65 mm for the parent, 49.08/45.16 mm
for rehearsal and 51.83/49.29 mm for the mix. Command-to-measured gaps
ranged from 4.53 to 7.65 mm. Both trained arms had identical frozen IK
and Reference parameters. Their closed-loop feedback diverged, and the mix
recorded 978 braking ticks compared with 541 for rehearsal. Layered results
and their common scoring window are in
`pilot/training/e3-layer-attribution-dagger-round2-control.json`.

## Kinematic supervision at rejected Student decisions

Mid-trajectory continuity failures and startup position-bound failures have
different supervision needs. In Validation 0467, both trained Control arms
rejected all 80 startup events from 150 through 545 ms because the Student
waist pitch prediction crossed its position bound. The same-visited Teacher
admitted all 80 corresponding events using the archived actual receipts.
In Validation 1029, the mixed arm rejected 576 of 1,189 target events by
continuity alone in the 15.4–21.5 s window. Most violations were on left
arm joints 4 and 7.

Use `--kinematic-rejections` for an independent DAgger archive and matched
rehearsal. It supervises the native IK and elbow at the exact target event
when the Student rejected it and the Teacher candidate passes the same
admission rule against the captured Student history. The objective uses
only Kinematic losses with Reference and Control frozen. The Train 713 and
512 archive supplies 335 and 468 eligible decisions respectively, including
two with no action label. Another 1,432 matched Teacher solutions would
exceed the Student's single-event continuity gate. These remain evidence
for a separate temporal or reseed study. The exact audit is under
`pilot/training/dagger-round2-kinematic-rejections-paired-zero-update/`.

The first matched fit used 128 updates per arm, 256 decisions per update,
and a Kinematic learning rate of 3e-6. The mix replaced 8,192 rehearsal
visits and covered all 803 eligible rejected decisions. Each arm changed 12
Kinematic tensors, with 33 remaining state tensors bitwise equal to the
parent. The module and exposure audit is under
`pilot/training/dagger-round2-kinematic-rejections-paired/`.

The three independent E3 runs all completed. Rehearsal admitted 11,767
targets and the rejection mix admitted 22,106. Fitted left/right position
MAE improved from 191.59/190.83 mm to 152.16/158.36 mm. The parent was
72.61/79.34 mm. Relative to rehearsal, the mix increased nominal limit
ticks from 204 to 1,784 and self-collision ticks above 1 mm from 73 to 160.
The mix and rehearsal had zero physical limit excursions or severe
detachment. Some fitted delays reached the search boundary.

In Validation 0467 from 0.15 to 0.55 s, the mix admitted 10 of 80 events.
The parent and rehearsal each admitted zero. In Validation 1029 from 15.4
to 21.5 s, the parent admitted 1,186 of 1,190 events. The mix admitted 471
and rehearsal admitted 109 in that window. These results retain the startup
evidence and show a substantial loss of mid-trajectory coverage. The two
fits remain diagnostic. The comparison and time-window audit are at
`pilot/training/e3-dagger-round2-kinematic-rejections-comparison.{json,md}`
and `pilot/training/e3-kinematic-rejections-window-audit.json`.
