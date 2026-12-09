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
In Validation 1029, the Control-only mix rejected 576 of 1,189 target events by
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

### Mid-trajectory continuity evidence

In the same 1029 window, the Kinematic mix had 570 continuity-only rejects,
127 position-only rejects, and 22 with both. The first 201 rejects before
18 s were continuity-only. Later position violations were all on right
arm joint 7. Using measured q as the gate anchor would have recovered 16
rejects and invalidated 338 original admissions. On the actual mix
observations and history, using the frozen parent Kinematic instead admitted
519 events, compared with 471 for the mix. On the original parent's
observations and history, all three Kinematic models admitted at least
1,182 of 1,190 events. Native Teacher IK was valid on all 1,190 mix states.
Against the archived Student history, each exceeded the one-step continuity
gate, with joint displacement up to 1.67 rad. This replay kept the original
executed receipts. Per-decision evidence is
`pilot/training/e3-kinematic-rejection-mechanism-validation-1029-v1.json`.

Frozen Train 713 and 512 have separate chronological evidence. Under the
same gate, a chain beginning at a locally admissible Teacher IK candidate
could reach 1,351 of 1,432 locally excluded candidates by consecutive legal
steps. Only 312 of those were within 64 control ticks of a feasible seed.
This supports carrying the Student history across optimization windows
while supervising valid upstream transitions. The Teacher-IK path establishes
feasibility on recorded feedback. Independent E3 is needed to measure learned
Student behavior. The exact Train joins, masks and chains are in
`pilot/training/kinematic-temporal-feasibility/train_713_512_gate_reachability.json`.

Reproduce the Train-only sampling plan with the exact prior rejection audit.
The plan records original decision rows, selected target indices and clocks,
verified consecutive edges, and feasible seed rows. It preserves trajectory
order and raw label provenance for chronological training.

```bash
base=artifacts/mz2603_unified_200hz
pilot="$base/pilot"
uv run --with rosbags python scripts/mz2603_audit_unified_kinematic_temporal.py \
  --audit "$pilot/training/dagger-round2-kinematic-rejections-paired-zero-update/audit.json" \
  --audit-sha256 94cd6ba2e608d32616c139a3033e40da18b48fd324a44217f45bdaf417e1f741 \
  --capture "$pilot/training/dagger-round2-wide-tracking/manifest.json" \
  --checkpoint "$pilot/training/control-wide-response/checkpoint_0000492.pt" \
  --frozen "$base/frozen_sources.json" \
  --selection "$base/train_widening_15_v1/selection.json" \
  --genuine "$pilot/combined_width_packs/manifest.json" \
  --out "$pilot/training/kinematic-temporal-feasibility/new_window_plan.json"
```

### Matched chronological Kinematic Pilot

The two captured Train sources contribute 803 pointwise-supervised decisions
and 9,602 adjacent Teacher IK edges in seven seedable chains. Five genuine
rehearsal sources contribute 54,449 edges. The loader verifies the original
rejection audit and the planned rows and clocks, then reconstructs the actual
target arrivals and measured feedback. Four timeout resets owned by the
previous recording policy are left to the newly replayed Student's own gate.

Both arms begin at the same Control-wide parent and update only Kinematic.
Each arm builds its own history in order from the measured initial posture,
keeps that history across 64-tick optimizer windows, and detaches the graph
every four ticks. Both use the same pointwise joint, elbow, and hand-FK terms.
The temporal arm adds a loss on the change in raw IK predictions between
consecutive selected target events. It scales joint increments by the original
source-time interval and each axis's speed limit. The first supervised window
sets the incremental loss weight to give it 15% of the pointwise gradient norm.
The loss still observes raw candidates when the Student's gate rejects them.
E3 evaluates both checkpoints independently with the unchanged gate and native
executor, on the same three Pilot Validation stimuli as the parent.

```bash
base=artifacts/mz2603_unified_200hz
pilot="$base/pilot"
native="${UNIFIED_NATIVE:?Directory containing the frozen native executor}"
trial="$pilot/training/dagger-kinematic-chronological-v1"
uv run --with rosbags python scripts/mz2603_train_unified_kinematic_temporal.py \
  --plan "$pilot/training/kinematic-temporal-feasibility/train_713_512_window_plan.json" \
  --plan-sha256 7fa6d57c39e5bebadc19f11c9f35bb6922fca023fba3470f9f2a7b0d092a0366 \
  --audit "$pilot/training/dagger-round2-kinematic-rejections-paired-zero-update/audit.json" \
  --audit-sha256 94cd6ba2e608d32616c139a3033e40da18b48fd324a44217f45bdaf417e1f741 \
  --capture "$pilot/training/dagger-round2-wide-tracking/manifest.json" \
  --checkpoint "$pilot/training/control-wide-response/checkpoint_0000492.pt" \
  --frozen "$base/frozen_sources.json" \
  --selection "$base/train_widening_15_v1/selection.json" \
  --genuine "$pilot/combined_width_packs/manifest.json" \
  --arm-angle-library "$base/arm-angle-build/libmz2603_measured_arm_angles.so" \
  --out "$trial"

for variant in pointwise temporal; do
  checkpoint=$(jq -er --arg variant "$variant" '.variants[$variant].checkpoint' "$trial/result.json")
  uv run --with rosbags python scripts/mz2603_evaluate_unified.py \
    "$pilot"/inputs/validation/*.npz --checkpoint "$checkpoint" \
    --teacher-run "$pilot/teacher/validation" \
    --executor "$native/libmz2603_acceleration_executor.so" --policy-device cuda:0 \
    --out "$pilot/training/e3-dagger-kinematic-chronological-$variant-v1"
done

compare="$pilot/training/e3-dagger-kinematic-chronological-comparison-v1"
uv run --with rosbags python scripts/mz2603_compare_unified_eval.py \
  --run "parent=$pilot/training/e3-pretrained-wide-response" \
  --run "pointwise=$pilot/training/e3-dagger-kinematic-chronological-pointwise-v1" \
  --run "temporal=$pilot/training/e3-dagger-kinematic-chronological-temporal-v1" \
  --out "$compare.json" --markdown "$compare.md"
```

The indices, per-window training logs, input hashes, realized exposure,
calibration, and checkpoint hashes are saved under the trial directory.
Both arms completed 203 updates with 64,051 planned temporal edges and the
same pointwise supervision. On replayed Train observations the pointwise and
temporal arms admitted 60,164 and 60,272 target events, respectively. The
calibrated temporal coefficient was `0.00764619`. Both changed 12 Kinematic
tensors, with the other 33 parameters and buffers bitwise equal to the parent.
The last 84 updates include only genuine rehearsal lanes as the captured lanes
had ended. The initial run's checkpoint carries the parent's split metadata.
Use the adjacent `training_inputs.json` and `training_indices.npz` to identify
its actual seven Train lanes. The trainer now stores both split records.
This is a Pilot with seven Train source lanes. Final selection requires
complete frozen Validation and a separate held-out Test attempt.

#### Independent physical results

The parent and both fits completed all three Pilot Validation episodes using
their own IK predictions, the native executor, and measured simulated feedback.
All fitted hand delays were interior optima. Position and orientation are
sample-weighted means on the same original target times. Delay is the median
of the three fitted delays per hand.

| Controller | 50 ms position L/R (mm) | Fitted position L/R (mm) | Fitted orientation L/R (°) | Delay L/R (ms) |
| --- | ---: | ---: | ---: | ---: |
| Native Teacher | 8.32 / 6.96 | 8.00 / 6.80 | 0.95 / 0.81 | 46 / 48 |
| Parent | 73.68 / 80.30 | 72.61 / 79.34 | 11.81 / 9.25 | 79 / 82 |
| Chronological pointwise | 77.90 / 81.65 | 76.82 / 80.49 | 11.87 / 9.26 | 81 / 85 |
| Chronological temporal | 74.88 / 80.53 | 73.76 / 79.22 | 11.52 / 9.06 | 84 / 88 |

| Student | IK admits | Measured limit ticks | Nominal limit ticks / peak (rad) | Self-collision ticks / peak (mm) | Severe detachment axis-ticks |
| --- | ---: | ---: | ---: | ---: | ---: |
| Parent | 30,852 | 0 | 283 / 0.1612 | 7 / 1.332 | 10 |
| Chronological pointwise | 30,757 | 0 | 348 / 0.0885 | 17 / 1.726 | 0 |
| Chronological temporal | 30,525 | 0 | 403 / 0.0404 | 10 / 1.560 | 0 |

Limit and contact counts use the fixed 1 mrad and 1 mm thresholds. In the
1029 continuation window, the temporal arm admitted 1,189 of 1,190 events.
The parent admitted 1,186 and the pointwise arm admitted 1,182. All rejects
there were continuity-only. In the 1029 startup window, admissions fell from
128 of 149 for the parent to 37 for pointwise and 25 for temporal. The 124
temporal startup rejects failed the Waist2 position bound, and the controller
spent 111 of 150 ticks in hold. All three arms rejected all 80 events in the
0467 startup window at the same position bound.

The incremental loss improved tracking relative to the matched pointwise
arm. At fixed 50 ms, both hands still had higher mean position error than the
parent. The temporal arm also had the longest fitted delays, fewer total IK
admissions and more nominal limit ticks than the parent. The 1029 startup
position-bound failure is distinct from the late continuity problem. This
pair remains diagnostic and neither fit advanced to full Validation or Test.
The primary JSON and fixed-window audit SHA-256s are
`b4e80e5491cfec962d375a587854c42c09b7f3286afbbabee38a33bbab2be277` and
`83580cc4d4724adc794e0195ba42700a7f2397d9e31ea1e7b10c350372e30a7d` under
`pilot/training/e3-dagger-kinematic-chronological-comparison-v1*`.

#### Startup waist pitch position errors

The three 0467 startup trajectories have identical 482-value observations
for all 80 target events in `[0.150, 0.550)` s. All three models predicted
Waist2 below the 0 rad position bound. The raw predictions missed by a median
of 20.67, 19.57, and 21.16 mrad for parent, pointwise, and temporal,
respectively. Measured pitch was around +1.68 mrad and the held IK was
+1.72 mrad. On the same archived physical feedback and executed receipts,
the frozen native Teacher produced an admitted matching IK event with
Waist2 at +1.717 mrad throughout both startup windows.

On the unchanged admission history, replacing only the rejected pitch with
the matched Teacher value recovered every startup reject in these windows.
This recovered 80 per model in 0467 and 21, 112, and 124 in 1029. Every
originally admitted candidate still passed. The counterfactual held the
original command receipts fixed. Independent E3 measures subsequent
closed-loop behavior.
The 1029 observation swap isolates the history effect. The temporal head
admitted 25 of 149 on its actual observations and 121 on the parent's
observations. The parent head admitted 39 on the temporal observations.
The mismatch in visited state and IK history amplifies an absolute
joint-position prediction error in this window.

Reproduce the pitch comparison using the original E3 trace, its own
checkpoint and the archived Teacher baseline. The common switches and
asset checks are in `scripts/mz2603_audit_unified_control_inputs.py`.

```bash
uv run --with rosbags python scripts/mz2603_audit_unified_control_inputs.py \
  --run "$E3_RUN" --checkpoint "$E3_CHECKPOINT" --inputs "$INPUT_1029" \
  --frozen "$base/frozen_sources.json" --frozen-sha256 "$FROZEN_SHA256" \
  --selection "$pilot/selection.json" --teacher-run "$pilot/teacher/validation" \
  --teacher-native "$native/libmz2603_distillation_native.so" \
  --arm-angles "$base/arm-angle-build/libmz2603_measured_arm_angles.so" \
  --ticks 420 --ik-boundary-window Waist2_Joint 650000000 1400000000 \
  --out "$NEW_AUDIT_JSON"
```

The six original audits are under `pilot/training/e3-waist2-startup-native-replay-v1/`.
The independent head-by-observation audit is
`pilot/training/e3-dagger-kinematic-chronological-startup-waist2-v1.json`.
Train 713 and 512 also contain the failure in actual captured Student
starts. Their startup segments provide 76 and 148 same-state Teacher
candidates that pass the full gate on the original history. Genuine Train
39 and 499 reproduce the response during fixed-feedback replay, while
1057 and 1042 have in-range Student predictions close to the same bound.
The Train coverage and hash audit is
`pilot/training/kinematic-temporal-feasibility/train_waist2_startup_coverage_20261209.json`.

#### Matched startup waist pitch training

The fitted arms share the Control-wide parent and 1,282 unique Train rows.
The material includes 224 captured startup rows, 749 genuine startup rows,
and 309 interior rehearsal rows. Both arms visit the same 12,288 examples
over 96 AdamW updates. Only the last affine row and bias for Waist2 receive
gradients. The two saved checkpoints preserve 43 other state tensors, the
remaining 19 affine outputs, and the original 482-input policy architecture.
The native runtime gate and executor are used for every independent E3 run.

The pointwise arm uses the native Waist2 position label. The treatment adds
a squared lower-bound violation term when the Teacher label is within 20 mrad
of the lower bound. Calibration targets 15% of the pointwise gradient norm
on the initial Train examples, which yielded a coefficient of `0.33637184`.
The models leave the other 15 joint candidates and four elbow components
bitwise equal on identical input. Once the Student accepts different
candidates, its subsequent history and other predicted joints can differ.

| Fixed Train inputs | Parent underflow rows | Pointwise underflow rows | Treatment underflow rows |
| --- | ---: | ---: | ---: |
| Captured startup (224) | 224 | 195 | 105 |
| Genuine startup (749) | 386 | 315 | 235 |
| Genuine interior (309) | 0 | 0 | 0 |

On fixed recorded Train feedback with autonomous Student history, the
treatment raised startup admissions from 0 to 22 on Train 39 and from 0 to
10 on 499. On the near-bound control 1042, admissions fell from 150 for
the parent to 75 for the treatment. These replays expose why the measured
underflow count alone is insufficient for selecting a checkpoint.

```bash
coverage="$pilot/training/kinematic-temporal-feasibility/train_waist2_startup_coverage_20261209.json"
trial="$pilot/training/waist2-startup-row-paired-v1"
uv run --with rosbags python scripts/mz2603_train_unified_waist2_startup.py \
  --base "$base" --coverage "$coverage" \
  --coverage-sha256 1cf66baac212feaaddbe075e1b9ae1bd130e38f4410d5cfc065556a605ab44ed \
  --out "$trial"
```

The trial saves the actual sampled indices, per-update metrics, calibration,
and both optimizer checkpoints. Its `result.json` has SHA-256
`0bc3869b427ff1e6dfaf375e46b39eb98d8092c0740502d71eea7cc736636f04`.

#### Startup waist pitch study in independent E3

Both arms completed all three Pilot Validation trajectories. The lower-bound
objective improved the paired position errors and overall IK admission count.
The two fitted models remained below the parent's performance and each failed
the 0467 startup gate throughout the `[0.150, 0.550)` s window.

| Student | Fixed-50 ms position L/R (mm) | Fitted position L/R (mm) | IK admissions | Nominal limit ticks / peak (rad) |
| --- | ---: | ---: | ---: | ---: |
| Parent | 73.68 / 80.30 | 72.61 / 79.34 | 30,852 | 283 / 0.1612 |
| Row pointwise | 137.93 / 141.84 | 136.31 / 139.65 | 18,675 | 4,278 / 0.0233 |
| Row lower-bound | 112.06 / 116.56 | 109.00 / 113.92 | 23,524 | 8,341 / 0.0357 |

Teacher fixed-50 ms position errors are 8.32 and 6.96 mm. Some row-model
delay fits landed on the upper search boundary. The common interior set has
one left-hand episode and two right-hand episodes, so the fixed-50 ms scores
provide the direct three-episode comparison.

In 0467, the lower-bound fit advanced the first admitted event from 0.620 s
to 0.555 s. In 1029, it advanced the first admitted event from 0.400 s to
0.315 s. The 1029 startup window subsequently admitted 17 of 149 events,
compared with 21 for the pointwise arm and 128 for the parent. Late in 1029,
the treatment admitted 783 of 1,190 compared with 196 for pointwise and 1,186
for the parent. Earlier initial admissions were followed by sustained rejects.

The 4,278 and 8,341 nominal limit ticks in the fitted arms all occurred at
the Waist2 lower bound. The treatment accounted for 6,320 such ticks in
1029 with a longest continuous run of 6.35 s. All three controllers had zero
measured limit excursions. The fits had zero contacts deeper than 1 mm and
also spent less time tracking. These results keep both fits at Pilot status.

In the late 1029 prediction replay, all three heads admitted 1,186 of 1,190
on the parent's own observations, with zero Waist2 lower-bound violations.
On the treatment's exact observations, the parent head admitted 1,180 and
the treatment head admitted 783, with 400 Waist2 predictions below the
gate. On the pointwise arm's observations, even the parent head admitted
only 425. Both the changed visited state and the fitted Waist2 response to
that state affect admission. The fixed-history swap is saved in
`pilot/training/e3-waist2-startup-row-late-head-context-v1.json`.

The comparison and per-window audit are under
`pilot/training/e3-waist2-startup-row-comparison-v1*`, with JSON SHA-256s
`8fccc3b3dd49d1233932823a1ef1e60b85ea1eced2bdbc962bd92fcfbfc7ac82` and
`13671f4069015ff8029a0b36af4e3858c0eda7fa9c405882967792d7b3b0c863`.

## Larm4 lower-limit training coverage

The first 271 accepted genuine Train packs contained no measured Larm4
within 30 mrad of its physical lower limit, `−2.1817 rad`. The effective IK
lower bound is `−2.1293016874 rad`. At a 50 mrad physical margin the corpus
had 23 outward-motion decisions with positive executed Teacher correction.
Only six had both measured and nominal outward velocity, and they were in
779, 993 and 590. The ranked source and clock audit is in
`formal_study_v1/train-larm4-lower-coverage/` at result SHA-256
`422c0fad71961ddf36bb108ba76dbc5adfca717085d8003e5490ea7a81c87c9c`.

Three independent Student captures on those frozen Train inputs used the
same Control-wide parent as the 31-source E3 baseline. They executed and
committed all 37,764 decisions. Their matched native Teacher produces only
counterfactual labels. The loader verifies each frozen stimulus, exact
receipt join, native action/Reference masks, and IK event match. Only the
student native execution receipt advances the independent physical state.

| Train | Min measured Larm4 margin (mrad) | Measured within 30 mrad correction rows | Nominal near-or-below-limit correction rows | Unique rows across both conditions |
| --- | ---: | ---: | ---: | ---: |
| 779 | 88.76 | 0 | 0 | 0 |
| 993 | 0.00 | 87 | 20 | 104 |
| 590 | 0.00 | 62 | 205 | 253 |

The scored conditions use axis-wise valid native tracking, the Student in
tracking, positive native acceleration of at least `0.5 rad/s²` and outward
velocity of at least `0.05 rad/s` in the measured or nominal coordinate for
that condition. The nominal band ends 1 mrad above the physical bound. Of
149 measured-near-limit tracking rows with a positive native correction,
the learner proposed the wrong sign on 42 and less than half the native
amplitude with the right sign on 42 more. The broader union has 357 actual
row indices, recorded without resampling.

In 590 the archived post-step detachment rule reports 36 consecutive Larm4
axis-ticks in `[13.090, 13.270)` s. The nominal position reached `0.2293 rad`
below the physical lower bound. All 36 steps had matched positive native
tracking labels. Mean native counterfactual, Student raw and executed
acceleration were `10.77`, `2.44` and `2.44 rad/s²` on the same decisions.
The two execution paths are evaluated at the same preceding q/v/a, and the
Student remains the actor throughout. The records provide positive and
negative Train examples for a subsequent matched supervision study.

The full physical receipts and labels are in
`formal_study_v1/train-student-larm4-lower-dagger-v1/`. The joined capture
manifest SHA-256 is
`1c0d6b745b556b72531198c35d164108f8a5405c8bf5f3b3f481a2b2b32cd19a`.
`actual_student_coverage.json` contains separate visited, outward, label-valid
and positive-correction populations. `larm4_candidate_rows.json` preserves
the row indices and exact severe interval evidence.
