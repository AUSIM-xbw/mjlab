# Unified Control oracle diagnostic

This Phase 5 command evaluates the isolated Control network with native
Teacher IK and references in a live 200 Hz mjlab simulation. Its output
is tagged `control_oracle_assisted_diagnostic`. The Tracking Policy's
autonomous acceptance gate continues to use the separate E3 entrypoint.

## Per-tick contract

1. Read q/v and hand FK from the current physical world. Release only
   original target events that have arrived by this decision. The native
   Teacher sees the same raw event batch and q/v as the acting host.
2. The Teacher adapter checks its pre-command nominal q/v and previous
   acceleration against the preceding executed receipt. On the initial
   decision these values are measured q, zero command v and zero a.
3. The oracle supplies the Control network with the previously admitted
   native IK history, current native IK and elbow, and four native
   reference q/v/validity knots. The same arrival-host slot rule, source
   stamp, hand mask and held-value rules as in pretraining select the IK
   values. Match reference knots by their integer time stamps. Complete
   missing q knots with the held/current IK q and set missing v and
   valid bits to zero. The native solver's proposed acceleration is
   retained for same-state comparison.
4. Run only `UnifiedPolicy.predict_control`. Each tracking axis must have
   at least two valid Teacher reference knots. An axis without matching
   references brakes or holds. The regular host still applies its target
   admission, freshness, and hold/brake guards. The independent native
   executor integrates the selected acceleration for 5 ms, computes
   effort and emits the applied q/v/a receipt.
5. Apply that receipt to mjlab. After the physics step, commit its q/v/a to
   the native Teacher with the ABI's independent execution path. The
   Student endpoint uses the physical clock. The Teacher endpoint is 25 ms
   earlier on its existing reference clock. The adapter validates both
   clocks and changes only the endpoint stamp for the Teacher commit. The
   next label calculation then uses the actual applied acceleration and
   the executed nominal q/v.

The waveform includes target arrival and source clocks, measured q/v/FK,
Teacher IK events/statuses, original and matched knot clocks/values/masks,
the learned raw and selected acceleration, the executed q/v/a/effort,
the shadow Teacher's proposed acceleration, and which axes used the learned
action. `receipt_committed` tracks successful commits and terminal reasons
are preserved. The command is inference-only. `SameVisitedTeacher` can
also be used by a separate DAgger actor to record labels and import its
applied receipts, independently of the oracle-assisted Control path.

## Running the diagnostic

The native paths must point to the frozen streaming Teacher and acceleration
executor builds. The supplied learned checkpoint must come from isolated
Control training. `--teacher-run` can point at an independently executed
Teacher baseline for physical endpoint comparisons on the same stimulus.
Use `--max-ticks` to run a matched prefix for screening. The report records
the requested length and the complete stimulus length.

```bash
uv run --with rosbags python scripts/mz2603_diagnose_unified_control.py "$INPUT" \
  --checkpoint "$CONTROL_CHECKPOINT" \
  --teacher "$NATIVE/libmz2603_distillation_native.so" \
  --executor "$NATIVE/libmz2603_acceleration_executor.so" \
  --teacher-run "$TEACHER_RUN" --out "$NEW_ORACLE_DIAGNOSTIC_DIR"
```

`--smoke-untrained --smoke-ticks 300 --device cpu` replaces the trained
checkpoint for engineering checks. The 0365 smoke ran 300 live decisions,
including 299 tracking decisions on every axis, and committed all 300
receipts. All 19,136 declared knots matched the reference grid and were
finite. The applied acceleration differed from the Teacher proposal on
all 4,784 tracking axis samples. Each successive Teacher q/v/a start
matched the previous acting receipt bit-for-bit. This is a verification of
the execution and labeling contract using random Control weights.

A synthetic 230 ms dual-hand dropout from the same stimulus exercised
braking, hold, measured reseed and the target jump guard across 240 live
decisions. A recovery stimulus that returned to the measured reseed pose
resumed tracking for all 80 decisions after 800 ms, while the original pose
after the dropout triggered the jump guard. Both traces committed every
receipt and applied zero Control actions while both hands were missing.

## Validation 0365 paired checkpoint prefix

The two Control checkpoints each had 492 optimizer updates. Both executed
the same first 1,600 decisions (8 s) from the frozen Validation 0365 stimulus.
Each run had 1,592 all-axis tracking decisions, seven braking decisions and
one hold. The adapter verified all 1,600 receipts, the physical feedback
clocks and exact nominal q/v/a continuity. The Teacher, baseline and
response runs had zero severe detachment, limit excursions above 1 mrad,
or self-contact penetration above 1 mm on this window.

| Controller | Action RMSE vs own same-state Teacher (rad/s²) | Fitted delay L/R (ms) | Fitted mean position L/R (mm) | Fitted mean rotation L/R (deg) |
| --- | ---: | ---: | ---: | ---: |
| Native Teacher | — | 48 / 47 | 8.40 / 2.99 | 1.34 / 0.60 |
| Baseline Control with oracle | 0.6183 | 50 / 46 | 14.10 / 6.06 | 2.08 / 1.27 |
| Response Control with oracle | 0.9676 | 53 / 46 | 21.47 / 8.73 | 2.90 / 3.23 |

Action errors use all 25,472 tracking axis samples in each run. The
physical comparison uses 392 valid original target samples per hand.
Action errors are measured against the Teacher on each model's own visited
state. The baseline had lower action and end-effector errors on this
oracle-assisted prefix. Autonomous Validation and held-out Test claims
require the independent E3 pipeline.

Raw evidence is retained in `artifacts/mz2603_unified_200hz/pilot/training/`
under `control-oracle-baseline/` and `control-oracle-response/`.
`control-oracle-comparison.json` records their hashes and the same-window
physical health of the independent Teacher baseline.

## Same-state Control inputs on frozen Validation

The whole-trace diagnostic replays the parent Student's archived independent
E3 feedback and native execution receipts on all 31 frozen Validation
recordings. The native Teacher receives the original released target events
and the actual preceding nominal q/v/a. Substitutions are evaluated on the
archived observations after replay. They preserve the original history and
execution. With `--score-window-ns`, replay still starts at tick zero and
only the scoring domain is restricted to the half-open decision interval.

```bash
uv run --with rosbags python scripts/mz2603_audit_unified_control_inputs.py \
  --run "$E3_RUN" --checkpoint "$CHECKPOINT" --inputs "${stimulus[@]}" \
  --frozen "$base/frozen_sources.json" --frozen-sha256 "$FROZEN_SHA256" \
  --selection "$base/formal_inputs/validation/selection.json" \
  --teacher-run "$base/formal_validation/teacher/validation" \
  --teacher-native "$UNIFIED_NATIVE/libmz2603_distillation_native.so" \
  --arm-angles "$UNIFIED_ARM_ANGLE" --all-executed-ticks --out "$NEW_AUDIT_JSON"
```

The diagnostic verified the original Student Reference outputs and raw
acceleration before substitution. The maximum raw-action replay error was
`5.34e-5 rad/s²`. A q/v substitution replaces only valid native knots at the
matched integer clocks. The q/v-only contrast keeps Student validity and
current IK. An IK substitution replaces only finite native results on the
matched current event and observed hands. Unmatched axes and elbow components
retain the Student's actual current-node values.

Across 404,007 replayed receipts, 370,781 decisions supplied Student and
native Teacher tracking, or 5,932,496 common action-axis samples. Scores pool
these exact samples. During the Student's 7,039 braking and 25,137 hold ticks,
the native Teacher had valid tracking actions on 6,933 and 22,317 decisions,
respectively. Those decisions stay outside the tracking RMSE.

| Learned Control inputs | Pooled raw acceleration RMSE (rad/s²) |
| --- | ---: |
| Student | 7.8910 |
| Native Reference q/v only | 4.7049 |
| Native Reference validity only | 7.8901 |
| Native Reference q/v and validity | 4.7044 |
| Native current IK and elbow only | 7.7252 |
| Native current IK, elbow, and Reference | 4.6671 |

The q/v-only substitution reduced action RMSE in every recording. Student
Reference q/v errors on the matched native tracking knots were 0.255 rad
and 1.041 rad/s. Three high-error clean windows (0716 left, 0673 right,
0726 left) had 100 common tracking ticks apiece and no preceding or in-window
IK rejection. Their arm-only q/v contrasts were 5.65→3.28, 6.60→4.26, and
7.93→4.14 rad/s². The moving low-error 0250 comparison went 2.09→1.67 rad/s².
The same-state acceleration contrast measures a change in one-step error;
independent physical E3 measures end-effector tracking over the trajectory.

The complete report is
`formal_study_v1/validation-parent-same-state-control-full-v2/report.json`
(SHA-256 `e85cd3c901733661c2dd50759be2c8e37d8cfa7eb95ee45c327801ccc4e71f8a`).
The scored windows and original prefix lengths are in
`formal_study_v1/validation-parent-same-state-clean-windows-v1/`.

## Train-only controller and Reference factorial

The separate Train 713/512 capture retained the same parent and actual
receipts. Compare Native MPC and learned Control using either the Student or
Teacher Reference on the same four integer-clock knots. The learned cells
hold the Student's current IK and validity probability fixed. Native MPC
uses the same exact q/v/a start and the four-knot counts. The cold solver
reproduced warm native labels within `0.01 rad/s²` on 964 of 965 sampled
receipts; one complete decision was excluded. All four cells score the
remaining 15,424 common action-axis samples.

| Controller | Student Reference RMSE (rad/s²) | Native Reference RMSE (rad/s²) |
| --- | ---: | ---: |
| Learned Control | 6.938 | 4.810 |
| Native MPC | 5.907 | 0.000328 |

Setting the learned validity input to one changed these RMSEs by less than
0.001 rad/s². The result isolates two observed effects. The learned q/v
degrades the original MPC too, and the learned Control has residual error
even on matched native q/v. This Train capture lacks Student arm states
within 0.03 rad of a physical joint boundary. Near-limit corrective
supervision needs its own covered states and independent closure check.
The frozen script and detailed result are under
`pilot/training/train-control-reference-factorial-v1/`, with result SHA-256
`6aa7eb585fc02cc72ba394a2b680fb35195875f72003adba32edc189ebdce0e5`.
