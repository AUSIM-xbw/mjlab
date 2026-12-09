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
