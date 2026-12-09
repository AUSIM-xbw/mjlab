# Unified Policy host and independent E3

The 200 Hz host owns arrival clocks, validity, measured initialization and
the native execution receipt. The neural input stays at 482 floats. The
separate `mz2603_measured_arm_angles` library calculates sin/cos at reset
using `forwardTargetPose` and `estimateThetaFromJoint`, the same geometry
calls in Express's measured seed path. It accepts the frozen 16-axis order,
does not solve IK, and carries no Teacher history. Initial accepted-IK
waist velocity is zero, matching the clearing of Express waist-motion
history at a measured seed. Subsequent Student waist velocities use its
own admitted predictions and the corresponding source-stamp interval.
An empty decision uses 5 ms for the current interval. Its previous-interval
field retains the time between the last two admitted IK events.

The most recent admissible target packet at each 5 ms decision fills the
latest slot. A batch of arrivals is consumed in receipt order and the
earlier usable targets can update the trusted pose for the jump check.
Only the latest slot can advance the Student IK state. The trace records
the last raw packet clocks and hand mask separately from the accepted input.
No-packet slots carry held geometry and zero validity bits. Missing hands
use the measured anchor latched on first loss. The runtime applies the
validated 90 mm and 30 degree raw-pose jump guard. Duplicate, backward and
future-clock inputs cannot advance history.

A raw target gap of over 40 ms since the last admitted Student event
causes hold or acceleration-limited braking. A 150 ms target timeout or a
feedback interruption reseeds the IK history from measured q and arm
angle. A stale feedback check uses 100 ms and requires a new measured
packet to recover. This reseed preserves the authoritative integrated
q/v/a from the previous native execution receipt. There is no Student
playback offset.

The independent predicted-IK gate checks position bounds, finite values,
nondegenerate elbow outputs and continuity. The pilot continuity rule uses
the velocity bound times the accepted-event interval with a 0.15 rad floor
and a 0.60 rad allowance at the measured seed. This is a provisional
admission threshold. Rejects do not advance the predicted IK history or
refresh watchdog time. Host hold and brake do not apply the model's
acceleration. The only executed action path is
`NativeAccelerationExecutor.integrate`. Braking retains the native
velocity and acceleration constraints and does not teleport nominal q.

## Running the independent comparison

Use the same resampled input and frozen asset/configuration files for both
actors. First run Teacher with the existing acceptance script in its own
process and environment. Then give that output to E3 as a comparison
artifact. E3 verifies the input and shared configuration hashes, initial
feedback and matching control grid and does not load the Teacher shared
library. Scene and geometry hashes are compared when recorded by the
Teacher run.

```bash
cmake -S controller-ik-source/offline -B artifacts/mz2603_unified_200hz/arm-angle-build \
  -DCMAKE_BUILD_TYPE=Release -DMZ2603_BUILD_DISTILLATION=ON -DBUILD_TESTING=OFF
cmake --build artifacts/mz2603_unified_200hz/arm-angle-build \
  --target mz2603_measured_arm_angles -j 5

uv run --with rosbags python scripts/mz2603_evaluate_unified.py "$INPUT" \
  --checkpoint "$CHECKPOINT" --executor "$NATIVE/libmz2603_acceleration_executor.so" \
  --teacher-run "$TEACHER_RUN" --out "$NEW_E3_DIR"
```

`--smoke-untrained --smoke-ticks 300` may replace the checkpoint and
limits the run to a clearly marked engineering smoke test. This mode seeds
small random predictions around one measured pose to exercise the
independent inference and execution path. It carries no model selection
claim.

## E2 diagnostic with recorded measured feedback

E2 advances Student IK history and the native execution receipt at every
5 ms decision. Its measured q/v and FK come from the matching row of the
completed, independently recorded Teacher physics run. The replay changes
neither the next measured row nor the initial conditions. Teacher output
commands and acceleration are kept for offline comparisons. The Student
does not receive those values in its observations or history.

```bash
uv run --with rosbags python scripts/mz2603_evaluate_unified_nominal.py "$INPUT" \
  --checkpoint "$CHECKPOINT" --executor "$NATIVE/libmz2603_acceleration_executor.so" \
  --teacher-run "$TEACHER_RUN" --out "$NEW_E2_DIR"
```

E2 verifies the source hash and recorded decision clocks. It reports
Student nominal command and applied action differences, limit excursions
and hand FK of Student and Teacher **commands** on the same clock. E2
command errors can expose nominal drift. Tracking and physical acceptance
must use E3 because E2 cannot measure the physical response to its actions.

The untrained smoke replay exercised 300 decisions each on Validation
stimuli 0365 and 0467. The Student executed 69 and 142 tracking decisions,
and the emitted traces preserve all 301 measured rows in both cases. This
check used random weights and intentionally exercised both ordinary receipts
and hold/brake behavior.

## Diagnosing Kinematic admission

Audit a completed `mz2603_measure_unified_history.py` Validation replay
with the same checkpoint and Validation packs.

```bash
uv run --with rosbags python scripts/mz2603_audit_unified_ik_admission.py \
  --history "$HISTORY_DIR" --packs "$PACK_ROOT/validation" \
  --checkpoint "$KINEMATIC_CHECKPOINT" --out "$NEW_GATE_AUDIT_JSON"
```

The initial pilot admitted 3,080 of 32,960 eligible events. Of the
rejections, 6,399 violated position bounds alone, 17,633 violated
continuity alone and 5,848 violated both. Every rejection failed at least
one of these two checks. The Teacher labels passed both when compared
with the Teacher's own preceding solutions. Their largest axis change
had a 95th percentile of 0.0181 rad and a maximum of 0.1225 rad. The
Student's largest candidate jump had a 95th percentile of 1.2479 rad in
autonomous replay. With Teacher history, the Student candidate still
exceeded the continuity threshold on 7,534 events. Replacing each
candidate with its Teacher label while retaining the Student predecessor
would still fail continuity on 17,671 events. This is consistent with
the history already occupying a different joint configuration.

The pilot's event source-to-receipt and receipt-to-decision times had
95th percentiles of 3.78 ms and 4.86 ms. There were 503 reset triggers and
one sequence of 215 rejected events, counting received target events.
The audit preserves the original thresholds and uses trajectory, pack
and checkpoint hashes to identify the compared evidence.

Scoring uses valid original 50 Hz targets on common scoring windows and
reports samples outside those windows and terminal failures. It computes
source-clock, fixed 50 ms and separately fitted delay errors. Waveforms
retain the raw policy prediction, selected and executed acceleration,
body command, measured state, timing and contact. Nominal and measured
position excursions are reported separately. The pilot uses the old
0.15 rad, 0.03 rad and 50 ms detachment criteria with the current physical
bounds. Five training-only Teacher runs yielded zero severe events across
27,893 decisions. Pitch contributed 2,861 near-bound, outward-command
decisions with a maximum measured–nominal gap of 0.0028 rad. The left and
right wrist Rz contributed two and seven decisions with maximum gaps of
0.0062 and 0.0501 rad. The other axes had no near-bound outward commands in
this audit.

In the 300-tick untrained smoke run on stimulus 0230, the host executed 248
tracking ticks, 2 braking ticks and 50 hold ticks in independent physics.
The trace captured 269 nominal limit-excursion ticks and 6 sustained Pitch
detachment ticks. The largest nominal violation was 0.170 rad. Measured
joint positions stayed inside the bounds and the run had finite feedback
throughout. These measurements validate the runtime and failure counters.
They describe untrained random weights and carry no tracking-performance
claim.
