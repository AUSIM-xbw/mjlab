# MZ2603 Unified Tracking Policy — frozen design and local execution goal

**Status:** new implementation on an isolated experiment branch. The Teacher at
`55af492238ad869ba2a7c7b573818cea8287bcab` has a six-trajectory acceptance
report in `configs/mz2603_teacher_20261208/VALIDATION.md`. The Student is not
yet trained, physically validated or deployed. The old Stage 1–3 code, data
contracts, reports and model archives are retained.

## Objective and boundaries

One policy replaces IK + MPC, at 200 Hz. Output is **16 absolute accelerations**,
in order waist yaw, pitch, left arm 1–7, right arm 1–7. Retain the validated
native integration/target_feedforward executor and MIT control. No online IK,
QP, MPC matrix, Teacher validity/state/command, GRU or attention in Student.
No RL or dynamics model in this phase. Do not add an explicit Student playback
delay or prediction horizon: the target window is all eight already-arrived
5 ms slots, oldest first, spanning 35 ms. The four auxiliary reference labels
retain their Teacher semantics only. Reproducing Teacher labels does not itself
prove a reduction in end-to-end latency.

The validated assets/configuration (including 13 ms arm/yaw actuator delay,
waist MIT 2000/50, pitch [0,0.8], wrist v/a 8/80) must remain unchanged. The
Teacher acceptance report is the authoritative configuration record. The
measured six-trajectory hand delays were 46–50 ms. Full dataset baseline is
still required. 50 Hz natural recordings may be interpolated offline to
synthetic 200 Hz; no claim of native 200 Hz Pico data.

## Fixed observation ABI

The tensor is [B,482], float32, physical units before normalization, all
histories oldest first. Joint names are explicit. Pose rotation 6D uses the
first two rotation matrix columns in column-major order. Completed hand poses
remain meaningful even if original validity is false. The runtime owns integer
source/arrival clocks, scheduling, stale feedback, missing-hand anchors,
admission, timeout, initialization and safety. Clocks are logged but not
features except two accepted-event intervals in seconds.

| Block | Slice [start:stop] | Shape | Width |
| --- | --- | --- | ---: |
| Target window | 0:160 | 8 × (L xyz/rot6d, R xyz/rot6d, original L/R valid) | 160 |
| Actual q | 160:224 | 4 × 16 | 64 |
| Actual v | 224:288 | 4 × 16 | 64 |
| Actual hand FK | 288:306 | 18 | 18 |
| Nominal q/v/a_prev receipt | 306:354 | 3 × 16 | 48 |
| Student IK history q | 354:466 | 7 × 16 | 112 |
| History validity | 466:473 | 7 | 7 |
| Last accepted elbow sin/cos | 473:477 | 4 | 4 |
| Last accepted IK waist v | 477:479 | 2 | 2 |
| Current and preceding accepted-event dt | 479:481 | 2 | 2 |
| Initializing/reseeded bit | 481:482 | 1 | 1 |

Normal current input uses the latest event available by the decision. The
host must produce finite completed inputs; absent event slots have false raw
validity and held values, not future interpolation. If a late batch contains
several events, define and audit causal handling in the runtime. IK history
slots hold the latest accepted Student prediction, including during missing
slots; validity marks new admissions. Reset from measured q and arm angle,
never Teacher q. Current admission must be Student-owned; this initial
implementation has a raw-presence gate for the normal static graph and a
separate `from_ik(..., admitted=...)` interface for a host rejection decision.

## Architecture

All three models: Linear → ReLU → two residual blocks (each two 512-wide
Linear layers with ReLU and identity Add) → output projection.

| Module | Input | Output | Trainable parameters |
| --- | ---: | ---: | ---: |
| Kinematic | 95 | 16 q + 4 elbow | 1,110,036 |
| Reference | 300 | 128 trajectory coefficients + 64 validity logits | 1,303,232 |
| Control | 918 | 16 absolute a | 1,529,360 |
| Total | 482 external ABI | 228 physical/auxiliary values | 3,942,628 |

Kinematic uses current completed target and raw validity (20), prior IK
state (25 = q16 + elbow4 + waist v2 + dt2 + initial1), actual q/v (32)
and FK (18). Reference uses target window 160, previous seven and current
IK q 128, their validity 8, elbow 4. It predicts a C1 cubic reference: each
joint's normalized initial q/v and three pairs of coefficients, scaled by
5 ms times velocity scale. Evaluate four q/v knots from the same curve;
reference validity is a logit head. The control module receives original
482, current IK/elbow 20, 192 reference values, 128 reference error features,
32 nominal-minus-measured errors and 64 position/velocity margins. It returns
the absolute acceleration with no deterministic MPC base action. Reference
and IK labels are auxiliary learning targets, not external runtime inputs.

The model constructor requires explicit training normalization buffers and
effective position/velocity bounds. They must be derived from Train and the
new native/physical assets, not from R8. Do not change the data layout without
a contract version change. Kinematic, reference and control methods permit
independent pretraining with Teacher intermediate labels; use the complete
Student graph for joint training and final physical evaluation.

## Code delivered remotely

- `unified/observation.py`: layout, packing, explicit recurrent state, held
  values and functional history/receipt replacement.
- `unified/model.py`: exact three-stage MLP, normalization, C1 reference
  parameterization and explicit derived control inputs.
- `unified/labels.py`: new four-node label packing by integer clock, not by
  index; malformed/unmatched nodes reported and excluded from validity
  supervision. Old ABI storage capacity 13 is not the new node count.
- `unified/losses.py`: masked IK, elbow, FK, reference, validity, consistency,
  action, finite-difference response, recovery, nominal rollout and aligned
  command-FK helper functions. Physical state is not a differentiable loss.
- `unified/sequence.py`: differentiable explicit self-history and optional
  nominal integration unroll, with activity and admission masks. It is a
  training primitive, not a physical simulator or complete event scheduler.
- `unified/export.py`, `scripts/mz2603_export_unified_policy.py`: strict
  checkpoint and fixed batch-1 ONNX graph export.
- `configs/mz2603_unified_policy.yaml`, `tests/test_mz2603_unified_policy.py`:
  frozen dimensions, default training knobs, tests to execute locally.

Checkpoints must store `policy_contract: unified_markov_200hz_v1`,
`joint_names`, `policy_state_dict`, expanded config, normalization/bounds
in the state_dict, source hashes, optimizer/step, split and exposure audit.
Export only selected new-contract checkpoint. Do not reuse R8/S4 weights.

## Loss and stage policy

Normalize by Train physical scales; mask invalid labels **before** differences
or FK. Base weights: action 1, IK .3, elbow .1, elbow unit .01, IK FK
position .1/rotation .1, reference q .5/v .3, validity .05. These are starting
values, not experimentally established. Recalibrate gradient norms with the
new network and new Teacher. Add reference consistency, control-response,
recovery, command FK, delay-aware nominal FK and rollout (total initial .15)
by phase. Response uses the actual new Teacher's full derivative vector on
identical state/reference/history and perturbs nominal q/v including all
derived features; no old cross-axis-zero assumption. Use valid finite
differences and cold/warm parity checks. Report saturation/one-sided cases
separately. For actual joint and task tracking, log independent physical
scores; without differentiable physical dynamics do not add detached metrics
to the optimization objective. Align nominal FK to a fixed command-clock
delay, separate from actual end-to-end delay.

## Codex GOAL — complete integration, verification and first training study

**Goal:** complete the new 200 Hz Unified Policy implementation from this
branch, locally validate every contract and run a meaningful staged training
study on the RTX 4090. Deliver a reproducible report and a validated commit.
Do not change the frozen architecture merely to achieve faster training;
do not promise the design meets Teacher accuracy before measured evaluation.

### A. Inspect, test and finish integration (blocking)

1. Pull the experiment branch. Inspect git status and preserve the new Teacher
   on main and all archived results. Run
   `uv run python -m pytest tests/test_mz2603_unified_policy.py -q` and
   relevant native, Python, lint/type tests. Fix implementation bugs before
   training. Confirm exact parameter count and all shapes, gradients into
   all three modules, explicit state across chunks, padding, rejection,
   resync, short reference, NaN masks and CPU/GPU parity. Audit the initial
   waist-velocity/arm-angle state against current Express IK source; record
   any correction to the state contract. Verify C1 reference representation
   against actual Teacher nodes, including attainable precision and numeric
   scaling. If it is a bottleneck, report a controlled comparison, not a
   silent architecture change.
2. Build a new causal 200 Hz Student observation/runner and dataset adapter.
   Do not use old `commands.py`/legacy attention/80 ms constants for the new
   policy. Reuse tested pose encoding, missing-hand anchors, native executor,
   FK and clock utilities where valid. Explicitly map joints by name. Keep
   raw original validity separate from completed finite poses. Verify the
   first frame, all missing/one missing hands, delayed/multiple arrivals,
   out-of-order/duplicate stamps, >40 ms gaps, >150 ms timeout, stale feedback,
   target jumps, reseed and recovery. No new event must not silently refresh
   a watchdog or IK history. Define deterministic pad/hold/brake using Student
   state only; do not run an acceleration through an invalid mode. Handle
   measured arm-angle initialization and candidate admissibility (finite,
   effective IK limits, continuity and safety) outside neural computation.
   Inference must not call Teacher; if a candidate is rejected, consistently
   use the held node or brake and do not admit its history. Ensure host
   clocks do not impose a new 25 or 35 ms playback delay. Use authoritative
   executed receipt q/v/a for next step, not raw predictions or stale labels.
3. Use `NativeAccelerationExecutor.integrate` in independent Student
   execution; `execute(TeacherTick,...)` is Teacher-dependent and unsuitable
   for E3. Check effective bounds, native time/effort and integration parity
   at 5 ms. Verify the existing differentiable executor matches new native
   tracking step on normal/saturated states before using it for rollout.
   Do not inject Teacher feedback or Teacher mode during E3. Teacher can
   run separately for labels; commit actual executed Student receipts to the
   labeling Teacher as appropriate. Distinguish raw solve, selected and
   applied acceleration; train on consistent pre-executor action and audit
   executed equivalence. Treat hold/brake/reuse states explicitly, not as
   ordinary valid tracking labels unless their independent semantics agree.
4. Add usable collection/training/evaluation CLI entrypoints for the new
   contract, using isolated artifacts e.g.
   `artifacts/mz2603_unified_200hz/`. Preserve old scripts and old traces.
   Use the actual new Teacher .so, config directory and assets from acceptance.
   New manifest/schema must include Teacher commit/config/library/asset hashes,
   resampling and raw source provenance, native joint order, control dt,
   reference clock/count, source and arrival stamps, original masks,
   admitted IK/arm angle, pre/post nominal and physical q/v/a, selected
   action, applied action, effort, status, safety, and execution history.
   Reject old manifests. Validate exact 4-node label packing against recorded
   per-axis reference origins. If declared nodes don't align with t-25 ms,
   investigate actual sampling timestamps/modes and explicitly mask/report;
   no rounding, shifting, or falsely labeling off-grid nodes as invalid.
   Teacher-only intermediate labels never enter autonomous Student forward.
5. Test static batch-1 ONNX export on random weights using the new checkpoint
   format (clearly mark test-only). Compare PyTorch and ONNX outputs including
   reference decoding and logits, on normal and missing-input histories. Try
   RKNN conversion where the installed toolkit is available; report unsupported
   ops or fallback, no claim of board 5 ms performance without board tests.
   Conversion feasibility is an early gate, full latency/quantization is later.

### B. Establish a reproducible data and evaluation baseline

6. Reuse existing frozen session-level split where possible; keep all derivatives
   of a source recording in its group. Use real 50 Hz recordings, offline
   linear xyz and SLERP 200 Hz synthesis, no bridging missing poses/long gaps,
   preserve raw timestamps and labels. No old Teacher actions or references.
   First generate a representative small full-trajectory pilot (Train and
   fixed Validation) and validate all traces and masks, then scale production
   toward the previously accepted six-hour Train cohort (subject to new
   quality gate). Re-evaluate new Teacher on the same frozen Validation and
   Test source sets; keep Test untouched for model selection. Record accepted,
   rejected and actual unique supervised examples, including failures.
7. E1 (same state), E2 (self nominal integral with recorded physical feedback)
   and E3 (fully independent physics) are distinct. E3 is the primary gate.
   Use same trajectories/initial conditions/physics as Teacher, all valid
   target samples and common score windows. Report each hand's identifiable
   fitted delay, aligned mean position and orientation error, fixed 50 ms and
   original-clock errors, plus physical limit excursions, nominal limit
   excursions/severe detachment, contact, completion, solver/actuator events.
   Recalibrate severe-detachment thresholds for current bounds and keep
   instantaneous nominal limit statistics. Do not hide unstable intervals
   by dropping them; report exclusions and their counts separately.

### C. Staged training study (after A/B pass)

8. Train Kinematic alone: IK q/elbow/FK, yaw/pitch and construct continuity;
   compare one-step Teacher history vs autonomous Student history over complete
   trajectories. Diagnostic Student IK + Native MPC is allowed only for
   isolation. Do not advance because open-loop loss alone is small.
9. Train Reference alone with correct Teacher IK history first, then Student
   history. Match q/v/validity and compare consistency. Train Control alone
   with correct Teacher reference, then add same-state response supervision
   with explicit perturbations; evaluate genuine independent physical closed
   loop with oracle references as a diagnosis and compare local derivatives.
   Teacher history/inputs in these controlled pretraining tests must be
   distinguished from autonomous evaluation. Identify failures before joint
   training.
10. Joint BC of all three networks using actual Student predictions and
    causal sequence histories. Start from complete episode reset, or carry
    actual state through chunks and detach only at BPTT boundary. Track
    real optimization exposure rather than sampled window count. Benchmark
    batch size and BPTT on the 4090. Use a representative pilot, then run the
    predefined formal budget of complete Train traversals. Report the exact
    budget, observed training throughput, seeds, optimizer and gradient
    clipping, and all checkpoint selection decisions. Complete the study once
    the planned evaluations and deliverables are in place. Record observed
    policy performance and any unmet physical acceptance targets.
11. Add multi-step nominal rollouts 4/10/20/40 steps and aligned command-FK
    objectives; verify differentiable receipts and loss gradients. Only use
    consecutive genuinely executed Teacher trajectories for rollout labels.
    Never treat DAgger counterfactual actions as an independently integrated
    Teacher sequence. Calibrate gradients per phase, retain ablations and
    select on E3. If nominal improves but E3 worsens, stop and diagnose.
12. Once joint BC and rollout have been evaluated, run targeted DAgger rounds
    with independent Student physical execution and a same-visited-state
    Teacher labeler. Maintain both actors' real histories, commit executed
    receipts, never overwrite Student inputs with Teacher intermediates.
    Include natural normal/fast/slow/waist motion, onset of error, near-limit
    behavior, actual Teacher recovery and hand-back. Audit distinct events,
    recovery coverage and actual optimization exposure. Compare same-budget
    controls before adding losses/sampling changes; do not repeat eight
    rounds blindly. If the pilot fails, diagnose and fix before scale-up.
13. Compare to the newly frozen Teacher on independent Validation: target
    about 50 ms or lower and aligned mean position/rotation not worse than
    Teacher, no unacceptable physical excursions, complete trajectories,
    severe detachment and collision not worse. Record uncertainties,
    remaining gaps and counterexamples. Only select the final candidate on
    Validation and evaluate Test once after freezing selection. Do not
    claim convergence merely because E1/E2 improves.

### D. Deliverables and integration

- Executable new pipeline and commands, regression/CPU/GPU/ONNX evidence,
  corpus manifests and hashes, training logs, exposure audits, actual loss
  scales/weights and selected checkpoint hashes, complete E1/E2/E3 metrics.
- Report pretraining, joint BC, rollout and DAgger separately; include
  paired Teacher comparisons and failures, no invented measured results.
- Record all unresolved blockers (data, native dependencies, hardware,
  operator conversion). If a phase is blocked, preserve evidence and
  provide exact next commands; do not silently substitute simulated results.
- Commit validated implementation and concise report on the experiment
  branch; only merge to main after local integration and tests pass.
  If physical performance is not accepted, clearly label the policy as
  experimental and keep the existing Teacher and prior results reproducible.
- Do not deploy to live hardware, begin RL, modify Teacher gains/assets,
  or expand to an 8M network without a justified controlled experiment.

The model and helpers in this branch are initial engineering implementation,
not a new policy performance result. Local validation and actual data/training
are essential before accepting the new controller.

## Remote implementation validation (2026-12-08)

Implementation commit: `570f3a413837da1b534c99dc35d536bb2fef537b`.

The seven new package source files and the unit-test file were reconstructed in an isolated CPU environment. Each local Git blob hash was verified against its remote file. The parent mjlab packages were stubbed only to avoid importing unrelated simulator dependencies; no implementation or test code was changed. With PyTorch 2.10.0+cpu, `python -m pytest tests/test_mz2603_unified_policy.py -q` returned **10 passed (1.89 s)**. The suite checks the exact 482-input/3,942,628-parameter contract, feature layout, C1 reference decoding, explicit history and padding, rejected/missing-event hold, action gradients to all three networks, Control-only response gradients and rebuilt errors, NaN-safe supervision, reference timestamp alignment, and nominal recurrence gradients.

Additional CPU checks passed: strict checkpoint round trip, rejection of an old contract, and numerical agreement of the six outputs before and after fixed batch-1 `torch.export`. The traced graph uses ordinary tensor/linear operators, including the explicit presence gate. This is **not** an ONNX/RKNN conversion result. ONNX, MuJoCo and CUDA were unavailable in that environment.

Codex must repeat tests in the full repository, integrate the actual 200 Hz native Teacher/executor and data pipeline, perform physical E3 closed-loop verification, and check the ONNX/RKNN conversion. No model training or real-robot deployment has been performed by this change.
