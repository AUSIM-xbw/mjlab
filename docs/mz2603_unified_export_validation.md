# MZ2603 Unified Policy export validation

> 历史复现资料。下文的模型、命令、Test 流程与阈值仅对应当轮实验。当前约定见 [AGENTS.md](../AGENTS.md)。

The graph qualification used a seed-2603 random checkpoint under
`unified_markov_200hz_v1` with 3,942,628 trainable parameters. Its filename
and manifest mark it as test-only. No training checkpoint entered this run.
The five inputs cover initialization, dual-hand tracking, each hand missing
in turn, and a held two-hand target. Held poses remain finite in every case.

The static ONNX graph has a float32 `[1,482]` input. Its six outputs retain the
acceleration, candidate IK position, elbow components, continuous reference
q/v and validity logits. ONNX Checker and ONNX Runtime's CPU execution provider
accepted the graph without an operator rewrite. The same PyTorch weights also
ran on CUDA. Toolkit2 2.3.2 then compiled the graph for RK3588 with
`do_quantization=False` and ran the in-memory build in the host simulator.
The Toolkit2 compiler selected FP16 and logged default FP16 tensor-type
warnings. Conversion completed without an unsupported-operator error.

| Output | ONNX Runtime vs CPU, maximum absolute error | CUDA vs CPU, maximum absolute error | RKNN simulator vs ONNX Runtime, maximum absolute error |
| --- | ---: | ---: | ---: |
| Acceleration (rad/s²) | 7.63e-6 | 8.11e-6 | 0.01828 |
| IK position (rad) | 1.86e-7 | 1.64e-7 | 0.000387 |
| Elbow sine/cosine | 7.45e-8 | 1.12e-7 | 0.000173 |
| Reference position (rad) | 2.98e-7 | 2.38e-7 | 0.000547 |
| Reference velocity (rad/s) | 2.15e-6 | 1.91e-6 | 0.00484 |
| Reference validity logits | 3.13e-7 | 2.09e-7 | 0.000554 |

The CPU/ONNX and CUDA comparisons passed with absolute tolerance 1e-5 and
relative tolerance 1e-4. The host RKNN comparison passed with absolute
tolerance 0.003 and relative tolerance 0.015. Acceleration RMSE for the RKNN
comparison was 0.00542 rad/s². These tolerances qualify the random export
fixture. Conversion and accuracy validation must be repeated for the final
Validation-selected checkpoint with representative recorded observations.
The host simulation establishes conversion feasibility. RK3588 board runtime,
operator placement and 5 ms latency require separate measurements.

## Graph output and host execution

The export verification report includes the checkpoint's 16-axis limits,
joint order, and control period as `host_profile`. `StaticStudentRunner`
consumes that profile and a batch-1 callable that returns the six graph
outputs in manifest order. The host builds the 482-column observation,
calls the graph once, and checks the returned candidate with the same
joint, elbow, and continuity rules as the PyTorch runner. It then selects
tracking, hold, or braking and advances the native execution and IK history.

The ungated graph acceleration is kept as a diagnostic on a rejected event.
The actual command for that event comes from the host's hold or braking
rule. A short gap with no target event already uses the previous IK node
inside the graph. The host determines whether tracking may continue during
that gap.

In a replay of 2,400 real Validation feedback rows, the eager static graph
host and the original PyTorch host, both running on CPU with separate native
executors, produced bitwise-identical modes, admits, selected actions,
receipts, and carried IK states. Raw accelerations differed on 646 rejected
ticks. Relative to the original batched GPU trace, the CPU feedback replays
matched 2,156 modes and 2,177 admissions. This evidence verifies host logic
on identical inputs and demonstrates why an eventual target-backend
physical run must still measure admission, modes, and latency. The replay
inputs, report, and reproducer are under
`export_qualification/static_graph_host_v1/`.

## Independent physics using ONNX Runtime

The E3 entrypoint accepts `--onnx-evidence "$ONNX_EVIDENCE"` with the
checkpoint used in that export. The CPU policy graph runs once per active
simulation lane each 5 ms decision. The native executor and GPU physics
advance from that lane's own measured feedback. The old PyTorch backend is
the default. E3 records the actual backend and graph proof. The final
selection tool binds the selected backend for the single final Test.

```bash
uv run --with rosbags python scripts/mz2603_evaluate_unified.py "${validation_inputs[@]}" \
  --checkpoint "$CHECKPOINT" --onnx-evidence "$ONNX_EVIDENCE" \
  --executor "$UNIFIED_NATIVE/libmz2603_acceleration_executor.so" \
  --arm-angles "$UNIFIED_ARM_ANGLE" --teacher-run "$TEACHER_VALIDATION" \
  --out "$ONNX_E3"
```

Separate test-only rollouts used the same seeded near-home weights and real
Validation 0365 stimulus. The 192 independent physics decisions matched
all modes and admits. Maximum differences were 4.18e-7 rad/s² in applied
acceleration, 1.51e-8 rad in command position, and 3.07e-8 rad/s in command
velocity. The test-only graph itself passed discrete admission parity on 33
recorded observations, including 11 admissions. The rollout and waveform
comparison are under `export_qualification/onnx_physical_smoke_v1/`.

## Commands

Run from the experiment worktree with a CUDA-capable mjlab environment.
The verified host used PyTorch 2.14.0+cu130, ONNX 1.22.0, and ONNX Runtime
1.30.0.

```bash
export_root=artifacts/mz2603_unified_200hz/export_qualification
uv run --extra cu130 --group dev python scripts/mz2603_verify_unified_export.py \
  --test-only --cuda --out "$export_root/onnx_test_only"
```

The RKNN converter runs in a separate CPython 3.12 environment because the
Toolkit2 2.3.2 wheel requires a PyTorch version at most 2.4 and NumPy at most
1.26.4. Set `RKNN_WHEEL` to the vendor's Toolkit2 2.3.2 CP312 x86_64 wheel
and `RKNN_ENV` to a new environment path.

```bash
uv venv --python 3.12 "$RKNN_ENV"
uv pip install --python "$RKNN_ENV/bin/python" \
  --index https://download.pytorch.org/whl/cpu 'torch==2.4.0+cpu'
uv pip install --python "$RKNN_ENV/bin/python" "$RKNN_WHEEL" \
  'numpy==1.26.4' 'onnx==1.16.2' 'onnxruntime==1.18.1' 'opencv-python==4.11.0.86'
env -u PYTHONPATH -u UV_PROJECT_ENVIRONMENT \
  uv run --no-project --python "$RKNN_ENV/bin/python" python \
  scripts/mz2603_convert_unified_rknn.py "$export_root/onnx_test_only" \
  --out "$export_root/rknn_test_only" > "$export_root/rknn_console.log" 2>&1
uv run python scripts/mz2603_check_unified_rknn_admission.py \
  --onnx-evidence "$export_root/onnx_test_only" \
  --rknn-evidence "$export_root/rknn_test_only" \
  --out "$export_root/rknn_host_admission.json"
```

The last command runs in the mjlab environment. It checks the compiled graph
and output archive hashes, then compares the host IK decisions on the
actual converted outputs with the numerical ONNX reference. A changed gate
decision is reported distinctly from the numerical tensor errors. If the
converter saved compiled outputs but reported a numerical failure, run the
admission check separately. It writes both verdicts and returns a nonzero
status if either check fails.

When the source ONNX misses CPU tensor parity, use `--diagnose-source-parity`
with a fresh RKNN output directory to measure conversion on that exact hashed
graph and case archive. The report preserves both the source result and the
RKNN host simulator's measured result. Export qualification stays failed and
the command exits nonzero. The existing CPU and admission checks still apply
to the normal invocation.

The random fixture's five decisions agreed across CPU PyTorch, ONNX, and the
RKNN simulator. All five were rejected or had no event. The recorded native
replay supplies accepted event and physical hold/brake coverage for the host
implementation. The selected checkpoint still needs discrete gate parity
on its own Validation cases.

For a selected training checkpoint, use `--checkpoint "$CHECKPOINT"
--observations "$OBSERVATIONS"` in place of `--test-only`. The latter file
is an NPZ with a non-empty finite float32 matrix named `observations` with 482
columns. Run the same RKNN command with the new ONNX evidence directory.
The scripts require fresh output directories and reject an ONNX graph or
parity archive whose SHA-256 differs from the validation manifest.

Use `scripts/mz2603_audit_unified_control_inputs.py` with
`--graph-inputs-out "$OBSERVATIONS"` to collect cases from the selected
checkpoint's independent Validation run. The original replay command is in
`git show 4504661:docs/mz2603_unified_pilot.md` under “同状态 Reference 输入诊断”.
Pass the same checkpoint used by
E3. Sampling retains a small set from each observed combination of control
mode, hand validity, reseeding, and IK admission. The NPZ preserves source,
decision time, and E3 metric/checkpoint hashes. The export verifier checks
the checkpoint hash and records the archive hash and case names in its report.

For the final export, compare the graph's source against the frozen
Validation selection and keep the result with the other export evidence.

```bash
jq -e --slurpfile selection "$state/selection.json" '
  .test_only == false and
  .checkpoint_sha256 == $selection[0].checkpoint.sha256 and
  .observation_evidence.e3_metrics_sha256 == $selection[0].validation_e3.metrics.sha256
' "$ONNX_EVIDENCE/onnx_metrics.json"
```

The Pilot replay collected 33 cases from 2,400 recorded decisions. On the
519 decisions with a present target and rejected candidate, the raw-presence
graph differed from the host-gated model acceleration by up to 4.07 rad/s².
For all other decisions, using the same archived IK candidates gave exactly
the same acceleration. The 482-input static graph verifies the model's
numerical conversion. Candidate admission, hold/brake, and application of
the native execution receipt still belong to the runtime. The Pilot replay
audit is `export_qualification/replayed_validation_cases_v1/replay.json`.

Evidence in the local export directory includes `onnx_metrics.json`,
`parity.npz`, `rknn_metrics.json`, `rknn_outputs.npz`, the toolkit log and
the test-only models. The report separates FP32 tensor agreement from actual
controller performance. No board was contacted.

## Trained Pilot checkpoint on recorded observations

The Control-wide Response Pilot checkpoint `checkpoint_0000492.pt`, SHA-256
`d8b8b77434ed71d121b1f6c2dad9c43958ac6ea608d1f4235764c88c1b23555b`,
was evaluated on 33 observations reconstructed from three frozen Validation
recordings. The parent checkpoint also has a full independent Validation E3.

| Check | Result |
| --- | --- |
| ONNX Runtime CPU against PyTorch CPU | All six tensors passed. Acceleration max absolute difference 2.67e-5 rad/s², RMSE 6.06e-6 rad/s². |
| ONNX Runtime host IK admission against PyTorch | 33/33 agreed, including 7 admissions. |
| Toolkit2 2.3.2 build for RK3588 | Compiled and produced all 33 host-simulator outputs with `do_quantization=False`. |
| RKNN Simulator against ONNX Runtime | Acceleration and reference velocity failed the existing tolerances. Max absolute differences 0.08842 rad/s² and 0.00702 rad/s, respectively. |
| RKNN Simulator host IK admission against ONNX Runtime | 32/33 agreed, with 6 RKNN admissions. |

In Validation 1029 at decision time 0.400 s, the ONNX Waist2 candidate had
0.0884 mrad of position margin. The RKNN candidate exceeded the same limit
by 0.0115 mrad. This single boundary crossing changed the decision under
the original gate. The RKNN result is an unresolved deployment finding for
the Pilot checkpoint. The Validation-selected weight requires the same checks.

The local `export_qualification/` evidence contains
`trained_control_parent_onnx_v3/onnx_metrics.json`,
`trained_control_parent_rknn_v1/rknn_metrics.json` and
`trained_control_parent_rknn_admission_v1.json`. Their SHA-256 values are
`45f363f662229b6bd2c489bf4c11c01def97f15792510474940a00f1e759e59b`,
`33c1ee702d1709ff139de57311cb8b81e37dbd74d21f8f023657af2fd814d4fe` and
`8e34bf8979b0b69679ff5725952cbfe39eb7fe28f6de1a6a9c56986cf6d0d290`,
respectively. The evidence also includes the numerical outputs and graphs.

## Frozen experimental checkpoint

The final `df80c9d10824` Action-only checkpoint supplied 30 observations
from frozen Validation recordings 0365, 0467 and 1029. ONNX Runtime and
PyTorch made the same IK admission decision in all 30 cases. The maximum
acceleration difference was 2.77e-5 rad/s². One of the 480 CPU acceleration
values exceeded its tolerance. Its difference was 2.45e-5 rad/s² against a
2.29e-5 rad/s² allowance. The remaining five output tensors and the CUDA
comparison passed.

Toolkit2 2.3.2 compiled the same hashed graph and ran all 30 cases in the
RK3588 host simulator. Acceleration, reference velocity and validity logits
exceeded the RKNN tensor tolerances. The maximum acceleration difference
against ONNX Runtime was 0.23458 rad/s². The host admitted 8 cases using
ONNX and 9 with RKNN. The changed case was Validation 0467 at 3.780 s.
The export qualification failed. The evidence covers the host simulator.
[Final export evidence and original graph archive](../reports/mz2603_unified_policy/final_export_evidence.json)
