# 复核 MZ2603 联合 BC 与 DAgger 退化诊断

本轮以 `9db28389565e971aea86012ccf84e680b16f784f` 为起点，保留冻结的
MZ2603 V1.1、16 轴、200 Hz、1 ms 物理步长、5 ms 控制周期和 482 维策略输入。
所有训练权重和控制代码来自原实验。以下命令只做推理、物理评估、诊断反向计算与归档。

[最终诊断](FINAL_DIAGNOSIS.md) · [证据清单](ARTIFACT_MANIFEST.json) ·
[上一轮归档](https://github.com/AUSIM-xbw/mjlab/releases/tag/mz2603-joint-dagger-20261210) ·
[本轮附件](https://github.com/AUSIM-xbw/mjlab/releases/tag/mz2603-dagger-diagnosis-20261211)

## 安装与取证

用 Git 切到 `experiment/unified-dagger-diagnosis-20261211`。复评使用 Linux x86-64、
PyTorch 2.14.0+cu130、MuJoCo/Warp 及项目依赖。执行器和 Teacher 的动态库需要与归档
相同的 OSQP、YAML-CPP 和 Pinocchio 依赖，可用 `ldd` 检查。环境的硬件控制频率
与终端执行这些脚本的墙时相互独立。

```bash
uv sync --frozen --python 3.12 --extra cu130
diagnose() { uv run --frozen --python 3.12 --extra cu130 --with rosbags python "$@"; }
prior=/data/mz2603_unified_joint_dagger_20261210
out=/data/mz2603_unified_dagger_diagnosis_20261211
reports="$PWD/reports/mz2603_unified_dagger_diagnosis"
native=/home/admins/mjlab_mz2603/artifacts/worktrees/mjlab_teacher_20261208/artifacts/mz2603_teacher_20261208/native
mkdir -p "$out"
```

实际执行环境沿用先前研究机器已经安装的 CUDA PyTorch，使用 `uv run --offline
--no-sync --with rosbags`。归档中保存运行时版本、源文件与输入指纹。本地原研究
路径与上面示例一致。独立 Review 可以下载任意附件，按附件和成员的 SHA-256 校验，
再按清单里的相对路径解包。新附件中的 `gradient-batches/` 内是精确使用的批次切片、
历史及监督掩码，可独立重算梯度，无需完整 BC 语料。完整复跑需要按上一轮原始清单
提供冻存训练包的原路径，以及本轮清单列明的目标序列和原生资产。实机 MCAP 由数据持有方保管。

## 历史模型和 B1

```bash
diagnose scripts/mz2603_audit_joint_dagger_runs.py \
  --recipe "$prior/recipe.json" --out "$out/ORIGINAL_TRAINING_RECHECK.json"
diagnose scripts/mz2603_dagger_diagnosis_sweep.py \
  --prior "$prior" --out "$out/sweep" --jobs 4
diagnose scripts/mz2603_dagger_diagnosis_sweep.py \
  --prior "$prior" --out "$out/sweep" --models B1-000768 --jobs 1
diagnose scripts/mz2603_dagger_diagnosis_sweep.py \
  --prior "$prior" --out "$out/sweep" --joined --jobs 3 \
  --models D1-000768 D4-000768 B1-001536 D1-001536 D4-001536 D1-003328 D4-003328
diagnose scripts/mz2603_dagger_diagnosis_controls.py historical \
  --prior "$prior" --out "$out/historical" \
  --validation /data/mz2603_unified_full_bc_20261209/packs-validation/manifest.json
diagnose scripts/mz2603_dagger_diagnosis_sweep.py \
  --prior "$prior" --out "$out/full-fixed" --cohort fixed \
  --models B1-000256 B1-000512 --jobs 1
diagnose scripts/mz2603_dagger_diagnosis_decisions.py selection \
  --prior "$prior" --sweep "$out/sweep" --fixed "$out/full-fixed" \
  --new "$out/new-validation" --out "$out/B1_SELECTION.json"
diagnose scripts/mz2603_dagger_diagnosis_decisions.py crosscheck \
  --prior "$prior" --sweep "$out/sweep" --fixed "$out/full-fixed" \
  --out "$out/COHORT_CROSSCHECK.json"
```

检查点名称由原训练审计解析。可用 `--models` 在冻结子集上补跑已有中间权重。显式
`--joined` 把同批模型分配给 mjlab 中独立的物理世界，每个世界独立推进。
多模型联合调度的模型清单在 `sweep/commands/joined-groups.json`。正式候选
全量比较保持原门槛，用原始目标时间戳插值实际 FK，左右手等权，并对轨迹配对重采样。
交叉核对使用同一权重在 8 条子集与全量运行中共享的录制，核对准入、积分命令及实测
反馈的变化。选型 JSON 记录实际补跑和进入新增 Validation 的组别。两套 Test 保持封存。

## 积分、失效时刻和同状态分支

```bash
diagnose scripts/mz2603_dagger_diagnosis_controls.py limits \
  --prior "$prior" --out "$out/NATIVE_LIMITS.json"
diagnose scripts/mz2603_dagger_diagnosis_decisions.py nominal \
  --prior "$prior" --out "$out/NOMINAL_FAILURE_AUDIT.json"
diagnose scripts/mz2603_dagger_diagnosis_physics.py trace \
  --prior "$prior" --out "$out/trace-D1" --model D1-004687 --ids 162 467 673
diagnose scripts/mz2603_dagger_diagnosis_physics.py trace \
  --prior "$prior" --out "$out/trace-J0-000000" --model J0-000000 --ids 162
diagnose scripts/mz2603_dagger_diagnosis_physics.py trace \
  --prior "$prior" --out "$out/trace-B1-004687" --model B1-004687 --ids 162 595
diagnose scripts/mz2603_dagger_diagnosis_physics.py trace \
  --prior "$prior" --out "$out/trace-D4-004687" --model D4-004687 --ids 162
diagnose scripts/mz2603_dagger_diagnosis_physics.py branch \
  --prior "$prior" --out "$out/branches-D1" --model D1-004687 --ids 162 467 673 \
  --parent-waveforms
diagnose scripts/mz2603_dagger_diagnosis_physics.py branch \
  --prior "$prior" --out "$out/branches-train-J0" --model J0-000000 \
  --scope train --ids 101024 708 --parent-waveforms
diagnose scripts/mz2603_dagger_diagnosis_physics.py branch \
  --prior "$prior" --out "$out/branches-B1" --model B1-004687 \
  --ids 595 --parent-waveforms
diagnose scripts/mz2603_dagger_diagnosis_decisions.py trace \
  --prior "$prior" --out "$out/FIRST_FAILURE_TRACE.json" \
  --inputs "$out/trace-J0-000000" "$out/trace-B1-004687" "$out/trace-D1" "$out/trace-D4-004687"
diagnose scripts/mz2603_dagger_diagnosis_decisions.py recovery \
  --prior "$prior" --out "$out/COUNTERFACTUAL_RECOVERY.json" \
  --inputs "$out/branches-D1" "$out/branches-train-J0" "$out/branches-B1"
```

每个分支从同一个冻结刺激确定性回放。分支点前的校验包括物理 q/v、求解器热启动、
原生历史/延迟缓冲、腰部执行器回执、控制状态、Student 历史与 Teacher 参考和时钟。
进到分支之前哈希必须相同。E 通过 Native Executor 有界纠正名义积分，将实际执行的
回执交给 Teacher。波形保存原始 Student 动作、选中动作、实际动作与控制归属。
Teacher 真正执行的掩码字段是 `teacher_exec_axes`。B/F 的数据只在诊断包中，纯
Student E3 及原始同状态采集保持独立。

## 采集、历史和分来源梯度

```bash
diagnose scripts/mz2603_dagger_diagnosis_data.py \
  --prior "$prior" --out "$out/data-audit"
diagnose scripts/mz2603_dagger_diagnosis_parity.py \
  --prior "$prior" --out "$out/parity"
diagnose scripts/mz2603_dagger_diagnosis_history.py isolate \
  --prior "$prior" --out "$out/parity-isolation" --parity "$out/parity"
diagnose scripts/mz2603_dagger_diagnosis_history.py label-rebuilt \
  --prior "$prior" --out "$out/label-history" --parity "$out/parity" \
  --data-audit "$out/data-audit"
diagnose scripts/mz2603_collect_unified_policy.py collect \
  --frozen "$prior/sources/train_and_fixed_evaluation.json" --prepared "$prior/draw" \
  --split train --ids 336 527 708 101024 101790 103097 \
  --out "$out/train-teacher" --native "$native" --batch-size 6 --teacher-workers 6
diagnose scripts/mz2603_dagger_diagnosis_controls.py paired-train \
  --prior "$prior" --out "$out/paired-train" --teacher-run "$out/train-teacher"
diagnose scripts/mz2603_dagger_diagnosis_gradients.py \
  --prior "$prior" --out "$out/gradients" --data-audit "$out/data-audit"
diagnose scripts/mz2603_dagger_diagnosis_gradient_replay.py freeze \
  --prior "$prior" --out "$out/gradient-batches" --gradients "$out/gradients" \
  --data-audit "$out/data-audit"
```

下载并解包 `gradient` 和 `weights` 附件后，可从独立归档复核 D1 更新 257 的梯度。
这条命令只读取冻结权重和批次。输出的源梯度按 Kinematic、Reference、Control 顺序
展平，各模块内按 PyTorch 参数注册顺序排列。

```bash
stage=/path/to/extracted-diagnosis-assets
checkpoint=$(find "$stage/weights/D1-000256" -maxdepth 1 -name '*.pt' -print -quit)
diagnose scripts/mz2603_dagger_diagnosis_gradient_replay.py replay \
  --batches "$stage/gradient-batches" --checkpoint "$checkpoint" \
  --case D1-000256/D1-000257-restored --out "$stage/replayed-update-257"
```

## 定向测试与归档

```bash
PYTHONPATH="$PWD/scripts:$PWD/src" \
  uv run --frozen --python 3.12 --extra cu130 --with rosbags pytest -q \
  tests/test_mz2603_dagger_diagnosis.py tests/test_mz2603_joint_dagger.py \
  tests/test_mz2603_unified_runtime.py
diagnose scripts/mz2603_dagger_diagnosis_archive.py pack \
  --run "$out" --prior "$prior" --out "$out/release-parts" --reports "$reports"
diagnose scripts/mz2603_dagger_diagnosis_archive.py manifest \
  --run "$out" --prior "$prior" --out "$out/release-parts" --reports "$reports"
diagnose scripts/mz2603_dagger_diagnosis_archive.py verify \
  --run "$out" --prior "$prior" --out "$out/release-parts" --reports "$reports"
```
