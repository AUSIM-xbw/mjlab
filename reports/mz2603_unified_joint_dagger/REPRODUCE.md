# 复核联合 DAgger Loss 消融

实验分支是 `experiment/unified-joint-dagger-20261210`。训练由用户手动执行，评估以冻结的
J0 和 B1、D1–D5 的最终权重为准。选型只使用独立 Validation。

[实验附件及下载](https://github.com/AUSIM-xbw/mjlab/releases/tag/mz2603-joint-dagger-20261210) ·
[逐文件 SHA-256 清单](ARTIFACT_MANIFEST.json) · [选型记录](FINAL_SELECTION.json) ·
[研究报告](FINAL_REPORT.md)

## 读取归档

清单给出每个原件的归档内路径、用途、大小和 SHA-256。`storage.asset` 是所在附件。
各 `.tar.zst` 可独立下载和解包。多个附件可以解包到同一个新目录。验证方式如下。

```bash
stage="$(realpath ./joint-dagger-review)"
mkdir -p "$stage"
archive=/path/to/mz2603-joint-dagger-20261210-training-d4.tar.zst
sha256sum "$archive"
tar --zstd -tf "$archive"
tar --zstd -xf "$archive" -C "$stage"
sha256sum "$stage"/runs/D4/final-*.pt
```

训练附件包含展开的配方、所有 Checkpoint、逐更新 Loss、学习率及监督曝光，也保留原始
`gradient_diagnostics.jsonl` 和 `optimization_index.npz`。每隔冻结的审计周期测量各
Loss 的梯度贡献及余弦相似度。完整实际窗口逐更新保存在索引内，冻结训练计划的样本和
掩码另存于 provenance 附件。各文件保留原运行路径字段作为历史证据。

固定 Validation 的 Teacher 和各 Student 评估附件含每条轨迹的 `waveform.npz`。
`original_target_stamp_ns` 是以原记录起点为原点的目标源时钟，`original_target_available_ns`
是可见时钟，`body_state_ns` 是物理反馈时钟。波形保存原始 Target Pose、实测
`body_state`、Student `body_cmd`、原始及执行加速度、IK 和 Reference 等中间预测。
Teacher 附件同时保存原生 IK 和 MPC 时钟证据。主指标在原始有效目标时间戳插值实测
FK，包含正常跟踪、拒绝、制动和保持。

## 从归档波形复核 E3

在已安装 mjlab 依赖的本实验 checkout 内执行。提取 `reference-assets`、各固定 E3
与评估诊断附件。比较器复核实际归档波形与分组冻结的输入、权重和配置指纹。

```bash
uv run --with rosbags python scripts/mz2603_compare_joint_dagger_e3.py \
  --e3 "$stage/post-training/e3-fixed" \
  --protocol "$stage/post-training/e3-protocol.json" \
  --out "$stage/review-e3-fixed.json"
```

独立 E3 也可用 `reference-assets`、`teacher-fixed` 和所选权重重放。以下示例选 D0。
原始完整命令可在各评估根目录下的 `commands/` 中查阅。独立仿真使用兼容 CUDA 的
PyTorch 及 mjlab/Warp，同一控制周期为 5 ms。冻结原生库为 Linux x86-64，
需要 YAML-CPP 0.8、OSQP、Pinocchio 3.9、URDFDOM 4.0 等动态依赖。用 `ldd`
查验已解包的库，加载对应版本后再重放。

```bash
mapfile -t inputs < <(
  jq -r '.inputs[].input | split("/")[-1]' "$stage/post-training/e3-fixed/plan.json"
)
for i in "${!inputs[@]}"; do inputs[$i]="$stage/inputs/fixed/${inputs[$i]}"; done
uv run --with rosbags python scripts/mz2603_evaluate_unified.py "${inputs[@]}" \
  --checkpoint "$stage/baselines/D0/checkpoint_0035832.pt" \
  --teacher-run "$stage/teacher/fixed" \
  --executor "$stage/native/libmz2603_acceleration_executor.so" \
  --arm-angles "$stage/native/libmz2603_measured_arm_angles.so" \
  --device cuda:0 --policy-device cuda:0 --out "$stage/replay-D0"
```

## 导出一致性与训练复现

将已选 Checkpoint 的路径设为 `checkpoint`，并将选型记录所列的真实 E3 输入
NPZ 路径设为 `graph_cases`。归档同时保存静态 ONNX、PyTorch/ONNX 的六项原始输出
和主机侧 IK 准入结论。

```bash
uv run --with onnx --with onnxruntime python scripts/mz2603_verify_unified_export.py \
  --checkpoint "$checkpoint" --observations "$graph_cases" \
  --batch-1-reference --out "$stage/review-onnx"
```

当前图在这批真实观测上会保留五个加速度元素超严格容差的证据。验证器仍生成图和
对照文件，然后以非零状态退出。实验图的数值归因、逐项结果和证据位置均可复核。
[ONNX 验证](ONNX_PARITY.json) · [数值归因](ONNX_NUMERICAL_ATTRIBUTION.json)

[准备阶段报告](PREPARATION.md)记录数据生成及质检。原训练入口为
`bash scripts/mz2603_joint_dagger.sh run --group B1`，其余正式组用同一入口和各自
组名。完整重训需额外使用上一轮冻结的 BC 训练包和原始路径布局。
本轮提供 DAgger 采集波形、标签和质检、确切采样及 BC 文件哈希。
原始实机 MCAP、整套历史 BC 训练张量和封存 Test 波形由原数据持有方保管。
