# MZ2603 Unified Policy 的 Control Response 验证

新版 Teacher 的原生 MPC 缓存先核对该拍的名义关节状态、上一拍加速度、完整 4 节点参考和 5 ms 时钟。每次只扰动一个名义 `q` 或 `v` 坐标，输出全部 16 轴的中心差分。缓存记录冷启动回放与录制加速度的逐轴一致性，并保留单边差分、约束标志和求解状态。只有 `train_mask` 标记的输出参与监督。

Control trainer 在载入缓存时核对源录制、数据包和缓存文件 SHA-256，以及决策时间戳、原始加速度、跟踪掩码和有限差分结果。使用 `--response-cache` 的两组都保留同一条 Train 源录制，排除该源的全部动作和导数优化采样。仍沿用全 Train 的冻结归一化。留出导数用于诊断，预训练 checkpoint 仍按 Validation E1 选取。两组使用独立于响应采样的相同动作采样顺序。

## 本地复现

在已配置新版 Teacher 和训练依赖的 mjlab 工作区运行。示例使用修正了启动名义速度的同一套 Pilot 数据。

```sh
pilot=artifacts/mz2603_unified_200hz/pilot
native=/home/admins/mjlab_teacher_20261208/artifacts/mz2603_teacher_20261208/native

uv run python scripts/mz2603_cache_unified_response.py \
  --packs "$pilot/packs_exact_start/manifest.json" \
  --native "$native/libmz2603_distillation_native.so" \
  --out "$pilot/response_exact_start_repro"

for ratio in 0 0.05; do
  uv run python scripts/mz2603_train_unified_policy.py \
    --stage control --device cuda:0 \
    --train "$pilot"/packs_exact_start/train/*.npz \
    --validation "$pilot"/packs_exact_start/validation/*.npz \
    --normalization "$pilot/packs_exact_start/normalization.json" \
    --response-cache "$pilot/response_exact_start_repro/manifest.json" \
    --response-gradient-ratio "$ratio" --response-batch-size 64 \
    --batch-size 256 --epochs 1 --max-updates 4 \
    --out "$pilot/control_response_repro_${ratio}"
done
```

`--response-gradient-ratio 0` 只评估留出导数。正值使用 Train 拟合样本校准 `q` 和 `v` 两项损失各自的梯度权重。`--response-held-source` 可指定预先选定的源 SHA-256。缺省时按 SHA-256 排序保留最后一项，结果与命令行文件顺序无关。`training_indices.npz` 和 `response_training_indices.npz` 记录实际用到的索引和批次边界。`validation.json` 记录留出导数的对角、跨轴和总体误差。

## 四次更新的接线验证

| 设备 | 优化目标 | Validation E1 动作 RMSE（rad/s²） | 留出对角 q 导数 RMSE（s⁻²） | 留出对角 v 导数 RMSE（s⁻¹） |
| --- | --- | ---: | ---: | ---: |
| CPU | 动作 | 9.8686 | 24.0320 | 7.0722 |
| CPU | 动作和响应 | 9.8514 | 23.6342 | 6.8847 |
| RTX 4090 | 动作 | 9.8686 | 24.0319 | 7.0722 |
| RTX 4090 | 动作和响应 | 9.9743 | 23.6496 | 6.8876 |

5 条 Train 的缓存共含 2,554 个可用导数向量。轨迹 1197 留出 512 个向量，其中 `q` 和 `v` 各 256 个。四次运行的动作采样索引完全相同，每次运行累计 1,024 个动作样本。两次响应运行的实际采样索引相同，共 256 次，其中 238 个唯一向量。核对磁盘上的索引和权重后，留出源的动作和导数优化采样均为零，非 Control 模块参数未变。旧数据包对应的缓存因 SHA 不同在训练前被拒绝。

本地证据位于 `artifacts/mz2603_unified_200hz/pilot/control_response_smoke/`，其中 `paired_audit.json` 保留四次运行的误差、权重和 checkpoint 哈希。四次更新只用于验证管线。正式比较应在 Kinematic 自回归闭环检查完成后进行。每个预设种子固定初始化、动作采样、优化步数和留出源，同时报告留出对角及跨轴导数误差，并用独立物理闭环判断动作性能。

## 正式 Train 响应缓存

正式缓存覆盖封存后的全部 340 条通过录制，合并 5 个经过验证的分片，核对了全部
340 份扰动文件的 SHA-256、对应训练包和原始波形。87,040 个采样拍共做了
174,080 次扰动，保留 173,609 个有效响应向量和 2,773,651 个有效输出轴标签。
计划留出源 1197 的名义位置和速度通道各有 256 个有效向量。

[正式缓存核验] 记录了统计和清单哈希。本地正式缓存位于
`artifacts/mz2603_unified_200hz/formal_study_v1/05-response/`。

[正式缓存核验]: ../reports/mz2603_unified_policy/formal_control_response_seal.json
