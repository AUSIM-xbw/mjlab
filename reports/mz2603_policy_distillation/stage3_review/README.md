# MZ2603 Stage 3 实验归档

归档覆盖冻结 R8 和 16 个 Stage 3 正式模型。运行产物按原始字节保留。评估和选型口径见 [Stage 3 报告](../STAGE3_REPORT.md)。

| Review 内容 | 文件入口 |
| --- | --- |
| 原始文件路径、大小、SHA-256、实验组和下载位置 | [ARTIFACT_MANIFEST.json](ARTIFACT_MANIFEST.json) |
| R8 及 16 个模型的最终 Checkpoint、53 份已有中间 Checkpoint | [Release 附件](https://github.com/AUSIM-xbw/mjlab/releases/tag/mz2603-stage3-review) 中的 `checkpoints-*` |
| 正式逐更新日志、配置、Loss 权重、结果、实际曝光 | [R8](evidence/stage2/training/round8) · [种子 26120701](evidence/stage3/seed_26120701) · [种子 26120702](evidence/stage3/seed_26120702) |
| 实际监督拍的已保存区间、独立覆盖审计 | [SAVED_TRAINING_INTERVALS.json](SAVED_TRAINING_INTERVALS.json) · [R8 原覆盖审计](evidence/stage2/training/selected_lineage_audit.json) |
| 252 条 Stage 3 与 62 条 R8 对照的配对 E3 波形和 62 条 Teacher 原始录制 | [Release 附件](https://github.com/AUSIM-xbw/mjlab/releases/tag/mz2603-stage3-review) 中的 `validation-*`、`test`、`r8-teacher-*`、`teacher-source-*` |
| 348 份 Control Response 原始标签缓存和专项恢复质检 | [扰动标签与合约](evidence/stage3/response_labels) · [恢复质检](evidence/stage3/recovery/quality.json) |
| 冻结数据划分、源文件和资产哈希 | [冻结划分](evidence/stage1_stage2/training/frozen_training_split.json) · [源文件哈希](TRAINING_INPUT_HASHES.json) · [原始录制哈希审计](evidence/stage1_stage2/portable_trace_hashes.json) |
| Test 前选型及归档核对 | [原始选型锁](evidence/stage3/selection.json) · [归档核对和缺项](ARCHIVE_AUDIT.json) |
| 已有复现实验命令 | [Stage 3 复现](../STAGE3_REPORT.md#复现) · [原生诊断构建和冻结资产](../STAGE2_ROOT_CAUSE_REPORT.md#复现实验) |

## 下载和核对

从 Release 下载所需的 `.tar.zst`，放到本目录后解压。每个压缩包都是独立卷，成员路径位于 `evidence/`，和 Git 中的小文件共用相同目录。下载全套后可用 [SHA256SUMS](SHA256SUMS) 检查所有卷。

```bash
sha256sum -c SHA256SUMS
for package in mz2603-stage3-*.tar.zst; do
  tar --zstd -xf "$package"
done
```

清单内的 `files` 指向解压后的相对路径，`storage.asset`给出对应 Release 卷名。原始 JSON、日志和 Checkpoint 保留运行时路径。定位文件时可将记录的 `artifacts/mz2603_distillation/` 后缀与 `evidence/` 下的路径对应。源数据哈希清单记录冻结 BC、可用 DAgger 和恢复训练源录制的文件指纹，完整训练语料需要从其原存储取用。

## 评测波形

Stage 3 的 252 条 E3 波形包括固定 Validation 128 条、完整 Validation 93 条和独立 Test 31 条。R8 的完整 Validation 与 Test 各 31 条。每个配对 NPZ 保存 Teacher 和 Policy 的同轨迹记录，包含 `clock_ns`、`target_stamp`、`target_available`、`raw_target`、两路各自消费的目标、关节位置和速度指令、实测状态及实际执行加速度。Teacher 源录制的 `trace_*.npz` 另外保存 MPC 求解加速度、选中加速度、执行加速度、带 effort 的指令、参考网格和求解状态。

## 当时未保存的字段

- 正式 E3 的 Policy/R8 逐拍执行前原始加速度及完整 IK、参考轨迹等网络中间输出。当时保存了逐拍执行回执和相同状态下的诊断报告。
- 每次更新完整展开的 episode、lane 和原始拍清单。逐更新日志保留组哈希、偏移、来源、拍数和标签数。Checkpoint 中保存了每个训练源的实际监督区间并集，已提取至 `SAVED_TRAINING_INTERVALS.json`。
- R8 逐更新的 `parameter_step_l2` 及独立的 `objectives.yaml`、`recipe.json`、`result.json`。现存配置、运行参数和训练摘要在 R8 目录。16 个 Stage 3 正式组均记录了 `parameter_step_l2`。
- 扰动两侧的逐次原始求解向量。缓存保留扰动位置、尺度、导数和交叉轴屏蔽。
- 独立签名的选型时间戳。审计记录保留原选型锁、Validation 哈希和源文件时间顺序。
