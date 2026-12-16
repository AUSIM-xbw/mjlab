# Stage 1 与 Stage 2 历史复现命令

保留早期 GRU 训练和数据生产的命令，供对应报告复核。
当前遥操模型、评测和选型以 [AGENTS.md](../AGENTS.md) 为准。
原始方案可用 `git show 4504661:docs/mz2603_policy_plan.md` 查看。

## 训练与评价入口

| 实现 | 作用 |
|---|---|
| `observations.py`、`policy.py` | 在线与离线共用的输入、两个 GRU、17 个 Preview Query 和因果缓存 |
| `sequence_dataset.py`、`losses.py` | 跨分片读取 Trace v2、训练集归一化、掩码监督及多步积分损失 |
| `mz2603_train.py` | 按录制 session 划分、BC、可微积分课程和断点恢复 |
| `rollout.py`、`mz2603_evaluate.py` | Student 独立调度与执行，E1 至 E4 评价 |
| `mz2603_dagger.py` | 使用训练集目标采集 Student 访问状态、Teacher 旁路标注、混合历轮监督 |
| `mz2603_prepare_corpus.py` | 为完整真实数据冻结划分、连接同次录制的 MCAP、分批生产并汇总已通过质检的样本 |

为试产数据准备录制分组 JSON，键为采集目录名，值为原始录制 session ID。同一次录制只有一个分组。以官方采集、独立质检生成的 Trace v2 为输入：

```bash
uv run python scripts/mz2603_train.py split \
  --collection "$collection" --quality "$quality" \
  --groups "$recording_groups" --out "$split_manifest"
uv run python scripts/mz2603_train.py fit \
  --manifest "$split_manifest" --out "$bc" --stage bc --device cuda:0
uv run python scripts/mz2603_train.py fit \
  --manifest "$split_manifest" --out "$integration" --stage integration \
  --resume "$bc/latest.pt" --config "$integration_config" --device cuda:0
uv run python scripts/mz2603_evaluate.py --manifest "$split_manifest" \
  --checkpoint "$integration/latest.pt" --level E1 --out "$eval_dir/e1.json"
uv run python scripts/mz2603_evaluate.py --manifest "$split_manifest" \
  --checkpoint "$integration/latest.pt" --level E2 --out "$eval_dir/e2.json"
uv run python scripts/mz2603_evaluate.py --manifest "$split_manifest" \
  --checkpoint "$integration/latest.pt" --level E3 --shortest-first --max-episodes 2 --out "$eval_dir/e3.json"
```

`latest.pt` 保存参数、归一化、优化器和调度器。在一个训练轮次中途通过
`--max-updates` 停止时，也保存两个 GRU、节点缓存、随机数和下一批的游标。继续同一实验时保持数据及采样设置一致。这个上限按累计优化次数计。新课程可从完整轮次的 checkpoint 开始，调整 YAML 中的积分步数、权重以及是否重启优化器。
DAgger 的采集、质检、续训命令见[数据生产使用说明](mz2603_distillation.md)。

### Stage 2 多轮检查点对照

每个候选权重单独使用一个输出目录。以下示例沿用冻结划分和同一组固定
Validation 编号，运行 E1、E2、八条完整 E3 及单手保持专题。结果写入
`metrics.json`，其中 `e3.recordings` 可按相同录制逐项比较两版模型。

```bash
uv run python scripts/mz2603_stage2_evaluate.py \
  --manifest "$split_manifest" --fixed-ids "$fixed_validation_ids" \
  --checkpoint "$candidate_checkpoint" --suite fixed --out "$candidate_evaluation"
```

选定最终权重并记录 SHA-256 后，再对完整 Validation 和独立 Test 运行下列
两步。`--reuse-fixed` 校验检查点、划分、物理判据及评分程序，复用同一
权重已经完成的 Validation 录制。Test 从各录制的原始初态独立执行。

```bash
uv run python scripts/mz2603_stage2_evaluate.py \
  --manifest "$split_manifest" --fixed-ids "$fixed_validation_ids" \
  --checkpoint "$selected_checkpoint" --suite validation \
  --reuse-fixed "$selected_fixed_evaluation" --out "$full_validation_evaluation"
uv run python scripts/mz2603_stage2_evaluate.py \
  --manifest "$split_manifest" --fixed-ids "$fixed_validation_ids" \
  --checkpoint "$selected_checkpoint" --suite test --out "$independent_test_evaluation"
```

正式实验的初始权重、各轮采集量和选模依据见[多轮 DAgger 实验报告](../reports/mz2603_policy_distillation/STAGE2_REPORT.md)。

### 准备完整真实录制

输入选生产录制目录。同次录制的 MCAP 位于同一叶目录。计划复用已质检的试产数据及其划分，通过完整 session 的录制时长分配其余数据。含多个 MCAP 的 session 会按记录时钟合并所需的两个 topic，保留原始消息、接收时间、缺目标区间和一个连续的仿真初态。每批按时长组织，减少并行时的空等。

```bash
uv run --with rosbags==0.11.11 python scripts/mz2603_prepare_corpus.py prepare \
  "$recordings"/*/env_prod --pilot-split "$split_manifest" \
  --pilot-quality "$quality" --out "$production"
uv run --with rosbags==0.11.11 python scripts/mz2603_prepare_corpus.py collect \
  --plan "$production" --batches 0
uv run --with rosbags==0.11.11 python scripts/mz2603_prepare_corpus.py manifest \
  --plan "$production" --out "$production/training_split.json"
```

本次计划共有 48 批，编号 0–47。`--batches` 接受多个编号。完成每批即独立质检，可随时重新生成包含已验收样本的 `training_split.json`。生产目录和 checkpoint 保存在本地。模型选择使用 Validation，Test 留作独立评价。

### 在新教师配置上生产 Stage 1 数据

已有完整生产计划时，用 `stage` 按原始录制划分独立抽取完整 session，
再用当前教师、执行器和仿真重新标注每一条。预算按原始 50 Hz 事件数估算，
最终可用训练小时数按质检后 Train 的 200 Hz 控制拍计算。按时长排批只影响执行顺序。

```bash
uv run --with rosbags==0.11.11 python scripts/mz2603_prepare_corpus.py stage \
  --plan "$production" --out "$stage1" --train-hours 6.12 \
  --validation-hours 0.70 --test-hours 0.70 --batch-size 16
uv run --with rosbags==0.11.11 python scripts/mz2603_prepare_corpus.py collect \
  --plan "$stage1" --batches 0 --device cuda:0 --shard-ticks 1200
uv run --with rosbags==0.11.11 python scripts/mz2603_prepare_corpus.py manifest \
  --plan "$stage1" --train-hours 6.0 --out "$stage1/training_split.json"
```

将 `--batches` 设为计划中的其余编号即可继续。清单从新批次的质检结果汇总，
核对每个 session 的 IK 配置 SHA-256 和目标补齐策略版本。历史 checkpoint 可用于
初始化模型，继续使用 checkpoint 中的归一化尺度。
若质检后的训练时长尚未达到预算，使用同一个种子和划分重跑 `stage --extend`，
将 `--train-hours` 调到新的累计候选时长。这会在原有批号之后按同一抽样顺序
追加录制，已经完成的批次可以直接复用。
`manifest --train-hours` 按同一抽样顺序保留质检通过的完整录制，直到实际控制拍首次达到指定时长。
省略此选项会列出全部已通过质检的录制。
