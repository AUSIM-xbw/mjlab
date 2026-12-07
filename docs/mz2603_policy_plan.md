# MZ2603 统一运动控制 Policy：主干方案与实施边界

控制链基准为 `87d8842`，统一 Policy 工程从 `2a9a02c` 开始联调。
已验收基础设施见 [控制链](mz2603_distillation.md) 和
[规模化验收](../reports/mz2603_pipeline_alignment/SCALE_VALIDATION.md)。
本文件记录策略接口和课程。早期 45.69 分钟数据的工程验证见[首轮验收](../reports/mz2603_policy_distillation/REPORT.md)。
6 小时正式训练、逐步积分课程和首次 DAgger 配对闭环结果见[正式 Stage 1 与 Stage 2 实验报告](../reports/mz2603_policy_distillation/STAGE1_STAGE2_REPORT.md)。

## 固定契约

- 真实物流分拣自然分布；约21小时原始50 Hz Target Pose只定义参考任务，
  由当前Teacher在mjlab生成200 Hz监督。不预先构造极限任务。
- MZ2603 V1.1、operator_passive、Waist1/2 + 双臂14轴、Roll锁零。
- 80 ms playback，Teacher MPC 60 ms，Student Preview 80 ms（17个5 ms Query）。
  原始事件按到达顺序进入Policy，不在外部插值，不访问未来，不补造参考。
- 单一端到端Policy，200 Hz输出16轴加速度。Native Executor积分、限幅和前馈；
  每个控制拍执行五个1 ms物理步。当前阶段无RL、Critic或Dynamics模型。
- 保留原IK、MPC、机器人资产、仿真及ABI 2，真实板端配置由用户确认。

正式 Stage 1 使用 [Pitch 下限对齐后的 IK 配置](mz2603_distillation.md#pitch-下限对齐2026-12-05)：
Waist2 的 IK 采样下限 0.025 rad、上限仍为 0.5 rad。
此前 pilot 标签和模型属于旧 Teacher；保留原始数据/session 划分，按新 IK
配置重新生成监督数据及评价基线，不混采旧标签。

## B01 Observation / B02 Network

| 项目 | 规格 |
|---|---|
| 双手Pose | 20：左右xyz+Rotation6D+各自有效Mask；base_link |
| 目标事件 | 39：20 + 实际q16 + 源间隔/接收间隔/到达延迟 |
| 200 Hz控制 | 102：qcmd/vcmd/previous_applied_a各16，实际q/v各16，双手FK18，时间4 |
| 时间4 | 本拍计划周期、最新源目标年龄、到达年龄、反馈年龄 |
| 节点Token | 170：Pose20、Latent128、预测IK16、臂型sin/cos4、相对参考时间/到达延迟 |
| 低频模块 | 39→128→256，GRU256；实际初始q→128→256 |
| 低频Head | z128、IK16、elbow4；按目标事件更新并缓存当时的预测 |
| Preview | token 170→256→128；2层self attention、2层cross attention、4 heads、FFN256 |
| Query | 17×128，时间、上一拍Control Hidden、当前积分状态；相对时间bias |
| Reference Head | 前13×16 q/v/validity；65–80 ms仅Latent |
| Fusion | 17×128 + 13×48 = 2800→512→256 |
| 高频模块 | 102+128+256=486→256，GRU256 |
| Action | 102+128+256+256=742→512→256→128→16，Linear物理加速度 |

保留事件的两个源时钟和两个GRU的状态。正常缓存选参考起点前两个源时间
前驱及之后已到达节点，保持到达顺序。严格依据已到达前缀，
不使用原 `TargetPoseBuffer.preview_slice` 中的全Episode有序性属性。
真实单手事件用该手首次缺失时的实际 FK 作固定保持目标，有效目标参与 Mask。
双手均无效和整段断流仍沿用调度器语义。300 ms目标接收间隔触发低频记忆重新初始化。
80 ms是名义预瞄范围，不等待缓存凑满。空缓存也能有限推理。

Teacher中间量仅用于监督。训练和部署下游均使用自身预测。模型参数、归一化
和配置存入同一Checkpoint。实时Hidden及缓存属于各环境运行状态，不是永久数据。
归一化统计仅训练集，Action逐轴max(P95(abs(a)),1)，q/v逐轴尺度；
时间采用20 ms单位，极长时间特征截至±1 s（原始时钟不变）。

## B03 Loss

归一化Huber(delta=1)用于Action、IK q、参考q/v；臂型sin/cos用MSE；
参考有效性用BCEWithLogits。逐轴Mask先于NaN运算。每个真实IK事件只监督一次。
参考标签按整数时间戳匹配前13个Query而不是数组下标；不存在的节点不回归。
初始权重：Action1、IK0.3、Elbow0.1、ref_q0.5、ref_v0.3、validity0.05。

多步积分分支从合法Teacher状态起步，输入自身q/v/applied_a，反馈仍用记录值；
目标为原Teacher的多步q/v，初始误差尺度0.02 rad、0.2 rad/s。
可微积分只用于训练，跟随当前YAML的逐轴a/v约束，正常Tracking等价Native；
不跨Hold/Reset/非5 ms积分。普通BC分支仍用原状态监督原Action。
不得在偏离状态继续用原轨迹Action当正确标签。
初始H=4，依次12/20/40，可选100；rollout权重0.1逐渐增至0.3。
不加任务奖励、额外平滑、力矩或可微物理Loss。

## B04 训练课程及数据

按完整录制Session/任务分Train约17h、Validation约2h、Test约2h；
同源分片不得跨集。使用质量清单的valid及valid_difficult，
不以控制性能差为理由拒绝有效标签。用户继续积累自然物流数据即可；
实际失败分布决定后续补采。

C0约1–2h Sanity，C1逐步6/12/17h多任务BC，C2可微自积分课程，
继承Checkpoint；C3 DAgger约4–8h初始累计模拟预算，先15–30min、
30–60min、1h、1–2h，再根据表现推进。C4只针对真实失败分布采样。
DAgger使用Train的已有目标，产生新访问状态，不消耗新的真实轨迹配额。
初始AdamW 3e-4，warmup+cosine，TBPTT128–256拍，batch16–32，clip1，
这些是实验参数。连续Episode按段更新，detach两个GRU及节点缓存，不在文件
分片Reset。跨段的隐状态是截断梯度近似；新epoch从初态重新生成，
不长期存储旧网络Latent。

DAgger保留BC及历轮数据，初始50/50来源采样，后期30/70。
优先纯Student；必要时短片段20%→10%→0%专家执行，记录实际执行者。
Teacher用Student真实访问状态重新求Action，实际applied_a反馈下一拍。
Teacher候选命令不等于实际命令是正常的，质检不得以此拒绝DAgger。
多步积分Loss仍来自BC分支，不用Student的未来轨迹冒充Teacher。
不必等待BC闭环完美才开始DAgger。

## B05 评价

独立Checkpoint入口：
- E1 Teacher-forced：网络记忆自主更新，外部积分/反馈来自Teacher，
  统计逐轴Action、IK、elbow及参考q/v/有效性、方向及相邻动作变化。
- E2 Self-integrated：Native执行自己的动作，物理反馈仍来自记录，
  统计100/200/500 ms、1/5/10 s及整段的积分轨迹误差。
- E3 Teacher-free mjlab：相同目标、初态、物理模型，分别独立控制，
  比较body_cmd/body_state、末端、时延、饱和、碰撞、完成率。
- E4 Test：只在独立物流Test集合上执行，真实任务成功率需后续真机验证。

在原始源时钟、固定80 ms和诊断拟合时延三个时间轴分别报告末端误差。
评价脚本将post-step反馈时间记为decision+5 ms，因此Teacher基线同时重算，
不将历史报告的拟合值直接当验收线。拟合只评价，不改训练标签。
模型选择优先独立闭环完成率、末端跟踪和时延，再考虑关节一致性、
自积分、Action和辅助预测。非阻塞性能问题记录，不增加硬门槛。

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
