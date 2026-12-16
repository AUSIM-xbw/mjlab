# MZ2603 全量分模块蒸馏与保护性联合训练

> 历史复现资料。下文的模型、命令、Test 流程与阈值仅对应当轮实验。当前约定见 [AGENTS.md](../AGENTS.md)。

实验从 `cfbe8bdac57284e80204fdb4226225b60e107ee2` 开始，使用独立分支
`experiment/unified-full-bc-20261209`。冻结 Teacher `55af492`、机器人、执行器和
200 Hz Student 契约沿用 [上一轮实验](../reports/mz2603_unified_policy/FINAL_REPORT.md)。
上一轮最佳 Action-only 权重指纹为
`df80c9d10824d76bb09b17ea8f6cd86b8a8a48f5e0b93ca78b0fb8717a287e37`。

历史 Action-only 与冻结 Teacher 都重新执行了本轮 31 条固定 Validation。
固定 50 ms 对齐后，历史 Action-only 的左右手平均位置误差为 43.30 / 43.26 mm，
Teacher 为 7.85 / 6.81 mm。逐轨迹结果保留输入、权重和评测指纹。
[本轮历史基线 E3 配对结果](../reports/mz2603_unified_full_bc/HISTORICAL_VALIDATION_E3.json)

[本轮技术报告与最终选型](../reports/mz2603_unified_full_bc/FINAL_REPORT.md)

## 数据生产

数据源是 `/home/admins/data/TEST-044_20261202-20261204_six_topics`。
完整盘点包含 1,231 个 MCAP 文件、1,227 个会话、21.661 小时录制到达时钟跨度。
原生产会话划分保留 977 条 Train 和 31 条固定 Validation，分别约 17.396 和 0.567 小时。
原 31 条 Test 作为历史回归。新 Test 从原来保留的 Test 范围内分日期抽取 31 条，约
0.575 小时。抽取使用历史冻结清单、训练计划、录制索引及原始文件哈希检查已知曝光。
其余历史保留会话、`env_test` 会话及历史无效会话不进入本轮优化。
[各会话及原始文件 SHA-256](../reports/mz2603_unified_full_bc/SOURCE_INVENTORY.json)

运行时使用的冻结清单逐字节归档，包含 Train、Validation 和新封存 Test 的会话、时长和源文件指纹。
[冻结训练及评测来源](../reports/mz2603_unified_full_bc/FROZEN_SOURCES.json)

先用 `mz2603_freeze_unified_full_corpus.py` 核对生产 Session 计划和全部原始文件。
用现有采集器合成 5 ms 网格的目标事件，重新运行原生 Teacher、执行器及独立物理世界。
目标记录保留原始时间戳、到达时间、手部有效位和合成后的事件。
`pack --incremental-frozen` 接续已发布的完整波形，`--finalize` 验证完整成员与哈希，并
从全部合格 Train 拟合归一化。新 Test 在本轮保留原始来源清单，留待后续验收。

```bash
uv run --with rosbags python scripts/mz2603_freeze_unified_full_corpus.py \
  --raw-root "$RAW" --session-plan "$HISTORICAL_SESSION_PLAN" \
  --frozen "$PREVIOUS_UNIFIED_SOURCES" --historical-run-plan "$HISTORICAL_RUN_PLAN" \
  --historical-trace-root "$HISTORICAL_TRACE_ROOT" --out "$STUDY/sources"
uv run --with rosbags python scripts/mz2603_collect_unified_policy.py collect \
  --frozen "$STUDY/sources/frozen_sources.json" --split train \
  --native "$NATIVE" --batch-size 64 --teacher-workers 8 --device cuda:0 \
  --out "$STUDY/replay-train"
uv run --with rosbags python scripts/mz2603_collect_unified_policy.py pack \
  --selection "$STUDY/replay-train/selection.json" --teacher-dir "$STUDY/replay-train/teacher" \
  --split train --native "$NATIVE" --arm-angle "$ARM" \
  --incremental-frozen "$STUDY/sources/frozen_sources.json" --out "$STUDY/packs-train" --finalize
uv run --with rosbags python scripts/mz2603_audit_unified_full_corpus.py \
  --frozen "$STUDY/sources/frozen_sources.json" --packs "$STUDY/packs-train/manifest.json" \
  --out "$STUDY/audit/phase0-train.json"
```

按相同命令用 `validation` 生产独立 Validation 教师波形和训练包。已有固定 Validation
输入可以通过 `--prepared` 复用重采样后的原始目标文件。收集器核对其源身份和文件哈希。
并行采集时各批次可用 `--ids` 指定不相交的 Train 会话，完成的原始目录依次写入同一份
增量包清单，最后一次才使用 `--finalize`。Train 增量打包默认并行处理三个已发布会话，
清单仍按会话顺序写入。用 `--pack-workers` 调整打包进程数。

质检报告独立复算目标插值、原生时钟、执行回执和动作监督有效位。报告按录制时长、
物理执行时长、合格执行时长及各类实际监督时长计数。覆盖统计包括腰部启动和大范围运动、
双臂臂型角、速度、加速度、急停和反向、近边界样本、缺手、断流及恢复。
物理结果中的困难状态独立计数，原始波形随正式证据保留。
部分审计分别报告已核对的原始录制时长和冻结清单的录制总时长。
[全量数据生产与质检结果](../reports/mz2603_unified_full_bc/PHASE0_REPORT.md)

## 分模块 BC

```bash
bash scripts/mz2603_pretrain_unified_full_bc.sh "$STUDY" "$NATIVE" "$ARM"
```

该入口运行 K1 三轮 Teacher 历史、K2 两轮 50% Student 历史、K3 两轮 75% 和 K4 两轮
100%。每轮按实际监督行遍历，K2–K4 在轮首用该轮起始权重从每条轨迹的实测初态重新递推。
Kinematic 在已评价的 K1 与 Student 历史候选中，按自主接纳或保持的双手 FK 误差和准入数
选择供 Reference 使用的权重。
Reference 冻结 Kinematic 与 Control，使用 Student 自主历史运行五轮并保留逐轮 E1。
[本轮 Reference 逐轮结果、分状态误差与 C1 父权重](../reports/mz2603_unified_full_bc/REFERENCE_E1.json)

如果配对 Validation 显示 Kinematic 自主递推明显退化，可以保留已完成的实验产物和最佳权重，
从交接记录进入 Reference。交接文件中的 `checkpoint` 与 `history` 相对 `$STUDY`，分别指向
选定权重与其 E1 目录。文件同时记录 `checkpoint_sha256`、`history_metrics_sha256`、
`train_pack_manifest_sha256`、`validation_pack_manifest_sha256` 和 `normalization_sha256`。
续跑复用已完成的响应标签缓存与配对 E1，校验哈希后生成准入分析并继续 Reference 和 C1。

```bash
bash scripts/mz2603_pretrain_unified_full_bc.sh "$STUDY" "$NATIVE" "$ARM" "$KINEMATIC_HANDOFF_JSON"
```

本轮 K2 首轮的配对 E1 出现退化。在第二轮重放期间结束该分支，保留首轮权重与训练证据。
Reference 使用 31 条固定 Validation 上选出的 K1 第 1 轮权重。
[实际 Kinematic 选型记录](../reports/mz2603_unified_full_bc/KINEMATIC_SELECTION.json)

C1 两组共享初始化、样本顺序和三轮优化预算。Action-only 只拟合动作，Response 组额外
拟合同状态的原生 q/v 扰动。响应留出会话保留其普通动作监督，扰动标签只用于响应评分。
C1 在相同的独立物理闭环上判断。C2 从选定 C1 权重继续优化两轮，处理组在同一 Teacher
实测、执行回执和 IK 输入下替换 50% Reference q/v 及有效度。对照组继续使用真实 Teacher
参考。原生扰动监督仍在干净参考上计算。记录实际被替换的行和独立闭环结果。
[本轮 C1 配对训练及 31 条独立物理验证](../reports/mz2603_unified_full_bc/C1_COMPARISON.md)
[本轮 C2 配对训练及已完成的 Validation 结果](../reports/mz2603_unified_full_bc/C2_COMPARISON.md)

C1 每组权重完成后即可开始该组评测。入口对入围权重和最后一轮权重运行固定 31 条
Validation，保存逐轨迹物理波形、三条固定场景的 Control 隔离诊断和展开命令。两组实际采样
完成配对核验后，生成供 C2 选型的汇总。训练尚在运行时，可额外传入 Phase 1 进程号以等待
相应的已完成训练结果。

```bash
bash scripts/mz2603_evaluate_unified_c1_pair.sh "$STUDY" "$NATIVE" "$ARM"
```

在导数留出会话上单独核对上一拍实际加速度响应。先验证该输入与上一拍执行回执一致，
然后固定名义 q/v、实测反馈和 Teacher 参考，逐轴对上一拍加速度做正负扰动。报告保留
原生重新求解的状态、约束标志、响应矩阵和各模型的同轴及跨轴误差。

以下命令中 `C1` 指由 Validation E3 选出的 C1 权重。`cohort` 复用 Phase 1 记录的有序
`--train`、`--validation` 和 `--storage-root` 参数。`response` 复用选中 C1 路线的响应参数。
`stimulus` 是固定 Validation 的输入，`teacher` 是本轮重新执行的原始 Teacher 基线目录。

```bash
uv run --with rosbags python scripts/mz2603_prepare_unified_control_reference.py \
  "${cohort[@]}" --checkpoint "$C1" --arm-angle-library "$ARM" --out "$STUDY/c2-inputs"
for fraction in 0 0.5; do
  uv run --with rosbags python scripts/mz2603_train_unified_policy.py \
    "${cohort[@]}" "${response[@]}" --stage control --epochs 2 --batch-size 1024 \
    --seed 26031220 --learning-rate 0.00015 --resume-optimizer --initial-checkpoint "$C1" \
    --normalization "$STUDY/packs-train/normalization.json" \
    --student-reference-cache "$STUDY/c2-inputs" --student-reference-fraction "$fraction" \
    --out "$STUDY/c2-$fraction"
done
uv run --with rosbags python scripts/mz2603_evaluate_unified.py "${stimulus[@]}" \
  --teacher-run "$teacher" --executor "$NATIVE/libmz2603_acceleration_executor.so" \
  --arm-angles "$ARM" --device cuda:0 --policy-device cuda:0 \
  --checkpoint "$CANDIDATE" --out "$EVALUATION"
```


C2 对照权重可在另一组训练期间提前跑同一批 Validation。评测结束后由
`scripts/mz2603_precomputed_unified_e3.py` 登记原始运行和逐文件 SHA-256。
主流程只在命令参数、权重、物理资产、输入及波形均通过核验时复用这次独立 E3。

## 保护性联合训练

完成 C1 配对训练及完整 Validation E3 后，可以运行下面的入口完成 C2、分模块选模、
联合筛选、E2 诊断和推荐模型的 ONNX 检查。入口为每次调用保存展开的复现命令。

```bash
bash scripts/mz2603_compare_unified_full_bc.sh "$STUDY" "$NATIVE" "$ARM"
```

从独立 E3 冻结的最佳分模块权重分出对照。代表性 Train 会话以完整物理序列开始，所有
候选共享冻结子集和优化顺序。使用 `mz2603_train_unified_joint.py --fit-plan` 和
`--train-modules` 指定每个对照。对冻结 Control 的候选，动作梯度仍可回到 Kinematic 或
Reference。已有 4 拍 IK 梯度截断和 64 拍 BPTT 保留前向历史。逐更新保存整体和分模块
梯度、参数更新、模型来源和样本窗口。用 `--gradient-audit-period` 归档各损失的分模块梯度。

```bash
uv run --with rosbags python scripts/mz2603_select_unified_joint_fit.py \
  --packs "$STUDY/packs-train/manifest.json" --coverage "$STUDY/audit/phase0-train.json" \
  --frozen "$STUDY/sources/frozen_sources.json" --inventory "$STUDY/sources/raw_inventory.json" \
  --fraction 0.15 --out "$STUDY/joint-fit-plan.json"
uv run --with rosbags python scripts/mz2603_train_unified_joint.py \
  "${cohort[@]}" --checkpoint "$BEST_MODULE_BC" --arm-angle-library "$ARM" \
  --fit-plan "$STUDY/joint-fit-plan.json" --train-modules reference \
  --kinematic-lr-scale 0.01 --reference-lr-scale 0.03 --control-lr-scale 0.01 \
  --kinematic-bptt 4 --bptt 64 --episode-batch 64 --gradient-audit-period 128 \
  --epochs 1 --out "$STUDY/j2"
```

其余候选共用同一父权重、子集和学习率设置。J1 训练 `control`，J3 训练
`kinematic reference`，J4 训练 `kinematic reference control`。J5 只在稳定候选支持
继续研究时进入。在初始筛选报告里单独列出实际梯度、参数改变量、上游精度和闭环结果。

四组训练结束后，用原始优化日志、采样索引和权重核对配对预算及冻结模块。
核验同时记录 J2、J3 的 Action 损失向上游传播的梯度范数，以及全部候选的实际参数改变量。

```bash
uv run --with rosbags python scripts/mz2603_audit_unified_joint_pair.py \
  --phase3 "$STUDY/phase3" --baseline "$BEST_MODULE_BC" \
  --selection "$STUDY/phase2/bc-choice.json" --out "$STUDY/phase3/paired-optimization-audit.json"
```

选模以完整 31 条独立 Validation E3 为准。左右手分别报告固定 50 ms 误差、拟合后误差和
可辨识时延，同时保留模式、准入、关节限位、严重积分脱离、自碰撞和完成率。
报告优先比较实际物理越限和严重积分脱离，随后比较双手平均固定 50 ms 位置误差。
联合模型进入最终推荐比较前，须改善固定 50 ms 位置误差，并维持分模块模型的物理限位、
名义限位时长、严重脱离和自碰撞表现。对比本轮分模块基线、合格联合候选和上一轮历史
基线后记录推荐权重。E3 分层报告保存名义越限的连续区间和最长拒绝持续时间。
ONNX 检查使用被选权重真实 Validation 闭环中的正常、启动、缺手和历史状态样本，
保留原始 FP32 数值容差和 IK 准入对比。
