# Unified Policy 正式训练与评测

> 历史复现资料。下文的模型、命令、Test 流程与阈值仅对应当轮实验。当前约定见 [AGENTS.md](../AGENTS.md)。

正式训练使用冻结 Train 的新版 Teacher 有效录制。Validation 使用独立录制的
31 条 Teacher 基线和同源输入。Test 保留到 [Validation 选型冻结](mz2603_unified_acceptance.md) 后。
以下命令给出正式实验的预定预算。各阶段保存实际曝光、误差和独立闭环结果，超出物理
验收目标的差距写入实验结论。
[最终技术报告和交付入口](../reports/mz2603_unified_policy/FINAL_REPORT.md)

## 工程回归验证

仓库的 `tests/` 在 CPU 环境完成两组标记测试，共 1,323 项通过、28 项跳过。
快测含 1,319 项通过，慢测含 4 项通过。起点 `a825d01` 与本分支原先的快测均出现同样
9 个执行器随机化测试失败，原因是测试夹具提供了控制输入地址字段，运行代码读取的是
执行器模型索引。夹具改用实际读取的 `global_actuator_ids` 后复测通过。

```bash
CUDA_VISIBLE_DEVICES='' FORCE_CPU=1 uv run --with rosbags python -m pytest -q tests/ -m 'not slow'
CUDA_VISIBLE_DEVICES='' FORCE_CPU=1 uv run --with rosbags python -m pytest -q tests/ -m slow
```

两个 CPU 结果位于 `preflight/python_suite_cpu_fast_formal_v2.log` 和
`preflight/python_suite_cpu_slow_formal_v1.log`。基线与当前分支的全仓 `make check`
仍有相同文件和诊断类型分布的 74 条 Ruff 和 60 条类型诊断。本次修改的 Python 文件
分别通过 Ruff 和 `ty` 检查。

## 准备训练输入

在仓库根目录运行。`UNIFIED_NATIVE` 指向技术方案冻结的两份原生库目录，
`UNIFIED_ARM_ANGLE` 指向已验证的实测臂角库。原始质检流程见
`git show 4504661:docs/mz2603_unified_data_validation.md`。
`run` 使用新的实验输出目录。`cache` 可由同一批源文件的后续阶段复用。

Kinematic、Reference 和 Control 共用同一份按轨迹原顺序展开的 482 维观测。
在同一批实际 Train 轨迹上，新旧缓存的所有字段逐项相等。31 条录制的三套展平缓存
从 2,188,720,056 字节降至 1,035,756,520 字节。正式 Train 的前 159 条通过记录
也完成了对照。归一化逐位一致，曝光统计完全一致。归一化在同次运行中从 3.27 秒降到
0.96 秒，曝光汇总从 0.54 秒降到 0.13 秒。证据位于
`formal_study_v1/worker_handoff/formal-training-storage-reuse-review.json`。

```bash
set -euo pipefail
base=artifacts/mz2603_unified_200hz
train_packs="$base/formal_train_v1/packs_incremental"
valid_packs="$base/formal_validation/packs"
run="$base/formal_study_v1"
cache="$base/formal_training_cache"
run_python() { uv run --with rosbags python "$@"; }

jq -e '.finalized and .expected_episodes == 341 and (.episodes | length) == 341 and .frozen_split == "train"' "$train_packs/manifest.json"
jq -e '(.episodes | length) == 31 and all(.episodes[]; .split == "validation" and .status == "accepted")' "$valid_packs/manifest.json"
[[ "$(sha256sum "$train_packs/normalization.json" | cut -d' ' -f1)" == "$(jq -er .normalization_sha256 "$train_packs/manifest.json")" ]]
mapfile -t train < <(jq -r --arg dir "$train_packs" '.episodes[] | select(.split == "train" and .status == "accepted") | $dir + "/" + .path' "$train_packs/manifest.json")
mapfile -t valid < <(jq -r --arg dir "$valid_packs" '.episodes[] | $dir + "/" + .path' "$valid_packs/manifest.json")
mapfile -t stimulus < <(jq -r '.episodes[].source_input' "$valid_packs/manifest.json")
[[ ${#train[@]} -gt 0 && ${#valid[@]} -eq 31 && ${#stimulus[@]} -eq 31 ]]
cohort=(--train "${train[@]}" --validation "${valid[@]}" --storage-root "$cache")
arm=(--arm-angle-library "$UNIFIED_ARM_ANGLE")
scales=(--normalization "$train_packs/normalization.json")
```

基础预训练脚本在每轮优化结束时保存权重、AdamW 状态、实际采样索引和曝光统计，然后开始
Validation。若验证中断且输出目录内已有 `validation_pending.json`，可按保存的配置重试该轮验证。

```bash
run_python scripts/mz2603_train_unified_policy.py --retry-validation --out "$run/03-kinematic"
```

重试会检查源文件和训练证据的哈希，并使用已保存的权重生成评分和正式 checkpoint。如果原计划
还有后续训练轮次，重试只完成待验证轮次的评分，整次训练仍视为未完成。
在 Pilot 录制上的短流程注入验证中断后，恢复的权重、优化器、采样、曝光和评分与原流程一致。

## Kinematic 和 Reference

Kinematic 先学 Teacher 关节、臂角和 FK，再比较 Teacher 历史与 Student 自主历史。
读 `03-history/result.json` 中各组的完整 Validation 准入、选择/保持关节误差和曝光记录。
下面的 `k` 选择自主历史组用于可复现实验，保留对照的权重和报告。Reference 两组
使用相同的 Kinematic 权重和采样顺序，比较四个节点的 q/v、有效性和一致性。
两组共用初始权重在 Teacher 和 Student 历史下的验证分数。各组完成训练后独立评估这两种输入。
使用 `pilot/training/reference-paired-wide/` 留存的三条 Validation 录制、33,943 拍和权重复核，
共享初评和两组末评的全部指标与归档一致。

```bash
run_python scripts/mz2603_train_unified_policy.py "${cohort[@]}" "${scales[@]}" \
  --stage kinematic --epochs 1 --batch-size 1024 --out "$run/03-kinematic"
k0="$run/03-kinematic/$(jq -er .selected_pretraining_checkpoint "$run/03-kinematic/result.json")"
run_python scripts/mz2603_retrain_unified_kinematic.py "${cohort[@]}" "${arm[@]}" \
  --checkpoint "$k0" --variant teacher_forced --variant student_mix_temporal \
  --epochs 1 --batch-size 512 --out "$run/03-history"
k="$run/03-history/student_mix_temporal/$(jq -er .student_mix_temporal.checkpoint "$run/03-history/result.json")"
run_python scripts/mz2603_reference_unified.py "${cohort[@]}" "${arm[@]}" \
  --checkpoint "$k" --epochs 1 --batch-size 512 --out "$run/04-reference"
ref="$run/04-reference/$(jq -er .outcomes.student_history.final_checkpoint "$run/04-reference/result.json")"
```

正式 Kinematic 预训练完成 4,043 次更新。历史对照从同一份预训练权重出发，
每组完成 8,085 次更新，实际行索引、批次边界及曝光逐项一致，每组覆盖
4,139,378 个唯一优化时刻。混合组使用 2,069,689 个 Student 历史输入，
并监督 63,662,803 个相邻关节增量元素。

| 训练历史 | Validation 自主准入（共 386,185 个目标事件） | 自主接纳或保持的 IK RMSE（rad） | 自主接纳或保持的 FK 位置 RMSE L/R（mm） | 相邻关节增量 RMSE（rad） | Teacher 历史下 IK RMSE（rad） |
| --- | ---: | ---: | ---: | ---: | ---: |
| Teacher 历史 | 101,768 | 0.16106 | 79.61 / 98.22 | 0.03884 | 0.00710 |
| 混合 Student 历史与相邻监督 | 356,835 | 0.14100 | 73.35 / 54.10 | 0.01004 | 0.01429 |

两组在 31 条 Validation 上各回放完整的 404,007 拍，使用相同录制反馈，
由 Student 自己累积 IK 历史。Reference 阶段沿用混合组权重。这里的 FK 是
接纳或保持的 IK 与 Teacher IK 之间的差异，实际末端跟踪由后续独立 E3 打分。
[正式 Kinematic 结果与产物哈希](../reports/mz2603_unified_policy/formal_kinematic_history.json)

正式 Reference 两组从同一份权重出发，每组完成 8,446 次更新，访问相同的
4,323,898 个优化时刻。非 Reference 权重与归一化逐张量保持一致。下面两组均在
31 条 Validation 的 Student 实际回放历史上评分。

| Reference 训练输入 | q RMSE（rad） | v RMSE（rad/s） | q/v 一致性残差 RMSE（rad/s） | 有效位差异率 |
| --- | ---: | ---: | ---: | ---: |
| Teacher 历史 | 0.13957 | 0.44500 | 0.07424 | 6.62% |
| Student 历史 | 0.09767 | 0.33906 | 0.06446 | 1.11% |

位置、速度评分共用 25,333,504 个有效节点轴项。有效位差异率对应真值与预测门限
不一致的比例，按布尔差异 RMSE 的平方计算。Control 两组从 Student 历史组的同一份
权重开始。 [正式 Reference 结果与产物哈希](../reports/mz2603_unified_policy/formal_reference_history.json)

## Control 和联合训练

Response 标签可在语料封存后独立生成。`held` 是预先记录的留出源，要求该源同时有
位置和速度的有效在线扰动。命令优先使用 Pilot 留出源；若该源不可用，按源哈希排序选择。
基线组和响应组使用相同的 `cohort`、`ref`、留出源和预算，输出各自的权重和响应评分。
核对响应幅值、方向和扰动覆盖。两个 Control 权重各跑完整的 31 条独立 Validation，
将正式进入 BC 的权重和选择依据写入实验记录。

每条已发布的 Train pack 可单独生成 Response 扰动。`--ids` 为每个分片指定互斥的
已接收来源。归档的首个 128 条发布边界中有 127 条通过，已生成 65,024 次扰动和
64,829 个有效响应向量。同一 Train 664 单独运行和接在 329 后运行，输出二进制逐字节
一致。封存后只生成其余已接收来源的标签，以下工具逐条核对 pack、波形、时钟和扰动文件，
要求全部分片正好覆盖封存清单的已接收 Train，再写出正式训练可读取的缓存。
训练的数据加载器已读取这 127 条的所有向量，验证了位置与速度通道和独立留出录制。
合并记录及加载核验位于 `formal_study_v1/05-response-verified-128/`。

```bash
run_python scripts/mz2603_merge_unified_response.py \
  --packs "$train_packs/manifest.json" \
  --native "$UNIFIED_NATIVE/libmz2603_distillation_native.so" \
  --cache "$EARLY_RESPONSE_MANIFEST" "$FINAL_RESPONSE_SHARDS"/part-*/manifest.json \
  --out "$run/05-response"
```

也可以按下面的代码从整个封存语料直接生成一个新缓存。若正式合并文件已生成，直接
从 `rc` 变量所在的行继续。

```bash
run_python scripts/mz2603_cache_unified_response.py --packs "$train_packs/manifest.json" \
  --native "$UNIFIED_NATIVE/libmz2603_distillation_native.so" \
  --ticks-per-episode 256 --columns-per-tick 2 --seed 26031208 --out "$run/05-response"
rc="$run/05-response/manifest.json"
jq -e --argjson count "${#train[@]}" '(.episodes | length) == $count and all(.episodes[]; .path != null or (.response_exclusion == "no_eligible_response_ticks" and .train_vectors == 0))' "$rc"
held=$(jq -er --arg pilot e878c6c3d09a41d1a31a7c7d29e03d7e2cb93e55e941c80b5884bd7dd705a25b '
  [.episodes[] | select(.path != null and ((.train_vectors_by_column[:16] | add) // 0) > 0 and ((.train_vectors_by_column[16:] | add) // 0) > 0) | .source_sha256] |
  if length < 2 then error("response sources lack position and velocity probes")
  elif index($pilot) then $pilot else sort | last end' "$rc")
held_response=(--response-cache "$rc" --response-held-source "$held" --response-batch-size 64)
response=("${held_response[@]}" --response-gradient-ratio 0.05)
run_python scripts/mz2603_train_unified_policy.py "${cohort[@]}" "${scales[@]}" "${held_response[@]}" \
  --initial-checkpoint "$ref" --stage control --epochs 1 --batch-size 1024 --out "$run/05-control-action-only"
run_python scripts/mz2603_train_unified_policy.py "${cohort[@]}" "${scales[@]}" "${response[@]}" \
  --initial-checkpoint "$ref" --stage control --epochs 1 --batch-size 1024 --out "$run/05-control"
action_control="$run/05-control-action-only/$(jq -er .selected_pretraining_checkpoint "$run/05-control-action-only/result.json")"
response_control="$run/05-control/$(jq -er .selected_pretraining_checkpoint "$run/05-control/result.json")"
run_python scripts/mz2603_audit_unified_control_pair.py \
  --action-only "$run/05-control-action-only" --response "$run/05-control" \
  --initial-checkpoint "$ref" --out "$run/05-control-training-audit.json"
evaluate_validation() {
  run_python scripts/mz2603_evaluate_unified.py "${stimulus[@]}" \
    --teacher-run "$base/formal_validation/teacher/validation" \
    --executor "$UNIFIED_NATIVE/libmz2603_acceleration_executor.so" \
    --arm-angles "$UNIFIED_ARM_ANGLE" --policy-device cuda:0 --checkpoint "$1" --out "$2"
}
evaluate_validation "$action_control" "$run/05-control-action-only-e3"
evaluate_validation "$response_control" "$run/05-control-response-e3"
run_python scripts/mz2603_compare_unified_eval.py \
  --run "action=$run/05-control-action-only-e3" --run "response=$run/05-control-response-e3" \
  --out "$run/05-control-e3-comparison.json" --markdown "$run/05-control-e3-comparison.md"
```

训练对照报告核对实际优化行、批次和记录边界逐项一致，保留两组的原始日志哈希和留出
响应分数。读取 checkpoint 逐张量核对冻结的上游参数和归一化。留出源在动作和响应
样本中的优化曝光均为零。用全部 31 条 E3 比较完成率、实测限位、脱离、自碰撞、逐手
时延与误差，记录 Joint BC 初始化权重的选择依据。

用留存的宽域 Pilot 对照验证了上述核验工具。两组各有 251,806 次动作行访问，
覆盖 182,174 个独立时刻。响应组实际使用了 62,976 次扰动样本，覆盖 9,687 个
不同向量，留出源曝光为零。将同一批中的两行互换后，工具能识别采样顺序不一致。
实际 Pilot 审计在 `pilot/training/control-wide-paired-optimizer-audit-v2.json`。

正式两组各完成 4,182 次更新和 4,281,544 个唯一动作行。动作索引文件的 SHA-256
完全一致。响应组优化了 267,648 次扰动向量，覆盖 135,921 个不同向量。
1197 在两组的动作和响应优化曝光均为零，两组均保留相同的 Kinematic、Reference
和归一化参数。

| 正式 Control | Validation 同状态动作 RMSE（rad/s²） | 留出 q 对角导数 RMSE（s⁻²） | 留出 v 对角导数 RMSE（s⁻¹） |
| --- | ---: | ---: | ---: |
| 动作监督 | 0.46263 | 2.47960 | 0.82675 |
| 动作与响应监督 | 0.50487 | 0.56660 | 0.10681 |

Validation E1 使用同一批记录中的 IK、参考及回执，在 6,400,496 个有效动作轴项上
评分。留出导数分别使用 256 个 `q` 及 256 个 `v` 对角样本。正式 E3 则让两个
Student 分别从自己的物理反馈和历史计算下一拍。 [正式 Control 训练证据](../reports/mz2603_unified_policy/formal_control_pretraining.json)

所有完整 E3 继续用原始目标时间轴评分。时延搜索只计算用于选定偏移的误差，选定后
再完整计算位置与姿态。20 个归档的手侧案例逐项复算，包括 6 个缺目标和 3 个达到
150 ms 搜索上界的案例，结果与旧实现和原始报告一致。该批末端评分耗时从
23.98 秒降为 2.29 秒。原始物理步进仍是独立闭环的主要耗时。

将 Validation 选出的 Control 权重路径设为 `CONTROL_CHECKPOINT`。下面的联合训练使用
Pilot 中已核验的低学习率和响应保留设置。

一次真实 Train 前缀的无更新测速覆盖了较宽的并行组。该测量固定 BPTT 为 64 拍，包含
前向、反向和梯度裁剪。31、64、96 路分别达到 2,821、5,831、8,761 个决策/秒，
同期峰值分配约为 157、290、425 MiB。短窗口中所有参与轨迹均活跃。完整轨迹准备、
优化器步进和 Validation 另计。较宽并行组也会改变梯度批次和每轮的更新次数，
这些数字用于容量评估。可复现实测为
`formal_study_v1/joint-bc-width-capacity-v1.json`。随后对同一批完整录制实际构造了
31、64、96 路训练输入，峰值分配分别约为 983、2,085、3,166 MiB。96 路含
1,099,613 个实际决策，最长轨迹 12,618 拍。构造记录位于
`formal_study_v1/joint-bc-full-group-preparation-v1.json`。正式首轮仍采用下方 31 路配置。

```bash
control="${CONTROL_CHECKPOINT:?Set the Control checkpoint chosen on Validation}"
[[ "$control" == "$action_control" || "$control" == "$response_control" ]]
joint=(--episode-batch 31 --bptt 64 --kinematic-bptt 4 --kinematic-lr-scale 0.01 --control-lr-scale 0.01)
run_python scripts/mz2603_train_unified_joint.py "${cohort[@]}" "${arm[@]}" "${joint[@]}" "${response[@]}" \
  --checkpoint "$control" --epochs 1 --out "$run/06-joint"
jckpt="$run/06-joint/$(jq -er '.[-1].checkpoint' "$run/06-joint/validation_e1.json")"
evaluate_validation "$jckpt" "$run/06-joint-e3-validation"
```

正式 Joint BC 完成了 2,628 次更新，在 339 条 Train 录制访问 4,318,291 个决策，
并使用 168,192 次响应扰动样本。完整留出源 1197 未参与优化。31 条 Validation 的
E1 用实际录制的反馈及名义执行回执，并使用 Student 的自主 IK 历史。关节 IK、
Reference q/v 和动作的 RMSE 分别为 0.01936 rad、0.09715 rad、0.51896 rad/s 和
3.16153 rad/s²。这些结果与 Control 预训练 E1 的输入条件不同。

留出扰动的 q/v 对角 RMSE 分别从 2.47962 降至 2.42713 s⁻²、从 0.82673 降至
0.63376 s⁻¹。速度全矩阵 RMSE 从 0.31568 升至 0.48344 s⁻¹，主要变化在非对角项。
[Joint BC 和 E1 原始产物索引](../reports/mz2603_unified_policy/formal_joint_bc_e1.json)

### Joint BC 独立闭环和退化归因

两个 Student 均完成 31 条 Validation 和 404,007 个控制步。目标到达时间、目标状态和
初始反馈一致。两侧拟合时延均覆盖全部 31 条。误差为匹配窗口内各样本的算术平均。

| 控制器 | 等效时延中位数 L/R（ms） | 固定 50 ms 位置 MAE L/R（mm） | 拟合后位置 MAE L/R（mm） | 拟合后姿态 MAE L/R（°） | 名义越限拍（>1 mrad） | 严重脱离轴拍 | 自碰撞拍（>1 mm） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 冻结 Teacher | 47 / 48 | 7.85 / 6.81 | 7.66 / 6.72 | 1.06 / 1.00 | — | 0 | 337 |
| Control 动作组 | 53 / 55 | 43.30 / 43.20 | 43.39 / 43.21 | 6.59 / 5.84 | 1,316 | 0 | 1,092 |
| Joint BC | 68 / 54 | 142.67 / 117.34 | 142.56 / 117.30 | 24.11 / 14.69 | 72,955 | 33 | 1,929 |

两组 Student 的实测越限拍均为零。Joint BC 新增的持续脱离都发生在 Larm4，实测
自碰撞峰值从 5.31 增至 8.47 mm。固定 50 ms 的位置 RMSE 在 30 条左手和 29 条右手
轨迹上退化。两个 Student 对外部目标的逐拍可用性判断一致，但 Joint BC 的内部 IK
拒绝从 39,784 增至 66,310，保持从 41,016 增至 64,111 拍。0006 的 40–45 s
两手平均位置误差分别增至 322.30 和 271.67 mm。这一窗 Joint BC 有 646 拍保持。
逐拍复核表明，仅因位置范围触发的拒绝从 38,089 增至 63,943，最大的几处增量为
Larm4 下限、Rarm6 下限和 Larm6 上限。

固定 50 ms 的空间投影中，Reference 首节点到执行器指令的距离分量从 25.35 / 25.19 mm
增至 112.40 / 76.66 mm，是两手跟踪误差增量最大的部分。指令到实测 FK 的平均无符号
距离增至 12.52 / 5.72 mm。相对初始化，Kinematic、Reference、Control 参数向量的
变化范数分别占原范数 0.56%、27.53%、2.46%。1029 的左手在 38.5–39.0 s 内两组均
持续跟踪，无 IK 拒绝、碰撞或限位超出。指令到实测的平均距离由 6.50 降至 5.08 mm，
Reference 到指令的有符号分量由 −1.20 增至 170.15 mm。

保持实测反馈和执行回执的离线替换中，0726 的 55–60 s 使用原生 Reference q/v 后，
共同跟踪样本的加速度 RMSE 从 10.43 降至 3.23 rad/s²。0006 的 40–45 s 同项误差
从 8.80 升至 9.06 rad/s²。两个窗分别有 7,248 和 4,640 个有效轴样本。

用同一 CPU 和 31 条录制给两份权重重算 E1，Joint BC 的 IK RMSE 从 0.02031 降到
0.01936 rad，Reference 速度 RMSE 从 0.33794 升到 0.51905 rad/s，动作 RMSE 从
2.84704 升到 3.16271 rad/s²。预定的多步组沿用这份 Joint 权重，用真实执行回执约束
名义积分，分别记录 E2 指令变化和独立 E3 的改变量。
[完整 E3 配对结果与离线归因证据](../reports/mz2603_unified_policy/formal_joint_e3_diagnostics.json)

同一份 Joint 权重在 E2 完成 31 条、404,007 拍，逐拍核对录制反馈及输入时钟。
关节指令 q/v 相对 Teacher 的 RMSE 为 0.16310 rad 和 0.39624 rad/s，实际执行加速度
差异的 RMSE 为 11.22373 rad/s²。以指令计算的双手 FK 固定 50 ms 位置 RMSE 为
106.58 / 69.69 mm，Teacher 指令为 17.67 / 15.01 mm。名义越限在 E2 为 20,816 拍，
进入 E3 独立物理闭环后增至 72,955 拍。
[Joint E2/E3 原始分卷、配对结果及 SHA-256](../reports/mz2603_unified_policy/formal_joint_validation_pair.json)

## 多步积分和物理闭环

使用已评估的 Joint BC 权重做下一组。用完整真实 Teacher 回执监督连续 4、10、20、40 拍
名义积分和命令 FK，再独立跑 E3。根据同轨迹的固定 50 ms/实际时延误差、完成率、
自碰撞和脱离情况判断哪组进入 DAgger 对照。

按正式配方的 31 路并行和 64 拍 BPTT 窗口，预检核对了封存的 340 条真实 Teacher
录制，预计优化使用留出源以外的 339 条及 2,628 个更新块。4、10、20、40 拍的
有效回执前缀分别有 66,502、66,111、65,263、63,812 个，另有 4,281,544 拍
命令 FK 回执和 7,281,584 个时延对齐手部标签。预检与正式训练一致，将决策时间加上
录制起点后再与绝对标签时钟比较。在 0664 上已用实际积分损失函数逐项核对计数。
实际优化曝光仍以训练结束后的采样统计为准。
[全量标签预检](../reports/mz2603_unified_policy/formal_rollout_label_preflight.json)

```bash
run_python scripts/mz2603_audit_unified_rollout_coverage.py \
  --joint-config "$run/06-joint/config.yaml" --sealed-train "$train_packs/manifest.json" \
  --storage-root "$cache" --out "$run/07-rollout-coverage-preflight.json"
```

多步组在窗口内携带 Student 名义积分状态，同时加入多步和 FK 目标。对照记录这套配方
带来的整体变化。逐状态 Teacher 加速度监督在随后独立采集的 DAgger 阶段获取。

正式多步组完成了预定的 2,628 次更新。实际 4、10、20、40 拍及两项 FK 计数和预检
逐项一致，训练窗口和 Response 采样索引与 Joint BC 逐字节一致。根据首个有效更新
校准后，多步积分、命令 FK、时延对齐 FK 的正式 Loss 系数分别为 0.389108、0.086867、
0.040110。相同的 31 条 Validation E1 中，Reference 速度 RMSE 从 0.51896 增至
0.54021 rad/s，动作 RMSE 从 3.16153 增至 4.70671 rad/s²。留出响应的 q/v 对角
RMSE 为 2.09592 s⁻² 和 0.66784 s⁻¹。
[多步训练计数、权重和 E1 原始证据索引](../reports/mz2603_unified_policy/formal_rollout_e1.json)

```bash
run_python scripts/mz2603_train_unified_joint.py "${cohort[@]}" "${arm[@]}" "${joint[@]}" "${response[@]}" \
  --checkpoint "$jckpt" --rollout-pack-manifest "$train_packs/manifest.json" \
  --command-fk-gradient-ratio 0.10 --delay-aware-gradient-ratio 0.05 \
  --epochs 1 --out "$run/07-rollout"
rollout="$run/07-rollout/$(jq -er '.[-1].checkpoint' "$run/07-rollout/validation_e1.json")"
evaluate_validation "$rollout" "$run/07-rollout-e3-validation"
```

Joint BC 和多步积分训练在最后一轮优化后先保存权重、AdamW 状态、实际采样、曝光
和梯度配比，再进行 E1 及留出响应评分。如果评分中断且已写出 `validation_pending.json`，
可在原目录恢复评分。恢复会核对输入和产物哈希，并使用保存的设备、精度及批次设置。

```bash
run_python scripts/mz2603_train_unified_joint.py --retry-validation --out "$run/06-joint"
```

多步积分使用同一命令，将输出目录设为 `$run/07-rollout`。已有 128 次更新的 Pilot
多步权重重试后，E1 和留出响应分数与原记录逐项一致，模型和 AdamW 张量逐位一致，
采样及训练日志哈希一致。修改测试副本中的一行训练日志后，工具拒绝评分。
另用一次优化更新的工程烟测在 Joint BC 进入 E1 时注入中断，从完整暂存证据恢复，恢复中
优化器调用次数为零。 [两项恢复核验](../reports/mz2603_unified_policy/joint_validation_recovery.json)

用同一批 Validation 输入补齐 Joint 与 rollout 的 E2。E2 读取已录制的 Teacher
实测反馈，并用 Student 的历史、名义积分和原生执行器生成指令。它衡量指令差异，正式
选型使用各模型自己的仿真反馈和完整 E3。

```bash
evaluate_nominal() {
  run_python scripts/mz2603_evaluate_unified_nominal.py "${stimulus[@]}" \
    --checkpoint "$1" --teacher-run "$base/formal_validation/teacher/validation" \
    --executor "$UNIFIED_NATIVE/libmz2603_acceleration_executor.so" \
    --arm-angles "$UNIFIED_ARM_ANGLE" --policy-device cuda:0 --out "$2"
}
evaluate_nominal "$jckpt" "$run/06-joint-e2-validation"
evaluate_nominal "$rollout" "$run/07-rollout-e2-validation"
```

正式多步组和 Joint BC 的 E2、E3 均完成同一批 31 条、404,007 拍。多步组 E3 拟合后
的左右手位置 MAE 为 75.82 / 69.51 mm，姿态 MAE 为 9.99 / 11.15°，时延中位数为
46 / 59 ms。两组实测越限均为零，名义越限从 72,955 降至 3,119 拍，严重脱离从
33 降至 0 轴拍，自碰撞超过 1 mm 从 1,929 降至 619 拍。E2 执行加速度差异 RMSE 从
11.22373 降至 6.225 rad/s²，关节指令位置差异 RMSE 从 0.16310 升至 0.2024 rad。
根据独立 E3 选用多步组作为 08 的采集和配对训练父权重。
[正式 E2/E3 结果、父权重决策和本地归档](../reports/mz2603_unified_policy/formal_rollout_validation.json)

## 定向 DAgger 与实验收尾

比较完整 E3 后，记录作为采集者的 Joint 或 rollout 权重。用冻结 Train 的完整轨迹
采集 Student 实际遇到的状态及同状态 Teacher 标签。保留常规运行和困难事件，分别记录
近限位、脱离、恢复及交还事件的覆盖。原生接管恢复使用单独的
恢复采集并记录实际执行者。复现命令见
`git show 4504661:docs/mz2603_unified_recovery_collection.md`。

冻结候选样本的来源、数量和修复目标后，按当时的成对训练命令
（`git show 4504661:docs/mz2603_unified_dagger_optimization.md`）
做一轮固定预算的对照。沿用已验证的每组 128 次更新、每批 256 行、混合组替换 25% 的
预算。以两组实际训练曝光和完整 E3 判断这次监督的作用。把参与最终选型的各组结果放入
同一个比较记录，保留未达标或退化实例及各阶段中间量误差。随后执行
[选型冻结、一次 Test 和导出验证](mz2603_unified_acceptance.md)。

正式采集使用 [冻结的 Train 来源表](../reports/mz2603_unified_policy/formal_dagger_train_cohort.json)。
117、244、1129 分别邻近原始实测臂速统计的 P10、P50、P90。907 在剩余接受轨迹中拥有
最大的新版 Teacher 仿真实测腰部角度跨度。590 在 Pilot 的独立 Student 闭环中出现过
连续 36 拍 Larm4 脱离，本次使用实际选出的父权重重新测量。来源表记录这五条及五条
复习录制的原始、重采样和训练包哈希。复习录制与采集录制互斥，均来自封存 Train。

下面的 `DAGGER_PARENT` 使用完整 E3 后确定的父权重。采集先独立运行；在新父权重的
执行记录上按实际近限、脱离和连续拒绝选定接管案例，另存 Teacher 接管和交还回执。
成对更新使用独立采集的有效同状态标签，对比相同预算的真实 Teacher 复习组。

```bash
cohort_plan=reports/mz2603_unified_policy/formal_dagger_train_cohort.json
hash_file() { sha256sum "$1" | cut -d' ' -f1; }
frozen="$base/frozen_sources.json"
prepared="$base/formal_inputs/train/selection.json"
genuine="$train_packs/manifest.json"
[[ $(hash_file "$frozen") == $(jq -er .evidence.frozen_source_inventory.sha256 "$cohort_plan") ]]
[[ $(hash_file "$prepared") == $(jq -er .evidence.prepared_train_index.sha256 "$cohort_plan") ]]
[[ $(hash_file "$genuine") == $(jq -er .evidence.sealed_train_packs.sha256 "$cohort_plan") ]]
mapfile -t collect_ids < <(jq -er '.captures[].id' "$cohort_plan")
mapfile -t rehearsal_ids < <(jq -er '.rehearsal[].id' "$cohort_plan")
[[ ${#collect_ids[@]} -eq 5 && ${#rehearsal_ids[@]} -eq 5 ]]
dagger_sources=(--frozen "$frozen" --frozen-sha256 "$(hash_file "$frozen")" \
  --selection "$prepared" --selection-sha256 "$(hash_file "$prepared")" \
  --checkpoint "${DAGGER_PARENT:?Select the parent on Validation E3}")
capture="$run/08-dagger-capture"
run_python scripts/mz2603_collect_unified_dagger.py "${dagger_sources[@]}" \
  --ids "${collect_ids[@]}" --device cuda:0 --policy-device cuda:0 \
  --native "$UNIFIED_NATIVE" --arm-angles "$UNIFIED_ARM_ANGLE" --out "$capture"
jq -e --argjson expected "$(jq -c '[.captures[].id]' "$cohort_plan")" \
  '([.episodes[].source_id] == $expected) and all(.episodes[];
    .complete_stimulus and .eligible_for_same_state_supervision and
    .committed_ticks == .executed_ticks and .executed_ticks == .expected_ticks)' \
  "$capture/manifest.json" >/dev/null
fit="$run/08-dagger-paired"
rehearsal=(--genuine "$genuine" --genuine-sha256 "$(hash_file "$genuine")"
  --rehearsal-ids "${rehearsal_ids[@]}" --arm-angles "$UNIFIED_ARM_ANGLE")
pure=(--dagger "$capture/manifest.json"
  --dagger-sha256 "$(hash_file "$capture/manifest.json")")
run_python scripts/mz2603_train_unified_dagger.py "${dagger_sources[@]}" \
  "${rehearsal[@]}" "${pure[@]}" --out "$run/08-dagger-label-audit"
event_audit=(--capture "$capture/manifest.json"
  --capture-sha256 "$(hash_file "$capture/manifest.json")"
  --frozen "$frozen" --selection "$prepared")
run_python scripts/mz2603_audit_unified_dagger_events.py "${event_audit[@]}" \
  --out "$run/08-dagger-natural-events.json"
run_python scripts/mz2603_train_unified_dagger.py "${dagger_sources[@]}" \
  "${rehearsal[@]}" "${pure[@]}" \
  --optimize --seed 26031208 --steps 128 --batch-size 256 --mix-fraction 0.25 \
  --auxiliary ik reference --out "$fit"
run_python scripts/mz2603_audit_unified_dagger_events.py "${event_audit[@]}" \
  --training-indices "$fit/rehearsal_only/training_indices.jsonl" \
  --training-indices "$fit/dagger_mix/training_indices.jsonl" \
  --out "$run/08-dagger-difficult-window-exposure.json"
e1_checkpoints=()
for name in rehearsal_only dagger_mix; do
  checkpoint=$(jq -er --arg name "$name" '.[$name].checkpoint' "$fit/result.json")
  [[ $(hash_file "$checkpoint") == $(jq -er --arg name "$name" '.[$name].sha256' "$fit/result.json") ]]
  e1_checkpoints+=(--checkpoint "$name=$checkpoint")
  evaluate_validation "$checkpoint" "$run/08-$name-e3-validation"
  evaluate_nominal "$checkpoint" "$run/08-$name-e2-validation"
done
run_python scripts/mz2603_evaluate_unified_e1.py --joint-config "$run/06-joint/config.yaml" \
  --validation-manifest "$valid_packs/manifest.json" "${e1_checkpoints[@]}" \
  --storage-root "$cache" --out "$run/08-dagger-e1-validation.json"
```

单独的 E1 入口沿用 Joint 评分函数、精度和 Validation 顺序，核对训练包和臂角库哈希，
记录两组权重的独立结果。CPU 工程验证回放了已有的 9,256 拍，Joint 的准入数和各项
E1 指标与原报告一致，同次评分还读取了一份实际 DAgger 权重。

如实际独立轨迹触发默认恢复条件，选择有足够剩余时长的一条 `RECOVERY_TRAIN_ID` 做
单独的真实接管采集。用同一父权重、默认恢复门限和原生库。保留接管触发、Teacher
实际执行的轴、回执提交、交还及后续运行记录。出现未交还或没有适合触发条件的轨迹
时，记录实际覆盖。恢复采集仅做零更新审计，配对训练预算仍为上述两组。
`08-dagger-natural-events.json` 复放同一个恢复判断到首次触发。困难窗口曝光报告用
实际采样位置核对近限位、严重脱离和有效目标被 IK 拒绝的访问数及唯一决策数。

```bash
recovery="$run/08-recovery-capture"
run_python scripts/mz2603_collect_unified_recovery.py "${dagger_sources[@]}" \
  --ids "$RECOVERY_TRAIN_ID" --native "$UNIFIED_NATIVE" --arm-angles "$UNIFIED_ARM_ANGLE" \
  --device cuda:0 --policy-device cuda:0 --out "$recovery"
run_python scripts/mz2603_train_unified_dagger.py "${dagger_sources[@]}" "${rehearsal[@]}" \
  --recovery "$recovery/manifest.json" --recovery-sha256 "$(hash_file "$recovery/manifest.json")" \
  --out "$run/08-recovery-label-audit"
```

正式采集的 5 条 Train 录制共执行 64,515 拍，全部提交执行回执。自然采集提供了
63,994 个有效决策和 1,023,904 个同状态动作轴标签。专项录制 0907 采用默认恢复条件，
完成 12,500 拍，包含 9 次 Teacher 接管和 9 次交还，以及 4,976 个实际执行的恢复轴
样本。最后一次交还后继续执行 409 拍。

两组各完成 128 次更新，每组实际访问 32,768 行。混合组的 8,192 行替换来自自然采集，
其余 24,576 个复习采样位置与复习组一致。31 条 Validation 的 E1 中，复习组和混合组的
动作 RMSE 分别为 2.65891 和 4.69493 rad/s²，IK RMSE 分别为 0.03313 和 0.09425 rad。
[正式采集、配对训练、恢复及 E1 原始证据索引](../reports/mz2603_unified_policy/formal_dagger_fit_e1.json)

## 全量独立 Validation 的 Pilot 父模型基线

取此前 Pilot 的 Control-wide Response 权重 `checkpoint_0000492.pt`，在全部
31 条冻结 Validation 上使用 CUDA 并行仿真。相同初始实测状态、5 ms 决策时钟、
原始目标流及独立 Teacher 逐条核对通过。Student 完成 31 条、404,007 个控制步。
该权重作为后续正式阶段的比较基线，训练来源是此前的 Pilot Train 子集。

| 控制器 | 固定 50 ms 位置误差 L/R（mm） | 拟合位置误差 L/R（mm） | 拟合姿态误差 L/R（°） | 内部最优拟合时延中位数 L/R（ms） |
| --- | ---: | ---: | ---: | ---: |
| Pilot Student | 84.37 / 76.80 | 81.82 / 75.86 | 13.32 / 10.32 | 99 / 81 |
| 冻结 Teacher | 7.85 / 6.81 | 7.66 / 6.72 | 1.06 / 1.00 | 47 / 48 |

Student 左手有两条轨迹的拟合落在 150 ms 搜索上界。固定 50 ms 评分保留这两条。
实测越限为零，名义越限超过 1 mrad 有 8,383 拍，峰值为 0.3472 rad。严重脱离的
96 个轴拍均发生于 Larm4，集中于 1028、0726、0595。超过 1 mm 的自碰撞有 59 拍，
峰值 1.9001 mm。

归档 IK 门限逐拍复算得到 357,376 次准入、28,809 次拒绝。其中 20,091 次只触发
位置限制，8,633 次只触发连续性限制，85 次同时触发。Waist2 和 Larm4 的位置超限
分别参与 12,038 和 4,674 次拒绝。同一拍可以触发多个关节的限制。

对固定 50 ms 的共同有限样本做有符号空间投影。在左、右手各约十万个样本上，目标到
保留 IK 的平均分量分别为 45.37、43.55 mm，IK 到首个 Reference 节点为
−19.81、−23.18 mm，Reference 到 native command 为 57.84、55.68 mm，
command 到实测 FK 为 0.96、0.75 mm。这些是实际闭环轨迹上的分解，各环节的独立
因果影响需要在保持同一状态或重新运行的对照中验证。

31 路评测总耗时约 19 分 14 秒，含波形和评分。满 31 路时，每批主机决策中位数为
37.43 ms，仿真步进和反馈为 24.48 ms。归档后使用优化版评分重新计算全部 124 个
Student／Teacher 手侧端点，逐项一致。

评测、门限和空间归因位于 `formal_study_v1/validation-control-wide-pilot-parent-v1*`。
完整对照 JSON 的 SHA-256 为
`3ead5523af8b382e5b8541dc0f08894bd9e7f7a4570306ceab1abb2b98fe8f31`，
四段空间投影汇总的 SHA-256 为
`bc9bbae636f427b8aa5546078ad9a1e410a1f16728b18cae669615eb3e9dd126`。

## 正式动作监督组 Validation

动作监督组在全部 31 条冻结 Validation 上完成了 404,007 个独立物理控制拍。
与相同原始轨迹、初态、时钟和仿真资产的 Teacher 对照，两侧均有 31 个内部最优时延拟合。

| 控制器 | 时延中位数 L/R（ms） | 对齐位置 MAE L/R（mm） | 对齐姿态 MAE L/R（°） | 实测越限拍 | 严重脱离轴拍 | 自碰撞超过 1 mm 拍数及峰值（mm） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 正式动作监督 Student | 53 / 55 | 43.39 / 43.21 | 6.59 / 5.84 | 0 | 0 | 1,092 / 5.31 |
| 冻结 Teacher | 47 / 48 | 7.66 / 6.72 | 1.06 / 1.00 | 0 | 0 | 337 / 4.04 |

固定 50 ms 下的左右手位置 MAE 为 43.30 / 43.20 mm。按与 Pilot 父模型相同的
100,491 / 100,528 个有限位置样本做空间投影，目标到保留 IK 的平均分量从
45.37 / 43.55 mm 降至 27.84 / 27.14 mm，Reference 首节点到执行器指令的分量
从 57.84 / 55.68 mm 降至 25.35 / 25.19 mm。指令到实测 FK 的平均无符号距离
仍为 5.19 / 5.41 mm。这些分量衡量真实闭环轨迹上的空间差异。

动作组的自碰撞中有 1,081 拍发生在跟踪模式，161 段连续接触里有 160 段在连续跟踪
至少 100 ms 后开始。与 Teacher 和 Pilot 父模型按准确时钟比较，1,016 拍新增超阈值
接触在两条基线同拍均未出现。0625 在决策 7.825 s 达到最大穿透，1029 则在
42.915–43.000 s 持续接触且两条基线同拍均未超阈值。原波形只保存每拍最大穿透值。

在围绕这两次接触的离线回放中，保持实际反馈、Student 历史和上一执行回执，仅替换
Control 输入中对时的 Reference q/v，原始加速度相对同状态 Teacher 的 RMSE 在
0625 从 9.78 降为 3.78 rad/s²，在 1029 从 8.18 降为 1.03 rad/s²。这项回放
定位了两个窗内的加速度差异。接触变化的物理因果仍未验证。正式选型使用与响应监督组
一致的独立 E3 对照。 [动作监督组 E3、分层与接触证据](../reports/mz2603_unified_policy/formal_control_action_e3.json)

## 正式 Control 对照与 Joint BC 初始化

响应组也完成同样的 31 条 Validation 和 404,007 个物理步。两组共用推理后端、仿真
设备、初态和逐手评分样本。所有 31 条的左右手时延都在搜索区间内可识别。

| 正式 Control | 拟合时延中位数 L/R（ms） | 对齐位置 MAE L/R（mm） | 对齐姿态 MAE L/R（°） | 自碰撞超过 1 mm 拍数 / 峰值（mm） | 名义越限拍数 / 峰值（rad） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 动作监督 | 53 / 55 | 43.39 / 43.21 | 6.59 / 5.84 | 1,092 / 5.31 | 1,316 / 0.1019 |
| 动作与响应监督 | 52 / 54 | 52.79 / 54.05 | 7.79 / 7.04 | 1,800 / 6.28 | 4,991 / 0.0456 |

两组均无实测越限或严重脱离。响应组的名义越限峰值更低，每侧时延中位数少 1 ms。
动作组的双手位置和姿态误差更低，超阈值接触也更少，作为 Joint BC 初始化。联合阶段
按预定配比保留响应监督，用独立 E3 评测联合权重。
[Joint BC 初始化记录](../reports/mz2603_unified_policy/formal_control_joint_initialization.json)

## 已归档的预训练与 Validation 证据

`artifacts/mz2603_unified_200hz/delivery/` 下现有六个压缩卷，共 680 个原始文件。
包含 7 个正式预训练 checkpoint、训练配置、逐更新日志、采样和曝光、Response 标签、
两组 Control 的原始 E3 波形，以及冻结 Teacher 的 Validation 波形、IK、时钟和输入。
逐卷解压校验了成员的相对路径、大小及 SHA-256。

在对应的卷目录运行 `sha256sum -c SHA256SUMS` 核对实际压缩文件。用
`tar --zstd -xf <文件名>` 解包到新的复核目录。索引记录了每卷及成员清单的位置和哈希。
[本地归档索引](../reports/mz2603_unified_policy/formal_pretraining_validation_delivery.json)
