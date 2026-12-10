# MZ2603 Unified Policy 全量 BC 与保护性联合训练

本轮推荐 **C1 Response 第 3 轮（J0）** 作为下一轮 DAgger 的父模型。固定 31 条 Validation
独立物理闭环全部完成。J0 左右手在固定 50 ms 下的平均位置误差为 25.12／19.15 mm，
实际物理越限和严重积分脱离均为零。四种保护性联合策略完成了匹配的筛选预算，
其中 J3 最接近 J0。J0 保留为最终 BC 权重。[最终模型选型原件](FINAL_SELECTION.json)

本报告对应《Goal：MZ2603 Unified Policy 全量数据 BC 与保护性联合训练研究》，原始文件
SHA-256 为 `4525cea5b5f9b60ec10cb1cf3ed229d1530e5b37bde7e190a3ef4f1c15a41b7c`。

## 数据与冻结条件

原始库盘点得到 1,231 个 MCAP 文件、1,227 个会话和 21.661 小时录制数据。冻结 Teacher
`55af492238ad869ba2a7c7b573818cea8287bcab` 重新执行了 977 条 Train 和原有的 31 条
Validation。两条全程 HOLD 的 Train 留存原始日志并从训练剔除。975 条合格 Train 覆盖
17.215 h 物理执行和 12,229,657 个有效动作监督拍。新的 31 条 Test 保留来源指纹，供后续验收。
11 份实际训练配置的 Train、归一化、优化及 Validation 成员均与封存来源核对通过。
Train、Validation 和新 Test 的会话与原始文件内容指纹均互斥。
[质检与覆盖](PHASE0_REPORT.md) · [冻结划分](FROZEN_SOURCES.json) · [实际训练来源隔离核验](SOURCE_ISOLATION_VERIFICATION.json)

本轮以全量合格 Train 的归一化训练全新分模块权重。模型沿用 MZ2603 V1.1、16 轴、5 ms
步长、482 维输入及 3,942,628 个参数。所有独立 E3 使用相同目标、初态、执行器、物理配置
和评分窗口。时延中位数只纳入可辨识的内部拟合，精度主比较使用固定 50 ms。
[运行与复现方式](../../docs/mz2603_unified_full_bc.md)

## 分模块 BC

K1 在全部合格 Train 上完成三轮。固定 Validation 自主历史下，接纳或保持构型的双手 FK
位置 RMSE 从首轮的 21.13／16.03 mm 变为第二轮的 32.35／18.36 mm、第三轮的
59.53／31.33 mm。K2 的 50% Student 历史首轮测得 39.73／47.32 mm。在第二轮历史
重放中按回归保护停止，后续使用 K1 首轮完成 Reference 和 Control。K2 首轮原始权重和
优化日志均保留。原始采样索引在中断时尚未发布，另有按日志和实际曝光核对的确定性复算。
[运动学选型和 K2 证据](KINEMATIC_SELECTION.json)

Reference 使用选中的 Kinematic 产生的 Student 自主历史，在 975 条 Train 上训练五轮，
共 60,525 次更新和 61,975,435 次决策访问。第五轮在固定 Validation 上的 Reference
位置和速度 RMSE 为 0.02164 rad 和 0.25172 rad/s，权重及逐轮证据已冻结。
[Reference 逐轮 E1](REFERENCE_E1.json)

C1 的 Action-only 与 Response 两组各完成三轮、35,832 次更新。实际动作行顺序和批次
配对。Response 第 3 轮在固定 50 ms 下为 25.12／19.15 mm，Action-only 第 3 轮为
24.67／23.87 mm。按固定的物理闭环选型规则，双手平均位置误差更低的 Response 第 3 轮进入 C2。
[C1 实际配对及隔离闭环](C1_COMPARISON.md)

C2 的两组各完成两轮、23,888 次更新。混合组在 Student Reference 输入下改善了同状态
E1，加速度误差从 1.3023 降至 1.1549 rad/s²，首轮独立 E3 为 40.03／32.14 mm。混合
第二轮达到 54.79／49.50 mm 和 84 个严重积分脱离轴拍，超过阈值的名义越限最长持续
60.315 s。等预算纯 Teacher 对照的最佳 E3 为 26.78／22.51 mm。C2 四个权重均保留。
[C2 对照、错误分解和选型原件](C2_COMPARISON.md)

因此分模块基线 J0 冻结为 C1 Response 第 3 轮，权重 SHA-256 为
`ac533b61a78d4dae848109f6f6366d38d60418e1f8c315d8709615067d5f83ce`。在全部 31 条
Validation 上，双手固定 50 ms 平均位置误差由历史 Student 的 43.28 mm 降至 22.13 mm，
减少约 48.9%。可辨识时延中位数为 50／49 ms，正常跟踪占 96.12%。冻结 Teacher 的位置
误差和时延分别为 7.85／6.81 mm 和 47／48 ms。[完整分模块选型](BC_SELECTION.json)

## 保护性联合训练

J1 至 J4 从 J0 的同一权重出发，使用按日期、速度、腰部运动和缺手分层选出的 149 条 Train。
每组对同一完整轨迹窗口执行 1,614 次 AdamW 更新，实际监督 1,965,313 拍，占合格 Train
物理拍数的 15.86%。四组的窗口索引、监督掩码统计及 Response 采样完全一致。Kinematic
梯度每 4 拍截断，整体 BPTT 为 64 拍，前向历史跨窗口延续。Gradient Clip 为 1.0。
[分层清单](JOINT_FIT_PLAN.json) · [完整配对优化审计](JOINT_OPTIMIZATION_AUDIT.json)

学习率按开启的模块采用 Kinematic 3e-6、Reference 9e-6、Control 3e-6。每组以相同顺序
评分 103,296 次 Control Response 扰动。扰动用于这一轮的诊断评分，优化目标保留 IK、臂型角、
Reference、Action 等原有监督。Action Loss 的抽样梯度在 J2 到达 Reference，在 J3 同时
到达 Kinematic 和 Reference。两组的 Control 参数逐位等于 J0。

### 实际权重改变量与 E1

位置、速度和加速度分别以 rad、rad/s 和 rad/s² 报告。E1 使用录制反馈与名义执行回执，
Student 自主推进 IK 历史。数值以完全匹配的有效监督通道计算。

| 组别 | 参数相对改变量 Kinematic／Reference／Control | IK RMSE | Reference q RMSE | Reference v RMSE | Action RMSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| J1 | 0／0／0.519% | 0.02902 | 0.02164 | 0.25172 | 1.24599 |
| J2 | 0／0.489%／0 | 0.02902 | 0.02137 | 0.24630 | 1.30383 |
| J3 | 0.357%／0.504%／0 | 0.02472 | 0.01984 | 0.24672 | 1.26946 |
| J4 | 0.359%／0.514%／0.554% | 0.02212 | 0.01608 | 0.24507 | 1.22809 |

### 独立 E3 及选型

各组使用同一初态、物理资产、固定 31 条 Validation 和同一评分窗口。以下位置和姿态用固定
50 ms 对齐，时延为可辨识的配对轨迹内部拟合中位数。

| 组别 | 位置左／右（mm） | 姿态左／右（°） | 时延左／右（ms） | 跟踪占比 | IK 准入 | 名义越限拍 | 自碰撞拍 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 历史 Action-only | 43.30／43.26 | 6.57／5.84 | 53／55 | 89.06% | 89.70% | 1,439 | 1,078 |
| J0 | 25.12／19.15 | 3.81／2.77 | 50／49 | 96.12% | 96.78% | 204 | 570 |
| J1 | 44.20／40.83 | 6.62／5.81 | 57／57 | 80.96% | 81.49% | 20,017 | 349 |
| J2 | 28.47／26.77 | 3.75／3.77 | 52／51 | 92.43% | 93.00% | 3,601 | 124 |
| J3 | 26.83／22.80 | 3.50／3.44 | 50／52 | 94.03% | 94.62% | 3,692 | 196 |
| J4 | 39.07／34.71 | 5.16／5.01 | 51／51 | 89.45% | 90.03% | 5,569 | 151 |

每组均完成 31/31，实际物理越限拍数和严重积分脱离轴拍数均为 0。名义越限阈值为 1 mrad，
自碰撞阈值为 1 mm。IK 准入占比以有目标可用的控制拍计数。

J3 是位置均值最低的联合候选，为 24.82 mm，J0 为 22.13 mm。J3 名义越限拍数为 3,692，
J0 为 204。J4 在 E1 中的 IK 和 Reference 位置误差具有优势，独立 E3 左右手位置误差为
39.07／34.71 mm。四组的位置误差和名义越限时长均高于 J0，联合晋级名单为空。
本轮在四组保护性筛选后结束优化预算，保留全部联合权重及退化证据。
[联合选型与各权重指纹](JOINT_SELECTION.json)

## 误差归因

J0 从参考首节点到名义指令的平均位置误差投影为 18.94／15.61 mm。J3 的这一项为
17.34／16.20 mm，左手目标到接纳或保持 IK 的投影从 J0 的 8.14 mm 增至 15.37 mm。
J4 的两段左手投影分别为 26.27 mm 和 26.62 mm。J0 名义指令与实测位置之间的平均空间
距离为 5.66／5.27 mm。位置投影按目标到实测的方向计算，各层贡献在同一批样本上相加。
[E3 分层统计](E3_LAYER_SUMMARY.json)

J0、J3、J4 的最长连续名义越限分别为 0.390、2.365、5.035 s，最长连续 IK 拒绝分别为
5.925、7.265、42.865 s。联合组的 E1 进步伴随实际闭环访问状态、准入及名义积分轨迹的改变。
现有波形支持优先调查闭环访问状态和指令侧累积误差。网络容量固定，容量影响需要独立对照。
合格 Train 中双臂臂型角在各自 12 个等宽区间中覆盖 4 个区间，优先把该覆盖信息用于后续
采样。具体覆盖计数已随数据审计保留。
[覆盖和质量报告](PHASE0_REPORT.md)

在 128 个留出状态上，固定实测、名义 q/v、Teacher IK 和 Reference，逐轴改变上一拍实际
加速度。2,048 个扰动的原生重新求解通过一致性核对。对 2,047 个平滑无约束同轴通道，
J0 的平均响应斜率为 0.8316，原生值为 0.8203，同轴和跨轴响应 RMSE 为 0.01457 和
0.00414。唯一命中约束的同轴样本上，J0 斜率为 0.8029，原生斜率为 0。该类状态的
响应表现仍需更多约束样本验证。
[原始动作扰动与模型对照](PREVIOUS_ACTION_RESPONSE.json)

## E2 回放与同状态替换

两组均完成 31 条录制反馈回放。Student 保留自己的 IK 历史和名义积分，接收相同的录制
实测反馈。关节指令 RMSE 以 6,464,112 个轴拍对比 Teacher，末端误差按名义指令 FK 计算。

| 组别 | 指令位置 RMSE（rad） | 指令速度 RMSE（rad/s） | 固定 50 ms 命令 FK 误差左／右（mm） | 名义越限拍 |
| --- | ---: | ---: | ---: | ---: |
| J0 | 0.0532 | 0.2135 | 23.26／20.23 | 454 |
| J3 | 0.0398 | 0.1801 | 18.49／17.95 | 1,394 |

J3 的回放指令更接近 Teacher。独立 E3 中，J0 的误差和名义越限更低。
[匹配输入的 E2 与 E3 原件](E2_E3_COMPARISON.json)

在 J0 真实访问的三段 Validation 上，固定测量、执行回执和历史，只逐项替换 Control
输入。对共同有效的 76,144 个轴拍，Student 的加速度 RMSE 为 3.7267 rad/s²。只替换
匹配的 Reference q/v 节点时降至 0.8621 rad/s²。只替换 Reference 有效度为 3.7288，
只替换当前 IK 为 3.7243。该受控替换给出了这三段访问状态上的 Reference q/v 误差影响。
[同状态替换及可复用输入指纹](FINAL_CONTROL_INPUTS.json)

## 静态 ONNX

导出的 FP32 图固定 Batch-1 和 482 维输入。六个输出分别为 16 维绝对加速度、16 维 IK、
4 维臂型角编码及各为 4×16 的 Reference 位置、速度和有效度 logits。检查使用三条独立
Validation 里的 22 个实际输入，覆盖启动、单手有效、常规跟踪、制动、保持及递推历史。
图与权重的指纹已绑定。22 个样本的 CPU PyTorch 与 ONNX 主机 IK 准入一致。
[原始 ONNX 检查及样本](ONNX_PARITY.json)

原检查将整批 PyTorch 推理与逐条 ONNX 推理比较。在 `atol=1e-5, rtol=1e-4` 下，原检查
保留一个加速度元素超差的结果。超差来自 0467 首拍的 `Rarm4_Joint`，绝对差为
`2.6971e-5 rad/s²`，其中复用 ONNX Control 输入得到的上游差异份额为 `1.9096e-5`，
Control 和后端残差为 `7.8753e-6`。添加诊断输出后原 ONNX 的六个结果均可逐位复现。

将 CPU PyTorch 也按相同 Batch-1 形状逐条推理，在原容差下六个输出均通过，IK 准入
结果依然一致。保留原整批结果、逐条结果和实际失败样本。ONNX 的 SHA-256 为
`95f489f0381a3b11920d453393a45902f04a5a89cb0b4f6ec2476c5fa8d6d86d`。
[数值归因及两种批量形状的结果](ONNX_NUMERICAL_ATTRIBUTION.json)

## 下一轮 DAgger

从 J0 收集 Student 自身历史、测量状态及实际执行加速度。在相同访问状态上查询冻结的
原生 Teacher，优先覆盖持续 IK 拒绝、名义越限、制动反向、缺手恢复及稀少的臂型角状态。
保存实际执行回执和 Reference q/v、有效度、Action 标签。将触发约束的上一拍加速度响应
纳入专门的留出评价，扩大当前只有一个约束同轴样本的覆盖。

初始对照可冻结 Kinematic 和 Control，先验证访问状态上的 Reference q/v 监督与一致性
损失。再根据相同 Validation 的独立 E3，判断是否单独适配 Control 并保留原有 Action
和 Response 监督。新 Test 留待候选冻结后的最终验收。

## 复现与产物

复现说明包含原始库盘点、200 Hz 重采样、冻结 Teacher 回放、不同模块的训练、固定
Validation E3、E2 和 ONNX 命令。附件另存每次实际运行展开的命令、配置、逐更新训练
日志、原始索引、优化器状态、权重、响应扰动和物理波形。
[复现入口](../../docs/mz2603_unified_full_bc.md) · [文件清单和 SHA-256](ARTIFACT_MANIFEST.json)

| 交付 | GitHub Release 内的包 | 包内路径 |
| --- | --- | --- |
| 推荐 BC 权重、AdamW 和归一化 | `mz2603-unified-full-bc-c1-response-training.tar.zst` | `phase1/c1-response/checkpoint_0035832.pt` |
| ONNX 图与原始数值检查 | `mz2603-unified-full-bc-final-diagnostics.tar.zst` | `results/onnx/policy.onnx`、`results/onnx/onnx_metrics.json`、`results/onnx/parity.npz` |
| 最终录制反馈回放 | `mz2603-unified-full-bc-modular-e2.tar.zst`、`mz2603-unified-full-bc-joint-e2.tar.zst` | `results/modular-e2/`、`results/joint-e2/` |
| 数值差异复现与两层配对核验 | `mz2603-unified-full-bc-final-review-evidence.tar.zst` | `audit/`、`provenance/attribute_unified_export.py`、`results/commands/` |

清单逐文件记录相对路径、用途、大小、SHA-256、实验组和所属附件。可按清单下载对应包，
校验包 SHA-256 后用 `tar --zstd -xf` 解压，再核对所需成员的指纹。K2 原始未发布的采样
索引、后续停掉的训练和封存的 Test 均有单独记录。原始 MCAP、完整 Train 包与 C2 Train
Reference 缓存留在本地，复现使用冻结清单、哈希和对应运行命令。

本轮 CPU 测试套件实测 1,323 通过、28 跳过。冻结来源、连续采样、实际参数更新和物理
评测的针对性核验均保留。全仓库 `make check` 在原基线和本轮结果均留下 74 个既有 Ruff
问题和 104 个 Ty 诊断，具体日志随附件交付。
