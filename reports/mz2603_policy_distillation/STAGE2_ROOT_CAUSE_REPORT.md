# MZ2603 Stage 2 全链路误差归因

**当前精度差同时来自上游参考偏差和下游闭环纠偏不足。** 固定八条 Validation
在各自时延对齐后，Teacher 左右手平均位置误差为 4.37/4.05 mm，R8 为
16.51/13.19 mm。Student IK 给原生 MPC 已明显退化，继续换入 Student
Preview q/v 后误差进一步增加。向 R8 提供正确 Preview 能改善同状态动作，
其名义位置反馈增益仍只有 Teacher 的约 35%。五个边界接管对照显示，Teacher
在 R8 的困难状态上仍有有效恢复动作。

两个种子的八组续训共完成 3,200 次真实更新和 120 次完整独立物理闭环，
记录 1,562,088 个 Student 控制拍。两个种子均观察到 Loss 和重采样的交互，
联合组减少了严重脱离，双手位置精度仍落后于冻结 R8。逐录制结果与训练
证据见 [实验评价](stage2_root_cause_evaluation.json) 和
[分层指标与训练审计](stage2_root_cause_metrics.json)。

## 固定基线和评价方法

实验以提交 `3fa9cd5bfafe1bfa1818fa71ab8126772d664c04` 的 R8 为起点。R8 的
SHA-256 为 `dba86ec25f61ee73c80387383088a549062731f7b69eb1da411f4a9f2a3f3f95`。
训练干预沿用冻结的 Train 录制和已通过质检的历史 DAgger 窗口。所有归因对照
在 Validation 上完成。主表以固定的 8 条录制（809、106、940、716、796、595、
200、204）为准，合计 104,690 个物理控制拍。补充组包括左臂第 4 轴的 140、
右臂第 4 轴的 673、腰部 Yaw 的 625、姿态误差突出的 6、低速及静止占比较高的
862 和连续运动的 1114。腰部 Pitch 典型失败已在 595。

仿真控制周期为 5 ms，物理步长为 1 ms，播放时延 80 ms。Student 的预览窗口为
80 ms，Teacher MPC 的参考时域为 60 ms，Express IK 的 Pitch 范围为
[0.025, 0.5] rad。物理与力矩前馈沿用冻结验证环境。所有独立闭环组均由各自
仿真反馈驱动，各拍提交自己执行的 q/v/a 回执。Teacher 旁路使用同一分支当拍的
实测反馈与目标历史，下一拍由实际执行的名义状态和加速度继续求解。

末端位置误差是每个有效原始目标与对应 `base_link` FK 的欧氏距离。姿态误差是
SO(3) 最短旋转角。每只手分别按共同有效目标样本取算术平均，样本数多的录制
在该误差统计中权重更高。时延先按录制拟合，再对可辨识录制等权计算平均值和
中位数。搜索范围为 0–300 ms，步长 5 ms。位置激励不足时按姿态 RMSE 拟合，
两者的目标 90 分位变化均低于 5 mm 或 0.5° 的片段标为低激励。最优点落在
搜索端点，或近最优区间宽于 30 ms 时，保留固定时钟误差并标注时延可辨识性。
原始时间、固定 80 ms、各组自身拟合和 Teacher 拟合按同一评估窗口计算。

## Task 0 · 重新计分的冻结基线

以下误差均为逐有效目标样本平均。斜线前后分别为左手、右手。该表复用上一轮的
完整物理波形。固定八条中，两组左右手的时延都可辨识，各 8 条。两手有效目标样本
分别为 26,051 和 26,045。

| 时间轴 | Teacher 位置（mm） | R8 位置（mm） | Teacher 姿态（°） | R8 姿态（°） |
| --- | ---: | ---: | ---: | ---: |
| 原始源时间 | 57.86 / 55.29 | 62.91 / 59.33 | 8.05 / 7.04 | 9.75 / 8.68 |
| 固定 80 ms | 26.54 / 25.82 | 33.99 / 31.48 | 3.72 / 3.33 | 6.48 / 5.78 |
| 自身拟合时延 | 4.37 / 4.05 | 16.51 / 13.19 | 0.54 / 0.55 | 4.79 / 4.31 |
| 固定 Teacher 拟合时延 | 4.37 / 4.05 | 16.68 / 13.38 | 0.54 / 0.55 | 4.84 / 4.34 |

Teacher 左右手拟合时延均值均为 141.25 ms，中位数均为 140 ms。R8 均值为
151.25 / 147.50 ms，中位数为 150 / 145 ms。自身时延对齐后的辅助位置 RMSE
为 Teacher 11.73 / 13.21 mm、R8 21.31 / 19.13 mm。Teacher 严重积分脱离
0 拍，R8 为 54 拍（0.052%）。接触率分别为 0.109% 和 1.269%。

0.5 s 片段单独检查了 862、788、796、204。862 的低速片段仍能辨识时延。
788、796、204 各有一个手部片段落入低激励，另有近最优区间过宽或最优点落在
搜索端点的片段。此类片段保留同一固定时钟下的误差，时延统计排除这些片段。

## Task A · 误差从哪里出现

两种访问态各有 26,148 个源事件，其中各有 26,147 个已准入 IK 事件。回放以入队
实时时间戳匹配同一事件，FK 使用两侧原始末端定义、`base_link` 和零命令 Roll。
先报告发送目标，另按 Express 的精确、近似和碰撞修复标签拆分。精确且未修复的
Teacher IK 对原始有效目标几乎无位置误差。仅比较近似但未修复的事件时，左右手
Teacher 的平均误差是 25.30 / 34.07 mm。碰撞修复事件相对原始有效目标的误差
是 25.42 / 41.00 mm。用 Express 当场修复后的目标评分，位置误差为
0.118 / 10.208 mm，样本数为 714 / 515。R8 访问态在有效原目标上的
Student IK 左右手位置为 22.26 / 18.69 mm，姿态为 5.46° / 4.44°。
同状态 Teacher IK 分别为 1.55 / 1.52 mm、0.012° / 0.176°。

| 同状态指标 | Teacher 访问态 | R8 访问态 |
| --- | ---: | ---: |
| Student 对同事件 Teacher IK 的关节角 RMSE（rad） | 0.05372 | 0.17729 |
| Student 对 Teacher IK 的左右臂型角 RMSE（°） | 3.25 / 3.47 | 16.95 / 17.56 |
| Student 对 Teacher IK 的左右手平均 FK 位置差（mm） | 23.09 / 22.09 | 22.63 / 19.24 |
| 13 个匹配节点的 Preview q RMSE（rad） | 0.03216 | 0.17686 |
| 13 个匹配节点的 Preview v RMSE（rad/s） | 0.37614 | 0.48926 |

R8 访问态的 q/v RMSE 按左臂、右臂、腰部分别为 0.191/0.547、
0.179/0.489、0.099/0.176，其中 q 单位为 rad，v 单位为 rad/s。沿
13 个整数时间节点，起点、
30 ms 和 60 ms 的 q RMSE 分别为 0.17696、0.17646、0.17954 rad，
对应 v 为 0.54596、0.47515、0.50455 rad/s。有效性判定的精确率为
98.57%，召回率接近 100%，但真实无效节点占比仅 1.46%，其中判为无效
的比例为 1.88%。84.68% 的误报位于最后一个 60 ms 节点。

在 R8 访问态以 Teacher 参考为底，Preview 只换 Student 腰部后，左右手的平均
FK 误差为 55.79 / 60.22 mm。只换双臂后为 60.21 / 65.11 mm，同时换腰和
双臂则为 22.31 / 21.10 mm。当前的构型误差有明显的腰臂补偿，各部位的数值
不能直接相加。动作侧 R8 原始输出到自己实际执行值的 RMSE 为 0.067 rad/s²，
同状态相对 Teacher 的误差为 8.69 rad/s²。以 R8 对独立 Teacher 同时刻物理
关节角的 16 轴 RMSE 按 0.1 rad 分层，较小偏差层动作 RMSE 4.92、投影
增益 0.535，较大偏差层分别为 10.52 和 0.252。

## Task B · 同状态与独立闭环 Oracle

IK 替换在事件 token 写入前发生，换入有效的 16 轴 IK 和对应臂型角。Preview
替换发生在 Reference Fusion 前，按整数时间戳使用有效 Teacher q/v，使用当拍
名义 q/v 计算误差。各组仍维护自己的 GRU 和其他内部特征。同状态重放共享实际
反馈和执行回执，独立物理闭环按各组自己执行后的反馈推进。有效性替换 BV 在 B2
基础上使用 Teacher 掩码。

| 组别 | Teacher 访问态原始动作 RMSE（rad/s²） | R8 访问态原始动作 RMSE（rad/s²） | R8 访问态执行后动作 RMSE（rad/s²） | R8 访问态投影增益 |
| --- | ---: | ---: | ---: | ---: |
| B0 冻结 R8 | 1.419 | 8.690 | 8.689 | 0.308 |
| B1 IK 和臂型角 | 1.401 | 8.512 | 8.512 | 0.324 |
| B2 Preview q/v | 1.503 | 7.785 | 7.768 | 0.417 |
| B3 联合 | 1.514 | 7.756 | 7.738 | 0.422 |
| BV Preview q/v 和有效性 | 1.504 | 7.785 | 7.768 | 0.417 |

B0 的诊断闭环在 104,690 拍复现冻结 R8。16 轴物理反馈 q/v RMSE 分别为
`6.60e-8 rad` 和 `1.04e-6 rad/s`，执行加速度 RMSE 为 `1.58e-5 rad/s²`。
显式 Preview 的作用随访问状态变化。它在 R8 偏离时改善单拍动作，也在 Teacher
状态下小幅增大动作误差。显式 Oracle 保留网络隐藏特征，因此单拍改善仍要
与独立物理闭环的响应变化一起解释。

在独立闭环里，B1、B2、B3 在固定 Teacher 时延下的左右手位置误差相对 B0
均为 8/8 条上升。B1 的严重脱离为 3,032 拍，106 一条占其中 2,980 拍。
B2 为 185 拍，B3 为 106 拍。一同替换两层使 B1 的严重脱离大幅回落，
但 B3 的位置误差仍大于 B0：29.77 / 35.12 mm 对 16.68 / 13.38 mm。
对同一目标样本的交互项 `B3 − B1 − B2 + B0`，左右手平均位置为
-12.47 / -21.86 mm，姿态为 -3.83° / -3.52°。两层替换的物理影响无法
线性相加。单拍动作 RMSE 下降也不足以预测闭环改善。
在 B2 基础上再换有效性，双手自身对齐位置误差都变化不到 0.04 mm，严重拍则
从 185 变为 141。这一差异主要来自个别边界时段。

## Task B+ · 原生控制链交叉替换

X1 保留 Express 事件求解、发布门控和历史，仅在同事件准入时将下发轨迹的位置
替换成 R8 显式 IK，沿用原 SharedTrajectory 插值及 Native MPC。X2 从 X1
继续换入 R8 的 Preview q/v，只有与原 MPC 下发完整时间网格精确匹配的关节
参与替换。固定八条上 X0 与 X1 的实际准入事件数逐录制相同。X2 的
1,674,297 个可替换轴拍全部匹配原生参考时间网格。将原 Teacher q/v 经由同一
诊断输入路径传入，三条录制的 76,608 个双方 Tracking 的轴拍上，加速度逐轴
相等。X0 闭环与冻结 Teacher 的固定八条接触拍总数同为 114，末端差在百分之一
毫米量级。原生 OSQP 使用原来的 2.5 ms 时间约束，独立运行中个别候选可改变。

以相邻原生节点的位置差分减去两节点速度的平均值，X1 各录制的 RMSE 为
0.008–0.015 rad/s，X2 为 0.495–0.906 rad/s。两组使用同样的参考采样
契约。换入整组预测 q/v 后，跟踪误差增加。q/v 差分不一致与这一退化同时发生，
单独改变该一致性仍缺少独立干预。完整网络优于
这两条替换链，说明其后续部分已经学到一定程度的补偿。这个结果也限制了将
B1/B2 闭环表现简单解释为 IK 或 Preview 本身无关的做法。

在额外六条 Validation、78,234 个物理控制拍上，X1 的左右手平均位置误差为
38.61 / 29.38 mm，X2 扩大到 104.79 / 128.21 mm。该组右手的自身时延对齐
仅统计所有分支时延都可辨的录制。固定 Teacher 时延时，X1 和 X2 的右手平均
位置误差分别为 37.60 和 157.11 mm。X2 严重脱离 14,301 拍（18.28%），
X1 为 401 拍（0.51%）。

## Task C · 名义状态局部反馈

同一决策前状态分别向名义 q 加减 0.005、0.01 rad，向名义 v 加减
0.05、0.1 rad/s。只改当前名义输入，固定实际反馈、Teacher 参考、时钟、上拍
实际加速度和扰动前的循环历史。每个 Student 探针从同一份 R8 缓存独立推理，
B2 局部对照也从这一缓存开始。样本按名义对实测 q 的 RMS 分出正常
（低于 0.04 rad）、小偏差（0.04–0.10 rad）和较大偏差（至少 0.10 rad）。
恢复样本满足之前 100 ms 内 RMS 从至少 0.06 rad 下降超过 0.015 rad，
边界样本距至少一轴的有效边界小于 0.03 rad。原生
MPC 每轴独立求解，每个扰动用独立冷工作区。另将未扰动冷解与当拍原暖解比对。
受速度、加速度限幅或明显单侧不对称影响的工作点单列，完整 16×16 矩阵和
单侧结果可由本地波形重建。此实验的增益是自然决策点附近的局部响应，不能
解释成完整 Teacher 对实测反馈的灵敏度。

| 名义输入扰动 | 平滑轴工作点 | Teacher 自轴响应均值 | R8 自轴响应均值 | B2 自轴响应均值 | R8 / B2 对 Teacher 的矩阵投影增益 |
| --- | ---: | ---: | ---: | ---: | ---: |
| ±0.005 rad | 5,542 | -47.17 | -17.04 | -16.64 | 0.360 / 0.352 |
| ±0.01 rad | 5,539 | -47.17 | -17.04 | -16.65 | 0.360 / 0.352 |
| ±0.05 rad/s | 5,539 | -11.83 | -4.40 | -6.31 | 0.372 / 0.534 |
| ±0.1 rad/s | 5,535 | -11.83 | -4.39 | -6.31 | 0.371 / 0.533 |

原生正向核对涵盖 14 条录制、352 个状态的 5,632 个轴工作点，未扰动动作相对暖解 RMSE 为
`4.04e-6 rad/s²`。给 R8 正确预览后，局部速度纠偏响应有部分恢复，位置
纠偏响应仍约为 Teacher 的 35%。在 ±0.005 rad 和 ±0.05 rad/s 两个较小档，
原 R8 非对角跨轴响应 RMS 分别为 3.95 和 1.78。这个差距发生在同一实际历史、
相同名义扰动和正确预览下，不能由目标轨迹整体时延解释。
以 ±0.005 rad 计，正常和较大偏离的增益分别是 0.370 和 0.331。速度在
同一分层分别为 0.378 和 0.357，换入正确 Preview 后为 0.544 和 0.510。
平滑工作点的本轴响应方向与 Teacher 一致。实际纠偏动作仍可异号，参考偏差、
动作基准和跨轴耦合都可能参与。四个扰动档各有 90、93、93、97 个轴工作点另行报告，
大多数触及加速度约束，两个速度档各有 3 个单侧未解的轴工作点。

## Task D · 边界接管

完整 Validation 的 31 条录制包含 402,690 拍。补录复现冻结 R8 的全部
850 个严重拍，逐拍严重掩码一致。左臂第 4 轴负侧贡献 652 拍、右臂第 4 轴正侧
19 拍、腰 Yaw 正侧 82 拍、腰 Pitch 正侧 60 拍，另外 37 拍来自左臂第 7 轴。
在左臂第 4 轴负侧，Teacher 要求的强反向加速度达到该轴 BC 幅值的第 90
百分位、而名义速度仍向外的 1,325 拍中，R8 有 282 拍方向错误、1,015 拍幅值不足
Teacher 的一半。在该侧 5,459 个有效参考拍中，有 5,452 拍的位置参考已位于
边界内至少 0.06 rad。

五个自然事件覆盖双臂第 4 轴和 Waist Yaw/Pitch，完成 80 个物理分支。所有 D0
对照都逐拍重现原 R8 严重区间。接管分支继承完整历史，接管前反馈位置差最大
0.000318 rad、速度差最大 0.000314 rad/s。持续偏离阶段的严重拍数如下，
第一列时间为接管区间，第二列为切回 R8 后 1 s。

| 接管时长 | D0 持续 R8 | D1 单轴 Teacher | D2 全轴 Teacher |
| --- | ---: | ---: | ---: |
| 100 ms | 81 / 140 | 14 / 10 | 14 / 0 |
| 200 ms | 155 / 66 | 14 / 0 | 14 / 0 |

持续全轴接管使 140、1028、673、625 的实测离边时间分别从 1,020、790、
365、955 ms 提前到 485、510、230、705 ms。595 的 R8 分支在 2 s 内未离开
Pitch 边界，全轴接管在 555 ms 离开。离边定义为实测在界内至少 0.06 rad 并
持续 50 ms。673 的持续接管落在原严重区间最后一拍，同窗口的名义越限积分从
0.04751 降到 0.01395 rad·s，但名义恢复时间从 475 ms 延至 590 ms。
严重发生前提前接管 100 ms，
切回后仍有 3/5 条出现严重脱离。该结果支持困难状态下的 Teacher 标签包含可执行
恢复动作，也显示介入时点、持续时间和切回后的 R8 行为都会影响恢复。

1028 左臂第 4 轴负侧的持续偏离拍中，实测 q 为 -2.18170 rad、v 为 0，
名义 q/v 为 -2.44909 rad 和 -0.86515 rad/s。参考已在边界内（q=-2.06407 rad、
v 接近 0），R8 继续输出 -1.227 rad/s²，Teacher 则输出向内的
+27.875 rad/s²。595 正侧 Pitch 的名义 q/v 为 0.81233 rad 和 +0.65658 rad/s，
实测 q 为 0.54417 rad，参考 q 为 0.50018 rad。R8 与 Teacher 分别输出
-3.95 和 -23.61 rad/s²。前两例分别呈现纠偏方向错误和纠偏幅值不足。

同为持续偏离后接管 200 ms，单轴接管相对 D0 的左右手平均位置变化是
-7.36 / -0.80 mm，姿态变化是 -0.89° / +1.04°。全轴接管的变化为
-13.76 / -9.25 mm 和 -1.93° / -0.50°。这些是接管及随后 1 s 内的固定
80 ms 共同目标误差。单轴纠正足以处理这五例的严重状态，全轴协调在恢复过程
中仍影响末端跟踪。

## Task E · 训练分布与实际优化曝光

恢复样本按真实接管后的控制拍和每拍 16 轴有效标签统计。正式 BC Train
包含 4,321,769 拍，无确认严重脱离。DAgger Train 包含 5,803,399 拍，其中
18,217 拍在决策前就已确认发生严重脱离，这些拍均进入最终 R8 父链训练，
累计曝光 154,726 次。按动作后的真实物理反馈确认，严重拍为 19,075，
累计曝光 159,488 次。首次确认前 500 ms 有 97,693 个独立拍、585,359 次曝光，
实际退出严重状态后的 500 ms 只有 10,285 个独立拍、87,723 次曝光。已有严重
标签被反复使用，独立退出事件的数量和严重时截取前缀仍影响训练分布。

最终 R8 的 8,660 个正式祖先更新中，1,692 次发生全模型梯度裁剪（19.54%）。
按真实优化中每拍、每轴的 Action 权重，纠偏代理占全部监督的 6.65%。其中
49.78% 的归一化残差进入 Huber 线性区，全体标签的线性区比例为 6.44%。
在固定 R8 输出上，纠偏轴贡献全部直接输出梯度绝对量的 22.86%，改用半平方
则为 36.36%。只看 DAgger，纠偏轴权重占 15.64%，纠偏残差进入线性区的
比例为 57.65%，直接输出梯度占比由 Huber 的 28.53% 增至半平方的 42.46%。
这里衡量的是损失对归一化动作残差的导数，梯度裁剪统计来自实际参数更新日志。

R8 对历史 DAgger 纠偏代理的投影增益为 0.519，Teacher/R8 动作 RMS 为
32.72/22.31 rad/s²。决策前已确认严重的有效训练轴上，投影增益为 1.004，
但 RMSE 仍有 13.99 rad/s²。严重解除后 500 ms 的投影增益为 0.855，RMSE
19.32 rad/s²，右臂第 4 轴相应为 0.678 和 22.32 rad/s²。高幅度动作在
已有严重样本上并非一律学不出来，真实释放过程的分布和误差更值得单独看。

按实际受控评估前冻结的 Train 抽样规则，重采样在相同 DAgger 来源和原窗口
长度档内，提高严重纠偏较多的完整窗口的抽取概率。各组从同一 R8 和原 Adam
状态续训，使用相同学习率峰值 2e-5、12 次预热、400 次更新及冻结归一化。
E0/E1 共享原样本顺序，E2/E3 共享重采样后的顺序。MSE 使用
`0.5 * ((a_student - a_teacher) / s_a)**2`，与 Huber 在小误差区间保持
同一曲率。每组 240 次更新来自 BC、88 次来自历史 DAgger、72 次来自最新
DAgger，BC 和 DAgger 批大小分别为 128 和 320。截断反传使用 128 拍，
积分 Loss 使用 200 ms 的预测窗口。其余辅助损失和训练分组保持一致。

原混采下，半平方相对同预算 Huber 的正常状态动作 RMSE 从 1.433 增至
1.629 rad/s²，自行积分的 q RMSE 从 0.127 增至 0.160 rad，同 R8 访问态
比较则从 8.703 增至 8.772 rad/s²。固定八条物理闭环的严重拍减少 772 拍，
其中 940 和 595 贡献了主要变化。补充七条的严重拍从 837 降至 604。
固定八条的双手平均位置变化仅为 -0.65/+0.14 mm。两组实际抽样顺序逐步
相同，模型净参数位移 L2 从 0.416 增至 0.704，历史/最新 DAgger 更新的
梯度裁剪率从 2.3%/0% 增至 50.0%/72.2%。半平方同时改变了实际优化步幅，
这些结果对应冻结优化器条件下的损失干预。
严重率变化为 -0.737 个百分点。按录制配对重采样的 95% 区间为
[-1.533, -0.009] 个百分点，3 条减少，5 条持平。双手位置差各自的 95%
区间均跨越零。

E2 对相同来源和长度档的困难窗口重采样后，DAgger 纠偏标签在原生
Action 目标中的权重从 E0 的 10.72% 增至 16.28%。纠偏轴曝光从 314.7 万次
增至 460.1 万次，独立纠偏轴标签从 314.7 万降至 301.9 万，独立窗口
从 1,444 降至 1,013。退出严重状态后 500 ms 内的独立曝光从
5,341 到 5,253，总曝光从 5,341 到 9,056。重采样改变了困难样本的训练权重，
独立恢复覆盖仍受原语料约束。

保持 Huber 时，E2 相对 E0 的固定八条物理位置从 18.70/14.58 增至
20.39/16.86 mm，姿态从 5.53°/4.62° 增至 5.72°/5.20°。严重拍从
900 降至 170，接触拍从 1,772 增至 3,423。额外七条的左右手位置也由
24.61/19.65 增至 28.02/25.17 mm。原 R8 同状态动作 RMSE 在这两个
续训组中为 8.703 和 8.732 rad/s²，高纠偏轴的误差未下降。

在重采样组内，E3 相对 E2 的固定八条双手位置改善 3.56/2.59 mm，
严重拍从 170 降至 8，接触拍从 3,423 降至 1,192。原混采下
E1−E0 的位置变化为 -0.65/+0.14 mm，位置交互项约为 -2.91/-2.73 mm。
按录制成对重采样，主种子的 95% 交互区间为左手 [-7.54, -0.01] mm，
右手 [-6.76, -0.41] mm。后续复核采用独立训练种子和相同的评估录制。
E3 的正常态动作 RMSE 为 1.723 rad/s²，自积分 q RMSE 为 0.177 rad，
原 R8 同状态动作 RMSE 为 8.792 rad/s²。这三项均是同种子四组中误差最大的。
额外七条的严重脱离为 616 拍，稍高于 E1 的 604 拍。主种子结果支持联合
配置有尾部收益，其幅度随录制和评价指标变化。

复核种子 26040802 从同一 R8 开始，使用相同四组配置和每组 400 次更新。
该种子的 E0 在固定八条上位置为 18.85/13.82 mm，姿态为 5.96°/4.64°，
严重 122 拍、接触 896 拍。与主种子原配置的 900 个严重拍相比，原配置本身
的尾部波动很大。复核 E0 实际抽到的训练轨迹中，决策前已确认严重的拍和退出后
500 ms 的恢复拍均为零。用同一基准继续训练时，随机种子会同时改变独立轨迹簇
覆盖，以下结果按各自种子内的配对差异解读。

复核种子保持原混采时，E1 相对 E0 的严重拍从 122 增至 349，
额外七条从 824 增至 1,233。固定八条接触拍从 896 降至 697，但双手
位置由 18.85/13.82 增至 24.37/17.13 mm，姿态由 5.96°/4.64° 增至
7.06°/6.55°。同状态原始动作误差为 8.715→8.788 rad/s²，也与主种子
的方向一致。原混采条件下，首种子的严重率收益未复现。

复核种子保持 Huber 时，E2 相对 E0 的位置由 18.85/13.82 变为
18.97/15.12 mm，严重拍 122→249，接触拍 896→1,142。姿态在左手略改善，
右手退化。额外七条的右手位置从 18.77 增至 21.22 mm，严重拍从 824
增至 908。原配置到重采样配置的严重率变化方向随训练种子反转。两个种子中，
右手位置误差和接触都增加。复核 E2 实际采到 87 个动作后首次确认严重的拍，
决策前已确认严重和严重退出后的样本数仍为零。

两个种子的 Loss 与采样交互项均为负。复核种子的位置交互为
-6.81/-2.91 mm，按录制配对重采样的 95% 区间为 [-8.51, -4.90]/
[-4.27, -1.38] mm。固定 Teacher 时延时，交互仍为 -6.74/-3.24 mm。
复核 E3 相对同种子 E0 的严重拍为 122→41，额外七条为 824→750。
左手平均位置改善 1.16 mm，右手增加 1.71 mm。两个种子中，联合配置均
减少了同预算原配置续训的严重脱离，也均增大了相对冻结 R8 的左右手位置
误差，未改善相同 R8 真正访问状态上的原始纠偏动作 RMSE。联合配置的
尾部收益和更低的平均跟踪误差是两个不同的评价结论。

## Task F · 显式输入与下游适配

冻结主干其余参数，从 R8 单独优化 Reference Fusion、Control Encoder、
Control GRU 和 Decoder，使用 B3 的精确显式替换条件，做 120 次小型诊断更新。
优化使用真实 BC 和 DAgger 的连续历史，共使用 400,933 个有效轴标签，
其中 DAgger 为 155,952 个。相同 R8 真正访问状态上，冻结 B3 的 7.756 rad/s²
在适配后降至 6.508 rad/s²，投影增益由 0.422 升至 0.577。在这一条件下，
原 R8 下游仍有可训练的控制差距。

F1 自行闭环后，左右手位置为 35.36 / 31.19 mm，姿态为 5.04° / 7.19°，
拟合时延为 142.50 / 140.00 ms。严重拍降到 23，但接触拍为 2,526，
仍高于 R8 的 1,329。对比冻结 B3，适配改善右手平均位置 3.95 mm，
左手反而增加 5.75 mm。改善单拍动作、时延和部分边界指标后，位置精度
依然没有超过原 R8。下游适配只在正确显式参考的诊断条件下进行。

另用 Train 的完整精确参考节点、名义 q/v 和实际前拍 a，训练每轴独立的线性
控制探针。在同一 R8 Validation 访问态且未逼近加速度和初始速度上限的
1,408,975 个轴标签上，探针动作 RMSE 为 0.507 rad/s²，投影增益为 0.984。
全体完整网格 1,410,235 个轴标签上的 RMSE 为 2.122 rad/s²，投影增益为 1.005。
临近约束的 1,260 个轴标签上误差上升到 68.94 rad/s²。约束分层使用真实
Teacher 标签事后划分，探针只用于离线评估可学习性。结果支持精确参考和名义
状态足以识别平滑区控制规律，边界
处仍需要约束感知。

## 统一的 Validation 闭环对照

所有组各跑完整固定八条，累计各 104,690 拍。时延为逐录制拟合后的等权
平均，位置和姿态为各组自身拟合时延下的逐目标算术平均。动作 RMSE 来自
相同 R8 访问状态，B、F、E 组评分均使用当场记录的 B0 旁路 Teacher 候选。
原生交叉组使用同状态原生重求的候选，X0 为其正向对照。同状态动作采用
rad/s²，严重率和接触率的分母为各组全部控制拍。

| 实验组 | 左/右时延（ms） | 平均位置（mm） | 平均姿态（°） | 动作 RMSE | 严重率 | 接触率 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Teacher | 141.25 / 141.25 | 4.37 / 4.05 | 0.54 / 0.55 | — | 0.000% | 0.109% |
| R8 / B0 | 151.25 / 147.50 | 16.51 / 13.19 | 4.79 / 4.31 | 8.690 | 0.052% | 1.269% |
| B1 IK Oracle | 157.50 / 146.25 | 30.36 / 35.28 | 8.55 / 7.98 | 8.512 | 2.896% | 4.074% |
| B2 Preview q/v Oracle | 150.00 / 144.38 | 28.87 / 34.97 | 5.64 / 8.18 | 7.785 | 0.177% | 2.853% |
| B3 联合 Oracle | 150.00 / 144.38 | 29.61 / 35.15 | 5.52 / 8.32 | 7.756 | 0.101% | 2.395% |
| BV Preview q/v 和有效性 Oracle | 149.38 / 144.38 | 28.91 / 35.01 | 5.64 / 8.18 | 7.785 | 0.135% | 2.838% |
| X0 原生正向对照 | 141.25 / 141.25 | 4.36 / 4.05 | 0.54 / 0.55 | 0.000 | 0.000% | 0.109% |
| X1 Student IK + Native MPC | 146.25 / 152.50 | 31.90 / 38.29 | 7.88 / 9.39 | 8.822 | 0.390% | 1.898% |
| X2 Student Preview + Native MPC | 178.75 / 176.88 | 62.86 / 75.78 | 13.26 / 21.06 | 8.679 | 6.801% | 3.371% |
| F1 联合 Oracle 下游适配 | 142.50 / 140.00 | 35.36 / 31.19 | 5.04 / 7.19 | 6.508 | 0.022% | 2.413% |
| E0 同预算原配置续训 | 150.00 / 149.38 | 18.70 / 14.58 | 5.53 / 4.62 | 8.703 | 0.860% | 1.693% |
| E1 半平方 Action 损失 | 150.00 / 148.13 | 18.05 / 14.72 | 5.53 / 4.71 | 8.772 | 0.122% | 1.024% |
| E2 Huber 和纠偏重采样 | 151.25 / 150.00 | 20.39 / 16.86 | 5.72 / 5.20 | 8.732 | 0.162% | 3.270% |
| E3 半平方损失和纠偏重采样 | 148.75 / 148.13 | 16.83 / 14.26 | 5.28 / 4.43 | 8.792 | 0.008% | 1.139% |

复核种子 26040802 同口径结果如下。

| 实验组 | 左/右时延（ms） | 平均位置（mm） | 平均姿态（°） | 动作 RMSE | 严重率 | 接触率 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| E0 同预算原配置续训 | 151.88 / 148.75 | 18.85 / 13.82 | 5.96 / 4.64 | 8.715 | 0.117% | 0.856% |
| E1 半平方 Action 损失 | 153.13 / 150.00 | 24.37 / 17.13 | 7.06 / 6.55 | 8.788 | 0.333% | 0.666% |
| E2 Huber 和纠偏重采样 | 152.50 / 150.00 | 18.97 / 15.12 | 5.78 / 4.87 | 8.745 | 0.238% | 1.091% |
| E3 半平方损失和纠偏重采样 | 152.50 / 146.88 | 17.69 / 15.53 | 5.40 / 4.80 | 8.782 | 0.039% | 0.741% |

## 归因矩阵

| 假设 | 支持证据 | 反向证据或限制 | 因果干预结果 | 结论 | 下一轮验证 |
| --- | --- | --- | --- | --- | --- |
| H1 显式 IK 和臂型角 | R8 访问态 IK 构型 RMSE 增至 0.177 rad，臂型角约 17° | 双手 FK 相对 Teacher 的偏差增幅远小于构型偏差，预测腰/臂有补偿 | X1 比 X0 的左右手平均位置分别增加 27.54/34.24 mm。B1 直接替换也退化，同状态动作仅改善 0.18 rad/s² | 运动学输出在独立原生链是实质瓶颈，在 R8 内与后端共同适配 | 在真实访问态监督 IK 和双手 FK，并分开验证关节构型与末端误差 |
| H2 Preview q/v 和有效性 | R8 访问态 q/v 的 RMSE 为 0.177 rad/0.489 rad/s，X2 的 q/v 一致性残差大 | 给正确参考会破坏冻结下游所见的特征组合，有效性 BV 对位置影响小 | B2 同状态动作改善 0.905 rad/s²，独立闭环位置却变差。X2 比 X1 的自身对齐位置误差增加 30.96/37.50 mm | 参考数值和控制耦合有实质影响，单独一致性和隐藏特征的效应仍待隔离，validity 优先级低 | 联合训练时测 q/v 在真实时间网格上的一致性，并保留固定时延闭环对照 |
| H3 下游反馈控制律 | 平滑区 R8 名义位置响应增益约 0.36，速度约 0.37。大偏差状态的同状态动作误差 10.52 rad/s² | 平滑区局部响应方向一致，Teacher 分布的一拍动作误差仅 1.42 rad/s² | B2 使速度响应增益约 0.53，位置仍约 0.35。F1 同状态动作较 B3 改善 1.25 rad/s²，跟踪仍弱于 R8 | 下游纠偏幅值和闭环恢复不足已确认，短程适配改善局部能力，容量上限未知 | 监督同一历史下的动作和反馈响应，所有候选同时看闭环跟踪和接触 |
| H4 Huber 对高纠偏的影响 | DAgger 纠偏残差 57.65% 在 Huber 线性区，半平方会提高其梯度占比 | 损失替换同时放大更新步长与全模型裁剪，同状态动作和正常态预测在原混采下两种子均退化 | 原混采严重拍主种子 900→128，复核种子 122→349 | 尾部梯度受抑已确认，单独损失替换的闭环收益随种子变化 | 暂保留原损失作为对照。若再比较，联合记录实际参数步幅和高纠偏分层效果 |
| H5 数据分布和实际曝光 | 独立恢复片段少，主种子纠偏重采样使轴标签重复曝光增加但独立窗口减少 | 已有严重标签基本都曾进入祖先优化。复核种子部分长尾状态在原采样和重采样中均无独立覆盖 | 只重采样时，两个种子的右手位置误差和接触都增加，严重率变化反转 | 当前不足以把主瓶颈归于困难样本权重过低，真实恢复覆盖有明确缺口 | 优先补独立恢复历史，逐轴、逐侧对照实际训练曝光和物理释放 |
| H6 边界保持和释放 | 合法参考已经向内时，R8 仍有持续向外或偏弱动作。实测限位会放大名义与物理状态的差异 | 腰 Yaw 有参考正处于边界的情况，强纠偏首先用于制止越限，释放还取决于后续目标 | 在五个选定事件中，持续脱离后单轴接管 200 ms 将交还后 1 s 严重拍从 66 降至 0 | 问题轴自身纠偏是直接原因之一，全身协调另外影响恢复中的末端 | 采样时标注接近、保持、实际释放及交还后的连续状态，按轴和边界侧做专项 |
| H7 Teacher 在困难状态能否恢复 | 真实同状态 Teacher 在五个案例能持续给出有效纠偏，所有接管拍有有效标签 | 提前接管 100 ms 后仍可出现严重状态。673 的实测离边提前，名义恢复反而稍晚 | 全轴持续接管五例均在 705 ms 内实现实测离边，切回 R8 后的表现取决于接管时机和时长 | 当前证据支持 Teacher 能恢复这些自然访问状态，不能外推到所有未见状态 | 使用实际执行后的恢复片段和回执做闭环质检，保留失败反例 |
| H8 模块及训练因素交互 | 仅替换腰或臂参考的 FK 误差都大于同时替换，单层替换损害冻结闭环 | 同状态与物理闭环衡量不同效应，严重事件和主均值响应不一致 | B 联合 Oracle 的固定 Teacher 时延位置交互为 -12.47/-21.86 mm。E 的自身对齐位置交互在两个种子上分别为 -2.91/-2.73 和 -6.81/-2.91 mm | 已确认存在非加和交互，单个模块或因素的独立误差百分比无法从本轮识别 | 用联合训练或有明确接口的结构实验代替逐层独立选模 |

## 下一轮训练顺序

1. 先做一项针对真实偏离和恢复的控制监督对照。保持 R8 的正常分布和传统
   反馈/执行链，从真实严重前、持续和退出后各取完整连续片段，覆盖左/右臂第
   4 轴及腰 Yaw/Pitch 两侧。重点增加独立的边界释放样本，同时记录实际 a
   回执、名义与物理 q/v 和 Teacher 有效标签。采样审核同时核对独立恢复事件
   与优化曝光，避免把同一窗口的重复曝光解释为新增覆盖。
2. 让 Preview q/v、冗余构型和反馈控制一起适配。对精确时间网格上的 q/v
   一致性做单独干预，并用相同反馈历史比较控制响应，同时保留身体几何和
   末端监督。用 B0 和原 Native MPC 做实测对照，重点验证位置纠偏幅值、
   速度阻尼和边界释放，而后再决定是否提高某一个损失权重。
3. 每项改动都保留同预算的 R8 续训对照。选模以独立闭环的平均位置、平均
   姿态、严重脱离和接触为主。记录固定 Teacher 对齐和各组自己的时延，
   以免单拍动作误差下降或更合适的拟合时延掩盖物理跟踪退化。

## 复现实验

以仓库根目录为工作目录，现有冻结 Checkpoint、轨迹分组文件、原生库和物理
波形放在 `artifacts/mz2603_distillation/`。实验复制一套原生诊断构建，
正式采集库继续用 `artifacts/mz2603_distillation/native/` 中的冻结二进制。

```bash
cmake -S controller-ik-source/offline \
  -B artifacts/mz2603_distillation/stage2/root_cause/native \
  -DCMAKE_BUILD_TYPE=Release -DMZ2603_BUILD_DISTILLATION=ON
cmake --build artifacts/mz2603_distillation/stage2/root_cause/native -j 8
uv run python scripts/mz2603_root_cause_baseline.py
uv run python scripts/mz2603_root_cause_native.py --mode X0
uv run python scripts/mz2603_root_cause_native.py --mode X1
uv run python scripts/mz2603_root_cause_native.py --mode X2
uv run python scripts/mz2603_root_cause_native_parity.py
uv run python scripts/mz2603_root_cause_feedback.py \
  --ids 809 106 940 716 796 595 200 204 140 673 625 6 862 1114
uv run python scripts/mz2603_root_cause_response_summary.py
```

构建时使用本机原 Stage 2 的 Eigen、yaml-cpp、Pinocchio、OSQP 和 Morphilog
依赖路径。各脚本通过已冻结 manifest 查找真实录制，且独立运行。

```bash
stage=artifacts/mz2603_distillation/stage2
study="$stage/root_cause"
split=artifacts/mz2603_distillation/stage1_stage2/training/frozen_training_split.json
r8="$stage/training/round8/latest.pt"
fixed=(809 106 940 716 796 595 200 204)
extra=(140 673 625 6 862 1114)
for mode in B0 B1 B2 B3 BV; do
  uv run python scripts/mz2603_oracle_physical.py --mode "$mode" \
    --manifest "$split" --checkpoint "$r8" --out "$study/oracle/$mode" \
    --ids 809 106
  uv run python scripts/mz2603_oracle_physical.py --mode "$mode" \
    --manifest "$split" --checkpoint "$r8" --out "$study/oracle/$mode" \
    --ids 940 716 796 595 200 204 250
  uv run python scripts/mz2603_oracle_replay.py --mode "$mode" \
    --manifest "$split" --checkpoint "$r8" \
    --out "$study/oracle/same_state/Teacher/$mode" --ids "${fixed[@]}"
  uv run python scripts/mz2603_oracle_replay.py --mode "$mode" \
    --manifest "$split" --checkpoint "$r8" --recorded-root "$study/oracle/B0" \
    --out "$study/oracle/same_state/R8/$mode" --ids "${fixed[@]}"
  uv run python scripts/mz2603_oracle_summary.py --mode "$mode"
done
uv run python scripts/mz2603_oracle_summary.py --mode Teacher
for role in Teacher R8; do
  args=()
  if [ "$role" = R8 ]; then args=(--recorded-root "$study/oracle/B0"); fi
  uv run python scripts/mz2603_ik_repair_trace.py --manifest "$split" \
    --library "$study/native/libmz2603_distillation_native.so" \
    --out "$study/oracle/repairs/$role" --ids "${fixed[@]}" "${args[@]}"
  uv run python scripts/mz2603_oracle_layers.py --manifest "$split" \
    --root "$study/oracle" --role "$role" --ids "${fixed[@]}"
  uv run python scripts/mz2603_oracle_action.py --manifest "$split" \
    --root "$study/oracle" --role "$role" --ids "${fixed[@]}"
done
uv run python scripts/mz2603_oracle_summary.py --compact --mode B0
for mode in X0 X1 X2; do
  uv run python scripts/mz2603_root_cause_native.py --mode "$mode" --ids "${extra[@]}"
done
uv run python scripts/mz2603_root_cause_compare.py --ids "${extra[@]}" \
  --trace-roles X0 X1 X2 --training-roles --output native_supplemental_compare.json
uv run python scripts/mz2603_boundary_recovery.py plan \
  --evaluation "$stage/evaluation" --out "$study/boundary/plan.json"
for case in 0 1 2 3 4; do
  uv run python scripts/mz2603_boundary_recovery.py run --case "$case" \
    --plan "$study/boundary/plan.json" --out "$study/boundary/physical" \
    --checkpoint "$r8"
done
uv run python scripts/mz2603_boundary_scores.py --plan "$study/boundary/plan.json" \
  --physical "$study/boundary/physical" --out "$study/boundary/takeover.json"
for ids in '365 467 862 1029 1028 799 140 1069' '976 836 934 162 6 788 871 673' '1114 304 364 625 726 90'; do
  read -ra batch <<< "$ids"
  uv run python scripts/mz2603_oracle_physical.py --mode B0 --ids "${batch[@]}" \
    --manifest "$split" --checkpoint "$r8" --out "$study/boundary/validation"
done
uv run python scripts/mz2603_boundary_events.py --part training --stage "$stage" \
  --out "$study/boundary"
uv run python scripts/mz2603_boundary_events.py --part validation --stage "$stage" \
  --out "$study/boundary"
uv run python scripts/mz2603_boundary_summary.py --part training \
  --root "$study/boundary" --out "$study/boundary/natural_training.json"
uv run python scripts/mz2603_boundary_summary.py --root "$study/boundary" \
  --out "$study/boundary/natural.json"
for mode in exposure features effective earlier-bc clipping; do
  uv run python scripts/mz2603_root_cause_training_audit.py "$mode"
done
uv run python scripts/mz2603_root_cause_train_replay.py
uv run python scripts/mz2603_root_cause_loss_audit.py --full-lineage
for audit in clip-audit severe-exposure severe-fit; do
  uv run python scripts/mz2603_root_cause_loss_audit.py --"$audit"
done
uv run python scripts/mz2603_root_cause_control_probe.py
uv run python scripts/mz2603_root_cause_adapt.py
f1="$study/control_adaptation/diagnostic.pt"
uv run python scripts/mz2603_oracle_physical.py --mode B3 --manifest "$split" \
  --checkpoint "$f1" --out "$study/oracle/F1" --ids "${fixed[@]}"
uv run python scripts/mz2603_oracle_replay.py --mode B3 --manifest "$split" \
  --checkpoint "$f1" --recorded-root "$study/oracle/B0" \
  --out "$study/control_adaptation/same_state" --ids "${fixed[@]}"
uv run python scripts/mz2603_root_cause_adapt.py --score
for seed in 26040801 26040802; do
  for group in E0 E1 E2 E3; do
    uv run python scripts/mz2603_root_cause_training.py "$group" --seed "$seed"
  done
  uv run python scripts/mz2603_root_cause_sampling.py --seed "$seed"
  uv run python scripts/mz2603_root_cause_train_evaluate.py --seed "$seed"
  uv run python scripts/mz2603_root_cause_train_evaluate.py --seed "$seed" --stored-candidate
done
uv run python scripts/mz2603_root_cause_compare.py \
  --trace-roles B0 B1 B2 B3 BV X0 X1 X2 F1
uv run python scripts/mz2603_root_cause_compare.py --trace-roles --seed 26040802 \
  --output confirmation_physical_comparison.json
uv run python scripts/mz2603_root_cause_publish.py --confirm-seed 26040802 \
  --confirm-groups E0 E1 E2 E3
```

同状态逐层报告由 `mz2603_ik_repair_trace.py`、`mz2603_oracle_layers.py`、
`mz2603_oracle_action.py` 和 `mz2603_oracle_summary.py` 生成。每个诊断组
物理输出、训练更新与抽样索引、诊断权重和逐拍波形保留在本地实验目录。
公开 JSON 保留模型和数据清单哈希、覆盖总数及逐录制指标。

验证通过了 85 项 Python 回归和 3 项 Native CTest。变更文件的 Ruff 和类型
检查通过。全仓库 `make check` 仍报告与基准完全相同的 72 项既有 Ruff 诊断。
