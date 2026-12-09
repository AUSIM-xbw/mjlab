# C1 全量动作与 Control Response 对照

两组各使用 975 条合格 Train 轨迹，完成 3 轮和 35,832 次优化更新。每轮遍历
12,229,657 条有效动作样本。两组逐批的样本索引、批次边界及动作曝光次数完全一致，
Kinematic、Reference 和归一化张量与共同的 Reference 第 5 轮父权重逐位相同。
Response 两类扰动损失的权重按名义位置和速度各 0.05 的初始梯度比例校准。
扰动优化共访问 2,293,248 个标签，每次访问计数保留在原始索引中。
留出会话的扰动标签有 0 次优化访问，该会话仍提供普通动作监督。
[实际优化与采样核验](C1_OPTIMIZATION_AUDIT.json)

## E1 同状态误差

| 轮次 | Action-only 动作 RMSE（rad/s²） | Response 动作 RMSE（rad/s²） |
| --- | ---: | ---: |
| 初始化 | 11.9813 | 11.9813 |
| 1 | 0.4089 | 0.3759 |
| 2 | 0.3513 | 0.4107 |
| 3 | 0.3199 | 0.2661 |

第三轮留出扰动的名义位置响应 RMSE 从 Action-only 的 0.9266 降至 Response 的
0.0633，名义速度响应 RMSE 从 0.1064 降至 0.0918。两个响应指标分别在相同的
2,047 个有效通道上计算。

## E3 独立物理闭环

三个本轮候选与历史 Student 均完整执行了相同的 31 条固定 Validation。评测资产与输入指纹一致。
下表位置和姿态为固定 50 ms 对齐后的样本加权平均误差。时延来自同一组完整轨迹的内部拟合
中位数，所有模型均有 31 条可辨识结果。

| 模型 | 位置左／右（mm） | 姿态左／右（°） | 时延左／右（ms） | 名义越限拍数 | 自碰撞拍数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 冻结 Teacher | 7.85／6.81 | 1.05／1.01 | 47／48 | — | — |
| 历史 Action-only | 43.30／43.26 | 6.57／5.84 | 53／55 | 1,439 | 1,078 |
| Action-only 第 2 轮 | 30.05／25.52 | 4.79／3.80 | 53／52 | 857 | 507 |
| Action-only 第 3 轮 | 24.67／23.87 | 3.65／3.50 | 54／49 | 480 | 489 |
| Response 第 3 轮 | 25.12／19.15 | 3.81／2.77 | 50／49 | 204 | 570 |

Student 的实际物理越限拍数和严重积分脱离轴拍数均为 0。表中名义越限阈值为
1 mrad，自碰撞阈值为 1 mm。Action-only 第 3 轮在轨迹 0976 的制动段出现约
0.215 rad 的左臂第 7 轴名义越限，连续约 620 ms。Response 第 3 轮试验的名义越限峰值
为 0.079 rad，自碰撞比 Action-only 第 3 轮多 81 拍，最大穿透为 5.53 mm。

按冻结的选型规则，Response 第 3 轮以双手位置均值 22.13 mm 进入 C2。相比同预算
Action-only，右手平均误差减少 4.72 mm，左手平均误差增加 0.45 mm。

## Control 隔离诊断

对固定的 Validation 轨迹 0365、0467、1029 各运行 1,600 拍。每一拍使用原生 Teacher
在该模型当前访问状态上求出的 IK 和四个 Reference 节点，Student Control 的输出通过相同
执行器进入物理仿真。Action-only 第 3 轮和 Response 第 3 轮相对同状态 Teacher 的
加速度 RMSE 分别为 0.5043 和 0.4911 rad/s²。每组均包含 76,512 个有效轴拍。
该结果用于隔离 Control，最终选型采用完整 Student E3。

## 权重与证据

C2 初始化权重位于归档的 `phase1/c1-response/checkpoint_0035832.pt`，SHA-256 为
`ac533b61a78d4dae848109f6f6366d38d60418e1f8c315d8709615067d5f83ce`。
C2 配对比较相同 Teacher 状态上的纯 Teacher Reference 和 50% Student Reference。
C1 原始逐更新日志、三轮权重、优化器状态、采样索引和评测波形归入本轮附件。

| 证据 | 对应附件 |
| --- | --- |
| 两组训练及实际采样 | `C1_ACTION_TRAINING_ARTIFACTS.json`、`C1_RESPONSE_TRAINING_ARTIFACTS.json` |
| 三个候选的逐轨迹 E3 | `C1_ACTION_EPOCH2_E3_ARTIFACTS.json`、`C1_ACTION_EPOCH3_E3_ARTIFACTS.json`、`C1_RESPONSE_EPOCH3_E3_ARTIFACTS.json` |
| 完整配对结果、隔离诊断及制动段记录 | `C1_PAIRED_VALIDATION_ARTIFACTS.json` |

[GitHub 实验归档](https://github.com/AUSIM-xbw/mjlab/releases)
