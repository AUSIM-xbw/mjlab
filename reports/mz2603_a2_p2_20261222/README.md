# MZ2603 · A2 与 P2 离线复评

2026-12-22　[教师源码与构建](../../teacher_a2/README.md) · [仿真资产](../../configs/mz2603_p2/) · [复现步骤](../../scripts/a2/README.md) · [完成记录](completion.json) · [文件校验](SHA256SUMS)

本次在 P2 上运行 A2、A1 和冻结的 H50，按 Benchmark V1.0.2 做三组配对。历史协议另行报告，新跑的 A2 使用 P2，旧控制器使用各自原有环境和波形。全程离线，未使用独立 Test，未进行正式训练、模型晋级或真机部署。

| 评测 | 完成情况 | 查阅入口 |
| --- | --- | --- |
| Benchmark L1 | 每个控制器 14 个用例和 8 个标定用例，61,932 拍 | [L1](benchmark/L1/) |
| Benchmark L2 | 每个控制器 162 个用例和 8 个标定用例，407,096 拍 | [L2](benchmark/L2/) · [核验表](benchmark/comparisons.csv) |
| Validation68 | 204/204 次闭环完成，408 份逐手评分 | [汇总](validation68/summary.csv) · [配对](validation68/paired.csv) |
| S01–S08 | 75/75 次仿真完成，9 次任务失败 | [汇总](standard/summary.csv) · [用例](standard/cases.csv) · [配对](standard/pairwise.csv) |
| Train68 | A2 完成 68/68 段，主窗 491,812 拍 | [汇总](historical/train68.json) |
| 06 Pilot | 360/360 条，主窗 1,440,000 拍，尾段 21,600 拍 | [各组分母](pilot06/denominators.csv) · [标签](pilot06/label_groups.csv) |
| P01-A | 324 条训练分区、36 条验证分区，完成开发验收 | [分母](p01/denominators.csv) · [独立执行](p01/independence.csv) · [测试](p01/tests.json) |
| T02–T06 | 90 组历史策略及参考端点与新教师配对 | [历史表](historical/) |

## 1. 时序、参数和工程验证

输入、IK、MPC、执行和反馈统一为 200 Hz。每 5 ms 控制一次，仿真每拍 5 个 1 ms 物理步。连续输入下，播放滞后 25 ms，预览节点从 k−5 到 k−2。保持目标前馈力控、目标构型气弹簧补偿和并联腰电机零速度目标。

| 项目 | A1 / P1 | A2 / P2 |
| --- | --- | --- |
| 可信参考跳变阈值 | 90 mm、30° | 22.5 mm、7.5° |
| 腰 yaw 范围 | ±1.047 rad | ±1.04719755 rad |
| 腰 pitch 机构范围 | [0, 0.8] rad | [−0.01, 0.85] rad |
| pitch 的 IK 搜索域 | [0, 0.8] rad | [0, 0.8] rad |

P2 在 roll 锁定后的有效 pitch 范围为 [−0.008/0.89, 0.85] rad。左右臂 J4 均启用停止距离，速度上限 10 rad/s，加速度上限 120 rad/s²。完整参数见[生效值对照](engineering/effective.csv)、[机构采样](engineering/plant.json)、[执行边界](engineering/limits.json)和[来源指纹](engineering/sources.json)。

- [原生回放](engineering/engineering.json) 的 256 拍最大误差为 0。[批量和单路核对](engineering/stream.json) 两段各 128 拍，最大差值均为 0。
- [单轴阶跃](engineering/single_axis.csv) 覆盖 16 轴正反方向。[电机回放](engineering/motor.json) 覆盖 320 拍，并联腰电机目标速度绝对值峰值为 0。
- [790000 固定反馈](engineering/790000-fixed.json) 共 12,845 个事件，精确解 8,832 个，近似解 4,013 个，无解 0 个。该项复用历史反馈，单独计数。

## 2. Benchmark V1.0.2 同环境配对

L2 包含 B1 录制 10 条、B2 96 条、B3 40 条、B4 边界 16 条。另有 Calibration8。三组独立标定的锁定时延分别为 A2 45.9583 ms、A1 45.8750 ms、H50 48.7500 ms。每对 L2 核验 340 条记录、抽查 72 项，读取未来输入与 H50 调用教师的计数均为 0。

| 配对顺序 | M1 时延、M2 位置、M3 姿态 | M4 局部时延波动 | 行为、约束与核验 |
| --- | --- | --- | --- |
| A2、A1 | [分层表](benchmark/L2/A2-A1/suite.csv) | [M4](benchmark/L2/A2-A1/M4.csv) | [Q1–Q9](benchmark/L2/A2-A1/) · [核验](benchmark/L2/A2-A1/verified.json) |
| A2、H50 | [分层表](benchmark/L2/A2-H50/suite.csv) | [M4](benchmark/L2/A2-H50/M4.csv) | [Q1–Q9](benchmark/L2/A2-H50/) · [核验](benchmark/L2/A2-H50/verified.json) |
| A1、H50 | [分层表](benchmark/L2/A1-H50/suite.csv) | [M4](benchmark/L2/A1-H50/M4.csv) | [Q1–Q9](benchmark/L2/A1-H50/) · [核验](benchmark/L2/A1-H50/verified.json) |

`suite.csv` 的 `primary=True` 表示该层主评分频率，B1 的 50 Hz 属于录制评分采样率，控制仍为 200 Hz。`domain=common` 按各对分别取共同有效帧。`summary_deltas.csv` 以第二个控制器减第一个，时延单位 ms、位置单位 mm、角度单位 °。不可辨的时延留空。L2 的 9 条 A2 用例没有接收目标，用例仍在[接收和限位记录](engineering/benchmark-cases.csv)中。

## 3. 历史协议与跨环境对照

Validation68 在相同源目标上比较 A2@P2 和原 A1@P1、H50@P1。下表按双手汇总。`official` 为原协议，`common` 要求三方在源时刻及各自时延对齐所需的相邻反馈时刻都有效。两者分别覆盖 435,714 和 308,663 个手部评分点。原始帧及共同帧的分母见[评分表](validation68/summary.csv)。

![Validation68 双手位置与姿态对齐误差，分原协议和三方共同帧](validation68/tracking.png)

| 统计范围 | 控制器 | 时延 ms | 同步位置 mm | 同步姿态 ° | 对齐位置 mm | 对齐姿态 ° |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 原协议 | A2@P2 | 49.20 | 85.58 | 14.95 | 70.69 | 12.42 |
| 原协议 | A1@P1 | 48.00 | 32.64 | 5.78 | 10.82 | 1.90 |
| 原协议 | H50@P1 | 46.11 | 31.63 | 5.81 | 11.53 | 2.13 |
| 共同帧 | A2@P2 | 47.73 | 30.43 | 5.18 | 9.49 | 1.63 |
| 共同帧 | A1@P1 | 48.01 | 30.83 | 5.22 | 9.98 | 1.66 |
| 共同帧 | H50@P1 | 46.13 | 30.00 | 5.24 | 10.45 | 1.87 |

标准动作每个控制器完成 25 条，其中 A2、A1、H50 分别有 2、1、6 条任务失败。A2 的 `S08_60mm` 和 `S08_100mm` 未接收目标。Train68 使用冻结清单中的起始状态。重新读取的 68 段中有 55 段初始位置和 20 段初始速度与清单存在差异。见[原协议逐例汇总](engineering/legacy-cases.csv)及[初态计数](completion.json)。

直接引用教师的历史对照分为 [T02](historical/T02/) 3 组、[T03](historical/T03/) 11 组、[T04](historical/T04/) 11 组、[T04 补充](historical/T04-Supplement/) 8 组、[T05](historical/T05/) 33 组、[T06](historical/T06/) 24 组。T02 沿用 P0，其余沿用 P1。历史表的 `delta` 按第一项减第二项，方向与 Benchmark 分层差值表相反。[T05 固定参考](historical/T05-paired.csv) 共 726 行，[T06 固定参考](historical/T06-paired.csv) 共 1,056 行，保留 pitch 掩码分层。带实验前缀的 A1、A2 为历史组名，`P2/A2` 或 `A2@P2` 表示新教师。

## 4. 06 Pilot、P01-A 与计时

06 每条使用 4,000 主拍和 60 尾拍。[动作统计](pilot06/action_stats.csv) · [基线](pilot06/baselines.csv) · [覆盖](pilot06/bin_summary.csv) · [逐例计数](engineering/pilot-cases.csv)

P01-A 有 14 条轨迹无可用标签，两轮 [DA 资格复核](p01/DA_recheck.csv) 各有 30 条可用。保留[尺度](p01/scale.json)、[梯度](p01/gradients.csv)、[短程拟合](p01/fits_steps.csv)、[验证](p01/val.csv)及[恢复检查](p01/resume.csv)。6 项影子教师开关对照均完成。开发冒烟评测含 16 个测试和 8 个标定用例，失败 0 个，学生时延未锁定。

[原生并发计时](pilot06/timing.json) 记录 1,461,600 拍，其中 12,124 拍超过 5 ms，占 0.83%。计时包含训练机并发调度开销，未验证真机硬实时性。

## 5. 限位记录和例外

越界按 1e−6 rad 容差对各轴取并集，含尾段和标定。指令与执行后反馈分开计数。

| 评测 | 控制器 | 超 P2 边界的指令拍 | 超 P2 边界的反馈拍 |
| --- | --- | ---: | ---: |
| Benchmark L2 | A2 | 226 | 0 |
| Benchmark L2 | A1 | 141 | 0 |
| Benchmark L2 | H50 | 0 | 7 |
| Validation68 | A2 | 587 | 0 |
| Train68 | A2 | 54 | 0 |
| S01–S08 | A2 | 0 | 0 |
| 06 Pilot | A2 | 5,176 | 0 |

H50 在 `B4_high_R` 的 7 拍 pitch 反馈高于 0.85 rad，峰值 0.85171324 rad。`B4_high_L` 保持位置误差为 0，速度和加速度残差分别为 3.06e−16 和 6.11e−14。正式 L2 对 H50 的零值保持检查采用 1e−12 绝对容差，重新标定并重跑，保留原回执。

公开版包含代码、参数、汇总图、分组统计、逐例和测试窗口的统计量。删除了本机绝对路径，统一了表格换行。原始波形、逐拍输入与回执、三维回放数据、权重、二进制库和压缩包保留在训练机。`SHA256SUMS` 只覆盖本报告目录内的公开文件。在该目录执行 `sha256sum -c SHA256SUMS` 可校验。
