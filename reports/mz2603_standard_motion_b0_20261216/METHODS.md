# 输入、指标和 B0 的核算方法

[回到实测报告](README.md) · [输入清单](manifest.json) · [冻结阈值](thresholds.json) · [配方](b0_recipe.json) · [字段及数据表](#读表)

## 冻结范围

基于 GitHub 的实验提交 `41efeb4c7072b3fa2eb3328f35b0bebaf0409f1b`。新输入只在 [generate](../../scripts/mz2603_standard_replay.py) 创建，来源为 `synthetic_mz2603_standard_v1`。每例只写双手目标、兼容宿主的第三帧、相同的源时刻和到达时刻、初始 q/v 及来源。头部使用中性 FK，双手姿态为基座下的米制 xyz 与 xyzw。训练清单、归一化、Validation68、legacy-60 和 Test 均未加入这些文件。清单记录输入文件 SHA-256、窗口、全部 q0/v0、目标起点、覆盖包围盒、几何检查和资产。运行前校验 [manifest.sha256](manifest.sha256)、配置和源码指纹。

- **A1** 采用 [12 月 15 日发布清单](../mz2603_teacher_a1_union_20261215/release/manifest.json) 和 [teacher_files](../../src/mjlab/tasks/mz2603_distillation/teacher.py)。校验 IK 上游 `4992b2d9a763b995baefaa13e9dd91479c8020c7`、本机库的版本标识、库与配置文件哈希。原始 MPC 回放时刻 t−25 ms，预览 15 ms。轨迹执行器和策略执行器分开。使用训练工程冻结的 V1.1 URDF `8bb48fbb…`，腰 yaw ±0.5 rad。独立发布目录后来的 ±60° 版未混入。
- **H50** 由注册的 [H50Actor](../../src/mjlab/tasks/mz2603_teleop/runner.py) 读取原始 `release/selected.pt`，以发布的加速度尺度导出冻结网络。**Mirror_288** 从 [历史训练](../mz2603_mirror68_20261214/training/Mirror/config.json) 的 `step-0288.pt` 严格加载 Actor。二者均核对 [v2 评测资产](../mz2603_buffer68_20261214/policies/recipe.json)，分别锁定 `b75deb56…` 和 `8586e7a6…`。同一静态归一化和 target-history-v2，25 ms 到达历史，最新及 5/10/15/20 ms 包、第 5 个近历史空槽和 25 ms 锚点。只推理均值，关闭 TF32、无采样和训练扰动，无教师纠正。批量复用不可变源目标，观测器、执行器和物理反馈独立。
- **物理** 沿用 [Physics](../../scripts/mz2603_mlp_collect.py) 和 [固定回放环境](../../src/mjlab/tasks/mz2603_teleop/vecenv.py)，使用同一 [物理定义](../../src/mjlab/tasks/mz2603_distillation/env_cfg.py)。固定底座、锁 roll、冻结 MIT 增益、气弹簧、动力学前馈及保护。顺序为 yaw、pitch、左 1–7、右 1–7。状态 19 q、19 v，再接 Larm09_link、Rarm09_link、head02_link 三个位姿。测量在物理步后、reset 前获取，均在 base_link 下。反馈时钟 200 Hz，每个动作 5 个 1 ms 子步。每个子例一次初始化，独立名义 q 取实际 q，名义 v 和上一拍 a 为零。固定回放环境在终止后重新初始化空闲 lane，记录截止于本例第一次终止。活动期内无人工复位。
- **因果性** A1 从 Episode.buffer().advance(t) 收到当拍事件，策略通过 [rl_observe](../../scripts/mz2603_rl_batch.cpp) 仅将 arrival ≤ t 的新包交给 [宿主](../../scripts/mz2603_mlp_observer.cpp)。离线参考只参与回报和统计。每例 N 个包、T=N−1+60 个动作、T+1 帧实际反馈。按原契约，最后一包在 t=(N−1)×5 ms 发出，物理到 t+300 ms。尾段仅用于时延、保护和完整性核对。时刻 0 有状态和输入，没有对应上一个动作的分数。
- **可达性** [生成器](../../src/mjlab/tasks/mz2603_teleop/standard_motion/cases.py) 从真实 home 关节接口出发，设腰 [0,0.12]，左臂 [−0.40,0.30,0,−1.62,0,0,0]，右臂取负，单位 rad。初速为零。使用真实 MuJoCo 固定基座 FK、腕部几何雅可比和最小二乘迭代。先预检 10% 幅值，再检查全幅路径，每 20 ms 及端点和位置极值核对双腕运动学、16 轴位置和采样段平均速度。初始关节偏置单独检查。此检查只提供可达样本，不等价于连续动力学或全局最优证明。S07 为检查提供 yaw ∓0.12、pitch +0.26 rad 的平滑辅助路径，不送给控制器。S08 只改变真实关节初态，目标不动。左右两手无外部关节参考。

## 工程指标

[离线指标](../../src/mjlab/tasks/mz2603_teleop/standard_motion/metrics.py) 从反馈计算，不读取旧回报。所有候选阈值和比较容差在首轮回放前冻结，未经人体验收。波形完全不滤波。时间用相对源毫秒。窗口 [a,b] 的姿态含两端，速度和奖励取 (a,b]。时间差分在本例连续采样序列内完成，再按右端点选窗，允许使用同例窗口之前的有效历史。出现缺帧或时钟错立即拒绝，不跨缺口拼接。非有限反馈仅保留此前有效连续段参与计算，原始失败记录保留。没有有效状态的例不作数值补齐。

| 字段族 | 样本、单位与适用范围 | 算法和空值语义 |
|---|---|---|
| sync / sync50 / pos_rms / max_error | 各手位姿，mm、°，n 和 n50 | 原生 200 Hz 同步欧氏距离、SO(3) 最小角。兼容 50 Hz 固定取全局编号 0 mod 4，源自合成轨迹。双手等权。角度按相对旋转，q 和 −q 等价 |
| lag / aligned / best_grid | 每例每手，另按独立窗口复算。ms、mm、° | 在完整共同支持上固定一个滞后量，最小化 mean ‖FK(t+lag)−target(t)‖，0–150 ms，步长 1 ms，位置线性插值，姿态短弧 SLERP。正值代表晚到。与历史评分器的符号和插值相同，目标函数按本任务改用平均距离，历史代码最小化平方和。主同步成绩不平移 |
| lag_status | 每个拟合窗 | 相对首点最大位移 <2 mm 且角度 <1° 为 fixed。纯角度用 angular_lag 与 angular_aligned。极小值在边界，或相距至少 20 ms 的另一局部极小值在最优值的 1% 内，或缺充分尾段，分别记 boundary、ambiguous、insufficient_tail。此时只保留诊断性 best_grid，时延结论留空。汇总要求该例所有动手均可辨识，且三方均满足 |
| bias / jitter / drift | 固定目标，mm、°、mm/s、°/s | 位置误差向量均值的模和三分量，去均值向量 RMS，首尾净漂移，最大误差与最大去均值偏移。姿态波动为到平均旋转的角 RMS。手速和角速取相邻 FK 差分。保持与恢复段注明窗口，恢复时波动含初差 |
| speed_ratio / speed_std / lateral_rms / displacement_ratio | S02 恒速段，速度为 mm/s，比例无量纲 | 投影速度相对目标速度的均值、投影标准差、垂向速度向量 RMS、投影位移还原率。只评价运动手 |
| absolute / relative | S02 恒速段，次数、有效 ms、每有效分钟、最长和累计 ms、后续峰值 mm/s | 绝对口径要求 16 拍目标均 >80 mm/s，向量和模超过速率和的 93%，实测速率 <35 mm/s 连续至少 5 拍。相对口径要求投影速度 <目标的 25% 连续至少 5 拍。只在恒速窗内检查，后查最多 150 ms，记录实际可用长度、三维速率峰值和时刻。未达激励条件空白，不算零事件。事件重合列含后查窗。此次恒速窗没有保护或缺包 |
| gain / phase / fit_residual | S03 三个完整周期，fit_n 个点，mm 或 ° | 截去重复的周期终点，拟合 sin、cos 与常数。x 或绕基座 x 轴的旋转向量分量。增益为基频振幅之比，相位为目标减实测的主值，等效时延为相位除以角频率，残差为实测减拟合的 RMS。独立于时域搜索 |
| velocity_rms / acceleration_rms / j5 / b30 | 腰、左臂、右臂、16 轴，rad/s、rad/s²、rad/s³、rad/s | 反馈 v，Δv/0.005，J5=(v[k]−2v[k−1]+v[k−2])/0.005²，B30=v[k]−2v[k−6]+v[k−12]。工程 RMS 剔除不满历史的 1 或 11 拍，按样本与组内轴求均方根。分别列最差轴 RMS、瞬时峰值轴与时间、100 ms 最差组 RMS 及窗口起点 |
| turn / reversal / cut / rebound | S05 稳态每次换向前 100 至后 250 ms，mm、ms、mm/s² | 从入向到反向的第一次投影速度过零，按差分中点插值，允许提前。另列额外反转、未达到极值的切角或越过极值的反弹、峰值加速度。多次过零时不把首个过零解读为稳定响应 |
| stop / recovery | S04 终点后和 S08 从零时刻起，mm、ms、次数和比例 | 沿进入方向正超调和横向峰值。零初差方向未定义时超调留空。first_in_band 为首次位置与角度达标，first_quiet 为首次线角速达标。first_dwell 是首次同时达标且保持 100 ms 的起点。settled 是持续至发包结束且不少于 100 ms 的最后稳定段起点。首个新速度样本最早在 +5 ms，故 5 ms 表示第一拍就达标。band_exits 计几何出带，re_exits 计首次持续达标后再次破坏任一条件。unsettled_fraction 为不满足四条件的拍占比，not_settled 为窗口终点未稳定指示。short、quiet_off_target、unrecovered 分别对应样本不足、静止未到位及未恢复 |
| system / common_valid | 按动作，n 或拍数、rad、rad/s²、N·m | 实际 q 和名义 q 按有效限位统计，容差 10⁻⁶ rad。指令速度、加速度按控制配置，脱离沿用 DetachmentRule。接触为 5 个子步内最大自碰穿透 >0。修正按任一轴原始与执行差 >10⁻⁵ rad/s²。共同有效区取三方无上述越限及持续脱离的交集，不剔除其余困难帧。共同可信还要求三方 pitch 同在 [0.025,0.8]。低角区单列 [0,0.025)，负角另列。无交集时力矩空白 |

位置带 10 mm 与 B0 最细位置尺度相同，3° 约为姿态尺度的一半。20 mm/s 取最慢脚本速度，角速度 10°/s 对应 100 ms 内约 1°。100 ms 连续条件排除一次过零和极短安静。S07 同窗腰部 yaw 或 pitch 行程达 0.05 rad 才计激励，另分别列两轴，不能从单轴合格推断有大幅俯身。

## B0 与执行语义

[配方](../../src/mjlab/tasks/mz2603_teleop/b0.py) 显式展开所有权重，B0 与 K00 同义。保留旧默认值。训练入口选定具名配方时覆盖旧单项配置。固定回放沿用旧物理环境，关闭训练专用特征。离线从 [reference_grid](../../src/mjlab/tasks/mz2603_teleop/commands.py)、独立 [历史缓存](../../src/mjlab/tasks/mz2603_teleop/standard_motion/scoring.py) 和 [原版 reward、continuous_terms](../../src/mjlab/tasks/mz2603_teleop/rewards.py) 重建。对 (t,t+5 ms] 的目标在步前后实测 FK 插值，按有效手平均，速度无效时该手速度贡献为零，分母遵循原版。无时延对齐或额外时间权重。

设 G(x)=exp(−x²)，φ(x)=√(1+x²)−1，M 为腰两轴 φ 均值的 0.25 倍加双臂 14 轴 φ 均值的 0.75 倍，尺度按组取。d 单位 mm、θ 单位 rad、速度向量误差模单位 m/s。

| 项 | 单拍贡献 |
|---|---|
| position | 0.5G(d/10)+0.3G(d/30)+0.2G(d/80) |
| rotation、velocity | +0.35G(θ/0.10)、+0.08G(eᵥ/0.30) |
| large_error | −0.18φ(max(d−60,0)/120) |
| state_jerk、velocity_bend | −0.12 M(J5,150,500)、−0.25 M(B30,0.034,0.28)。首拍 J5 为零，B30 在第 12 步首次有完整历史 |
| acceleration_mismatch | −12 mean₁₆(((a_raw−a_applied)/a_max)²)。腰 30，各臂 1–5 轴 60、6–7 轴 80 rad/s² |
| waist_effort、low_pitch | −0.12 ((τ_yaw/8)²+(τ_pitch/20)²)/2、−1.2 max(1−q_pitch/0.025,0)² |
| failure | 物理终止或持续脱离的有效失败拍以 −10 替代常规分，再扣一次 mismatch。工程未停稳和拒包单列，未改写为物理失败 |

- [A1 原生输出](../../controller-ik-source/offline/distillation_native.cpp) 从 SharedTrajectory.accelerationSamples() 保存 sample.acceleration，含 Tracking、Hold、Braking、Reused 决策。按 [TeacherTick](../../src/mjlab/tasks/mz2603_distillation/native.py) 去除 roll，直接以 double 保存送原执行器之前的 16 轴加速度。区分 status 和 IK 事件。参考实现 [批接口](../../scripts/mz2603_mlp_lanes.cpp) 也把这一路写到标签前 16 列，但会转 float32。
- 策略 raw 为宿主改写前的网络输出。保护时 selected 为 −v_nom/0.005，执行后取实际 receipt[:,3]。A1 raw 已包含其内部保护，两者同为执行前的上游动作，保护所处阶段不同。完整 B0 使用各自可还原的 raw，另用原函数把 mismatch 权重设为零计算共同八项，保留失败规则。没有将未知的保护前 MPC 候选当作零。
- 反馈力矩由 yaw 实际 actuator_force 及并联电机反馈按实测构型 Jᵀ 映射的结构 pitch 给出。未用前馈指令、气弹簧或约束反力替代。实测 J5/B30 独立于加速度指令。未使用的 elbow 和 constraint 输入没有权重，若将其打开则拒绝沿用本离线格式。
- [两两比较](../../src/mjlab/tasks/mz2603_teleop/standard_motion/benchmark.py) 全部差值为第一方减第二方。工程侧以目标手同步位置、角度和各组主指标为准。S01 取双手保持抖动，S02 取动手投影速度标准差，S03 取基频残差及 |增益−1|，S04 取超调和真正停稳，S05 取最差换向窗 16 轴 J5 RMS，S06/S07 取保持手抖动，S08 取左手真正恢复时间。S02、S03、S05、S06、S07 同时看时延及对齐精度，纯姿态用角响应。S04 主窗已经静止，整例时延单列。容差见 [ties](thresholds.json)。优先顺序为失败、无激励、关键量缺失、权衡、平局，再判断一致或反向。彼此有得失标为权衡。零偏差对照如未稳定先计失败。pivotal 检查扣除一项能否反转奖励差值并跨过平局容差，仅作分解。任何工程判定均不依赖奖励高低。

## 读表

[benchmark.csv](benchmark.csv) 按 case、controller、window、group 过滤。case 窗含全部发包时段，单列 warmup、active、hold、recovery、cruise、cycles、brake、turn 以及 S06/S07 的分段。control 为中性保持的同窗对照。tail 仅含系统核验。[common.csv](common.csv) 使用 (start_ms,end_ms] 列共同有效与可信连段，fraction 为该例总覆盖率。空字段表示对应组或窗口不适用，或无法识别，结合 lag_status、stop_status、absolute_status、relative_status、trusted_n 读取。未发生事件时次数为零，峰值空白。

[reward_terms.csv](reward_terms.csv) 每个窗口一项一行。raw_mean 为带方向的单位权重输出，weighted_mean 是单拍带权均值，weighted_sum 为累计。失败覆盖后的常规贡献为零。均值以同窗所有转移为分母。valid_frames 和 valid_mean 排除该项无效手、历史未齐与被覆盖拍，trigger_rate 为非零贡献占窗口比例。total_mean、total_sum、common_mean 和分项重构误差在同窗各行重复，只取一次。

[cases.csv](cases.csv) 的 case_ 前缀表示整例。无前缀的同步项、主指标、B0 分项取主窗。两手均动则等权，仅一手动则取动手，保持手另列。S08 固定左手做恢复评价。B0 始终按双手有效位。S06/S07 的 extra_ 为同控制器同侧相对静止对照的变化。[matrix.csv](matrix.csv) 的 status 对应回放执行，task_outcome 另外计入未接纳与未停稳。[events.csv](events.csv) 给出时段和逐手事件，系统保护按决策区间，力矩、反馈及报警关联物理右端点。各图 CSV 的 flag_ 前缀标记状态，未加前缀的九项为奖励贡献。
