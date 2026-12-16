# Validation68 的复现与字段说明

[结论和操作](README.md) · [入口](../../scripts/mz2603_rl_review68.py) · [实现](../../scripts/review68/) · [版本化阈值](../../scripts/review68/thresholds.json) · [完整清单](manifest.json)

## 从评测工作区运行

本次基点 `2fda3bb04c5ee6777e039e05068e80fa29d5d7c8`，实验分支 `experiment/mz2603-validation68-review-3d-20261216`。主工作区和历史报告保留。变动为评测分发、回放封装、分析、展示、测试和文档。本机实际运行目录和输入如下。换机器后先提供相同的私有录制、权重、原生库、CUDA 环境和离线 uv 缓存。读预览无需这些资产。

```bash
cd /home/admins/.codex/worktrees/validation68-review-20261216/mjlab_mz2603
export MZ2603_LAB_HOME=/home/admins/mjlab_mz2603
H="$MZ2603_LAB_HOME/artifacts"
export MZ2603_H50_ROOT="$H/mz2603_pure_mlp_20261212"
export MZ2603_VALIDATION_SOURCE=/home/admins/data/MZ2603_validation_68
export MZ2603_VALIDATION_CACHE="$H/mz2603_validation_68_slerp"
export MZ2603_A1_NATIVE="$H/mz2603_teacher_a1_union_20261215/native"
RUN="$H/mz2603_validation68_review_20261216"
H50="$H/mz2603_rl_phase0_20261212/e3/initial_h50.pt"
MIRROR="$H/mz2603_mirror68_20261214/training/Mirror/step-0288.pt"
xdg-open "$RUN/report/index.html"
```

本轮从空 RUN 开始，单条冒烟后再全量并行，分阶段执行了以下命令。**重跑前给 RUN 换一个全新路径**。已有的物理回放和分析不能覆盖。`report` 可在同一次分析上刷新页面和几何，`verify` 可重复执行。`preview` 需新目录，先检查全量版的校验记录。本轮末步输出到 `$RUN/pilot/final-preview`，原样复制到此目录并补充文档及 qa。

```bash
scripts/mz2603_rl.sh review68 replay "$RUN" --teacher A1 \
  --baseline "H50=$H50" --candidate "Mirror_288=$MIRROR" --fresh
scripts/mz2603_rl.sh review68 analyze "$RUN"
scripts/mz2603_rl.sh review68 report "$RUN"
scripts/mz2603_rl.sh review68 verify "$RUN"
scripts/mz2603_rl.sh review68 preview "$RUN" --out "$RUN/pilot/final-preview"
```

整套执行使用 `all`。以下命令实际通过，复用 136 条参考，只对同一份候选权重换名后重新闭环。不要重复使用已存在的 `_repeat` 目录。

```bash
scripts/mz2603_rl.sh review68 all "${RUN}_repeat" --teacher A1 \
  --baseline "H50=$H50" --candidate "Mirror_repeat=$MIRROR" \
  --reuse-references "$RUN"
```

下轮只需指定兼容的 `NEW_CKPT`。`NAME` 可另取 1–61 位 ASCII 标识，与 Target、教师和基线不得重名。需要重跑全部角色时，将 `--reuse-references "$RUN"` 换成 `--fresh`。省略基线会默认用发布的 `selected.pt`，虽然 Actor 等价，文件指纹不同，复用本次缓存须继续显式传 `initial_h50.pt`。

```bash
NEW_CKPT="${NEW_CKPT:?请设置新权重绝对路径}"
NAME="${NAME:-MyPolicy}"
NEXT="$H/validation68_${NAME}_$(date +%Y%m%d_%H%M%S)"
scripts/mz2603_rl.sh review68 all "$NEXT" --teacher A1 \
  --baseline "H50=$H50" --candidate "$NAME=$NEW_CKPT" --reuse-references "$RUN"
xdg-open "$NEXT/report/index.html"
```

只做离线重算时，以下三步已在 #20000 实测。使用新目录，可给 analyze 加 `--config FILE` 更改离线阈值。去掉 `--id 20000` 即重算全部。单条使用原始整段波形，绝不从事件起点重置。`REVIEW68_WORKERS` 控制离线进程数，默认 6。

```bash
OUT="$RUN/single"
scripts/mz2603_rl.sh review68 analyze "$RUN" --id 20000 --out "$OUT"
scripts/mz2603_rl.sh review68 report "$RUN" --out "$OUT"
scripts/mz2603_rl.sh review68 verify "$RUN" --out "$OUT"
```

如需下载远程版，在已授权的 GitHub 环境中运行以下命令。检出后只读本目录也能使用。远端不附带原始录制、私有模型、原生库和全量波形。

```bash
git clone --single-branch --branch experiment/mz2603-validation68-review-3d-20261216 \
  git@github.com:AUSIM-xbw/mjlab.git mjlab-review68
xdg-open mjlab-review68/reports/mz2603_validation68_review_20261216/index.html
```

## 物理与身份

- 每个样本用 `session + id + input_sha256` 配对。`manifest.json` 的 `rows` 记录原始录制指纹、缓存路径、目标个数、原始首帧和初态 q0/v0。`validation_rows()` 沿用冻结的 Validation68 准备流程，逐项比对旧版输入清单。轨迹 #2310000 和 #2310001 共用会话，两个 id 都保留。总源时长按相邻目标间隔求和为 4355.78 s。
- `manifest.contract` 固定环境、资产、时钟、初态摘要、物理与观察依赖、404 个源文件和种子 42。Python 3.12.3，PyTorch 2.14.0+cu130，MuJoCo 和 MuJoCo Warp 4.0.1，RTX 4090。`cache_key` 对契约、控制器名和物理输入权重 SHA-256 作摘要。复用要确认旧 manifest 与 physical 两个封存文件、索引、每个元数据和波形摘要，拒绝失效或不完整缓存。新候选触发新的三方共同掩码、打分、分组、事件和页面。分析快照 `products.json` 与展示文件 `site.json` 分开封存，`delivery.json` 记录交付版本。早期分析快照中的 report.py 在分析后加入了 Mesh，评分源未因此改动。
- `A1` 走原始 Parallel、Physics、Teacher 回执路径。核对 IK 上游 `4992b2d9a763b995baefaa13e9dd91479c8020c7`、发布清单、原生库 `66094094f673e24e07cd022ee4714f7493e6b04178304bcdd1e077ecb7f8c1cc`、教师执行器、两份 YAML、URDF `8bb48fbbefb0152869187336a8f2e1db63cf2fff0c07d82d5267b6a88de9e80f` 和场景指纹。可指定 A0 进行另一轮独立复评。本次使用 A1 原生 25 ms 播放缓存、15 ms 预览，正常节点 t−25、−20、−15、−10 ms。
- `H50` 发布文件 `selected.pt` 为 `b75deb56d9dbef4d0cff922e373e9216af03f1cf798f6d33f456d388b7d40186`。实测为 E3 导出的 `initial_h50.pt`，文件为 `47cc0c36f635c9145981d29b8eb944e78d21a96be06b3fd52d9429b4add38579`。加载后 Actor 与原发布 Actor 摘要同为 `fd17db5b0a7237e7ebe6dde398b572a4ecc94515dc5ef39c67c34f43da769b29`。Mirror 原始 `step-0288.pt` 为 `8586e7a69c28deb7d171441a9787c11d15dda3a1df1f9f1d15f01be8d105b62f`。
- 策略走原始 E3 的 `session`、`actor_for` 和 `Group`。兼容权重严格加载 `actor_state_dict`，若原有 `layout=motion` 则沿用 MotionMLP。384 维输入、16 维确定性均值输出，eval、禁用梯度和 TF32，每个 Actor 独立的 68 槽批次。单条检查时仅重复推理输入以保持算子形状。`target-history-v2` 仅从已到达目标构造 25 ms 历史。各自连续反馈与积分，策略零教师纠正，未训练或续训。冻结的 MIT、前馈、固定基座和 roll 锁定不变。
- 物理阶段有 `smoke` 和 `waves` 各自日志、原始数据与完成索引。`waves/{teacher,baseline,candidate}/ID.npz` 对应同名 JSON。`physical.json` 含真实完成记录、权重前后摘要、零更新证据。`matrix.csv` 是可检索的扁平版本，每项包括实际 ticks、失败原因、首帧摘要、波形路径和 SHA。首拍真实 q/v 按清单初始化，名义积分使用控制器的初始化约定。

## 时间和信号

每个输入 NPZ 保存 `original_poses` 和 `poses`，维度为时刻 × 左右手 × 7，位置 m，四元数 xyzw。`original_target_stamp_ns`、`original_target_available_ns` 及 200 Hz 对应字段以 `initial_stamp_ns` 为原点。冻结数据的可用时刻等于源时刻，不假设额外网络延迟。50 Hz 每帧精确保留在索引 4j，位置线性、姿态短弧 SLERP。控制器只收到到达的点，未来目标仅参与离线打分。`first_frame + j` 为 50 Hz 帧号，插值点没有独立原始帧号。

| 数据 | 索引与单位 |
|---|---|
| `decision_ns[k]`、`body_state_ns[k]` | 源相对时间。T 个决策，T+1 个反馈。决策 k 读取状态 k，区间 (5k,5k+5] ms 后产生状态 k+1。起点没有上一拍执行。 |
| `body_state` | 0:19 是实测 q（rad），19:38 是 v（rad/s），38:45 左腕、45:52 右腕、52:59 头部位姿。19 轴为腰三轴、左七、右七、头两轴。紧凑 16 轴去掉结构 roll 和头，顺序见 `review.json.axes`。 |
| `pre`、`raw_acceleration`、`selected_acceleration` | 本拍前的名义 q、v、上次 a 各 16 列。本拍上游请求和选中请求为 rad/s²。A1 原生输出已含内部保护，不可见的保护前请求留作未知。策略选中值可含宿主制动。 |
| `receipt[k,0:4,:]` | 实际执行回执，依次为 q_cmd、v_cmd、目标前馈 effort（N·m）、执行 a。上一拍回执形成下一拍名义积分。不能用前馈代替反馈力矩。 |
| `waist_effort_nm[k]`、`contact[k]`、`failed[k]` | 区间结束反馈，yaw、pitch、roll、左右电机力矩（N·m），接触穿透量 mm，失败标志。力矩取电机输出，经实测传动映射，不含气弹簧和约束反力。 |
| `teacher`、`ik_*` | A1 原生标签，0:16 请求、16:64 名义量、64:80 逐轴模式（1 跟踪、2 保持、3 制动、4 复用）。事件级 stamp、result（1 精确、2 近似、3 无解）、admitted、q、elbow、residual。接纳不等于成功求解。 |
| `host`、`constraint_flags` | 策略当拍接纳的源序号（−1 表示无）、宿主原因码、历史重建、保护。原因码详见 `scripts/mz2603_mlp_observer.cpp`。执行器逐轴标志另存，修正量以执行减原始请求计算。 |
| `samples/事件ID.csv.gz` | 每个 t 有 Target 和三角色各一行。`left/right_*` 为未时移位姿，`left/right_common` 为共同掩码，`q/v` 紧凑轴，`aux` 为实测 roll、头 1、头 2。`cmd` 将回执四组顺次展平。`valid` 对应状态 t，`flags`、`waist`、`reward`、`applicable` 对应从 t 发出的区间。列号从 0 起，状态位顺序见 `review.json.flags`，奖励顺序见 `review.json.terms`，适用位从第一个分项开始。空值为缺失或不适用。 |

页面在 t 展示状态 t 和发出的命令 t，接触和反馈力矩使用区间 t−5 到 t。片段左界缺少上一拍时留空。尾段不当作目标静止、行为样本或新目标。故障后不作状态延拓，不把失效段的残缺分数计作胜利。

## 如何读四层表

### 整段和配对

1. `summary.csv` 是控制器 × 手侧 × 口径的汇总。`tracks.csv` 在此基础上保留每个 session、id、源指纹和秒数。`official` 在 50 Hz 原始时刻计算，同步为 FK(t) 对 Target(t)。每条每手用 `measure_grid` 在 0–150 ms 枚举全部 151 个整数时移，最小化位置误差平方和，正值表示跟踪滞后。位置线性、姿态同一 lag 短弧 SLERP，误差为欧氏距离 mm 与 SO(3) 最小角 °。延迟每手每轨迹一票，双手先等权平均。四个误差按有效原始手帧汇总。`dense_*` 单列 200 Hz 同步交叉检查，`rms/peak/p95/p99` 是同口径 RMS、最大值和分位数。`at_*` 和 `side_*` 用于定位最差原始帧。
2. `common` 仍用整段 lag，去除任一方实测或指令位置越界、超速、超加速度、持续脱离、失败、拒包或 IK 无解造成的无效反馈。三方同步时刻以及各自 lag 需要的两侧插值端点都要有效。本次保留 414960 / 435714 个 50 Hz 手帧。纯同步健康转移 `common_n` 为 835172 / 871156。`trusted_n` 另要求三方实测 pitch 同时在 [0.025, 0.8] rad，才比较腰部实测力矩。低 pitch 区间为 [0, 0.025)，负 pitch 单列。接触、动作微调和低 pitch 单独标记，未用来删除追踪困难点。
3. `matrix.csv` 的 `*_ticks` 通常以真实源转移为分母，包接纳和 IK 以实际输入事件为分母。`gap_rad` 是回执与反馈最大距离。`DetachmentRule` 用场景轴边界和并联腰可行面，脱离需 q_cmd 越界且与反馈差都超过 0.15 rad，实测距边界不大于 0.03 rad，速度仍向外，同轴连续 10 拍确认。位置越界容差 10⁻⁶ rad，速度与加速度比较容差 10⁻⁷，修正判定为任一轴 |执行 a − 请求 a| > 10⁻⁵ rad/s²。`constraints` 只计约束位，`corrected_ticks` 按实际差。
4. `joints.csv` 用真实 v。J5 = (v[k] − 2v[k−1] + v[k−2]) / 0.005²，B30 = v[k] − 2v[k−6] + v[k−12]。前两拍或 12 拍不足的反馈不补零。腰、左、右按各自轴和时间的平方均值开方。`worst_axis` 指单段组内 RMS 最大轴，`peak_axis` 指瞬时绝对值最大轴。`short_*` 在组内按 100 ms 连续窗找最高 RMS，开始时间是首个转移左界。
5. `paired.csv` 给 H50−A1、候选−H50、候选−A1 的逐轨迹差。`directions.csv` 每轨迹一票，前者减后者，误差与时延为负表示改善。严格方向和工程容差分开，等于门槛仍算持平。试用门槛为位置 ±0.2 mm、姿态 ±0.1°、时延 ±2 ms。缺失和失败不计投票。未把每拍当作独立样本估计置信度。`history.csv` 的 `old_*` 和 `change_*` 仅用于回归排查，未进入本次评分。

### 行为和样本量

- `target_freeze.json` 保存先于比较的目标定标与原阈值文件摘要，`calibration.json` 对应本次重算。`thresholds.json` 是同一份解析内容的格式化副本，序列化字节摘要不同。两次覆盖文件 SHA-256 均为 `4311991cdd85babb47662e17e5bdaf2799c925bff11290673d4e86e7ac1afc7d`。原 20 ms 插值可能形成四拍近似同速的平台。对相邻目标位姿差分得到速度，居中 9 拍平滑速率及方向向量，只用于离线分类。目标线速四分位约 340 / 558 / 840 mm/s，角速约 53 / 92 / 151 °/s。沿用历史低速和近停量级，高速与中高角速取目标分布的邻近圆整值。
- 线速分界 35、200、800 mm/s，角速 8.594、50、150 °/s。10% 双侧迟滞，持续 40 ms 后回标越带起点。各自四档内部互斥。低线速静止档且中高角速持续 80 ms 才算纯旋转。取速度绝对值最大的分量给 ±X、±Y、±Z，保持 40 ms。XY 半径 450 mm 和 Z 高度 145 mm 分组，2.5% 迟滞。双手同时运动与单手保持要求运动手线速或角速进入中高档至少 80 ms，重叠至少 40 ms。跨控制器按同一目标范围，不按各自腰动程度挑窗。
- `coverage.csv` 仅按目标计数。`behavior_metrics.csv` 为每手、控制器、组、raw/common 两套口径，`behavior_pairs.csv` 是同口径差值。每手分母为 871156 个源转移，`seconds` 是有效转移数 × 0.005，`fraction` 是它占本手全部源时间的比例。`segments` 是掩码连续段，`episodes` 为用于专项诊断的窗口数，`*_n` 是可计算该量的窗口或事件数。少于 5 个会话或 10 s 标为 sparse，无激励或缺测为 NA 或空白。维度之间可交叠，不能加总。共同有效运动转移要求两端均有效，单手任务还检查另一手。
- `groups.csv.gz` 为每条每手组内精确分母、整段 lag 和误差，`episodes.csv.gz` 为专项窗口。跟踪按实际有效拍计权，RMS 先合并平方。偏差、波动、行程、停稳时间等按可用窗等权。对齐值先按整段固定 lag 生成再切片。`local_delay.csv` 仅作诊断，稳定长运动、方向稳定慢移和保持窗中长度至少 800 ms，位置包围盒对角线至少 40 mm，按 20 ms 抽点搜索相同整数时移。最优点落边界或相距至少 20 ms 仍有代价在最优值 1% 以内时不可辨识。短窗、无激励、平坦或多峰均不返回时延。不使用动态时间规整。
- 两个速度都在静止档持续至少 120 ms，前 80 ms 为过渡，余下算稳定保持。`bias_mm` 为平均位置残差向量模，`jitter_mm/deg` 为相对平均位置和平均旋转的 RMS，`drift_*` 为首尾差。实际线速、角速与另一手误差单列。腰 yaw、pitch 行程为各自同一时窗内极差，单位 rad。
- `slow_steady` 要求处于低线速档，平滑线速至少 80 mm/s，80 ms 内合位移与路径长度比大于 0.93，平滑方向一致，连续至少 80 ms。实测速度在目标单位方向上投影得沿向量，横速为剩余向量模。报告沿向偏差、标准差、误差 RMS、误差标准差、横向 RMS、累计投影位移与目标路程比。`legacy_move` 沿用每拍都大于 80 mm/s、80 ms 合方向比大于 0.93 的旧激励筛选。
- `stalls.csv` 报三维速率小于 35 mm/s 的绝对近停，或沿向低于平滑目标速率 25% 的相对近停，连续至少 25 ms。每分钟按各组实际有效秒数换算，累计、最长时长为 ms。使用最后一个近停区间的目标方向，在其后最多 150 ms 内计算向前峰值和独立三维峰值，组表给出各事件峰值中的最大值。`clean` 排除近停及追赶段内有自然换向、目标线速停顿、保护或拒包的情形。仍需单看 `coverage`。
- 在双静止至少 40 ms 的前后 100 ms 查找超过 150 mm/s 的运动，分别标出减速、停止后保持或启动。停止参照为静止起点位姿，重新运动立即结束观测。复用原 stopping，沿入射方向测超调。候选门槛为 10 mm、3°、20 mm/s、10°/s，连续 100 ms。分别记录首次入位置姿态带、首次安静、首次持续满足四条件、最后一次持续至窗末的进入时刻、再离开次数。短于 100 ms 的 `short` 不进入未稳率，停稳时间均值只覆盖确实停稳的窗口。
- 换向取两侧各 50 ms 目标均速，均大于 80 mm/s 且夹角至少 120°。连续候选取夹角最大处，中心至少相隔 100 ms，向前取 100、向后取 250 ms。原方向投影以 ±10 mm/s 为死区，先正后负过零，确认需连续 25 ms。相对反转中心计首次和确认时刻，额外过零在首次反向后计数，冲击为沿向加速度绝对峰值。`rebound_mm` 是越过目标转折点的最大正向距离，`cut_mm` 为未走到转折点的差额。反转窗可能重叠，覆盖按并集，边缘不完整窗不计专项均值。

### 事件、奖励和可视化

`events.csv.gz` 含 319568 条索引，`events.csv` 是行为、近停和预览子集。时间均相对源起点，区间取 (start_ms, end_ms] 的反馈。`event_id` 在本轮内唯一，`kind` 为定长、目标组、行为、状态或近停，`source` 指触发角色。`teacher/baseline/candidate` 是同窗统计。`delta` 是候选减基线，近停行表示沿向速度差，状态行表示出现比例差。`coverage` 为该窗共同有效手帧比例。`worst_ms` 是诊断定位点，定长窗取差值与窗均值同方向的最大瞬时差，行为窗取对应诊断峰或候选同步位置峰，状态取首个反馈或修正峰，近停跳到结束点。它不一定等于该角色绝对误差最大的时刻。

`clips.csv` 含 264 个分类条目、255 个独立事件。按指标和行为分开，完整 500 ms 定长窗和可比行为窗要求三方有值、覆盖 100%。分别选改善、退化、双策略都超过各自上四分位且教师优于自身中位数并胜过两者、三方都超过上四分位、三方都在四分位间的常规对照。常规对照优先与最大退化同手同首标签。每类至多取 3 条不同轨迹，状态和近停按持续时间另选，保留无效标记。不同分类可能指向同一 ID，统计按 ID 去重。预览再排除相交窗，每侧最多 400 ms 上下文。失败不因覆盖不足消失。

`reward_terms.csv` 按整段（`event_id=track`）和每个入选事件记录双手共享的 B0 / K00 结果。复用 `standard_motion.scoring.rescore` 和原 `reward`，先在连续状态、真实命令与实际反馈上重建历史，再切窗。`b0_recipe.json` 给出权重和尺度。`mean` 为所有转移的带权均值，`valid_mean` 只看适用拍，`valid` 报适用数，三列差值使用前者。`total` 由原函数直接输出，`common8` 去除动作不匹配，保留八个连续分项和失败项。A1 的上游加速度已经内部保护，匹配代价不与裸策略请求完全等价。B0 分解与总分最大残差 8.72×10⁻⁷ 以内。低 pitch 项和奖励使用自己的原生口径，独立于工程剔除掩码。

`index.html` 载入同目录 `review.css`、`catalog.js`、`spatial.js`、`robot.js`、`robot-view.js`、`review.js`，按需读取 `data/*.js`。轨迹用原始双腕 FK，统一以 base_link 等比例显示。`mesh.py` 从冻结 scene.xml 解析 22 个真实视觉 STL、几何缩放、局部变换与关节树，保留各文件摘要。每台 25937 个三角形、24 个节点，含腕坐标系。无视觉几何的隐藏驱动和场景标注不绘制。浏览器按实测 19 轴独立做刚体正运动学，三台共享正交相机，各自有深度缓冲再半透明叠合。WebGL2 不可用时切到软件光栅化。显示刷新率受设备影响，播放可以跳过显示帧，5 ms 单步读取原始数据。整机不随诊断 lag 拼接躯干或双臂。

## 实际验收

- `verification.json` 对应本机全量版，`site.json` 对应所在目录的页面。物理计划与实际完成矩阵均为 68 × 3。2625708 个含尾段转移。首帧差为零，最短段单条与批量的反馈、命令和上游动作差为零，腰力矩最大差 3.56×10⁻⁹ N·m 以内。权重、Actor 和 Critic 摘要不变，更新次数为零。重算 408 个单手评分，全部 lag 一致，独立评分器的帧级最大差 3.88×10⁻¹² 以内，汇总差 6.40×10⁻¹³ 以内，J5 / B30 差为零。用实测 q 在 MuJoCo 独立复算 6936 个腕样本，最大位置差 0.000322 mm、姿态差 0.000038°。
- `qa/browser.json` 与 `qa/readbacks.csv` 记录 Chrome 146 在断网 file 模式下的页面与数值检查。两版各遍历 68 段、12 个片段，47 次读帧、204 条控制器手侧读数，其中 60 条对齐、2 条应留空。检查三机实绘像素、角色逐个开关、双手、90° 旋转与四元数反号、拖转平移、缩放、全屏、播放、逐拍、跳时、图表联动、离线对齐、分组跳转、奖励、链接重载与窄屏。19 轴实测 q、目标、选轴 q、q_cmd、请求、执行、pitch 反馈力矩差为零。浏览器刚体树相对仿真双腕最大差 0.000248 mm、0.000034°，另有强制禁用 WebGL 检查。未在其他浏览器或真机验证。
- `qa/clip_signals.csv` 在每个主窗按决策区间 [start_ms,end_ms) 统计标志拍数、最大修正及其轴、腰部反馈行程和 B0。`qa/wave_regression.csv` 和 `qa/repeat_waves.csv` 按原始波形逐项比对，first_ms 是数组行号乘 5，动作、力矩和接触用转移起始时刻，body_state 用反馈时刻。`qa/repeat_verification.json` 和 `qa/single_verification.json` 分别是复用和单条重算验收快照。`derived.csv` 指向本机逐轨迹分析 NPZ 指纹，`products.json` 指向统计文件，`review.json` 是结构化汇总。
- 新增模块 Ruff、格式与 ty 通过。6 个套件 74 项通过，1 个已有 TorchScript 弃用提醒。`make check` 会写回文件，故在基点和待提交树的两份独立 git archive 中运行。两边 Ruff 都剩 74 个相同既有问题，另跑全库 ty 各有 7 个相同诊断，涉及开发环境 rosbags 导入和旧模块张量类型。未改动这些文件。实际离线环境是 Python 3.12.3，uv 提示与项目请求的 3.13 有差异，沿用历史环境。未进行全项目 pytest、训练、真机或独立测试集评测。

以下是复核命令。开发检查使用已装 pytest、ruff、ty 的开发虚拟环境。浏览器测试需要 Node.js 可解析 Playwright、Chrome（可用 `CHROME` 指定）。脚本并不依赖浏览器联网。这里 `QA` 可以换成任意新目录。已有数据重查不需要重新闭环。

```bash
Q=reports/mz2603_validation68_review_20261216
QA="$RUN/browser/recheck"
export PYTHONPATH="$PWD/src:$PWD/scripts:$H/mz2603_distillation/cuda-local"
export UV_NO_SYNC=1 UV_OFFLINE=1
export UV_PROJECT_ENVIRONMENT="$H/worktrees/mjlab_unified_dagger_diagnosis_20261211/.venv"
uv run pytest -q tests/test_mz2603_{review68,standard_motion,teleop,validation68,pure_mlp,teacher_a1}.py
uv run ruff check scripts/review68/*.py scripts/mz2603_rl_review68.py tests/test_mz2603_review68.py
uv run ruff format --check scripts/review68/*.py scripts/mz2603_rl_review68.py tests/test_mz2603_review68.py
uv run ty check scripts/review68/*.py scripts/mz2603_rl_review68.py tests/test_mz2603_review68.py
export UV_PROJECT_ENVIRONMENT="$MZ2603_LAB_HOME/.venv"
export NODE_PATH="$HOME/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules"
node scripts/review68/check_browser.cjs "$RUN/report" "$QA" all
node scripts/review68/check_browser.cjs "$Q" "$QA" all
NO_GL=1 node scripts/review68/check_browser.cjs "$Q" "$QA/soft" smoke
uv run python -m review68.check_display "$RUN" "$QA" "$QA/full.json" "$QA/preview.json"
uv run python -m review68.check_preview "$Q" --signals "$QA/signals.csv"
uv run python -m review68.check_archives "$RUN" "$H" "$QA/history_wave.csv"
uv run python -m review68.check_archives "$RUN" "${RUN}_repeat" "$QA/repeat_wave.csv" --repeat
```

原始物理目录 `/home/admins/mjlab_mz2603/artifacts/mz2603_validation68_review_20261216/waves/` 约 4.4 GiB，全量站点加离线分析位于同级 `report/`。SHA-256 可用 `sha256sum -c` 在各清单所在目录校验。

| 清单 | SHA-256 |
|---|---|
| manifest.json | `0f6b8682f51e520b86eb07dcd2588176db66d2dc0c117cd091605e4e17cea8bf` |
| physical.json | `c78f9146c172b51e37c283d758b6be8d270dbc6ddd0048825915079dc8044524` |
| products.json | `ffe51c7295fcfb5633e31693053798a122b32a542f78786c78fd0bfb8d45214b` |
| 全量 site.json | `a2694661d963c0824185adcd180a7b1efe7459ad48cccf497e3a009bf91ef308` |
| 预览 site.json | `b171096d82f6f9e65e1c08b4fd5e4e044e641d11da4f04c28a2d0f4c0c3084d7` |
