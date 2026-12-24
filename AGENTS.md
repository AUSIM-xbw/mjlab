# MZ2603 遥操 Policy 与 mjlab 开发约定

本文件是 MZ2603 当前训练目标、评测和模型选型的统一入口。最后确认于 2026-12-15。
旧实验文档用于复现当时的结果。变更目标或评价口径时更新这里，保留历史报告原样。

**2026-12-24 · A2 Reset 日常工作空间**　[Benchmark V2 运行与数据口径](scripts/benchmark_v2/README.md)

[工作空间与三维查看器](scripts/reset_workspace/) · [A2、H50、H25 评测结果](reports/mz2603_benchmark_v2_20261224/)

本轮空间扩展使用 `scripts/benchmark_v2.sh`。只评单动单持的空间内任务及复位保持，
包括 Calibration8、B2、B3、B5。保留 Teacher A2、P2、H50 和旧评测入口。
空间内评测按共同支持、各自支持和实测范围给出逐手数据。教师对比由研究者判断。
原 B1 完整录制保留在 V1 单独回归，暂不安排 B4。历史协议及结果不改。

**2026-12-22 · P01-B 正式对照**　[运行命令](scripts/p01b/README.md) · [评测口径](scripts/p01b/METHODS.md) · [汇总报告](reports/mz2603_p01_b_20261222/README.md)

复用 A2 示范、P2 仿真与 2 小时合成目标。四组 BC 在 8,192 步处分出 DA 和等预算 BC+。
按同一源拍支持比较固定端点。独立 Test 继续封闭，保留既有教师和仿真版本，不做模型晋级。

**2026-12-22 · A2 / P2 隔离复评**　[教师源码](teacher_a2/README.md) · [运行说明](scripts/a2/README.md) · [复评报告](reports/mz2603_a2_p2_20261222/README.md)

A2 输入、控制与反馈均为 200 Hz。保留目标前馈、目标构型气弹簧补偿和并联腰电机零速度目标。
A1 及 H50 使用原控制配置。`MZ2603_PHYSICS` 显式选择 P0、P1 或 P2，默认仍为 P0。
A2 仅与 P2 配套。本次没有部署、正式训练或晋级。

**此前进度**　蒸馏基线 H50，PPO 选用 Mirror_288。68 段仿真复评中，PPO 相比
Teacher A0 时延缩短 7.13 ms，同时间戳位置误差降低 14.1%。对齐后位置误差
均值高 0.24 mm，姿态误差高 0.43°。当前 Teacher A1 已同步本地 IK `4992b2d9`，
在相同 68 段中没有无解事件，对齐后双手位置均值为 10.83 mm。
A0 保留为历史比较和蒸馏参考。A1 训练标签需单独验收。

[输入与执行](#200-hz-闭环契约) · [网络结构](#网络结构) · [蒸馏过程](#蒸馏过程) ·
[PPO 训练](#ppo-训练) · [奖励明细](#奖励明细) · [当前结果](#当前结果) ·
[评测规则](#正式-benchmark) · [文件入口](#工程与证据入口)

## Teacher 版本与调用

当前 200 Hz 遥操 Teacher 使用 **A1**。A0 保持冻结，H50 训练时用的标签仍归 A0。
历史结果中未注明版本的 Teacher 按各自的 `recipe.json` 核对，不能把 A0 标签改名为 A1。

- A1 使用 IK 上游 `4992b2d9` 的[肘部外侧判定](controller-ik-source/mq02_kinematics/src/solver/analytic_ik/express/core/elbow_outward_domain.h)。
  以候选躯干朝向或肩腕连线为基准，肘部满足任一外侧条件即可。左右臂的外侧方向相反。
  肩腕水平距离不超过 1 µm 时仅用躯干朝向。候选生成和修复、裁剪后的实际 FK 都要检查。
  保留臂型角搜索范围、关节限位及碰撞检查。
- [A1 IK 配置](configs/mz2603_teacher_a1/analytic_ik_service_node.yaml) 只改 A0 的五个采样值。
  旋转腰的 `waist_height` 对应 yaw，相对搜索 ±0.00155 rad。Pitch 相对搜索
  [−0.04, 0.006] rad，回零参考速度上限 0.4 rad/s。运动历史的最小有效间隔
  为 1 ms，控制周期仍为 5 ms。保留 20 ms 评分归一化、200 Hz 兜底频率、
  IK yaw ±0.5 rad、pitch [0, 0.8] rad、roll 恒零和源时间戳直通。
- A0、A1 共用[冻结的 MPC 配置](configs/mz2603_teacher_20261208/controller.yaml)与原始
  Teacher 执行器。输入、求解和控制周期均为 5 ms。回放时刻为 t−25 ms，
  正常跟踪的参考节点为 t−25、t−20、t−15、t−10 ms。保留跳变保护、
  断流制动和保持。不可直接用 ROS 上游的 `full_dynamics` 或 20 ms 输入配置替换。
- 使用积分后的目标 q/v 和实际采用的 a 计算全目标前馈，气动弹簧也用目标构型。
  实测反馈参与 IK 等反馈路径，不参与前馈力矩计算。下一拍的 MPC 名义积分与 Δa 基准来自执行回执。
  缺少完整的 16 轴 a 应拒绝。IK 限位不等于积分指令不会越界。Teacher 继续使用 A0
  原执行器，和带位置制动、恢复限制的 Policy 执行器分开核验。

从当前实验工作区运行 `scripts/mz2603_rl.sh build-teacher` 编译 A1 并执行 CTest。
加载时同时核对库哈希、A1 标识和 IK 源提交。旧 A1（`bf72de4d`）仅保留历史评测。
如曾手动指定旧构建目录，先取消 `MZ2603_A1_NATIVE` 再使用默认构建目录。
使用 [Python 入口](src/mjlab/tasks/mz2603_distillation/teacher.py) 时，每段轨迹创建一次上下文。
以下为单拍调用顺序，`t_ns` 从零开始，`q19`、`v19` 为最新反馈，
`events` 只含本拍新到达的目标。原始标注和回执中的实际加速度分开保存。

```python
from mjlab.tasks.mz2603_distillation.teacher import teacher_files

files = teacher_files()  # 历史复现用 teacher_files(revision="A0")
with files.open(origin_ns=episode.origin_ns) as (teacher, executor):
    buffer = episode.buffer()
    for t_ns, q19, v19 in feedback_stream:
        events = buffer.advance(t_ns)
        tick = teacher.teacher_tick(t_ns, q19, v19, events)
        receipt = executor.execute(tick, tick.acceleration)
        teacher.commit(receipt)
        step_simulation(receipt.position, receipt.velocity, receipt.effort)
```

上例中的反馈流和仿真步进由宿主提供。Teacher 回放使用自己的执行回执。独立学生
标注使用已执行的学生回执和 `independent_student=True`，不能把假设执行的教师动作回填。
`scripts/mz2603_rl.sh collect` 仅供已准备好的 Train 清单使用。A1 写入独立的
`demos_A1` 并核对版本，`--teacher A0` 保留旧路径。A1 数据投入训练前另行核对
标签、质检、缓存及归一化来源，禁止将 Validation68 放入任何训练集。

每段新采集或评测的 JSON 中，`ik_diagnostics` 按已处理目标事件计数。原始波形中
`ik_result` 为 1 表示精确解，2 表示有成功报告但非精确解，3 表示无成功解。
`ik_admitted` 只表示 MPC 接收了参考，保持帧也可能被接收。检查无解时还要看
`ik_q` 的有限性和 `admitted_without_solution`。执行器能输出有限动作、回放完整，
均不能证明 IK 连续有解。评测保留全部失败帧，不能用过滤后均值替代完整结果。

## 训练目标

用一个可独立运行的纯 MLP 替代 MZ2603 V1.1 双手遥操的 IK + MPC。
先通过监督蒸馏学习 Teacher 的闭环控制能力，再从 H50 出发用 PPO 争取超过它。
在长轨迹稳定、**实测动作平稳**的前提下，优先降低双手在原始目标时间戳上的位置误差。
允许策略选择不同的加速度、关节轨迹、腰部和手臂构型。

**实际验收要看操作者能否让双手跟得准、跟得快、停得稳、动得顺。**
即使平均误差更小，出现明显抖动、卡顿或突然追赶也不能直接判优。
Loss、平均 Reward、Teacher 动作拟合误差和中间预测只用于诊断。

## 200 Hz 闭环契约

```text
双手 target_pose + 实测 body_state + 执行回执
  → 宿主组装观测 → 纯 MLP → 16 轴加速度 a
  → 原执行器 → body_cmd → MIT 控制与 mjlab 物理步进
  → 将实测 body_state 和本拍执行回执送入下一拍观测
```

- 上游只需按 200 Hz 提供基座坐标系下的目标和时间信息。宿主只读截至当拍
  已到达的目标，组织 25 ms 窗口和历史锚点，补入实测 q/v、双手 FK、
  名义积分状态、上一拍实际执行的加速度和历史反馈。不偷看未来包。
- [Target Pose Buffer](scripts/mz2603_mlp_observer.cpp) 在宿主侧统一执行
  `target-history-v2`。只使用已到达且通过检查的源时间戳，近窗为 `(t−25 ms, t]`。
  保留最新 5 个包（含当前），原第 5 个近历史槽始终缺席，原始 age 为 −1，归一化后为 −0.2。
  锚点是已接收且时间戳不晚于 `t−25 ms` 的最后一个包。准点输入依次为
  `当前 0 / 近历史 5、10、15、20、空 / 锚点 25 ms`。丢包时保留真实包龄，
  突发包即使被挤出近窗也能按时成为锚点。保留原有 40 ms 保护、150 ms 超时清空和重置规则。
- 新评测、PPO、BC 特征和导出使用同一版本的观测代码。按源码、构建选项和架构
  分开缓存，默认在 `artifacts/mz2603_observers`。可用 `scripts/mz2603_rl.sh build-observer`
  和 `build-recovery` 预编译。旧发布包保留原始语义，不能将旧的 `observer.so`
  和新结果混用。切换版本后由原始数据新建特征缓存，导出时核对闭环观测库哈希。
- 网络内部不做 FK、IK、Jacobian、MPC 或缓存管理。保持纯 MLP，兼顾未来
  RK3588 部署。H50 的输入为 384 维，输出 16 轴绝对关节加速度，单位 rad/s²。
  轴序为腰 yaw、pitch，左臂 1–7、右臂 1–7。腰 roll 指令恒为零。
- 区分网络原始输出、宿主请求和执行器实际施加的加速度。执行器延续自己的
  名义 q/v，完成限幅、积分和全目标构型前馈，输出 q/v/effort。每 5 ms
  控制一次，mjlab 执行 5 个 1 ms 物理步。用本策略的实测反馈和回执进入下一拍。
- 每段轨迹只在开始时初始化一次。保留已有的丢包保护和制动并统计触发情况。
  正式 E3 不允许 Teacher 接管、用录制状态替代实时反馈、或中途重置以掩盖漂移。

### H50 与 Mirror_288 的 384 维输入

[宿主](src/mjlab/tasks/mz2603_distillation/unified/pure_mlp/host.py) 接收
`stamp_ns`、`available_ns` 和 `[3,7]` 位姿包（左手、右手、头部）。
取双手在 `base_link` 下的 `[x,y,z,qx,qy,qz,qw]`，位置用米，姿态转成旋转矩阵前两列。
仿真反馈含 19 个 q、19 个 v 和 3 个位姿，取其中 16 轴及双手 FK。

模型接口为 `float32[1,384] → float32[1,16]`。相同目标在不同实测状态、积分状态或
历史下可产生不同的动作。下标左闭右开，见[特征缩放](src/mjlab/tasks/mz2603_distillation/unified/pure_mlp/features.py)
和[调用示例](scripts/mz2603_mlp_host_check.py)。

| 下标 | 含义 |
| --- | --- |
| 0–20 | 双手最新有效目标相对实测 FK 的差值及本拍双手有效标志 |
| 20–70 | 实测 q/v 和双手 FK |
| 70–118 | 名义 q/v 相对实测值的差、上一拍实际执行加速度 |
| 118–120 | 近窗最新包的包龄及传输延迟 |
| 120–252 | 6 组各 22 维。前 4 组为近窗内最新包之前的事件，第 5 组固定缺席，第 6 组为 25 ms 边界锚点。每组含相对最新目标的位姿差、双手有效位、包龄和延迟 |
| 252–256 | 本拍接纳标志、额外接纳包数、保留零位、重置后的相对时间 |
| 256–352 | 5 和 20 ms 前相对当前的实测 q/v 差及当时已知的上一拍执行加速度 |
| 352–384 | 60 和 200 ms 前相对当前的实测 q 差 |

### 一拍如何执行

1. 每段开始时，仿真按首帧实测 q/v 初始化。名义 q 取初始实测 q，名义 v 与
   上一拍执行加速度清零。每个仿真环境分别维护观测历史、执行回执和物理状态。
2. 宿主按固定尺度归一化并裁剪特征到 `[−12,12]`。推理时使用网络均值
   `a_raw`。正常时直接请求该动作，保护触发时改为 `−v_nom / 0.005` 请求制动。
3. [执行器](controller-ik-source/offline/acceleration_executor.cpp) 从上拍名义 q/v
   和本拍请求计算可执行区间，考虑速度、加速度、位置与制动距离，得到
   `a_applied`。令 `h = 0.005 s`，用旧的 q/v 同时计算
   `q_next = q + v·h + 0.5·a_applied·h²` 和 `v_next = v + a_applied·h`。
   腰和双臂一起用目标 q/v/a 计算前馈力矩。正常运行中不逐拍用实测 q/v 重置积分。
4. [mjlab 动作层](src/mjlab/tasks/mz2603_distillation/actions.py) 将
   `body_cmd = (q_next, v_next, effort_ff)` 保持 5 个物理子步。两臂第 1–4 轴
   Kp/Kd 为 500/10，第 5–7 轴为 200/5。下一拍同时读取新实测状态和执行器
   回执。`a_applied` 是约束后用于积分的指令，实测加速度另由反馈速度差分得到。

## 网络结构

H50 和 Mirror_288 共用[双分支前馈 MLP](src/mjlab/tasks/mz2603_distillation/unified/pure_mlp/model.py)
结构，**5,568,528 个推理参数**。每拍调用一次，历史由宿主维护。

| 模块 | 输入与计算 | 输出及用途 | 镜像 PPO |
| --- | --- | --- | --- |
| 空间分支 `spatial` | 前 70 维 → 512 → 2 个 512 维残差块 | 512 维，表示双手误差与当前全身构型 | 冻结 |
| 历史分支 `history` | 后 314 维 → 256 → 256 | 256 维，表示目标变化、执行偏差和反馈历史 | 更新两层 |
| 融合层 `merge` | 拼接 512 + 256 → 768 → 1 个残差块 | 768 维，联合解释空间和动态信息 | 冻结 |
| 中间层 `middle` | 1 个 768 维残差块 | 768 维，传给动作头 | 冻结 |
| 动作头 `control` | 1 个 768 维残差块 → 256 → 16 | 16 轴绝对加速度，输出层线性 | 冻结 |

残差块为 `ReLU(x + W₂·ReLU(W₁·x + b₁) + b₂)`。导出时将各轴加速度尺度折入
末层权重和偏置。ONNX 含 16 个全连接层、15 个 ReLU、5 次残差加法及切片拼接。
[H50Actor](src/mjlab/tasks/mz2603_teleop/runner.py) 用上述 MLP 替换 RSL-RL 默认 Actor。

## 蒸馏过程

**数据和监督。** 候选 Train 有 4,112 条，排除 298 条时间映射缺失和 2 条教师拒绝
记录后，3,812 条进入数据池。教师回放得到 30,432,510 拍，其中 3,811 条有
29,906,456 个可监督拍，等效 41.54 小时。全程保护的一条没有动作监督。
按轴掩码拟合 Teacher 约束前的原始加速度，历史输入使用已执行的加速度。
旧 Teacher A0 的 IK + MPC 负责生成标签。25 ms 缓冲和 15 ms 求解预览属于
Teacher，学生推理不需要未来数据。

**权重来源。** 按父权重哈希回溯，起点 D6 为联合 DAgger 修正版第 128 步，
只迁移空间分支初始化和归一化统计量。纯 MLP 另做过四轮学生闭环采样，
由 Teacher 在学生状态上标注，供 D0–D3 等对照。H50 未继承这几组权重。

| 继承顺序 | 更新数 | 该阶段做了什么 |
| --- | ---: | --- |
| D6 → I3 | 8,192 | 转换空间输入基底，选用 384 维观测、768 宽主干 |
| BC1 → R1 | 32,768 + 12,288 | 用 1,009 条旧教师记录做行为克隆，强化对名义状态扰动的响应 |
| BC2 → BC3 → Full | 65,536 + 65,536 + 98,304 | 数据池依次扩大到 2,204、3,149、3,812 条，加入实测与名义状态联合扰动及末端误差约束 |
| FS → G32 → G20 | 各 16,384 | 先加入静止与匀速监督，再以局部响应估计约束 160 ms 和 100 ms 后的回正残差 |
| C16L → H50 | 16,384 + 8,192 | 以 80 ms 回正约束和接触前构型微调，最后补充双手接近样本 |

从 I3 到 H50 合计 356,352 次更新，每批 2,048 拍，包含重复抽样。
各阶段最后一个保存点记录的训练用时合计约 37.8 分钟，未计入数据生成、
其他候选或评测。使用 AdamW、预热后余弦衰减、梯度范数上限 1.0。
H50 最后一阶段峰值学习率为 2.5×10⁻⁵，空间分支使用其 0.4 倍。

**监督损失。** [主损失](src/mjlab/tasks/mz2603_distillation/unified/pure_mlp/training.py)
由加速度 1.0、IK 关节角 0.12、臂型角 0.02、参考 q 0.12、参考 v 0.06、
参考有效性 0.01 加权相加。回归项对有效元素取
`sqrt(1 + e²) − 1 + 0.04e²` 的均值，有效性使用二元交叉熵。
训练时从 `merge` 额外预测 16 个 IK 关节量和双臂角度的 4 个正余弦量，
从 `middle` 预测 4 个参考节点 × 16 轴 × (q、v、有效性)，共 192 维。
两个辅助头只参与监督，动作头直接读取隐藏特征。

[H50 末阶段配置](/data/mz2603_pure_mlp_20261212/training/H50/config.json)
还对扰动响应、静止与匀速、接触前和双手接近样本分别赋权 0.041、0.026、
0.00025、0.00015。扰动响应内部含末端投影与回正项，系数为 0.044 和 1.20。
这些[训练损失](src/mjlab/tasks/mz2603_distillation/unified/pure_mlp/response.py)
可以调用 FK 衡量动作后果。辅助计算均未进入导出的 MLP。

## PPO 训练

**Mirror 从 H50 开始**，复用 J02 的训练设置，只改右臂臂型角的镜像评分。
Actor 和 Critic 共用 384 维观测。学生独立驱动仿真，整轮 Teacher 调用为 0。

| 项目 | 本次实际设置 |
| --- | --- |
| 训练环境 | mjlab 的 `Mjlab-Teleop-MZ2603`，RTX 4090，RSL-RL 5.5.2，种子 42 |
| Actor | 仅优化 `history` 的两层权重和偏置，146,432 个参数，占 2.63%。对比两份 ONNX，仅这 4 个张量变化 |
| Critic | 384 → 512 → 256 → 128 → 1，ELU，训练时更新，推理包不包含它 |
| 探索 | 各轴独立高斯采样，标准差固定 1 rad/s²，熵系数为 0。评测用确定性均值 |
| 采样 | 512 个并行环境组成 256 对，每次采 128 拍即 0.64 s，共 65,536 次物理转移。跨更新延续未结束的轨迹 |
| 更新 | Adam，Actor 学习率 6×10⁻⁶，Critic 1.5×10⁻⁴。每批 2 轮、每轮 4 个小批次，PPO 比率裁剪 0.1，梯度范数上限 0.5 |
| 扰动与恢复 | 每对有 50% 概率扰动初始 q/v，两路共用同一扰动。训练允许跳变后连续两包一致时重新接纳有效目标。未启用人工插入停顿 |

**学习信号。** [每对环境](src/mjlab/tasks/mz2603_teleop/vecenv.py) 使用同一条
Train 录制和相同初态，独立采样动作并各自积分、执行和反馈。Actor 使用
[`paired_center`](src/mjlab/tasks/mz2603_teleop/paired.py) 比较两路奖励。
逐拍取差，按 0.96 向后续累积至采样段或轨迹结束，减去上一拍奖励差对应的
持续偏置。两路取相反的优势值，按批标准差缩放并裁到 ±8。保护接管拍的
Actor 优势置零。Critic 仍按 RSL-RL 的回报目标训练，γ = 0.995，λ = 0.95。
Actor 通过 PPO 的裁剪目标提高有利动作的概率，不需要对仿真器反向传播。

**实际进度。** Train 池 3,812 条，按录制打乱抽取。下表按日志累计，访问数
包含正在执行的录制，转移数包含两路并行探索。完整运行无物理失败，按预算结束。

| 保存点 | 访问录制数 | 控制转移数 | 优化器步数 | 日志累计用时 |
| --- | ---: | ---: | ---: | ---: |
| **Mirror_288，当前选用** | 1,329 | 18,874,368 | 2,304 | 30.0 分钟 |
| Mirror_320，训练结束 | 1,457 | 20,971,520 | 2,560 | 33.3 分钟 |

原轮比较 12 个保存点后选出第 288 步。**训练时使用旧观测实现**。修正目标窗口后
沿用选定权重做 v2 复评，未重训或对 12 个保存点重新排名。

[实际训练配置](reports/mz2603_mirror68_20261214/training/Mirror/config.json) ·
[逐更新日志](reports/mz2603_mirror68_20261214/training/Mirror/metrics.jsonl) ·
[可训练参数](reports/mz2603_mirror68_20261214/training/Mirror/parameters.json) ·
[训练入口](scripts/mz2603_rl_train.py)

## 奖励明细

[每拍奖励](src/mjlab/tasks/mz2603_teleop/rewards.py) 使用物理步进后的实测反馈。
在 `(t, t+5 ms]` 内按目标源时间戳插值实测 FK，按有效手求平均。没有有效参考的
手不参与该拍目标跟踪计分。训练评分可读取刚结束区间的参考，Actor 在 t 时刻
只看到已到达的包。以下为 Mirror 的实际系数，共 23 项非零。正负号表示作用方向。

### 跟踪与恢复

| 配置项 | 系数 | 计分方式 |
| --- | ---: | --- |
| `position` | +1.0 | 位置误差 d 在 10、30、80 mm 三种尺度下分别算 exp(−(d/尺度)²)，按 0.5、0.3、0.2 加权 |
| `rotation` | +0.35 | 姿态角误差用同类指数奖励，尺度 0.10 rad |
| `velocity` | +0.08 | 手端线速度向量误差，尺度 0.3 m/s。仅使用有效速度参考 |
| `hold` | +0.10 | 有效目标速度低于 0.01 m/s 时，额外奖励位置跟踪 |
| `tail` | −0.25 | 位置误差从 60 到 180 mm 线性加罚，之后封顶 |
| `large_error` | −0.18 | 超过 60 mm 的部分按 120 mm 缩放，采用持续增长的平滑惩罚 |
| `recovery` | ±0.16 | 对同一目标比较步进前后距离。超过 60 mm 逐渐启用，120 mm 时全权重，每拍改善或恶化 10 mm 达到正负上限 |
| `path_fidelity` | −0.60 | 另对照 8 拍前的目标，约束路径形状。位置、姿态、速度尺度为 8 mm、0.03 rad、0.2 m/s，内部权重 1、0.3、0.1 |

40 ms 仅用于辅助奖励。主跟踪按原时间戳评分，评测时延逐段逐手独立拟合。

### 动作执行与实测平稳性

| 配置项 | 系数 | 计分方式 |
| --- | ---: | --- |
| `acceleration_mismatch` | −12.0 | 16 轴平均 `((a_policy − a_applied) / a_max)²`。训练时取实际采样动作，包含宿主保护和执行器修正 |
| `constraint` | −1.60 | 执行器约束标志非零的轴占比，衡量保护使用频率 |
| `delta_a` | −0.08 | 相邻两拍实际执行加速度差除以 10 后取均方 |
| `magnitude` | −0.002 | 实际执行加速度除以 30 后取均方。30 是奖励尺度 |
| `boundary` | −0.01 | 名义位置到最近限位不足 0.02 rad 时逐渐加罚 |
| `braking` | −0.06 | 按当前名义速度扣除离散停车距离。朝近端限位运动且剩余不足 0.09 rad 时，取风险最高的轴 |
| `state_jerk` | −0.12 | 实测关节速度按 5 ms 做二阶差分得到 jerk，腰部和手臂尺度分别为 150、500 rad/s³ |
| `velocity_bend` | −0.25 | 以 30 ms 间隔在 60 ms 窗口内取实测速度二阶差，腰部和手臂尺度为 0.034、0.28 rad/s |
| `failure` | −10.0 | 环境终止、非有限状态或持续脱离时，以 −10 替换常规分数，再扣动作修正。训练检测到物理失败会在优化前中止 |

两项实测平稳性惩罚均按腰 25%、双臂 75% 合成。按
[遥操配置](configs/mz2603_teacher_20261208/controller.yaml)，腰 yaw/pitch、
左右臂各第 1–5 轴、各第 6–7 轴的速度上限分别为 4、6、8 rad/s，加速度上限
分别为 30、60、80 rad/s²。实际可执行范围还随名义 q/v 和剩余制动空间收紧。

### 双臂构型与腰部负担

| 配置项 | 系数 | 计分方式 |
| --- | ---: | --- |
| `swivel` | −0.08 | 左臂 2°–64° 免罚，右臂镜像后使用相同范围，等价于原坐标 116°–178°。接近几何奇异时降低置信权重 |
| `swivel_rate` | −0.012 | 臂型角变化速度超过 3 rad/s 的部分加罚 |
| `elbow` | −0.055 | 肘相对双肩中点沿肩轴向外超过 0.42 m 的部分，除以 0.10 m 后平方 |
| `radial_margin` | −0.60 | 实测肩中心到目标腕中心的距离超出 0.30–0.57 m 时加罚，尺度 0.04 m |
| `waist_effort` | −0.12 | 对实测反馈力矩取 `((τ_yaw / 8)² + (τ_pitch / 20)²) / 2`，单位 N·m |
| `low_pitch` | −1.20 | 对实测 pitch 取 `max(1 − pitch / 0.025, 0)²`，保留 0–0.025 rad 区间的运动能力 |

慢速专项 `slow_tracking` 和停稳预测 `stopping_error` 权重均为 0。无直接避碰奖励。
腰部力矩项不直接计入气弹簧和约束反力。

**权重和实际扣分要分开看。** 第 1–288 次更新的日志中，平均每环境每拍的
路径、腰部力矩、30 ms 速度二阶差、实测 jerk、低 pitch、加速度修正扣分分别为
0.35885、0.14517、0.14345、0.05777、0.01326、0.00185。
动作修正系数虽为 12，但只惩罚相对轴上限的修正量平方。以上均值来自有探索
噪声的训练，不能据此判断各项对最终性能的独立贡献。

## 当前结果

### 2026-12-15 A1 闭环复测

两版 A1 的输入哈希和每段首拍反馈相同，之后分别使用各自的仿真反馈。运行包中
只有求解库的哈希变化。按 `base_link` 下的原始目标时间戳统计双手末端误差，
每段、每手单独估计时延。复核全部 136 个时延与对应的同步、对齐误差，结果一致。

| A1 的 IK 提交 | 无解拍数 | 同步位置 mm | 同步姿态 ° | 时延 ms | 对齐位置 mm | 对齐姿态 ° | 同步位置 P99 mm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 历史 `bf72de4d` | 45,983 | 43.98 | 7.474 | 49.12 | 23.85 | 3.943 | 334.98 |
| 当前 `4992b2d9` | 0 | 32.61 | 5.778 | 47.93 | 10.83 | 1.900 | 107.68 |

- 68 段共 871,224 个事件，精确解 680,727，近似解 190,497，16 轴关节参考全部完整。
  活动段内未触发 MPC 制动。下一拍的名义 q/v 和上一拍实际 a 与执行器回执在记录精度下一致。
  左、右手的时延分别为 46.84、49.03 ms，对齐后位置均值为 8.57、13.09 mm。
- `790000` 在 60.695 s 得到近似解，整段无解由 675 拍降至 0。旧版从 60.695 s
  至 62.485 s 前连续无解的 358 拍中，左手同步位置均值从 151.18 降到 17.02 mm，
  右手从 174.67 降到 45.62 mm。使用旧版反馈单独重放同一段也未出现无解。
- 以相邻 5 ms 都有完整解且单轴变化超过 0.1 rad 为准，IK 参考由 2,061 次减至 218 次。
  最大值 0.227 rad 出现在 `2340000` 的 40.770 s。指令和实测均无同阈值跳变。
  该计数不能单独判定 IK 切换了解支。以上数据来自仿真，未变更策略权重或开展实机测试。

### 2026-12-14 A1 历史评测

本节的 A1 使用 `bf72de4d`，只按肩腕竖直平面判断肘部外侧。此前的无解诊断与动画均对应这版。

四个控制器均独立完成 68/68 段。同步位置和姿态按原始目标时刻汇总双手所有样点。
对每段、每只手独立估计时延，再计算对齐误差。PPO 和 H50 沿用原权重。

| 控制器 | 同步位置 mm | 同步姿态 ° | 时延 ms | 对齐位置 mm | 对齐姿态 ° | 同步位置 P99 mm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Teacher A0 | 33.25 | 5.824 | 47.90 | 12.00 | 1.989 | 112.39 |
| Teacher A1 | 43.98 | 7.474 | 49.12 | 23.85 | 3.943 | 334.98 |
| H50 | 31.66 | 5.814 | 46.11 | 11.57 | 2.136 | 101.90 |
| PPO Mirror_288 | 28.57 | 5.398 | 40.76 | 12.24 | 2.423 | 89.15 |

- A1 的 871,224 个输入事件中，45,983 个报告无解且关节参考不完整，MPC 接收了
  这些事件。A0 无同类事件。两版在下一拍读出的名义 q/v 和上一拍实际 a
  都与执行器回执逐拍一致，按记录精度核对。
- 按 A1 是否出现无解分组。出现过无解的 41 段，同步位置均值由 36.63 升至
  54.03 mm。其余 27 段由 27.59 降至 27.16 mm。对全部 200 Hz 控制拍做 FK，
  目标到当拍指令的位置偏差由 23.12 升至 34.56 mm，指令到下一拍实测的偏差
  由 8.51 降至 7.98 mm。差异主要出现在生成指令的环节。
- 最差退化段 `1350000` 从 15.06 s 首次报告无解，最长连续无解 36.13 s。
  在同步误差退化最大的 4 段固定相同反馈，52,512 个事件中，A0、仅换腰部采样、
  仅换肘部判定和合并两项分别出现 0、9、8,465、20,585 个无解事件。分开用 A0
  和 A1 的反馈各复核一遍，计数一致。两项有交互影响。此处只作固定反馈诊断，
  不作为新增物理闭环结果。未放宽实际关节限位、改动执行器或重新训练。
- 在 4 个退化段做了[上游 IK 配置对照](reports/mz2603_teacher_a1_20261214/evidence/fixed_yaml.csv)。
  固定 A1 反馈和 200 Hz 事件，直接读取上游 IK YAML 后，`1350000` 仍有
  9,799 个无解事件。`1790000` 无解由 3,919 降至 607，但 IK yaw 达 0.837 rad，
  超出当前模型范围。该诊断未向仿真或真机执行宽限位指令。

### A0 历史基线与选型

目标缓存 v2，三方独立闭环完成 68/68。输入插值至 200 Hz，按原始 50 Hz 时刻评分。

| 指标 | Teacher A0 | H50 | PPO Mirror_288 |
| --- | ---: | ---: | ---: |
| 同时间戳位置均值 / P95，mm | 33.25 / 76.86 | 31.67 / 71.97 | **28.57 / 63.23** |
| 同时间戳姿态，° | 5.824 | 5.814 | **5.398** |
| 跟踪时延，ms | 47.90 | 46.11 | **40.76** |
| 对齐后位置，mm | 12.00 | **11.57** | 12.24 |
| 对齐后姿态，° | **1.989** | 2.136 | 2.423 |
| 实测手臂 / 腰 jerk RMS，rad/s³ | 1,056 / 964 | 1,048 / 251 | **1,037 / 234** |
| 腰低角度占比 | **13.67%** | 21.34% | 14.31% |
| 共同可信区 pitch 力矩 RMS，N·m | **22.25** | 24.60 | 24.42 |
| 左肘 / 右肘平均外展，mm | 381.9 / 440.3 | 388.1 / 447.3 | 363.7 / 463.5 |
| 加速度修正占比 | 0% | 6.56% | 6.99% |
| 运动中近停候选，次 | 0 | 0 | 2 |

- **同步跟踪改善稳定。** 相比 Teacher，PPO 的同步位置、同步姿态和时延都在
  68 段逐段改善，三方均无持续脱离、指令超速和指令超加速度。
- **对齐后仍有差距。** PPO 对齐位置在 35 段改善、33 段退化，平均差的配对
  95% 区间为 −0.17 至 +0.65 mm。对齐姿态在全部 68 段均落后于 Teacher。
- **构型和平稳性仍要单独看。** 相比 H50，PPO 左肘平均内收 24.4 mm、右肘
  平均外展增加 16.2 mm。整体 jerk 较低，仍有 2 次运动中近停候选。腰部低角
  占比下降，但共同可信区的 pitch 力矩仍高于 Teacher。
- 此处沿用[既定选型](reports/mz2603_buffer68_20261214/evidence/selection.json)。
  最新独立闭环用 PyTorch。两份 ONNX 分别以 4,352 个样本核对过动作，
  尚未在 RK3588 或真机验收。旧独立 Test 保持封存。

## 正式 Benchmark

使用 `Mjlab-Teleop-MZ2603` 独立物理闭环 E3。默认只评测
`/home/admins/data/MZ2603_validation_68` 的 **68 段全长轨迹**。顺序和哈希见
[冻结清单](configs/mz2603_validation_68.json)。67 份源录制中一份有两个独立切段。
两段都保留，每段只初始化一次。旧 31 + 29 条仅用于 `--legacy-60` 历史复核。

- **仅限开发评测和选型，严禁进入任何训练、归一化或者采样池。** 按源录制、
  MCAP 分片、会话名、切段和重采样文件哈希隔离。禁止按局部数字 ID 判重。
  旧独立 **Test 继续封存**，只有明确授权并冻结最终方案后才开启。
- 共同输入从 217,857 个 50 Hz 双手目标离线生成。每对相邻目标间补三帧，
  位置线性插值，xyzw 四元数短弧 SLERP，原始样点原样保留。含两端共
  871,224 个 200 Hz 控制时刻。每 5 ms 只释放当拍包，不能重复四次，
  不提供未来帧。不得直接使用包内旧的教师关节参考或质检掩码。
- 各控制器都用每段首帧录制 q/v 按统一限位和 roll 规则初始化。之后各自独立闭环。
  A1 与历史参考 A0 均按 25 ms 缓冲、15 ms MPC 预览运行。H50 为保留的蒸馏基线。
  末包之后仿真延长 300 ms 用于时延和完整性核验，不计入活动段运动统计或动画。
- `scripts/mz2603_rl.sh teacher NEW_DIR` 评测 A1，追加 `--teacher A0` 复现 A0。
  `validate NEW_DIR` 跑 H50，
  `e3 NEW_DIR NAME=MODEL.pt ...` 跑指定策略。各目录均保留输入及权重哈希、实测
  波形和独立评分。检查各方 `recipe.json` 的每段输入和首拍反馈一致再比较。
- 主评分使用未平移的原始 50 Hz 目标事件，另报 200 Hz 全时刻同步误差。
  保留全部困难段和失败，仿真结果不代表实机或板端验收。

### 六个评价维度

| 维度 | 评测重点 |
| --- | --- |
| 跟踪精度 | **主指标为同时间戳的末端位置误差**。同时报告姿态、P95、P99、峰值和最差轨迹 |
| 闭环稳定性 | 完成率、长时漂移、名义积分与实测脱离、越限、关节跳变、大误差持续时间和自主恢复 |
| 响应能力 | 左右手端到端时延、按各自拟合时延对齐后的位置和姿态误差 |
| **控制平稳性** | 实测关节和双手在静止、慢移、快速运动、换向、停稳与恢复时有无抖动或卡顿 |
| 动作可执行性与构型 | 原始 a 与实际 a 的修正率和幅度、限幅与制动、剩余关节空间、臂型角和肘部外扩 |
| 控制经济性 | 腰部实际电机反馈力矩、低可信角度停留时间、无效关节运动 |

对每只手，在原始有效目标时间戳 t 上计算
`‖FK_position(q_state(t)) − p_target(t)‖₂`，单位 mm，**不平移时间**。
姿态取相对旋转角，单位度。用基座系下的实测 FK 在对应时刻取值，位置线性插值，
姿态球面插值。沿用评分器的有效目标和公共时间范围。每只手按有效事件平均，
双手等权。P95/P99 合并双手有效事件。分别保留左手、右手和逐轨迹结果。

另按每条轨迹、每只手在 0–150 ms 内以 1 ms 步长拟合位置误差最小的时延，
用该时延同时报告位置和姿态误差。时延按轨迹等权。对齐只用于分析，
不替换主指标，也不把拟合时延当成推理耗时。

### 控制平稳性看实际 body_state

**稳定性看能否一直跟踪和自行恢复，平稳性看运动过程中是否丝滑。**
关注末端，也要看腰部和各臂关节，避免多个关节相互抵消后末端看似平滑。
仅凭 `body_cmd` 连续、输出 a 平滑或没有单拍大跳变，无法判断实际运动平稳。

| 场景 | 应检查的实际表现 | 建议从 200 Hz 实测波形提取的证据 |
| --- | --- | --- |
| 定点保持、目标停止 | 末端微振、关节来回摆动、停下后反复修正 | 双手位置和姿态波动、关节速度 RMS、超调与停稳时间 |
| 连续慢移、匀速跟踪 | 目标仍在移动，手却反复停住再突然追赶 | 近停事件次数、累计和最长时长、随后速度峰值及同期误差 |
| 快速运动、换向、恢复 | 突然冲击、持续振荡、反复反向 | 关节实测速率变化、加速度及加加速度的 RMS、P95/P99 和峰值，末端线速度与角速度波形 |

- 同一目标、同一时间段对比 Teacher、H50 和候选。按运动速度及场景分组，
  给出最差的轨迹 ID、时间段、受影响的手或关节及原始波形。
  区分自然停顿、正常换向、输入断流、保护制动和有效目标运动中的异常卡顿。
- 对连续采样的实测关节速度用 `a_state = Δv_state / Δt`、
  `jerk_state = Δa_state / Δt` 估算，加加速度单位为 rad/s³。
  按 `body_state_ns` 检查时间间隔，不跨轨迹或缺帧差分。高阶差分放大噪声，
  保留原始曲线，披露滤波和窗口。不能靠过度滤波或降低速度换取平滑分数。
- 上表为新增评价要求和建议度量。具体频带、近停阈值、持续时间与容许退化量
  尚未冻结。先用共同基线标定并记录口径，缺少波形时标记为未验证。
  [平稳性审计](scripts/mz2603_rl_smooth.py)从整段波形单独计算关节与末端指标。
  具体诊断阈值随实验记录，不能单独代替原始波形和同步误差。

### 模型取舍

1. 先核对独立闭环完成情况、稳定性、实测平稳性和约束。长期失控、明显抖动、
   卡顿或频繁依赖保护的策略，不能凭平均分晋级。
2. 优先比较 68 条同时间戳位置误差。再结合姿态、时延、对齐精度、尾部误差、
   构型和力矩衡量取舍。列出逐轨迹改善与退化，重要结论用整条轨迹做配对统计。
   允许有依据的小幅权衡，不能用整体均值掩盖个别轨迹严重退化。
3. 旧选型脚本的逐项限制和历史实验的数值目标只代表当轮规则。报告中分开写
   脚本结果与综合判断。双手接触和自碰撞保留物理及统计，当前不作为选型门槛。
4. 腰部看实际 yaw/pitch 电机反馈，pitch 由并联电机力矩经实测构型的
   `Jᵀ` 映射。指令前馈 effort 不代表实际反馈。pitch 指令范围 0–0.8 rad，
   实测上界为软限制。单列 `0 ≤ pitch < 0.025 rad` 的实测时间占比，
   同时比较各控制器都处于可信角度的相同时刻，防止把低可信区的收益外推到真机。
   保留 effort 惩罚。训练可通过 `--low-pitch-weight` 增加实测 pitch 低角度
   软惩罚 `-w * max(1 - pitch / 0.025, 0)²`。两项权重默认均为零，
   改动只影响训练回报，不改变物理限位、执行器、正式评测或上游目标。
5. 臂型角奖励以左臂为标准。右臂按 `wrap(π − θ_R)` 镜像后用同一 2°–64°
   免罚区间，对应右臂原坐标 116°–178°。分别统计左右肘相对双肩中点沿肩轴
   向外的距离与臂型角分布。左右目标不同，奖励对称不保证动作或分布相同。

## 工程与证据入口

[实验索引与复核方法](reports/README.md) · [独立 A1 源码与使用说明](teacher_a1/README.md) · [权重、运行包、回放与压缩日志](https://github.com/AUSIM-xbw/mjlab/tree/9c9c13678ec1d511e690862bc2561e33a5e315ed)

- [12 月 15 日 A1 评测包清单](reports/mz2603_teacher_a1_union_20261215/release/manifest.json) · [两版 A1 闭环对比](reports/mz2603_teacher_a1_union_20261215/evidence/comparison.csv) · [逐段明细](reports/mz2603_teacher_a1_union_20261215/evidence/tracks.csv) · [790000 固定反馈](reports/mz2603_teacher_a1_union_20261215/verification/790000-fixed.json)。
- 2026-12-14 历史 A1 · [四方同步与对齐误差](reports/mz2603_teacher_a1_20261214/evidence/tracking.csv) · [逐段对比](reports/mz2603_teacher_a1_20261214/evidence/tracks_zh.csv) · [IK 与执行诊断](reports/mz2603_teacher_a1_20261214/evidence/ik_diagnostics.csv) · [固定反馈对照](reports/mz2603_teacher_a1_20261214/evidence/ik_ablation.csv) · [790000 目标与旧版回放](reports/mz2603_teacher_a1_20261214/diagnose/A1/replay-790000-target/Teacher-A1-790000-Target.html)。
- [目标缓存 v2 的 68 段复评](reports/mz2603_buffer68_20261214/README.md) · [三方回放](https://github.com/AUSIM-xbw/mjlab/tree/9c9c13678ec1d511e690862bc2561e33a5e315ed) · [同时间戳与对齐误差](reports/mz2603_buffer68_20261214/evidence/tracking.csv) · [逐手明细](reports/mz2603_buffer68_20261214/evidence/hands_zh.csv)。
  以同一版宿主和同一组目标比较 Teacher、H50 和 Mirror_288。J02_288 只作对照。
  本机 [H50 运行包](reports/mz2603_buffer68_20261214/bundles/H50/contract.json) 和 [Mirror_288 运行包](reports/mz2603_buffer68_20261214/bundles/Mirror_288/contract.json) 均使用目标缓存 v2。
- [镜像奖励训练审计](reports/mz2603_mirror68_20261214/evidence/training_audit.json) · [旧版结果偏差分析](reports/mz2603_mirror68_20261214_gap_review/README.md)。
  原始训练日志、权重和波形留作复核。旧 60 段结果和旧观测缓存的 68 段结果都不用于当前排名。
- [PPO 平稳性研究](reports/mz2603_ppo_smooth_20261213/README.md) · [蒸馏基线](reports/mz2603_pure_mlp/README.md) · [RSL-RL 环境核对](reports/mz2603_rl_phase0/README.md)
- [闭环环境](src/mjlab/tasks/mz2603_teleop/vecenv.py) · [奖励](src/mjlab/tasks/mz2603_teleop/rewards.py) · [运行入口](scripts/mz2603_rl.sh) · [E3](scripts/mz2603_rl_e3.py) · [评分](scripts/mz2603_rl_validation_score.py) · [200 Hz 目标重采样](src/mjlab/tasks/mz2603_teleop/validation.py) · [旧版选型](scripts/mz2603_rl_select.py)
- [PPO 长轨迹实验](reports/mz2603_ppo_recovery_20261212/README.md) · [腰部力矩实验](reports/mz2603_waist_effort_20261213/README.md) · [仿真资产](docs/mz2603.md) · [碰撞几何](docs/mz2603_collision.md)
- [早期控制链构建与采集](docs/mz2603_distillation.md) · [早期蒸馏复现命令](docs/mz2603_policy_plan.md)。这些文件和 `docs/mz2603_unified_*.md` 仅支持历史报告复核。
- 本机已有模型和仿真证据集中在 `/home/admins/mjlab_mz2603/artifacts/`。
  原始日志、波形、权重、采样清单和哈希按实验保留。重新训练或评测时使用独立输出目录。
  历史清单记录运行时的文件。已移除的缓存和页面见[本机清理记录](reports/mz2603_cleanup_20261214/SUMMARY.txt)。
  早期 BC 的数组由已校验的 Train 包按需展开。
  旧版特征缓存不能直接沿用，新训练从原始包和目标输入重建。
- `reports/` 保存各轮原始结论和复现证据。旧目标、历史脚本中的预算、阈值
  和运行命令不自动适用于新实验。早期方案可从 Git 提交 `4504661` 查阅，
  例如 `git show 4504661:docs/mz2603_unified_policy.md`。

# Development Workflow

**Always use `uv run`, not python**.

```sh

# 1. Make changes.

# 2. Type check.
uv run ty check

# 3. Run tests.
uv run pytest tests/  # Single suite
uv run pytest tests/<test_file>.py  # Specific file

# 4. Format and lint before committing.
uv run ruff format
uv run ruff check --fix
```

We've bundled common commands into a Makefile for convenience.

```sh
make format     # Format and lint
make type       # Type-check
make check      # make format && make type
make test-fast  # Run tests excluding slow ones
make test       # Run the full test suite
make docs       # Build documentation
```

Always run `make check` before committing. This runs formatting, linting,
and type checking. Do not commit code that fails type checking.

Before creating a PR, ensure all checks pass with `make test`.

When making user-facing changes, add an entry to `docs/source/changelog.rst`
under the "Upcoming version (not yet released)" section using
Added/Changed/Fixed categories. Reference issues with `:issue:\`123\``
(renders as a link to the GitHub issue).

# Commits and PRs

- Put `Fixes #<number>` at the end of the commit message body, not in
  the title.
- PR body should be plain, concise prose. No section headers, checklists,
  or structured templates. Describe the problem, what the change does, and
  any non-obvious tradeoffs. A good PR description reads like a short
  paragraph to a colleague, not a form.
- PR and commit messages are rendered on GitHub, so don't hard-wrap them
  at 88 columns. Let each sentence flow on one line.

Some style guidelines to follow:
- Line length limit is 88 columns. This applies to code, comments, and docstrings.
- Avoid local imports unless they are strictly necessary (e.g. circular imports).
- Tests should follow these principles:
  - Use functions and fixtures; do not use test classes.
  - Favor targeted, efficient tests over exhaustive edge-case coverage.
  - Prefer running individual tests rather than the full test suite to improve iteration speed.
