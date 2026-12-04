# MPC 到 /body_cmd 的计算力矩控制

## MZ2603 V1.1 目标前馈

`forcectrl_processor.dynamics_mode=target_feedforward` 使用同拍双臂和腰部
17 轴目标 `q/v/a` 调用一次 RNEA，写回双臂及腰部前馈。气弹簧补偿使用目标 pitch、roll，
结果按 URDF effort 限幅。力控模块可在没有 `/body_state` 时计算完整目标帧。

17 轴都必须提供有限的目标 q、v、a。使用 `ForceControlFrame` 时 q/v 需和
`body_cmd` 一致，a 从该帧按关节名读取。直接调用也可给出同拍 `body_cmd.q/v`
和完整的加速度 sidecar。静止轴须显式提供零加速度。任一轴参考缺失或无效时，
`process()` 返回 `false` 并保留调用方传入的指令，发布层跳过这帧运动指令。
反馈故障掩码和显式停机指令按原控制流程执行。

## 带反馈的计算力矩

force 发布后处理根据轨迹参考计算关节力矩：

```text
/body_cmd.name[i]     = 关节名称
/body_cmd.position[i] = 本拍 qpos_target
/body_cmd.velocity[i] = 本拍 qvel_target
/body_cmd.effort[i]   = 本拍计算并限幅后的 tau_cmd
```

`qpos_target/qvel_target/qacc_target` 来自受约束的 MPC 参考，不是原始 IK 点，也不是实测状态。每个关节的增益按名称从 YAML 读取：

```text
a_raw = a_target + kp*(q_target - q_actual) + kd*(v_target - v_actual)
a_cmd = clamp(a_raw, -max_command_acceleration, +max_command_acceleration)
tau_raw = RNEA(q_model_target, v_model_target, a_command_full)
tau_cmd = clamp(tau_raw, -URDF_effort_limit, +URDF_effort_limit)
```

RNEA 使用整机固定基座模型，双臂惯量沿用已有 YAML 标定覆盖；输出选择双臂 14 个关节。`q_model_target/v_model_target` 中，双臂关节使用同一控制帧的 `q_target/v_target`，因此惯性、科氏/离心和重力项均在双臂目标状态处计算；双臂实测 q/v 用于上面的 PD 误差项，并继续参与反馈有效性校验。

双臂的腰部上下文由 `forcectrl_processor.use_target_waist_context` 选择。MZ2603 V1.0 设为
`false`，使用实测腰部 q 和零 v/a。设为 `true` 时使用发布参考中的腰 q/v，
腰 a 固定为零，目标缺省 v 取零。腰轴未进入时序帧时，仍可使用同拍发布命令的 q/v，
无有效位置目标则采用实测 q 和零 v/a。参与该路径的时序参考 q/v
需与最终 `body_cmd` 对齐。这里的同帧指同一发布控制区间，各组的 playback 偏移仍由各自配置决定。

`forcectrl_processor.waist_feedforward.enabled` 独立控制腰部前馈，未配置时为 false。
MZ2603 机型 YAML 显式设为 true，其余机型设为 false。
两条 RNEA 路径共用已标定的固定基座 Model，并各自持有 Pinocchio Data。腰部使用
本拍腰部和双臂的参考 q/v/a 计算三轴力矩。双臂加速度参与腰部的惯性耦合补偿。
仅有位置目标时缺省 v/a 取零，因此线性位置组和普通位置命令也能提供腰部前馈。
部分参考未控制的手臂关节，以及无有效目标的腰部或手臂关节，使用实测 q/v 和零 a
补齐动力学输入。双臂反馈仍要求新鲜且有效。有效腰部位置目标对应的 effort 按关节名写回并限幅至
URDF effort 上限。其他未映射关节采用 neutral 构型和零 v/a。

MZ2603 的弹簧前馈读取 `forcectrl_processor.waist_feedforward.spring_total_force_n`，
单位为 N，机型配置为两根弹簧合计 1011.9 N。取新鲜实测 pitch、roll，用 URDF 连杆
几何求两侧弹簧长度对 pitch、roll 的偏导，再按虚功关系得到关节侧弹簧力矩。
每侧闭链都沿用机械零位对应的装配分支。
左右推力按总推力的一半计算，pitch 和 roll 的电机前馈为 RNEA 减去对应弹簧力矩，
然后按 URDF effort 限幅。取 0 N 时仅计算腰部 RNEA。

弹簧出力的平滑权重沿用 66.41 静态辨识。实测 pitch 不超过 0.0003817 rad 时权重为零，
0.025 rad 处平滑接上完整出力。V1.0 原版 URDF 缺少弹簧连杆关节时使用同版
V1.0.1 的 CAD 连杆数据与当前 pitch、roll 变换。腰部 RNEA 成功且实测弹簧几何不可用
时保留 RNEA 结果。66.41 的数据覆盖 roll 为零时的 0–0.50 rad 静态工况，非零 roll
的补偿采用几何和均分推力推算。

同时接受时序 `ForceControlFrame` 和 WB jerk MPC 的本拍加速度 sidecar。
请求使用时序帧时，腰部检查帧序号以及腰部和双臂 q/v 与发布命令的一致性。
同一关节优先按时序帧取 a，帧中没有该关节时可使用本拍 sidecar。
反馈或参考无效时腰部采用生产者和发布故障掩码给出的 effort。

加速度反馈增益 `kp` 单位为 s⁻²，`kd` 单位为 s⁻¹，不能直接当作电机 MIT 的力矩反馈增益。`sensor_msgs/JointState` 不携带 kp/kd；本模块只在 controller 内使用这些增益。下游必须独立配置其执行模式；本次没有修改驱动或电机配置，也没有部署。

## 文件与接口

| 文件 | 职责 |
| --- | --- |
| `include/force_control/joint_tracking_gains.h` | 逐关节 kp/kd 和修正后加速度上限 |
| `include/force_control/force_control_frame.h` | 区间终点目标 q/v、区间恒定 a、局部单调时钟执行区间、epoch/sequence |
| `include/force_control/computed_torque_controller.h`、`src/force_control/computed_torque_controller.cpp` | 无 ROS 的误差反馈、完整模型状态装配、RNEA 和限幅 |
| `trajectory_processor.hpp/.cpp` | 区分本拍输出状态与下一拍规划状态，生成完整帧 |
| `viservo_chain.cpp` | 将完整参考传入 `BodyCmdAux`，标记该生产者要求有本命令的参考 |
| `forcectrl_processor.hpp/.cpp` | 反馈缓存及其时效检查、名称映射、按臂故障隔离及腰部 effort 写回 |
| `config.hpp/.cpp`、各机型 controller YAML | 读取、校验逐关节增益和反馈时效参数 |
| `src/mpc.cpp` | 将各生产者的参考送入力矩处理器并发布 `/body_cmd` |

核心复用已标定的不可变 Pinocchio Model，每个实例独立持有 Data。关节只支持现有一维有界转动/移动关节；不对有界关节的位置差做 2π 取模。未支持的多维/连续旋转关节在构造时拒绝。

## 时间与完整性

MPC 按 IK 节点与控制边界的并集评价误差，求解和发布仍按 `dt2`。`dt1=10ms, dt2=20ms` 时，预测状态为 `0/10/20/30ms`，QP 约束 `a0=a1`。发布的是未来20ms的终点目标 `q20/v20`，加速度为覆盖当前20ms的共享值，不取20–30ms的加速度。

`ForceControlFrame.begin_ns/end_ns` 表示命令的生效区间；q/v 是该区间终点目标，不能当作当前实测状态。以发布序号表示，回归检查：

```text
v_target[k] = v_target[k-1] + a_target[k]*dt2
q_target[k] = q_target[k-1] + v_target[k-1]*dt2 + 0.5*a_target[k]*dt2²
```

初始化/重播种是例外：发布测量位置和零速度，不虚构一个已执行的区间。正常求解与超时制动都发布终点；早到的重复 `process()` 不推进规划状态，返回同一帧。计算力矩继续使用这一完整帧的目标q/v和本区间a，含义为目标伺服前馈；它不代表实机已经到达预测终点。

轨迹执行器使用 `begin_ns/end_ns` 管理执行区间。力控层读取随命令传入的参考 q/v/a，忽略参考帧的时间戳。力控仍校验 epoch/sequence、数组维度、关节名唯一性以及参考 q/v 与发布命令的一致性。时序链路的加速度取自通过校验的同一帧。

反馈使用最近接收的同一条 `/body_state` 快照，并额外检查 `max_state_age_sec`。该年龄基于本地接收单调时间，**未实现传输延迟辨识或实测状态预测到发布时刻**；不能把“接收新鲜”解释为精确同步采样。本次离线理想反馈明确无通信延迟。另一组是人为规定的运动跟踪滞后，不是给旧消息改时间戳模拟传输延迟。

普通关节无效时尽可能保留既有左右臂隔离；全局参考结构不合法、序号回退或上下文缺失时，双臂 effort 为 NaN。position/velocity 保持生产者原值，沿用既有下游失效语义。

## YAML 与链路选择

`forcectrl_processor.enabled` 是各机型的启动开关，默认为 true。设为 false 时跳过
处理器，普通和停机发布统一将整条 `/body_cmd.effort` 置零。轨迹链路由 `force_mode`
选择，开启力控的机型在处理器开关为 true 时计算前馈。

```yaml
forcectrl_processor:
  enabled: true
  # WB 等尚未提供新参考帧的生产者继续使用既有前馈模式。
  dynamics_mode: full_dynamics
  computed_torque:
    enabled: true
    max_state_age_sec: 0.05
  joints:
    Larm1_Joint: {kp: 25.0, kd: 10.0, max_command_acceleration: 20.0}
    # 其余 13 个双臂关节同样显式填写，实际 YAML 已列全。
```

25/10 是本次离线示例增益，不是从真机辨识得到的调参结果；没有收到另行指定的逐关节数值。默认不给缺失增益补值，启用后缺失、负数或非有限值会在初始化时报错。修正后的加速度上限与 MPC 规划上限独立：本次前者配置为 20 rad/s²，并将四套 YAML 的双臂 MPC 限制统一为先前指定的 6 rad/s 和 20 rad/s²，使生产配置与离线验证一致。腰部保持原有各关节限制（其中 Waist1 是移动关节）。

新计算力矩路径由 `computed_torque.enabled` 和生产者的完整帧标记共同选择。WB/其他生产者保持旧 `dynamics_mode` 行为。已有残差补偿仍可独立叠加，但本次四套 YAML 均关闭它，所以上式就是测试的完整计算律。

V0.5 默认仍为 `force_mode: false`。若将它切换到 force 并启用新计算力矩，需要先让三个腰部上下文关节有时序参考；否则启动检查会给出明确错误。当前 V1.0/V1.2/MZ2603 配置已有这三个活动组。

## 离线 effort 验证

结果见 [逐关节范围与图](artifacts/body_cmd_effort/README.md)、
[逐帧 body_cmd.csv](artifacts/body_cmd_effort/body_cmd.csv)、
[机器可读指标](artifacts/body_cmd_effort/summary.json)。

使用 `robot_urdf/urdf/v1.2/MQ03.urdf` 的结构和限位、`config/MZ2501_V1.2/controller.yaml` 的双臂标定惯量。模型和 YAML SHA256 记录在 summary.json。固定基座，腰部姿态 `[0.15 m,0 rad,0 rad]` 且静止，没有外加载荷或接触力模型。

沿用此前正弦叠加阶跃输入：

```text
s(t) = 0.32*sin(4.5*t) + 0.08*sin(17*t)
       + 0.18*[t>=1.2] - 0.25*[t>=2.4]
q_ik,j(t) = base_j + scale_j*s(t)
```

左臂基准姿态 `[0,0.6,0,-0.8,0,0,0]` rad，右臂 `[0,-0.6,0,-0.8,0,0,0]` rad。左臂幅值系数 `[1,0.7,0.6,0.5,0.4,0.3,0.2]`，右臂取相反数。该映射确保本次关节位置位于模型限位内；这是明确指定的离线关节轨迹，不代表某条已验证的末端任务轨迹。

`dt1=25 ms,dt2=10 ms`，每组回放 4 秒、400 帧，包含启动缓存阶段。真实调用生产 `TrajectoryProcessor`、`ForcectrlProcessor` 并检查最终 JointState 的 q/v 未被改写；不发布 `/body_cmd`。

两种规定的反馈：

- 理想：实际 q/v 与同一时刻 MPC 参考相等。
- 滞后：实际 q/v 取参考轨迹 20 ms 以前的值。

这两组用于比较力矩计算，**没有用输出力矩驱动正向动力学模型**，因此不能据此声称控制器稳定性或真机跟踪性能。理想跟踪的反馈修正为零；滞后组检验 kp/kd 非零修正和加速度饱和。

理想组全局峰值约 **32.52 N·m**，滞后组约 **32.38 N·m**；这两个全局峰值不能说明所有关节都减小了力矩，部分关节峰值增加。完整范围见结果表。两组均没有触发 URDF 力矩上限。

本机 i9-14900K 本轮 800 帧中，17 个规划关节的整次轨迹处理加上双臂力控计算平均约 0.877 ms、P95 约 1.327 ms、最大约 2.695 ms；其中力控阶段平均约 0.0177 ms。这里包含矩阵构建、求解器初始化/更新、所有关节求解、参考校验和 RNEA，比前面的单关节 `osqp_solve` 计时范围更完整；不含 ROS 收发、全节点其余后处理及驱动通信。示例 MPC 求解预算为 50 ms，目标设备实时性仍需实测。

## 复现与回归

在具备完整 controller 依赖的构建目录：

```bash
cmake --build <build-dir> --target force_torque_demo -j3
<build-dir>/force_torque_demo \
  config/MZ2501_V1.2/controller.yaml \
  <robot_urdf>/urdf/v1.2/MQ03.urdf \
  validation_tests/force_preview/artifacts/body_cmd_effort
python3 tools/plot_force_torque.py \
  validation_tests/force_preview/artifacts/body_cmd_effort
```

自动检查包括：

- 零误差输出与独立装配的整机 RNEA 一致。
- 非零跟踪误差下，输出与在目标状态处独立计算的 `M(q_target)*a_cmd + C(q_target,v_target) + g(q_target)` 一致。
- 固定目标且未限幅时，改变实测反馈造成的力矩差等于 `M(q_target)*Δa`；PD 增益为零时，双臂实测 q/v 的变化不影响前馈力矩。
- RNEA核心支持腰部速度与加速度对双臂力矩的影响，并拒绝上下文维度错误；processor只传目标腰q/v、将腰a置0。
- 腰部前馈与使用同拍双臂 q/v/a 的整机 RNEA 一致。yaw 参考静止时，双臂目标加速度仍产生 yaw 前馈。
- kp/kd 按关节名生效，目标 q/v 保持，修正加速度和最终力矩受限。
- 缺帧、过期帧、旧序号、重名、q/v 被后处理改变、反馈过期及单臂非有限加速度的处理。
- 相邻控制帧的 q/v/a 积分关系、ROS 链路完整帧传递、四套 YAML 加载。
- 两组 800 帧共 11200 条双臂输出记录的反馈公式、位置范围和力矩/加速度限幅检查。

2026-10-20 完整 `mpc` 节点编译链接成功。7 组回归共 48 个 GTest 用例通过：
核心轨迹/MPC 9、配置 12、轨迹适配 10、力控适配 11、计算力矩核心 3、
VISERVO force 集成 2、模型 IK 集成 1。依赖构建方式与前一轮相同，
见 [已有完整构建记录](README.md#本次完整构建记录)。

窗口内位置、速度误差均采用相同的逐点权重，包括末端；不按时间步长缩放跟踪误差。0ms 是固定初态，其误差属于常数项。绝对加速度惩罚仍按区间时长积分，加速度变化惩罚只在实际控制变化处生效。

## 批量 `/mpc_trajectory` 接入（2026-10-23）

在 `controller.yaml` 的 ROS 参数根目录设置：

```yaml
batch_trajectory:
  enabled: true
  connect_time_theshold: 0.02  # 单位秒，严格大于；保留约定参数拼写
  max_points: 4096
```

该入口要求 `force_mode: true`，并复用 `viservo.force_control` 的关节组、
MPC 权重、限幅和预测/控制周期；其 `sample_time_mode` 必须是 `timestamp_buffered`。
现有单点 IK 入口保持不变，分别使用独立的 TrajectoryProcessor 实例。
WB 仍由既有状态机在 MOTION/MODEL 下仲裁，每个周期只发布一个 body_cmd。
配置的关节组采用批量加速度 MPC；其他关节/底盘继续原 WB 后端。
混合底盘/其他 WB 求解器的批次仍要求 20 ms 控制周期；纯批量关节链路使用配置周期。

输入类型为 `trajectory_msgs/msg/JointTrajectory`，每个点的位置维度必须与
joint_names 相同。NaN 位置表示本批次不控制该关节：无论名称是否受支持，
只要某一位置点为 NaN，就排除该关节的整列，不跨 NaN 插值、不补零。
未知关节也被过滤，其 NaN/Inf 不影响合法关节；受支持关节的 Inf 仍报错，日志含点序号和关节名。
过滤后没有可控目标时忽略消息，保留当前执行状态，不把它当成 stop。重复/空关节名、
原始位置数组维度错误仍拒绝整批，不因过滤而放宽。点时间至少相隔 1 us，单批次内重复/倒序时间直接拒绝，
跨批次重叠则正常处理。header.stamp 必须非零且使用同一上游时间基准。
新批次 header 早于上次接受批次时拒绝；相同 header 可以修订未来点。
本话题约定 time_from_start 填绝对点时间（秒/纳秒），不是标准消息字段的相对时长语义。
节点直接读取该值，不能再加 header.stamp；header 只作消息顺序校验。
点时间允许早于发布时间，但必须非零。首批第一点建立唯一的相对时间原点，
后续批次不重新归零。执行采用本机单调时钟，没有按 ROS 绝对时间预约启动。
单批次不读取上游 velocity/acceleration，切线由位置和时间计算。

首批至少2点，以点间差分构造三次曲线并将有限轨迹终点速度设为0。
接收后在控制周期内开始执行；未来轨迹不足完整窗口时，终点保持是已知的参考，
可以补足窗口，不使用单点流的接收超时清空策略。
一次发送长轨迹后不再发送消息，仍执行到末端并保持。

后续批次将覆盖已承诺执行区间之后的旧未来轨迹。冻结边界仅推进到已发布的
控制周期末端（phase + control_period），不扩大到所在三次曲线段的末端。
边界落在曲线内部时，只截短旧段的时间定义域，保留原起点和多项式系数；
边界之前所有 q/v 严格不变，边界处从旧曲线读取 q/v 作为新 Hermite 段的起点。
在新批次中选取第一个 `point_time - frozen_boundary > connect_time_theshold` 的点，
等于阈值的点同样跳过。左端q/v取旧曲线，右端q取新点，右端v取新点到下一新点
的割线速度（没有下一点时为0）。后续内部切线采用跨邻点差分，终点速度为0。
新连接段和新后缀共用端点速度，保证C1，不保证C2。
未达到阈值的点不会被插值经过，原时间和后续保留点不被平移。

整批先校验/构建，成功才提交；没有可选点、容量超限、非有限系数或任一关节组
缺少必要点时保留旧轨迹。批量后端按单关节选择目标，单臂内的 NaN 不阻塞其余关节。
新批次缺省/NaN 的关节不再生成本批目标；新加入的关节从反馈状态接入当前播放时钟，
不会从重叠点的过去时间重新播放。未受控关节不依赖其反馈来进行其他关节的 MPC 求解。
入口归一化与 MPC 输入使用同一过滤结果，原 header/time_from_start 均保留。
批量 ForceControlFrame 显式标记部分目标。双臂力控以未受控手臂关节的反馈 q/v 和零 a、未受控腰关节的反馈 q 和零 v/a 补齐内部状态。有效的普通位置指令也可驱动腰部前馈。无有效位置目标的腰轴使用反馈 q/v 和零 a 补齐模型输入，
动力学仍需要必要的有限反馈，不能把实际反馈故障当成“不控制”并绕过。
原 WB 单点 IK override 没有批量重叠时钟语义，在该后端启用时拒绝，更新应发送
到 `/mpc_trajectory`。明确 stop 保留原 WB 停止协议：批量关节从当前积分q/v按加速度限制制动，
其他自由度仍由原 WB stop 执行器处理；批量关节速度归零后才允许完成/退出。

曲线替换与执行采样互斥，提交期间冻结边界不会变化。MPC状态、上次加速度和播放
时间在正常批次更新时不重置。原始 body_state 直接供给两个处理器，反馈失效或
调度严重超时时清除批量执行会话，恢复需要新批次。力矩计算消费同一次求解的
ForceControlFrame；两个处理器共享递增的帧epoch，避免切换后被当作旧帧。

临时内部参考记录：batch_trajectory.reference_trace.path 默认空串，完全关闭。
诊断时指定独立 CSV 文件路径，max_rows 默认 20000、硬上限 100000；stride 默认 1，
可每 N 个控制周期记录一次。达到行数上限后自动关闭，切换会话不重置额度，不逐点刷 ROS 日志。
CSV 记录实际传入求解器的每个窗内点（局部/源时间、q/v）、已承诺边界、同次求解最终
输出 q/v/a 和状态（0 solved、1 braking），用于区分参考错误和求解偏差。没有完整参考窗的
纯制动周期不记录；该记录不代表反馈实测。文件使用缓冲写入，仅限临时诊断；确认后关闭并移除。

最短连接时间只限制拼接几何时间，不限制参考速度/加速度。大偏差、边界非零速度、
或新后缀自身的短间隔仍可能产生尖峰。MPC约束只保证受控输出，不能保证无跟踪
滞后或无机械抖动。

离线复现：使用独立 `validation_tests/force_preview` CMake 工程，打开
`FORCE_BUILD_ROS_TESTS=ON`。`force_batch_demo OUTPUT PARAMETERS THRESHOLD_SEC`
执行真实 BatchTrajectory + AccelerationMpc。PARAMETERS 文本依次为控制周期、
预测周期、预测时域、位置权重、速度权重、加速度权重、加速度变化权重、最大速度、
最大加速度、求解时间限制、最大迭代数、容差。CSV包含各次旧/新曲线快照、新离散点、
滚动command和拼接诊断。ROS适配器与该离线核心轨迹还做了逐周期输出一致性测试。
