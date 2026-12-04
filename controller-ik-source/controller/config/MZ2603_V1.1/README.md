# MZ2603_V1.1 配置

## 当前共享轨迹执行周期

`force_mode` 和 `batch_trajectory.enabled` 同时启用时，
`trajectory_mpc.common.timing.control_period_sec` 默认为 5 ms（200 Hz 目标周期），
`shared_trajectory.parallelism` 默认为 4（含发布线程）。IK 名义输入和预测采样为 20 ms，
IK 和 Batch 的预测时域均为 60 ms。IK 播放延迟为 80 ms，Batch 为 -40 ms。
并行构建要求 OSQP 关闭进程级中断处理并启用 profiling。启动参数和验收见
[共享关节轨迹的并行执行](../../logit_and_constructionmd/加速度MPC预测网格与终点目标输出.md#共享关节轨迹的并行执行)。

## 历史调参记录

2026-11-25 同步 TEST-041 板端 YAML。TELEOP 播放延迟为 85 ms，预测时域为 80 ms，
目标超时为 150 ms。三个腰部组使用 `acceleration_limited`，组延迟为 -1
（继承 TELEOP/MODEL profile）。Waist1/2 的轨迹速度和加速度上限均为
4.0 rad/s、30.0 rad/s²。MODEL 播放延迟为 -40 ms，预测时域为 60 ms，目标超时为 90 ms。
下文历史调参记录以当前 `controller.yaml` 为准。

日常调整 IK → 三次插值 → 加速度 MPC → 力矩输出，请编辑 **controller.yaml**。
launch 和直接运行二进制均只加载这一份 YAML；不再加载或提供 force_tracking.yaml。
2026-10-22 已将原 force_tracking.yaml 的参数覆盖合并到 controller.yaml，合并前后有效参数一致。
IK/MPC 参数位于 `viservo.force_control`，力矩前馈和反馈参数位于 `forcectrl_processor`。
参数在启动时读取，修改后重启生效；显式 launch 参数仍可覆盖对应参数。
双臂和腰部前馈使用同拍 17 轴目标 `q/v/a` 进行一次逆动力学计算。
input/prediction/control=20ms、TELEOP horizon=40ms、MODEL horizon=60ms（playback_delay=-40ms）、margin=0ms、target_timeout=90ms；运行中支持动态缩窗。

本型号的双臂惯性参数对应本次 `robot_urdf/urdf/MZ2603_V1.1/robot_description.urdf`，
源文件 SHA-256 为 `d089cc71c696c81eb3762c0d5b86a94389da7a4090e6ba984d0f8a6cff187e65`。
辨识值来自 `eaa463e`；本次模型已将左夹爪固定安装 Z 从 -0.0336151 m 统一为 -0.034 m，
因此重新导出左第七轴的合并惯量，其余 13 组保持原值。
`forcectrl_processor.dynamics_calibration.enabled=true`，14 组参数由 Pinocchio 解析该 URDF 后导出，
以关节坐标系的质量、一阶质量矩和关节原点惯性矩覆盖原 MZ2603_V1.0 参数；
J1～J6 为对应臂节，J7 包含同侧 fixed 夹爪的坐标变换与惯性合并。
每侧含夹爪总质量约 9.74564659433138 kg。
运行时仍从顶层 `urdf_path` 加载运动学结构；部署时应将上述同版模型放到 `/robot/config/robot_description.urdf`，
才能同时保持关节变换、腰部姿态上下文和双臂惯性的一致。修改配置并安装后需重启 controller 生效。
2026-11-10 已核对全部 14 组导出向量，并在 503 组随机姿态、速度和加速度下对比
直接 URDF 模型与应用配置后的 RNEA，最大力矩差为 3.55e-15 N·m。
此验证为离线模型校验，不包含板端运行或硬件测试。

| 调参配置路径 | 当前值 / 含义 |
|---|---|
| `viservo.force_control.timing.input_period_sec` | 0.02 s，IK 名义周期；不改变上游实际发布频率 |
| `viservo.force_control.timing.prediction_period_sec` | 0.02 s，独立的 MPC 参考采样间隔 |
| `viservo.force_control.timing.prediction_horizon_sec` | 0.04 s，独立的 MPC 前瞻时域 |
| `viservo.force_control.timing.control_period_sec` | 0.02 s，MPC/输出周期，覆盖 force 模式的 publish_rate |
| `viservo.force_control.timing.missing_sample_policy` | 当前 `brake`：前瞻不足时受限停车并重新积累真实节点 |
| `viservo.force_control.timing.sample_time_mode` | `timestamp_buffered`：真实 IK 时间戳三次插值 |
| `viservo.force_control.timing.preview_buffer_margin_sec` | 0.0 s，启动无额外前瞻余量；仍需至少四个真实节点，且覆盖 40 ms |
| `viservo.force_control.target_timeout_sec` | 0.09 s，从最后有效真实 IK 接收计时；前瞻不足可提前制动 |
| `viservo.force_control.acceleration_mpc` | 代价权重、迭代次数、精度、单关节 QP 时间预算 |
| `viservo.force_control.joints.<关节>` | 双臂速度 6 rad/s、规划加速度 60 rad/s² |
| `forcectrl_processor.enabled` | true，设为 false 时跳过处理器，整条 `/body_cmd.effort` 置零 |
| `forcectrl_processor.dynamics_mode` | `target_feedforward`，每个耦合关节都要提供有限的目标 q/v/a |
| `forcectrl_processor.waist_feedforward.enabled` | 本机型配置为 true，发布同一次 RNEA 算出的腰部三轴力矩 |
| `forcectrl_processor.waist_feedforward.spring_total_force_n` | 两根氮气弹簧合计轴向推力，配置为 1011.9 N。按目标 pitch、roll 计算补偿，设为 0.0 时腰部力矩只取 RNEA |

完整参考到达后，力控模块可以独立计算前馈。任一轴缺少目标加速度或参考无效时，
力控模块直接拒绝该帧，发布层跳过这帧运动指令。静止参考须显式提交 `a=0`。
IK、MPC 初始化及 `/body_cmd` 发布保护继续使用 `/body_state`。

当前完整窗口使用 0/20/40 ms 三个状态点、两个预测区间，等权跟踪；每 20 ms 求解/发布，
输出 20 ms 的最优 q/v 和首个控制区间的加速度。`max_horizon_steps=128` 是区间容量上限。

在 `controller.yaml` 的 `viservo.force_control.timing` 下修改：

```yaml
input_period_sec: 0.02
prediction_period_sec: 0.02
prediction_horizon_sec: 0.04
control_period_sec: 0.02
preview_buffer_margin_sec: 0.0
```

- 显式设置时，输入周期、预测步长、预测时域互相独立。输入名义周期不对真实时间戳重采样，
  也不会把上游 IK 自动降到 50 Hz；实际频率需要在 IK 发布端配置。
- 修改后重启新版本节点生效；旧二进制不识别新增键，不能只给旧程序替换 YAML。
- 要保留 30 ms 前瞻，只改 `prediction_horizon_sec: 0.03`，输出仍为 q20/v20。
- 输入/控制/预测周期必须在 [1 us,10 s]，预测时域在 [1 us,30 s] 且不小于控制周期。
  预测网格还会插入控制边界和精确终点，非整数周期比时可能多于 ceil(horizon/prediction_period) 个区间。
  实际区间数不得超过 `max_horizon_steps`；horizon + margin 必须小于对应组 target_timeout。
- 例如 prediction=15ms、control=20ms、horizon=65ms 的网格是
  [0,15,20,30,40,45,60,65]ms；同一控制块内加速度相等。
- 为兼容旧文件，`dt1_sec`/`dt2_sec` 仍作为输入/控制周期的旧名；两种名字同时存在时，
  `input_period_sec`/`control_period_sec` 优先。新配置只保留新名，避免改到不生效的旧键。
  未设置预测参数时，默认预测步长=input_period、时域=3*input_period，保留旧行为。
- 独立预测参数只用于 `timestamp_buffered`；旧 fixed-slot 模式不支持偏离上述默认值，配置不符拒绝启动。
  不足四个真实节点时插值器仍未就绪，即使配置的时间跨度已满足也不会开始播放。

`sample_time_mode: timestamp_buffered` 与 `missing_sample_policy: brake` 的时间语义：

- IK 的非零 `header.stamp` 只用于相邻真实节点的时间差。以每组首个有效时间戳为原点，
  不拿上游绝对时间与本机 ROS/单调时钟比较，不要求节点落在 10 ms 网格上。
- 至少四个真实节点，且覆盖 `prediction_horizon_sec + preview_buffer_margin_sec` 后开始播放。
  当前要求至少 40 ms 覆盖且至少四个节点；理想 50 Hz 下四个节点仍需跨越 60 ms，消息离散和 20 ms 调度可能使实际启动等待更长。
- 三次 Hermite 曲线按每段真实时长构造，经过所有真实位置；节点速度用跨相邻点的
  时间差分，段间 q/v 连续。末端用真实相邻点的单边差分，不人为复制点/归零速度。
- MPC 每拍仅采样 `t_exec+[0,20,40] ms`，预测网格与 IK 节点位置无关。
  执行时间每拍前进 20 ms；已经承诺执行的整个 20 ms 区间涉及的曲线段被冻结。
  新节点只重建未冻结未来段；历史段被回收，每关节最多 132 个真实节点。
- 运行中真实覆盖不足40ms但仍覆盖一个20ms控制周期时，临时缩为20ms窗口；
  保留真实缓存、phase、规划q/v及上一拍加速度，收到新点后自动恢复完整窗口。
  缩短时域向下取整到控制周期边界，使用原预测网格前缀，不外推、不补点。
- 下一拍不足一个完整控制周期时关闭该参考段序列并受限制动，再等待至少四个真实节点且覆盖40ms；有效目标超时90ms也会重建参考。
  恰好执行到缓存末端不会提前清空，允许两拍之间新输入接续。超时/无效反馈/求解失败回退保持不变。
- 零时间戳、重复、轻微乱序和小于 1 us 的间隔不接收，也不刷新超时。
  接收中断或相邻源时间戳跳变超过 target_timeout 时重新积累前瞻。
  反馈失效、退出控制态及严重控制超时仍保留原有恢复逻辑。

`stamp_tolerance_sec` 只用于旧 `header_stamp` 固定周期校验；
`sample_wait_tolerance_sec` 只用于旧 `arrival_index + repeat_last`。
旧模式保留用于其他机型和离线对照，不影响本模式。前瞻余量越大，抗到达抖动能力越强，
但输入等待也越长；它不是预测未知未来的算法。

启动时仅加载对应型号的 controller.yaml：

```bash
ros2 launch mpc_controller mpc_real.launch.py robot_version:=MZ2603_V1.1
```

launch 读取安装目录，修改源码配置后需重新安装配置。旧的 `force_tracking_config` 参数已移除；
升级安装目录即使遗留 force_tracking.yaml，也不会被自动加载。

直接启动时只传一份参数文件（路径按实际安装位置填写）：

```bash
ros2 run mpc_controller mpc --ros-args \
  --params-file /path/to/MZ2603_V1.1/controller.yaml
```

板端包装脚本同样只使用 `--params-file .../controller.yaml`，移除原先
`--extra-args "--params-file .../force_tracking.yaml"`。已有进程需要重启才会采用新的加载方式。

## 基于物理关节限位的停车约束

逐关节开关：`viservo.force_control.joints.<关节名>.stopping_distance_enabled`。
仓库配置中双臂及腰部共 17 个开关当前为 false，夹爪 passthrough 不应用此约束。
开关与增益均在启动时加载；改变边界来源需要部署新二进制，而不是仅修改 YAML。

启用时，从顶层 `urdf_path` 指定的 URDF 读取该关节的 lower/upper，
与动力学使用同一模型。仅接受具有有限上下限的 revolute/prismatic 关节。
缺失模型、缺失关节、无界关节、非法或空区间均拒绝启动，绝不回退到 IK 极值。

可选的逐关节 `stopping_position_margin` 默认为 0，单位同关节位置（转动关节为 rad），
必须非负，且小于物理行程的一半。实际边界固定为：

- lower = URDF.lower + stopping_position_margin
- upper = URDF.upper - stopping_position_margin

余量越大，保护范围越保守；减小余量可放宽至 URDF 限位，但不允许负余量扩展物理行程。
例如 `Rarm4_Joint: {max_velocity: 9.0, max_acceleration: 90.0, stopping_distance_enabled: true, stopping_position_margin: 0.01}`。
输入 IK、暂停、反向、轨迹重建和超时均不会改变此边界。IK 仍只作为跟踪目标。

仅收紧本拍加速度，使下一拍命令状态满足：

- q_next - D(max(-v_next, 0)) >= lower
- q_next + D(max( v_next, 0)) <= upper

D 根据最大允许加速度和完整 dt2 控制周期计算离散制动距离，最后一拍用 a=-v/dt2 停车。
用单调二分计算首拍加速度可行区间，保留原 QP 的速度/加速度约束和积分关系。
后续预测点未逐点添加位置硬约束，下一拍重新检查将执行的控制量。
求解失败或输入超时仍执行整组制动，并使用同一物理边界。
初始状态已经不具备刹停条件时会报告不可行，并尽力按物理加速度限幅制动，不能保证恢复前不越界。

该约束保护的是规划 command 的可停车性，不保证实际电机零超调，也不再约束 command
必须停在在线 IK 的极值处。跟踪目标的超调由 MPC 代价、参考轨迹与下游控制另行处理。


### MODEL / TELEOP 共用绝对时间轨迹

`force_mode: true` 且 `batch_trajectory.enabled: true` 时，两种输入使用 controller 层唯一的共享关节执行器：

- TELEOP / TELEOP_MANUAL：`/ik_joint_trajectory_cmd` 的唯一点使用 `header.stamp` 作为绝对时间。
- MODEL / MOTION：`/mpc_trajectory` 各点的 `time_from_start` 按绝对时间解释，绝不叠加 header。
- SERVO_ALIGN / TRACK_EXEC 的 auto IK 仍可使用同一执行器；MODEL 的另一个 `/model/ik_joint_trajectory_cmd` 入口关闭，避免抢占。

消息时间不归零、不按来源平移。每次有效控制 tick 使用 `ROS now - playback_delay_sec`。
按轨迹类型选参：IK 单点流（包括模型 EEF）使用 TELEOP，批量 `/mpc_trajectory` 使用 MODEL。
切换继承已发布 q/v/a；延迟变化时重新建立未执行参考的接续锚点。

Waist1/2/3 与双臂均使用 `acceleration_limited`，继承各模式的播放延迟。
TELEOP 为 80 ms，MODEL 为 -40 ms。预测采样间隔为 20 ms，控制周期为 5 ms，预测时域为 60 ms。

```yaml
trajectory_mpc:
  teleop:
    playback_delay_sec: 0.08
    connect_time_theshold: 0.02
  model:
    playback_delay_sec: -0.04
    connect_time_theshold: 0.02
```

profile 延迟允许有限值 `[-30,30]` 秒，不再强制与 horizon、margin、control 或 connect 比较。
MODEL 从 `ROS now + 40 ms` 起算参考时间，上游必须提供可连接的未来点。
缺省延迟仍取 `max(horizon + margin, control + connect + input) + input`。
负延迟不外推未知未来；批次末端保留原有零速参考与最后指令保持语义。

拼接仅保留已经发布的控制区间对应的参考前缀。在旧冻结边界读取 q/v，寻找时间严格晚于 `frozen + connect_time_theshold` 的新点，用三次 Hermite 连接，后续采用新来源。过近的点不平移到未来。IK 至少积累两个点以估计切线；流式末点使用割线速度，不人为添加零速停车点，也不向未知未来外推。

切换期间原参考可短暂续用，超过现有各关节 `target_timeout_sec` 而仍未接入新来源则有界制动。切换会清除未提交的旧输入；FSM 消息带有效 header.stamp 时，还拒绝发布时间早于该状态事件的目标。FSM 时间戳为空时仅靠来源门控、同源消息排序和冻结边界过滤，无法识别仍含未来点的跨会话 DDS 迟到包；上游应填写 FSM 时间戳。返回 MODEL 必须提供新批次。有效流式尾部不足预测时域时缩短窗口，不足一个控制周期时制动，q/v/a 从上一拍继续。有限批次末点仍有零速保持语义。

NaN/缺失关节不输出新的控制目标，其他合法关节继续求解；未知列忽略、合法列 Inf 拒绝。退出控制从下一控制周期生效，已经发布的当前周期不撤销。力控仍通过反馈补齐未控制的动力学上下文，不能将 NaN 当成零位置。

`batch_trajectory.reference_trace` 继续支持关闭默认值和行数上限，开启后记录共享绝对时间参考、冻结终点、来源和 MPC command。三次连接保证 q/v 连续，不保证加速度连续；现有加速度变化惩罚继续跨切换生效。

启动进入有效控制状态、尚未接入首个目标时，各关节在首次有效反馈到来后锁定当前位置，输出 `q_hold / v=0 / a=0`，由原力控链路正常计算前馈力矩；不会逐帧跟随反馈漂移。首个流式点仍在等待后续点时保持该姿态，连接完成后沿共享时间轴接管。反馈无效或控制状态关闭时不生成保持指令。已收到的 NaN/缺失关节声明优先，不能被启动保持或 FSM 切换自动重新选中。

反馈校验按用途区分：本条消息请求控制的双臂/腰部关节必须有新鲜、有限的 q/v 反馈，否则提示具体关节并拒收整条目标；即使求解器已初始化也重新校验。passthrough 夹爪没有位置反馈时仅跳过该夹爪，不阻断双臂/腰部；位置有效时不要求夹爪速度反馈。上游 NaN/缺失表示不控制的关节不参与这项前置校验。夹爪未知位置不以零值代替。
