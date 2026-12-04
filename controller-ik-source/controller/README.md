
# MPC 控制工作区说明

force VISERVO 的三次插值、加速度 MPC、时钟约定及对比图见
[实现与测试说明](validation_tests/force_preview/README.md)。
逐关节 kp/kd、计算力矩 `/body_cmd.effort` 与离线结果见
[力控实现说明](validation_tests/force_preview/FORCE_CONTROL.md)。
计算力矩路径使用已传入同一 `ForceControlFrame` 的腰目标位置/速度作为模型上下文，腰加速度仍为零；不另行订阅或缓存腰目标。部分目标帧未控制的腰关节继续使用实测位置和零速度/加速度，非 tracking 路径及观测器仍使用实测状态。
MZ2603_V1.0 日常调参集中在
[controller.yaml](config/MZ2603_V1.0/controller.yaml)，
[加载方式与参数说明](config/MZ2603_V1.0/README.md)。
输入名义周期、预测采样间隔、预测时域、控制周期和缓冲余量可分别设置；
当前默认 20/20/40/20/20 ms，仅加载 controller.yaml。修改配置后需用支持这些参数的新版本节点重启生效。

SharedTrajectory 单轴刹车会自动记录 `[shared_brake]`，包含原因、OSQP 状态、
耗时与刹车前后 q/v/a；持续故障按轴合并计数，首次和原因变化立即记录。
字段与录包对齐方法见[单轴刹车诊断日志](logit_and_constructionmd/单轴刹车诊断日志.md)。

## 依赖

- 本工程依赖osqp，请确保系统库中已存在

## 工程的编译步骤

- 该工程依赖 https://code.morphic.cn/alg/algorithms/ddr_nav.git，请先 clone nav 工程
- 该工程依赖 https://code.morphic.cn/alg/algorithms/mpc_base.git，请先 clone mpc_base 工程
- 克隆本工程 
- 两个工程放在同一个 src 后统一 `colcon build --symlink-install`

## 导航模式启动顺序

在真机模式下，当 `ddr_nav` 已启动：

`ros2 launch ddr_real_robot ddr_planner_real.launch.py`

之后需要继续在本工作区启动 MPC：

`ros2 launch mpc_controller mpc_real.launch.py`

以上两步联合启动，等价于原先在 `ddr_planner_real.launch.py` 中一并启动 MPC 的行为。

## 整机联调模式

仅需要启动`ros2 launch mpc_controller mpc_real.launch.py`

MZ2501 V0.5、V1.0、V1.2 的 `whole_body_mpc.joint_limits.Head2_Joint`
速度上限为 2.0 rad/s，加速度上限为 5.0 rad/s²，以支持头部 yaw 补偿跟踪；
位置限位继续使用各型号原有配置。

`whole_body_mpc.trajectory_position_clamp.use_comm_proxy_limits` 仅控制
`/mpc_trajectory` 接收回调的 position clamp。C++ 默认关闭，各型号 YAML 开启。
`MZ2501_V0.5` 对 URDF 中有界的腰部和双臂关节使用零 delta；
该版 URDF 未提供有界头部和夹爪关节，因此这些未配置关节沿用 MPC 位置限位。
开启后从顶层 `urdf_path` 读取有界 revolute/prismatic 关节，并用
`trajectory_position_clamp.delta` 重建 comm_proxy 范围：
`lower=URDF.lower+delta.lower`、`upper=URDF.upper-delta.upper`。
重建范围再与 `whole_body_mpc.joint_limits` 取交集，保证回调限位不会比 MPC 原有限位更宽。
`delta` 可为负数；仅对配置了上下两项的关节生效，未配置关节沿用 MPC 位置限位。
配置了 delta 的关节若在 URDF 中缺失、无界、计算后区间非法或与 MPC 限位无交集，
controller 拒绝启动。
兼容设备上的旧 URDF 头部命名：找不到 `Head1_Joint`/`Head2_Joint` 时，分别回退读取
`Head01_Joint`/`Head02_Joint`，并输出 warning；controller 和 Comm Proxy 关节名保持不变。
该开关不修改 MPC 求解约束、输出侧预测限位或其他控制链路。

## VLA EEF 输入

`viservo.model_ik_topic` 默认 `/model/ik_joint_trajectory_cmd`（单点 JointTrajectory），
只在 MODEL 状态接收 auto IK 节点为 VLA 解出的关节目标，复用 VISERVO 配置的 PD/力控后端、限位和夹爪映射。
不需要在 controller YAML 重复配置模型的 `control_space`。原 joint/WB 和 auto 入口保持。
一个 MODEL 周期只能选择 joint 或 IK：首条有效指令锁定来源，退出 MODEL 后重新选择。
停止发消息仍保持最后目标；取消任务应同步退出 MODEL。
模型侧以 NaN 表达无腰部目标；controller 不额外强制腰部 NaN，仍沿用原有运控补齐及后处理。
MODEL 进入/退出清理旧控制 inbox/plan，发布使用 epoch 门控。

`colcon test --packages-select mpc_controller` 覆盖来源门控和伺服单元测试。
`validation_tests/manual/model_ik_routing_ros_test.py` 发布合成控制指令，**仅可在隔离 ROS 图内运行**，
例如 `docker run --network none` 容器内启动 controller 后运行；禁止在真机在线 ROS 域执行。

## MODEL 底盘速度输入

`model_chassis.cmd_vel_topic` 默认 `/model/cmd_vel`，消息为 `geometry_msgs/Twist`，
仅在 `FsmState.STATE_MODEL` 接收。`linear.x/linear.y/angular.z` 按 base_link 的 m/s、m/s、rad/s
解释；其余分量不使用。该入口独立于 `viservo.model_cmd_vel_topic`（SERVO_ALIGN），
不认领或切换上肢 joint/IK 来源，可与 `/mpc_trajectory` 或 `/model/ik_joint_trajectory_cmd` 同时使用。

本轮 MODEL 接纳首条有效速度后，发布线程使用现有 chassis 速度限幅、方向补偿及 4WIS
逆解覆盖八个底盘电机；接管期间不执行 WB 目标点停车死区或 MODEL X 舵角覆盖。
`model_chassis.cmd_vel_linear_deadband` 和 `model_chassis.cmd_vel_angular_deadband`
默认分别为 `0.01` m/s（vx/vy 各自判断）和 `0.05` rad/s（wz）；
四个机型 YAML 均在 `/**.ros__parameters.model_chassis` 下配置，与 C++ 默认值一致。
与 VISERVO 复用同一死区函数：vx/vy 各自满足 `abs(v) < 线速度阈值` 时置 0，
wz 满足 `abs(wz) < 角速度阈值` 时置 0，恰好等于阈值保留；0 关闭，负值按 0 处理。
死区作用于限幅后、电机逆解前，发布的 Twist 与八个底盘电机使用同一结果。
`model_chassis.cmd_timeout_sec` 默认 0.2 s，按接收端 steady clock 计算。
静默达到超时、显式零速、非法 NaN/Inf 或 controller_stop_request 使已接管底盘输出零速；
超时不恢复旧轨迹速度，新有效速度可恢复运行。退出/重新进入 MODEL 清空旧速度，
重复 MODEL 心跳保留当前会话。新会话舵角历史从当前反馈初始化。
Twist 没有时间戳，超时只表示接收静默，不能识别发送端延迟或保证与上肢 topic 原子执行。

参数为启动只读参数，修改 YAML 后需重启 controller；运行前应确认上游速度坐标约定。
没有收到本入口速度的 MODEL 会话沿用原控制行为。
验证入口：`test_model_chassis_command`、`test_controller_inbox`、`test_mpc_runtime_contract`，以及
`validation_tests/manual/model_chassis_cmd_vel_ros_test.py`（只允许隔离 ROS 图）。
该 ROS 回归在运行期间保留输出订阅，并在退出时显式释放订阅及节点。
详细数据流见 [MODEL 底盘速度接入](logit_and_constructionmd/MODEL底盘速度接入.md)。

### 加速度 MPC 的预测网格与输出时刻

预测评价与发布周期解耦：包含所有 IK 时间节点和控制更新边界。
`dt1=10ms, dt2=20ms` 时使用 `[0,10,20,30]ms`，约束首两个子区间加速度相等，每20ms发布预测的 `q20/v20`，前馈使用该20ms共享加速度。
所有预测点的位置/速度误差等权，末端不再因末段较短而降权；0ms初态误差为常数。
这改变了旧版发布区间起点q/v的语义；目标不等于当前实测状态。速度/加速度限值、权重、超时和原有物理关节停车保护保持配置值。
详见 [预测网格与终点目标输出](logit_and_constructionmd/加速度MPC预测网格与终点目标输出.md)。

### 2026-10-31 MODEL 下的 joint 与 EEF 两条链路

启用 force_mode 与 batch_trajectory.enabled 时，MODEL 同时提供 joint 的 `/mpc_trajectory`（Batch）和 EEF 的 `/model/ik_joint_trajectory_cmd`（独立 ModelIk 流式来源）两个入口。每次进入 MODEL 后，首条成功接纳的有效输入确定本次来源；重复 FSM 消息保留来源与曲线，退出 MODEL 释放来源并清除未执行目标。切换 joint/EEF 来源需退出并重新进入 MODEL，不新增控制空间选择参数。

### TELEOP / MODEL 轨迹 MPC 参数

四个机型的轨迹参数放在 `trajectory_mpc.common`、`trajectory_mpc.teleop`、`trajectory_mpc.model`。`common` 保存分组、关节约束、执行周期、求解器预算、缓冲容量和诊断设置；两种模式各保留输入周期、预测周期/时域、预览余量、目标超时、播放延迟、接续阈值及四个 MPC 权重，共 11 个调参项。按叶子参数读取，优先级为“模式显式值 > common 显式值 > 代码默认值”；数组整体覆盖，因此模式也可以单独覆盖某组延迟或某关节限值，无需复制完整配置。`batch_trajectory.enabled` 仍是共享轨迹后端的总开关。

- 按上游轨迹类型选参，不按 FSM 的 MODEL/TELEOP 状态选参：所有 IK 单点流使用 TELEOP 参数，包括 `/ik_joint_trajectory_cmd`（2/98）、`/auto/ik_joint_trajectory_cmd`（6/7）与模型 EEF 的 `/model/ik_joint_trajectory_cmd`（5）。
- `/mpc_trajectory` 批量轨迹窗口（3/5）使用 MODEL 参数。各入口的 FSM 准入、来源互斥及流式/批式时间解析规则保持不变。
- 新来源的首个有效目标与参数切换一并提交，坏消息不切换参数；IDLE 保留最近的参数配置及现有位置保持行为。执行状态与 `/body_cmd` 发布出口仍然只有一份。
- 切换继承最后发送的 q/v/a。播放延迟或曲线类型变化时重新建立接续锚点；新速度上限较低时先连续制动，再恢复正常求解。新物理停止边界无法容纳当前状态时拒绝该目标并给出诊断。
- profile 级 `playback_delay_sec` 支持有限值 `[-30, 30]` 秒，正值延后、零值不偏移、负值预瞄；不再强制延迟覆盖预测时域/余量或大于控制周期加连接阈值。连接仍按实际轨迹点严格检查 `point_time > frozen + connect_time_theshold`。两套受控关节集合须一致。
- 控制周期可以分别配置；MODEL 同包还包含旧 WB/底盘执行关节时仍须为 20 ms。50 ms 反馈有效性、反馈分组、力矩前馈与夹爪电机指令设置不随这次参数拆分改变。

酒店配置 MZ2501_V1.0/V1.2 的 TELEOP 使用 60 ms 时域、95 ms 播放延迟、20 ms 接续阈值；MODEL 使用 60 ms 时域、-40 ms 播放延迟、19 ms 接续阈值。两种模式的共享关节轨迹默认使用 20 ms 控制周期（50 Hz）和单路求解。物流配置 MZ2603_V1.0/V1.1 的共享关节轨迹默认使用 5 ms 控制周期（200 Hz）和 4 路并行。四个机型的 MODEL 时域均为 60 ms、延迟均为 -40 ms，其他调参值保留；MZ2501_V0.5 仍默认不启用 force 后端。

使用支持并行的配套 OSQP 时，酒店的纯共享关节轨迹可通过 YAML 切到 200 Hz。将 `trajectory_mpc.common.timing.control_period_sec` 设为 `0.005`、`shared_trajectory.parallelism` 设为 `4`，同时将 Comm Proxy 的 `state_rate_hz` 设为 `200.0`。修改后重启对应节点生效。

不含 `common` 的完整 TELEOP/MODEL 配置仍受支持；完全没有 `trajectory_mpc` 的旧 YAML 仍按原单套参数运行。两种模式仍需配置，控制周期可由 `common` 提供；`trajectory_mpc` 与旧的 `viservo.force_control` / `batch_trajectory` 调参块不能混用。启动日志会列出两套时间参数及当前激活的配置名称，校验错误带具体模式前缀。

model IK 接收单点，保留 header.stamp 的绝对时间语义，使用 TELEOP 参数中的播放延迟与加速度限制，沿用共享轨迹的夹爪和缺省关节保持。先复用现有关节限位 clamp，再提交共享轨迹；NaN/未知关节经校验过滤，不补零。无效或早于本次状态切换的输入不认领来源；IK 已认领时，joint 输入不能改写共享曲线。

### FSM 软急停与硬急停

两种急停由 `/fsm_state.state_code` 统一控制，优先于 TELEOP、MODEL、导航及夹爪/底盘独立输入，不新增 YAML 参数。

| FSM | 输入与窗口 | `/body_cmd` | 底盘速度话题 |
| --- | --- | --- | --- |
| 96（软急停） | 清空未执行目标，拒绝所有新运动目标 | 复用窗口耗尽的保持语义：最后实际发布的位置，参考速度/加速度为零，双臂每周期重新计算前馈力矩 | `/cmd_vel`、`/cmd_vel_stamped` 持续为零；舵角保持，轮速为零 |
| 97（硬急停） | 清空未执行目标，拒绝所有新运动目标 | 按固定关节顺序持续发布完整的 29 关节 NaN 帧，position/velocity/effort 全为 NaN；不经过补齐、夹爪映射或力控 | 两个速度话题持续为零 |

96 没有历史指令时从有效反馈锁定位置；保留现有 50 ms 反馈有效期与分组依赖，反馈失效后清除对应保持位置，恢复时从新反馈重新锁定。重复 96/97 心跳不会刷新保持位置或重建执行窗口。夹爪保持电机侧的已映射位置，避免重复映射；MIT 速度为零，PVT 的速度/effort 仍按其协议作为配置限制值发送。

退出急停后清理旧执行状态，等待新目标；不继续急停前的轨迹。97 切回 96 或正常状态时，旧目标不可用，保持从有效反馈重新建立。急停切换与实际发布串行化，输入提交和发布均校验会话序号，防止切换前的在途输入或旧求解结果恢复运动。该逻辑也适用于未启用共享 MPC 的配置。

此处 97 定义的是 controller 的 NaN 输出协议；电机侧动作由下游执行协议决定。原 `/emergency_stop` Bool 回调和 `/controller_stop_request` 轨迹制动入口不作为 96/97 的状态来源。

此修改基于 207 对应版本 a56ee519。编译、隔离验证与部署状态单独记录。

### 负延迟预瞄

参考时间 `t = ROS now - playback_delay_sec`。MODEL 配置 `-0.04`、20 ms 预测间隔、
60 ms 时域时，正常周期的参考网格为 `[ROS now+40, +60, +80, +100] ms`；首点对应固定初态，
真正参与优化的未来目标为 `+60/+80/+100 ms`。发布周期和力控帧有效时间仍按真实时钟计算。
显式配置的播放延迟与预测时域独立，无需随时域同步修改；时域加预览余量仍须小于目标超时。

上游需发送带绝对时间的未来轨迹。负延迟不生成未知未来数据：无可连接点的批次仍报
`no_connectable_future`；无有效目标时保持已有位置。有限批次末端继续使用零速终点参考，
执行游标到达末端后保持最后发布位置；流式输入只使用真实覆盖并按原规则缩窗/保持。
`preview_buffer_margin_sec` 不再限制共享执行器的延迟值；旧非共享执行器的启动缓冲逻辑不变。

组级 `groups.*.playback_delay_sec` 保留 `-1`/省略表示继承、显式 `0..30` 秒覆盖的约定，
因此继承组可获得负延迟。酒店 V1.0/V1.2 的 Waist1 显式 65 ms、Waist2/3 显式 0 ms 保持不变；
双臂继承 MODEL 的 -40 ms；四个机型的 MODEL 通过 `model.groups.left_gripper.playback_delay_sec`
和 `model.groups.right_gripper.playback_delay_sec` 分别将双手夹爪延迟设为 0。配置键沿用
`playback_delay_sec`（秒），passthrough 组同样支持独立覆盖。TELEOP（包括模型 EEF 单点入口）
的夹爪仍继承原有正延迟，以保留单点流接续所需的缓冲。
夹爪延迟 0 表示参考时间不再加 40 ms；输出仍取下一控制周期的参考位置，
20 ms 控制周期下为 `ROS now + 20 ms`，并不表示硬件响应时延为零。
详见 [负延迟时序与回归](logit_and_constructionmd/加速度MPC预测网格与终点目标输出.md#共享执行器的负延迟预瞄)。

## 2026-11-14 腰部限位同步

MZ2603 V1.0/V1.1 的 Waist1 joint_limits 为 [-0.5, 0.5] rad；配套 URDF 同范围，trajectory_position_clamp 两侧 delta 和 stopping_position_margin 均为 0。两款腰部轨迹参数统一：yaw 2 rad/s、16 rad/s²，pitch 1.6 rad/s、8 rad/s²，roll 4 rad/s、40 rad/s²；yaw/pitch 启用停止距离限制，roll 保持关闭。必须与配套 URDF 一起部署。
