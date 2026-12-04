# 加速度 MPC 预测网格与终点目标输出

2026-10-21：将预测评价周期与执行周期分开。适用于 force VISERVO 的 `AccelerationMpc`，不改变整身链路求解器。

## 时序约定

MZ2603_V1.0 的 `viservo.force_control.timing` 将五个参数分开配置：

| 参数 | 当前值 | 用途 |
| --- | --- | --- |
| input_period_sec | 0.02 | IK 名义周期；真实节点使用 header.stamp 的相对差值 |
| prediction_period_sec | 0.02 | 连续曲线的 MPC 参考采样间隔 |
| prediction_horizon_sec | 0.04 | 独立的预测时域 |
| control_period_sec | 0.02 | 求解/发布周期、加速度保持区间 |
| preview_buffer_margin_sec | 0.02 | 启动前瞻余量 |

当前 MZ2603 完整网格为 [0,20,40]ms：三个状态、两个区间，
发布 q20/v20 和首个控制块的加速度。配置为10ms预测采样时仍支持控制块保持等式。
每20ms求解一次、发布一次，下一轮从这个规划终点递推；并非等待20ms才发布。

输入名义周期不控制 IK 发布器，改变上游实际频率需要单独配置发布端。
窗口内的参考点由真实时间戳三次曲线插值得到，预测网格无需与真实 IK 节点重合。
至少四个有效节点、且覆盖 horizon+margin 后启动；默认需要80ms覆盖，50Hz等间隔时至少五个节点。
运行中允许动态缩窗：全组共同覆盖不足horizon但至少覆盖dt2时，取floor(available/dt2)*dt2，
使用完整预测网格的前缀；例如60ms→40ms→20ms。保留phase、规划q/v、previous_acceleration和真实缓存，
每拍phase仍前进dt2；新点到来后自动扩回完整窗口，无需再次满足启动余量。
下一拍检查时覆盖不足dt2才受限制动并重新缓冲；恰好到达终点不提前清空。
启动、时间戳跳变、反馈失效、target_timeout和求解失败的恢复逻辑不变。
实现见`src/force_control/trajectory_processor.cpp:386`。缩窗不会按比例放大跟踪权重，
也不会放松速度/加速度或已启用的停车约束；可变QP维度沿用现有工作区重建机制。

网格是“预测采样点、控制边界、精确窗口终点”的有序并集
（`src/force_control/acceleration_mpc.cpp:398`），从每拍phase相对零点构建后整体平移。
例如 prediction=15ms、control=20ms、horizon=65ms，得到
[0,15,20,30,40,45,60,65]ms。容量按实际并集区间数量校验。

配置加载（`src/force_control/config.cpp:111`）兼容旧 dt1_sec/dt2_sec；
新 input_period_sec/control_period_sec 优先；缺省预测参数回退到 input_period 和3*input_period。
发布线程也通过同一个 loadControlPeriod 读取周期（`src/mpc.cpp:18`），避免只修改规划步长而不改变发布调度。
独立预测参数仅允许 timestamp_buffered 模式；旧固定槽模式继续使用原窗口语义。
周期、时域、容量和启动覆盖/超时不一致会拒绝启动；参数修改需重启生效。

## 平权目标函数

每个预测状态采用相同位置和速度跟踪权重，包括最后一个状态，不设置时间衰减或终端倍率：

```text
J_track = Σ(k=0..N) [ Qq*(q[k]-q_ref[k])² + Qv*(v[k]-v_ref[k])² ]
J_acc   = Ra * Σ(i=0..N-1) (h[i]/dt2)*a[i]²
J_delta = Rd * [(a[0]-a_previous)² + Σ(i=1..N-1)(a[i]-a[i-1])²]
```

0ms状态由初态固定，其误差不影响最优解，因此不装入QP的变量相关部分；它仍保留在参考和预测序列中。实现见 `src/force_control/acceleration_mpc.cpp:167`、`:185`。

跟踪误差不再乘 h/dt2。加速度能量仍按区间长度计算：两个10ms区间共享同一个加速度时，总惩罚等于一个完整20ms区间。共享区间内部的加速度变化为零，变化惩罚只在控制真正变化时产生。

这改变了跟踪相对平滑惩罚的有效强度，即使YAML数字保持不变也可能改变峰值加速度和超调；平权不等于保证零超调。

## 控制保持与发布

QP中对同一20ms控制块的加速度添加等式约束（`src/force_control/acceleration_mpc.cpp:206`），而不是求解后将两个不同加速度简单拼接。10/20ms、60ms时域配置下明确满足 a0=a1、a2=a3、a4=a5。数值误差修正也以整个控制块为单位，防止分别限幅破坏等式。

求解结果 `next` 取当前规划时间加dt2处的状态；发布层同步使用该终点的q/v和第一个控制块的加速度（`src/force_control/trajectory_processor.cpp:386`）。力控帧的 `[begin,end)` 表示有效发布区间，q/v是区间终点目标，a是该区间共享加速度。仍保持目标状态逆动力学的计算方式。

正常连续周期应满足：

```text
v_target[k] = v_target[k-1] + a_target[k]*dt2
q_target[k] = q_target[k-1] + v_target[k-1]*dt2 + 0.5*a_target[k]*dt2²
```

受限减速也发布20ms后的终点。重复调用不额外积分；严重调度超期继续按原规则从反馈重新初始化。若启用物理关节停车约束，约束覆盖整个20ms执行区间，不只检查第一个10ms。

加速度零阶保持是规划模型约束，不保证真实电机恒加速度或逆动力学力矩在区间内精确实现该模型。直接发布未来终点可以提前下游目标，实际机械跟踪效果仍需真机反馈验证。

## 验证入口

- `validation_tests/force_preview/test_preview.cpp:248`：4点网格、10ms目标影响最优解、独立两变量解析解校验等权代价、a0=a1、输出20ms终点。
- 同文件包含混合周期网格、QP缓存约束行数切换、停车约束整周期覆盖测试。
- `validation_tests/manual/unit/test_force_trajectory_processor.cpp`：发布递推关系、超时制动、非整数周期、双臂物理限位等集成检查。
- 同包离线对比在工程外 `../diagnostics/mpc_velocity_ctrl2/four_point_update/`，保留旧基线、实际参考网格、起点诊断与终点输出，区别求解行为变化和发布相位前移。

新增回归覆盖：50Hz连续输入/80ms启动门槛、输入名义周期独立性、30ms短窗口、7点网格/全控制块保持、60ms末端影响首拍控制、新旧参数优先级、YAML叠加及非法参数拒绝。

动态缩窗回归：10/15/20ms预测网格、60/65ms完整时域、解析线性参考对照、缩短与恢复、
恰好耗尽后两拍之间接续、少于dt2一纳秒时制动、真正断流后重缓冲及q/v递推连续性。

## 共享执行器的负延迟预瞄

2026-11-06，基于 main `433d27e`：profile 级 `playback_delay_sec` 开放有限值 [-30,30] 秒。
此前正延迟可以配置，但 C++ 加载器、共享执行器及 Python YAML 审计均要求
`delay >= horizon + margin` 且 `delay > control + connect`，因此不能设置 -80 ms。
这些约束只适合作为实时单点流的缓冲建议，不能判断批量轨迹是否包含未来数据。
本次删除延迟大小关系校验，保留时间参数自身、求解器和实际曲线拼接校验。

共享执行器每拍使用 `t = ROS now - delay`，有符号纳秒运算本身无需更改。
当 delay=-80 ms、prediction=control=20 ms、horizon=40 ms 时：

| 项目 | 相对 ROS now |
| --- | --- |
| 参考游标 / 正常周期初态 | +80 ms |
| 第一个目标 / 控制端点 | +100 ms |
| 第二个目标 / 预测末端 | +120 ms |
| 实际发布有效区间 | 当前 steady tick 至 tick+20 ms |

曲线仍由真实时间戳节点连接；迟到 tick 的首个参考时间保留上一拍已发布的端点，
其后目标相对真实当前时间取点，避免积分状态被重新标记。
`connect_time_theshold` 仍为严格门槛：新点必须晚于冻结边界加该阈值。
-80 ms 预瞄时，首次锚点在 now+80 ms；若已经发布一拍，则冻结边界在 now+100 ms。
不能连接的批次返回 `no_connectable_future`，不会平移旧点来伪造可用预览。

批量轨迹保持已有的末点零速度参考，因此预测末端可越过最后节点并使用末点保持；
执行游标到达真实末端后，保持最后发布 q，并将 v/a 置零。
流式输入不外推未知未来，按真实剩余覆盖缩窗；没有足够数据时沿用已有缓冲/保持逻辑。
`preview_buffer_margin_sec` 不再作为共享执行器 delay 的下界，旧非共享执行器仍保留启动缓冲检查。

四个机型 MODEL profile 均设为 -80 ms，TELEOP 和其他调参值保持。
MZ2501_V0.5 的时域仍为 60 ms，预测末端为 now+140 ms，且默认关闭 force 后端。
分组显式延迟仍支持 0..30 秒，-1/省略继续表示继承 profile；酒店腰1的65ms、腰2/3的0ms不变。
所有 IK 来源（包括模型 EEF）仍使用 TELEOP，只有批量轨迹使用 MODEL。
参数为启动配置，生效需要重启。

回归入口：`test_shared_trajectory.cpp` 的 `SharedSignedDelay`、`SharedTimelineConfig`，
`test_force_config.cpp` 的 signed delay 测试，以及 `test_controller_config_validator.py`。
覆盖正/零/负偏移、实际参考 q/v、迟到 tick 积分、严格拼接门槛、批次末端保持与完成时间、
单点流不生成未来数据、组级覆盖、正负 profile 双向切换、无效数值和越界拒绝。

## 共享关节轨迹的并行执行

MZ2603 V1.0/V1.1 启用 `force_mode` 和 `batch_trajectory.enabled` 时，
使用 `trajectory_mpc.common.timing.control_period_sec = 0.005` 同步调度关节 MPC 和发布。
上游名义输入周期和预测采样间隔为 20 ms。两款 MZ2603 的 IK 和 Batch 预测时域均为 60 ms，
满窗包含 12 个 QP 区间。IK 播放延迟为 85 ms，Batch 为 -40 ms。

启动参数 `shared_trajectory.parallelism` 的取值为 1–4。两款 MZ2603 的默认值为 4，
发布线程参与计算，其余三路由常驻线程执行。每路按固定关节索引处理独立的关节状态、
参考曲线和 OSQP workspace。发布线程持有共享轨迹锁并等待整拍完成，再按原关节顺序
生成同一拍的 q/v/a 和诊断，交给原力控后处理。
实现见 `src/force_control/shared_trajectory.cpp:525`、`:747` 和 `src/mpc.cpp:308`。

同一帧 q/v/a 随命令进入双臂和腰部力控。执行区间由轨迹执行器管理，力控根据目标一致性、参考顺序和反馈新鲜度决定能否计算 effort。

并行要求 OSQP 构建参数 `OSQP_ENABLE_INTERRUPT=OFF` 与 `OSQP_ENABLE_PROFILING=ON`。
Unix 版 OSQP 的中断处理会读写进程级 SIGINT 状态。编译和运行均使用匹配的头文件和库，
详见 [RK3588 构建说明](../DEPLOY_RK3588.md#3-编译安装-osqp--osqpeigenarm64)。

板端验收先在 20 ms 周期用同一输入对比串行和四路执行，再用 V1.1 的 17 轴动态跟踪
测 5 ms 整拍时序。比较新参考帧数量、发布延迟分位数、最大耗时及超期次数。
常驻线程同步汇合，发布等待本拍最后完成的分片。
