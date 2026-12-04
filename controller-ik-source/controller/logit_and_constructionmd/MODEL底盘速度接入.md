# MODEL 底盘速度接入

## 接口与拥有权

上游 e2e_node SMR 1081 在 eef_chassis 控制空间逐行发布 `/model/cmd_vel` Twist；
controller 按 base_link 坐标解释 vx/vy/omega，复用已配置的限幅和方向补偿。
上游与 controller 的真实坐标语义、速度精度和执行效果仍须设备联调。

入口由 `model_chassis.cmd_vel_topic` 配置，默认 `/model/cmd_vel`；
`model_chassis.cmd_timeout_sec` 默认 0.2 秒。
`model_chassis.cmd_vel_linear_deadband` 和 `model_chassis.cmd_vel_angular_deadband`
默认分别为 0.01 m/s（vx/vy 各自判断）和 0.05 rad/s（wz）；
四个机型 YAML 均独立配置，与 C++ 默认值一致。
上述参数均为启动只读参数，修改 YAML 后需重启 controller。
超时须有限并处于 [1e-6, 60] 秒；深度 1 的 reliable 订阅兼容上游可靠发布。
本轮 MODEL 首条有效速度认领底盘，但不认领 `ModelControlGate` 的上肢 Joint/Ik 来源。
没有速度输入时原有 MODEL 行为不变，SERVO_ALIGN 仍使用 `/model/cmd_vel_viservo`。

## 数据流与线程

1. `ModelChassisCmdVelCallback` 读取 MODEL session，将 vx/vy/omega 和接收端 steady 纳秒
   在既有 FSM mutex 下提交。状态切换导致 epoch 变化时，旧回调提交失败。
2. `ModelChassisCommand` 只保存三个有限分量；NaN/Inf 不更新运动目标，已认领时转为零速。
   接收静默达到超时或 steady 时间反向时采样零速，并保留本轮底盘拥有权。
3. `mpc.cpp:295` 的发布阶段在链路命令形成后调用 `applyModelChassisCmdVel`：
   速度限幅后复用 `DirectCmdVelSmoother::applyDeadband`，vx/vy 各自按线速度阈值、
   wz 按角速度阈值清零严格小于阈值的分量；等于阈值保留，0 关闭，负值按 0。
   随后通过现有 `solveChassisMotorsFromVW` 生成/覆盖八个底盘电机；
   发布的 Twist 使用同一限幅和死区结果，上肢命令和关节来源保留。
4. 新 MODEL epoch 从有限舵角反馈重置发布线程历史。舵角反馈不全时输出零底盘速度；
   最终反馈故障掩码仍沿用现有策略。零速保持舵角并停止轮毂。
5. `mpc.cpp:363` 的后处理在模型接管时跳过旧 WB 终点 deadzone 与 MODEL X 舵角覆盖。
   因上肢没有运行计划而产生空 body_cmd 时，也允许独立底盘输出。
6. 最终 body_cmd 与 Twist 均复用 `publishForModelSession` 门控；旧 epoch 结果不能发布。
   重复 MODEL 心跳保留缓存，MODEL 进入/退出在 FSM 锁下清空缓存；退出不续用旧速度。

缓存只由 FSM mutex 保护，4WIS/舵角历史只由发布线程持有，未新增跨线程锁顺序。
`controller_stop_request` 在处理 odom/body_state 之前将模型目标清零；
原有其它停止处理继续执行，新有效速度仍按本轮 MODEL 准入接收。

## 时间与边界

Twist 无 header，无法判断发送端原始时间或标记源 MODEL epoch；本次只检查接收静默。
不同 topic 不能保证上肢/底盘原子执行，publish 不等于电机执行确认。
此入口不运行新的 MPC、不生成位置轨迹，也不改变已有上肢时间轴。
退出 MODEL 后由当前状态的原有链路生成底盘命令，不把旧速度塞入其它来源。

## 验证

- 原生 `mpc` 与 C++ 目标在 ROS Humble x86 容器构建，使用真实 mpc_base/traj_opt 依赖。
- `test_model_chassis_command`：首次拥有权、三分量映射、超时边界、反向时钟、非法值、显式停车与恢复。
- `test_controller_inbox`：MODEL 准入、epoch、重复心跳、退出重入、同时选择上肢 Joint/Ik。
- `test_mpc_runtime_contract`：真实回调、独立 topic、三轴限幅、4WIS 输出、上肢保留、反馈缺失、停止请求。
- `test_controller_parameter_loader` 与既有 coordinator/X-steer/state-machine 测试检查配置和控制来源保持。
- `model_chassis_cmd_vel_ros_test.py` 以私有 topic、合成反馈和 Docker 无网络验证最终 ROS 输出。

2026-11-03 验证结果：

- `mpc` 原生主程序及全部上述测试目标构建通过。
- 7 个定向 CTest 目标共 78 个 C++ 用例，76 通过、2 个既有断言失败；
  新增 10 个用例（缓存 5、inbox 1、原生 runtime 4）全部通过。
- 既有失败为 `PublishedCommandHistoryStoresChassisForStopTrajectory`（停止目标方向期望）和
  `WheelValidationRejectsMissingAndNonfiniteFeedback`（无效反馈缓存期望）。
  同一隔离环境运行先前基线可执行文件，重现了完全相同的断言文本；本次不更改这两项既有行为或测试。
- 私有 ROS 发布回归 6 个场景通过：非 MODEL 拒绝、MODEL 速度/电机输出及 X 舵角避让、
  静默停车、恢复与非法值停车、退出重入隔离、上肢 EEF 与底盘同时输出。
- 容器为本机 x86 ROS Humble，网络禁用，源码只读挂载；使用已有真实 mpc_base/traj_opt 安装。
  未部署或运行真实机器人动作。全量 ARM64/GPU 与实机闭环由对应 CI/设备环境另行验证。

2026-11-05 死区补充验证（首次实现时 C++ 和 YAML 默认线/角阈值均为 0.0001）：

- 基于最新 main `7fb451b`，使用 msgs main `d5ce1c5` 构建任务专用 overlay，
  保留 DDI `trigger_id` 为 int32 的编译校验；未修改全局依赖或板端环境。
- 新增 4 项原生 MODEL 路径死区回归，修复前 3 项失败、0 阈值用例通过；修复后 4 项全部通过。
  MODEL 相关 8 项原生用例全部通过，覆盖正负三轴阈值内/等于/外、零阈值、独立线角阈值、
  小速度停车时轮毂归零及上肢字段保持。
- `mpc` 主程序构建通过；4 个定向 CTest 目标共 66 项用例，64 通过。
  剩余 2 项为上文列出的既有 runtime 断言失败，已在本轮修复前同一 main 基线复现，未新增失败。
- 私有 ROS 图的 8 个场景全部通过。测试以合成 URDF 覆盖真机路径，显式设置
  线/角死区为 0.0002 m/s、0.0003 rad/s，验证参数覆盖、小速度 Twist/轮毂停车、
  混合轴过滤后运动恢复，以及原有状态、超时、非法值和 EEF 共存场景。
- 四份 YAML 解析、Cppcheck 2.22.0、Ruff 0.17.2 和 `git diff --check` 通过。
  本轮未做 ARM64 构建或实机运动验收。

后续按 192.168.67.207 的最终调参，将 MODEL 默认线死区同步为 0.01 m/s、
角死区同步为 0.05 rad/s。上文保留首次实现时的验证数据，隔离 ROS 测试中的
0.0002 m/s、0.0003 rad/s 为显式参数覆盖值，不代表最终默认值或实机运动验收。

最终默认值补充验证：重新构建 `test_mpc_runtime_contract`，MODEL 8 项回归通过，
覆盖线 0.01 m/s、角 0.05 rad/s 的正负阈值内、等于及阈值外，以及停车和独立设置。
四份 YAML 逐字段比对仅 MODEL 两项默认值变化，`git diff --check` 通过；
Cppcheck 2.13.0 与 HEAD 基线诊断一致，无新增诊断。
