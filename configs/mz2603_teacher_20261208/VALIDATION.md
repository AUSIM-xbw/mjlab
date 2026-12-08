# MZ2603 V1.1 200 Hz Teacher 迁移与验收

实验起点为 `1329d1e284c4acaf357b01e80b416ef902bcd26d`。迁移前的 `main` 基线为 `cce2dc9bb6d1ad94732f50b65002c5765b8eb691`。本轮只构建和验证 Teacher、Executor 与仿真。六段闭环达到约 50 ms 的末端时延目标，同输入同执行历史下的 ROS 与离线一致性验收通过。

## 固定配置

- 16 个输出轴按腰 Yaw、Pitch、左臂七轴、右臂七轴排序，Roll 锁在零。原始 URDF、并联腰算法和气弹簧模型保持原样。
- 控制周期 5 ms，物理步长 1 ms，播放延迟 25 ms，MPC 预测窗 15 ms，拼接阈值 10 ms。MPC 权重按位置、速度、加速度、加速度变化顺序为 18000、30、0.0045、0.1。
- Express IK 由目标事件触发。两套主循环的兜底频率使用 200 Hz。臂型角、腰部评分的 20 ms 时间归一化基准保留。离线跳变保护比较回放时间域里的反馈年龄，ROS 节点使用本机稳态时钟。
- 新版上游 `forcectrl_processor` 的配置解析缺少 `target_feedforward`。迁移时沿用仓库已有的目标 q/v/a 前馈实现，并接回生产 ROS 力控的配置分支。ROS 与 ROS-free 使用同一份 Batch QP 源码。主机 OSQP 使用单工作线程和 FP64。RK3588 NEON 精度和调度尚需板端数据。
- 腰 Yaw 和两个并联电机的运行模型中 MIT 参数为 2000/50。Yaw 的 native delay 为 13 ms，并联电机为 0 ms。配套 `comm_proxy_config.yaml` 把三个腰电机的 `motor_config.mit_kd` 设为 50，`mit_kp` 为 2000，并将并联腰 Pitch 的命令范围同步为 [0, 0.8] rad。配置加载及 POS、VEL、MIT 三种命令路径已在主机专项测试中验证。
- 双臂 J6/J7 的执行器正反向限幅实测为 8 rad/s 和 80 rad/s²。Pitch 旋转目标域为 [0, 0.8] rad。0、0.4、0.8 rad 台架仿真均达到目标，0.8 rad 处峰值约 0.80007 rad。Roll 峰值约 3.4e−9 rad，两个电机的行程限位均未触及。

## 真机与仿真执行器

`real_200hz.zip` 内的 body_state 和 body_cmd 各有 7,824 帧。活跃的 Target Pose、IK 和控制消息的 Header 中位间隔约 5 ms。录制可以反映控制器侧 200 Hz 链路。Pico 的原生采样周期、录制时的力矩模式与实际 MIT 配置缺少独立记录。

初始条件取真机数据并投影到合法关节范围。每个录制指令的 q/v/effort 在原始 Header 时刻之后的第一个 1 ms 子步进入执行器，之后闭环独立产生状态。关节顺序按名字映射。原有并联腰位置映射和电机速度目标选项保留。已核对 MuJoCo 与 Warp 实际加载的 native delay，软件延迟队列为零。选值使用同一运动区间的双臂 body_cmd → body_state 时延及同时间轴仿真与真机位置误差。

| 原生延迟 ms | 双臂实际指令跟踪时延 ms | 双臂时延对齐 RMSE ° |
| ---: | ---: | ---: |
| 0 | 3 | 0.078 |
| 5 | 9 | 0.077 |
| 10 | 14 | 0.077 |
| 12 | 16 | 0.077 |
| **13** | **17** | **0.077** |
| 14 | 18 | 0.077 |
| 15 | 19 | 0.077 |
| 20 | 24 | 0.077 |

真机双臂指令跟踪为 17 ms / 0.185° RMSE，分左、右分别为 17 ms / 0.173° 和 17 ms / 0.197°。13 ms 在本次搜索的双臂仿真与真机同时间轴对比中使位置 RMSE 最小，为 0.183°。该参数只用于原先设置 58 ms 的双臂和 Yaw 共 15 个电机。Yaw 真机拟合为 36 ms / 0.249°，仿真为 17 ms / 0.057°。Pitch 的录制缺少可可靠辨识纯延迟的激励。

真机同时重算了关节链路。双臂 IK → body_cmd 为 32 ms / 0.452°，IK → body_state 为 49 ms / 0.497°。16 轴依次为 32 ms / 0.423°、17 ms / 0.269°、50 ms / 0.506°。录制的笛卡尔末端拟合左 47 ms、右 52 ms，拟合后平均位置误差左 10.27 mm、右 35.15 mm，平均姿态误差左 1.37°、右 1.45°。

## 物流录制的独立物理闭环

输入子集在仿真前按原始记录选定。用了六段完整录制，原始 Target Pose 和到达时间随输入包保存。位置采用线性插值，姿态采用短弧 SLERP，最多跨 40 ms 有效区间。保留缺手掩码和原始断流。两段的第一条可用 body_state 比第一条目标晚到几十微秒，仿真等待该记录到达后只用一次 q/v 初始化。后续反馈全部由仿真生成。旧 IK、MPC 标签及关节力矩数据没有进入闭环。

挑选时检查了 34 段源录制。该批录制的第三个姿态槽缺少有效腰部目标。闭环中观察到的腰部运动来自 Express IK 的自主腰部求解。对 0–0.8 rad 全范围的验证另用并联机构和物理执行器测试完成。

表内位置和姿态均为各手按各自拟合时延对齐后的平均误差。全量统计含零偏移、固定 50 ms、各自拟合三种口径的均值、RMSE、P95 和样本数。

| 录制 | 左/右拟合 ms | 左/右位置误差 mm | 左/右姿态误差 ° |
| --- | ---: | ---: | ---: |
| 0094 | 50 / 48 | 9.5 / 3.8 | 1.8 / 0.6 |
| 0215 | 47 / 49 | 6.0 / 4.3 | 0.8 / 0.6 |
| 0230 | 47 / 49 | 6.3 / 11.0 | 0.8 / 2.4 |
| 0388 | 46 / 48 | 6.0 / 6.1 | 0.8 / 0.7 |
| 0520 | 48 / 50 | 7.7 / 6.4 | 1.2 / 1.2 |
| 0839 | 46 / 48 | 5.6 / 4.9 | 0.7 / 0.5 |

六段仿真双臂的关节 IK → body_cmd 为 31–36 ms，body_cmd → body_state 为 16–17 ms，IK → body_state 为 47–54 ms。共执行 34,578 个 5 ms 决策，实际运行 33,995 次 Batch QP，求解失败 0 次。Teacher 单环境每拍耗时 P95 为 1.36–1.73 ms。六环境物理批次的单步耗时 P95 约 24.5 ms，200 Hz 是仿真控制时钟。0215 存在 980.21 ms 的天然断流，恢复目标后的 9.56 ms 内重新进入全轴跟踪。

六段数据都低于严重积分脱离判据和 1 mrad 关节越限阈值。0388 和 0520 的穿透深度超过 1 mm 的控制步分别为 27 和 17，峰值为 3.14 mm 和 2.24 mm。各轴饱和、参考采样点、断流和恢复状态在逐轨迹 JSON 中列出。[逐轨迹闭环结果](validation/physical_closed_loop.json)

## ROS 一致性与分支状态

在相同的输入、决策时刻、反馈到达时间和执行历史下，将共享 C++ 控制链分别用 ROS 消息类型和独立消息类型构建并回放。实际 200 Hz 录制及缺手、跳变和断流干预的确定性回放中，IK 位置、臂型角、引用时间和 q/v、MPC 状态和 a、执行 q/v/a 和前馈 effort 的数值一致。

正常 ROS 进程另通过隔离 DDS 域独立回放。8 秒记录中，IK 按源时间匹配的 1,599 帧共 25,584 个关节量完全一致。按反馈、IK、时钟的顺序重新播放后，内部 75,952 个同时间戳的参考节点的 q/v RMSE 为 0.0000201 rad 和 0.00389 rad/s。MPC 命令加速度的 RMSE 为 0.0474 rad/s²，峰值差 1.124 rad/s²。6 秒内查到 272 条未对上 Native 参考采样时刻的 trace 行。[确定性同输入对比](validation/ros_message_type_parity.json) · [生产 ROS 有序回放](validation/live_ros_ordered.json)

已定位一处可复现的 Header 与内部执行拍差异。775 ms 的右臂 J4 `body_cmd` q/v 恰好是 ROS 内部 770 ms 的结果，775 ms 未观察到该轴的新参考节点，780 ms 才能再次找到参考记录。该记录中这处关节位置偏差为 0.00693 rad。生产 ROS 的控制快照与发布 Header 使用两次独立读钟，因此只按发布 Header 配对会混入上一拍的输出。有序回放保留原始的首条与末条发布，核对时同时使用 MPC 内部参考采样时刻。

对齐起始 hold 历史，并等待每个时钟点的控制周期结束后，1,199 帧 IK 的所有关节量、76,672 个同时间戳参考节点的 q/v 和 MPC 的 q/v/a 全部逐项一致。每个时钟点最后一条有有效反馈的 `body_cmd` 共 19,184 个关节量，其 q/v/effort 全部一致。首次发布仍记录了上一拍输出复用造成的差异，完整波形同时保留。[对齐启动历史后的生产 ROS 回放](validation/live_ros_history_matched.json)

在生产 ROS 进程中另注入 8 帧左手缺失、一次右手 0.5 m 跳变和约 400 ms 断流。跳变进入原有保护，ROS 与离线均接收其余 1,118 帧 IK，所有已匹配的关节量一致。71,616 个 MPC 参考节点及全部 19,200 个有效的末次 `body_cmd` 关节量逐项一致，包括断流恢复后的输出。[生产 ROS 异常回放](validation/live_ros_edge_cases.json)

本地证据位于 `artifacts/mz2603_teacher_20261208/`。其中 `delay-sweep/` 和 `delay-refine/` 保存同一真机指令的物理回放，`validation-physical-final/` 保存六段目标对应的完整物理波形和 IK 事件，`ros/` 保存两种比较的原始数组、节点日志和 MPC 参考跟踪。Stage 1–3 的原始结果及其归档仍位于原工程。[源录制选择与哈希](validation/frozen_inputs.json) · [资产和波形哈希](validation/asset_and_waveform_sha256.json)

## 复现

依赖 C++17、Eigen、OSQP、Pinocchio、yaml-cpp、morphilog，同机 GPU 闭环使用 mjlab 的原有物理运行环境。ROS 进程验证在 Jazzy 和当地已编译的 morphi_msgs、mpc_base、traj_opt 下完成。

```bash
cmake -S controller-ik-source/offline -B artifacts/mz2603_teacher_20261208/native \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON -DMZ2603_BUILD_DISTILLATION=ON
cmake --build artifacts/mz2603_teacher_20261208/native -j 6
ctest --test-dir artifacts/mz2603_teacher_20261208/native --output-on-failure

# BAG 是解包后包含 metadata.yaml 的 ROS2 sqlite 包目录。
uv run --with rosbags python scripts/mz2603_teacher_delay.py "$BAG" --out "$RUN/delay-sweep"
uv run --with rosbags python scripts/mz2603_teacher_delay.py "$BAG" --delays 12 13 14 --out "$RUN/delay-refine"
uv run --with rosbags python scripts/mz2603_resample_200hz.py <recordings...> --out <new-input-dir>
uv run --with rosbags python scripts/mz2603_teacher_acceptance.py <input-npzs...> --out <new-run-dir>
uv run --with rosbags python scripts/mz2603_teacher_waist_probe.py --out <new-probe-dir>
```

在加载 Jazzy 环境后，以同一 CMake 工程单独设置 `-DMZ2603_VALIDATE_ROS_TRANSPORT=ON`，通过 `scripts/mz2603_teacher_transport_parity.py "$BAG" --ros-library "$ROS_TYPED_SO" --out "$RUN/transport"` 对比两个构建。DDS 验证用 `scripts/mz2603_teacher_ros_replay.py "$BAG" --ik-node "$IK_NODE" --mpc-node "$MPC_NODE" --ordered --out "$RUN/ros"` 指定实际节点。PC 回放以 `MORPHILOG_CONFIG_PATH` 指定本地日志配置，MPC 使用单线程 OSQP。每次运行使用新输出目录。

Python 相关回归共通过 54 项，ROS-free CTest 通过 3 项，comm_proxy 的并联腰专项通过 4 项。冻结后的 comm_proxy 配置也通过了三种命令模式的单独配置验收。全仓 `make check` 的基线与迁移版均留下 72 条 Ruff 问题和 93 条类型诊断，改动的 Python 验证代码已通过定向 lint。本轮没有下发真机配置或执行 Policy 训练。
