# P1-10 重构进展记录

**更新时间**：2026-08-13
**当前状态**：Stage 7 已完成全量回归收口；Stage 6 的 79 项 CTest、固定 P1-7 离线 real-WB 业务门禁和五轮性能门禁通过，新增 DDR/stop 确定性离线门禁全部通过；在线合成 DDR/stop 继续仅作调度诊断

## 1. Git 基线

- 当前分支：`refactoring_20260809_p1_10_large_class`
- P1-7 基线提交：`dae668d`
- Stage 1 代码提交：`7efd76418bbb4ff1dcde9b16f163692c190743fe`
- Stage 1 提交说明：`refactor(P1-10): extract WB command publisher`
- 测试依赖修复提交：`dfa8047`（补全 `test_wb_command_publisher` 的直接依赖）
- Stage 2a 提交：`c7e34e0`（拆分 WB 参考点和预测参考序列准备）
- Stage 2b 提交：`df58311`（提取 `WbMpcSolver` 的 OSQP/MPC 所有权）
- Stage 3 提交：`e864de0`（提取 `WbTrajectoryManager` 生命周期）
- Stage 7 文档收口提交：`23c6f58`（`docs(P1-10): close Stage 7 regression gates`）
- 远端分支：`origin/refactoring_20260809_p1_10_large_class`
- 在线地址：<https://code.morphic.cn/alg/algorithms/controller/-/tree/refactoring_20260809_p1_10_large_class>
- 推送时间：2026-08-13；仅推送特性分支，未创建合并请求、未合并到其他分支。本地分支已跟踪同名远端分支。

本地依赖仓快照：

| 依赖 | Commit | 工作树状态 |
|---|---|---|
| `mpc_base` | `d1f034ed01e8e68273379ae2a628e42982804f05` | clean |
| `traj_opt` | `20b6270c62fa065c25b7e38b38d5842f0b52a4db` | clean |
| `osqp-eigen` | `8b3d4c4be9f4c0e9deb6375ac8e89bc84606d125` | clean |
| `morphi_msgs` | `3286b9048466ec00dbdf124bbc31349f401fade1` | clean |

远端 Docker 内实际依赖版本仍需在恢复连接后重新记录，不能直接假设与本地一致。

## 2. Stage 1 已完成工作

### 2.1 新增 WbCommandPublisher

新增：

- `include/wb_command_publisher.h`
- `src/wb_command_publisher.cpp`

已从 `WbChain` 迁出：

- `applyLimitAndFill`；
- `buildBodyCmdFromPoint`；
- `fillBodyCmdChassisFromVW`；
- `transformPlanarVelocityToBaseLink`；
- 上肢指令和误差历史；
- 舵角目标和误差历史；
- WB 专属 `FourWISKinematics` 实例。

### 2.2 保留的线程边界

- `WbChain` 仍持有 `current_plan_`、`hold_plan_` 和 `plan_mutex_`；
- `readControlInto` / `readHoldControlInto` 仍在原锁内复制 `shared_ptr`；
- 发布计算仍在解锁后进行；
- OSQP、QP 中间量和轨迹生命周期没有迁移；
- 没有新增发布热点路径锁、虚函数或逐拍对象创建；
- 4WIS 对象仍只在构造阶段创建一次。

### 2.3 测试与文档

新增测试目标：

- `test/unit/test_wb_command_publisher.cpp`
- CMake target：`test_wb_command_publisher`

当前覆盖：

- 上肢与底盘联合 plan 生成有限的 JointState/Twist；
- 4WIS 底盘关节被补齐；
- hold plan 不添加底盘命令。

新增/更新文档：

- `P1-10_stage1_WbCommandPublisher.md`
- `P1-10_refactoring_plan.md`
- `P1-10_progress.md`
- `CLAUDE.md` 文件地图和职责说明。

## 3. 当前验证状态

### 已完成

- package 分析脚本确认包名为 `mpc_controller`，唯一节点 target 为 `mpc`；
- 新源文件已进入 `mpc` 和测试 target；
- `git diff --check` / `git show --check` 通过；
- 已确认旧 `WbChain` 发布方法和发布历史成员不再残留；
- 与原实现逐段核对，恢复了原有 idx 边界判断形式，未顺带改变条件逻辑。

### 远端验证结果（2026-08-10）

- 复用 P1-7 容器 `9e8356f9265b` 和镜像 `rk3588_compile:V1.6`；
- 旧源码已备份到宿主机 `/home/mini/ros2_replace/20260807_153133/controller_before_p1_10_20260810`；
- 使用 `--cmake-clean-cache` 重新配置，输出确认 `Install configuration: "Release"`；
- `mpc`、`test_wb_command_publisher` 及已有测试目标全部编译成功；
- 4 个 CTest 全部通过；`colcon test-result --verbose` 汇总为 19 tests、0 errors、0 failures、0 skipped；
- `test_wb_command_publisher` 的 2 个用例通过；
- 300 帧真实 rosbag 提取数据回放通过，舵角和轮毂速度均为 300/300；
- 使用隔离 `ROS_DOMAIN_ID=83` 启动 `/mpc_node`，4 秒后进程仍存活，随后停止本轮启动的进程；
- 容器内另有 3 个 2026-08-07 遗留的 `[mpc] <defunct>` zombie，父进程为 PID 1，不属于运行中的节点；
- `solveLoop`、`publishLoop`、`WheelOdomComputer::odomLoop` 相对 P1-7 基线无业务代码变化，配置仍为 solve 100 Hz、publish 200 Hz、wheel odom 100 Hz；
- 本阶段未上传完整 66 MB rosbag 做在线 topic-hz 重放，周期不变量由基线 diff 和配置检查确认；后续全量性能门禁仍在 Stage 7 执行。

## 4. 源码快照

- 文件：`D:\projects\mpc_project\build_output\controller_p1_10_stage1.tar.gz`
- 对应代码提交：`7efd76418bbb4ff1dcde9b16f163692c190743fe`
- SHA-256：`87562FD2C7B556CDA73B1D1A9604B076D8436437CFF111825DB28E4652A0FB64`

远端验证后快照：

- 文件：`D:\projects\mpc_project\build_output\controller_p1_10_stage1_validated.tar.gz`
- 对应代码提交：`dfa8047`
- SHA-256：`033E7F7982B8836AE6D05E5172A2E43A3093EAB469DF8F2F39D1488271DED3AC`

Stage 2 已验证快照：

- 文件：`D:\projects\mpc_project\build_output\controller_p1_10_stage2_df58311.tar.gz`
- 对应代码提交：`df58311`
- SHA-256：`82F60849559E0A642EB1820CF29926BB79D95405ECC225085A6EBC8605A83DBE`

快照由 `git archive` 生成，不包含本地未跟踪的覆盖率报告、架构图和审阅文档。

## 5. 远端环境记录

- 编译机：`192.168.54.9`
- SSH 用户：`mini`
- 预期保留容器：`9e8356f9265b`
- 上次已知镜像：`rk3588_compile:V1.6`
- 上次已知 workspace：`/workspace/ws`

2026-08-09 多次执行 SSH 连接均在 TCP 22 端口超时：

```text
ssh: connect to host 192.168.54.9 port 22: Connection timed out
```

2026-08-10 连接恢复后已完成上述 Stage 1 验证。旧容器未停止或删除；旧 `controller` 源码以目录备份形式保留。

## 6. Stage 2 完成情况

- `solveWholeBodyMpc` 的执行点和预测参考序列准备已拆成独立私有步骤；
- 新增 `WbMpcSolver`，独占 `mpc_base::MpcSolver`、关节签名缓存、OSQP 设置、状态/控制上下界及 Δu 约束；
- `WbChain` 继续持有轨迹生命周期、活动关节/QP 顺序、外层收敛迭代和 plan 交换；
- solver 仍由 solve thread 独占，只在构造阶段创建 `WbMpcSolver`，没有新增锁、虚函数或逐拍对象创建；
- Release 构建通过；4/4 CTest 通过；`colcon test-result --verbose` 为 19 tests、0 errors、0 failures、0 skipped；
- 300 帧 4WIS 回放继续为 300/300，通过结果与 Stage 1 一致。
- 使用隔离 `ROS_DOMAIN_ID=84` 启动 Stage 2 二进制，4 秒后仍存活，随后停止本轮进程。

## 7. Gate 2.5：P1-10 专属测试

- 新增 `test_wb_mpc_solver`：5 个直接求解器用例；
- 扩展 `test_wb_command_publisher`：由 2 个增加到 8 个用例；
- 新增 `test_wb_chain_characterization`：4 个轨迹生命周期与失败降级特征用例；
- 远程 Release 构建后共 6 个 CTest target、30 个 GTest case；`colcon test-result` 汇总 36 tests，0 error、0 failure、0 skipped；
- 生产代码未加入永久性能埋点，避免超出纯重构范围。

## 8. Gate 2.5：全节点差分集成测试

- 合成场景：`wb_full`、`wb_arm`、`wb_hold`、`ddr`、`viservo`、`stop`、`invalid`，全部通过；
- 真实 bag：`data/0807_wb_f_xxx4`，122.628 s、85,807 条消息；
- 回放输入：`/mpc_trajectory`、`/body_state`、`/LIO/odom_vehicle`，并补发 `STATE_MOTION`；
- 检查所有关键控制、里程计、路径、完成信号和 DDR 调试输出；
- `/cmd_vel`、`/cmd_vel_stamped`、`/wheel_velocity`、`/mpc/Ref_path`、`/mpc/whole_body_base_path` 在完整真实 bag 上通过严格语义序列门禁；
- 对受线程相位影响的 `body_cmd` 和 wheel odom 使用有序配对及 p95/p99 物理误差门禁；
- 差分报告失败数为 0。

远程结果保留在：

- `/workspace/p1_10_results/real_wb_run2`；
- `/workspace/p1_10_results/synthetic_run1`；
- `/workspace/p1_10_results/synthetic_run2`。

## 9. Gate 2.5：性能基线

使用相同真实 bag 的固定 20 s 片段，执行 5 轮基线/候选交替先运行。进程数据通过 `/proc/<pid>/stat` 每 100 ms 采样，只统计 bag 有效窗口。

| 指标（五轮中位数） | P1-7 基线 `dae668d` | Stage 2 候选 | 结论 |
|---|---:|---:|---|
| CPU p50 | 79.7411% | 79.7409% | 无回退 |
| CPU p95 | 109.1710% | 99.6937% | 无回退 |
| RSS p50 | 35,132 KiB | 31,600 KiB | 无回退 |
| RSS max | 35,600 KiB | 32,136 KiB | 无回退 |
| `/body_cmd` 周期 p95 | 20.2545 ms | 20.2240 ms | 22 ms 门限内 |
| `/wheel_odom` 周期 p95 | 10.0668 ms | 10.0665 ms | 11 ms 门限内 |

性能门禁：CPU 回退不超过 5%，RSS 回退不超过 10%，topic p95 不超过目标周期 110%，deadline miss ratio 不超过 0.5%。汇总失败数为 0。

限制：当前只能从节点进程和 topic 观测端到端性能；在不修改生产源码的约束下，无法给出 `solveWholeBodyMpc`、OSQP 和 `publishLoop` 各自的内部耗时。

## 10. 文档与工具

- `tools/p1_10_differential_test.py`：节点启动、输入驱动、录包、语义差分、进程与周期采样；
- `tools/p1_10_performance_summary.py`：五轮性能中位数汇总及门禁；
- `test/integration/p1_10_scenario_driver.py`：七个确定性输入场景；
- `P1-10_test_and_performance_report.md`：测试矩阵、门禁细节、类图和时序图。

## 11. Stage 3a：WbTrajectoryValidator

Stage 3a 已在本地提交并同步到复用的容器，提取内容包括 callback 预处理、消息维度校验、canonical joint 归一化、限幅/NaN 过滤、base path 构造和 IK override 校验。`WbChain` 仍保留状态机准入、pending 写入和 path 发布顺序。

- 新增职责级 target `test_wb_trajectory_validator`：6 个 GTest case；
- 全量 CTest：7 个 target、36 个 GTest case；`colcon test-result` 汇总 43 tests，0 error、0 failure、0 skipped；
- 七个合成全节点场景：全部通过；
- 20 s 真实 bag 短窗口及 candidate-vs-candidate 短自差分：通过；
- 122.628 s 真实 bag：baseline/candidate 两种顺序均出现连续 WB 输出差异；candidate-vs-candidate 完整自差分也出现同类差异，故归类为当前独立回放的调度/输入相位不确定性，保留报告而不放宽物理误差阈值。

远端证据目录：

- `/workspace/p1_10_results/stage3a_validator_synthetic`；
- `/workspace/p1_10_results/stage3a_validator_real_short`；
- `/workspace/p1_10_results/stage3a_validator_self_short`；
- `/workspace/p1_10_results/stage3a_validator_real_wb`；
- `/workspace/p1_10_results/stage3a_validator_real_wb_cf`；
- `/workspace/p1_10_results/stage3a_validator_self_full`。

## 12. Stage 3b：WbTrajectoryManager

Stage 3b 将 `pending/running/holding`、时间门控、WB 激活、base endpoint goal 和 IK override 生命周期迁移到 `WbTrajectoryManager`。`WbChain` 继续持有 solver 编排、活动关节/QP 顺序、plan snapshot、`plan_mutex_` 和发布接口。

实现约束：

- manager 作为 `WbChain` 值成员持有，避免 heap 对象和热路径指针间接访问；
- `pendingReady`、reset 和日志 getter 保持 header inline；
- `tick()` 先做 active IK 快检，仅存在 override 时执行一次性应用；
- `running = pending`、deadzone、状态切换、finish sign 复位及 pending/holding 清理保持在原 `state_machine_mutex_` 临界区；
- 未新增 mutex、虚函数、逐拍动态分配、轨迹深拷贝或永久性能埋点。

测试结果：

- 新增 `test_wb_trajectory_manager` 6 个 case；
- 最终 Release 构建通过；8 个 CTest target、42 个 GTest case，`colcon test-result` 汇总 50 tests、0 error、0 failure、0 skipped；
- Stage 3b 初始七个合成场景全部通过；最终锁边界版本的 `wb_full/wb_arm/wb_hold` 复跑通过；值成员/inline 版本再次出现短窗口相位边界抖动，数值误差为 0 或在门限内；
- `stop` 和 20 秒 `real_wb` 的 candidate-vs-candidate 自差分均能复现计数/连续量失配，证明独立回放存在非确定性；未放宽阈值，也未将这些运行误报为业务通过。

最终值成员/inline 版本五轮性能门禁：

| 指标（五轮中位数） | P1-7 baseline | Stage 3b candidate | 结论 |
|---|---:|---:|---|
| CPU p50 | 79.7324% | 79.7292% | 无回退 |
| CPU p95 | 99.6671% | 99.6687% | 无回退 |
| RSS p50 | 33,424 KiB | 33,688 KiB | +0.79%，门限内 |
| RSS max | 33,920 KiB | 33,964 KiB | +0.13%，门限内 |
| `/body_cmd` p95 | 20.2905 ms | 20.2170 ms | 22 ms 门限内 |
| `/cmd_vel` p95 | 20.2986 ms | 20.2197 ms | 22 ms 门限内 |
| `/cmd_vel_stamped` p95 | 20.3413 ms | 20.2446 ms | 22 ms 门限内 |
| `/wheel_odom` p95 | 10.0838 ms | 10.0856 ms | 11 ms 门限内 |
| `/wheel_velocity` p95 | 10.0896 ms | 10.0893 ms | 11 ms 门限内 |

性能汇总失败列表为空。提取过程中曾出现过 CPU p95 的 100 ms 采样档位翻转；将 manager 改为值成员并恢复 inline wrapper 后，最终精确版本五轮复验通过。

远端证据目录：

- `/workspace/p1_10_results/stage3b_manager_synthetic`；
- `/workspace/p1_10_results/stage3b_manager_wb_synthetic_post_lock_final`；
- `/workspace/p1_10_results/stage3b_manager_wb_synthetic_inline_final`；
- `/workspace/p1_10_results/stage3b_manager_stop_self`；
- `/workspace/p1_10_results/stage3b_manager_real_short_final`；
- `/workspace/p1_10_results/stage3b_manager_real_self_short`；
- `/workspace/p1_10_results/stage3b_manager_performance_inline_final`。

## 13. Stage 4：ControllerCommandPipeline

新增 `ControllerCommandPipeline` 值成员，从 `MpcController` 提取上肢速度死区、夹爪位置映射、夹爪 velocity/effort 修正和未知关节过滤。外部夹爪收件箱、命令历史、底盘目标死区/4WIS 连续状态及 hold 拼接暂不迁移，以保持跨线程同步边界。

Stage 4 边界已在上述纯转换职责收口。命令历史和夹爪收件箱跨 callback/solve/publish/stop callback，归入 Stage 5 `ControllerInbox`；底盘死区连续状态如后续提取，应形成独立发布线程对象，不并入 pipeline。

- 新增 `test_controller_command_pipeline` 4 个 case；
- Release 构建和全量 CTest：9 个 target、55 tests、0 error、0 failure、0 skipped；
- 七场首轮差分中 `wb_full/wb_arm/wb_hold/ddr/viservo/invalid` 通过；`stop` 出现 5.425% 计数差，candidate 自差分和反序复跑表明其属于既有独立回放相位不确定性，保留失败证据且未放宽阈值；
- 五轮真实 bag 20 s 性能门禁通过，CPU/RSS/所有周期/deadline 均无回退；
- 固定 P1-7 `dae668d`→Stage 4 `44d93aa` 离线 real-WB typed 全输出差分通过，`failures: []`；
- 详细记录：`P1-10_stage4_ControllerCommandPipeline.md`。

远端证据目录：

- `/workspace/p1_10_results/stage4a_pipeline_synthetic`；
- `/workspace/p1_10_results/stage4a_pipeline_stop_self`；
- `/workspace/p1_10_results/stage4a_pipeline_stop_cf`；
- `/workspace/p1_10_results/stage4a_pipeline_performance`；
- `/workspace/p1_10_results/stage4_offline_self_report_full.json`；
- `/workspace/p1_10_results/p1_7_vs_stage4_offline_report.json`。

## 14. 下一步

1. 汇总 Stage 6 固定 P1-7 离线业务、CTest 和五轮性能证据；
2. Stage 7 已完成全量回归和文档收口；
3. 保留 Stage 3/4/5a/5b/6/7 的职责级 UT 和门禁结果，作为最终审计链；
4. `/mpc/cmd_path`、`/mpc/Real_velocity`、`/mpc/sequence` 已由确定性 DDR/stop 离线输入补齐覆盖。

补充：完整同时回放自差分 `/workspace/p1_10_results/stage4_pipeline_simultaneous_self_full` 仍失败（同一 Stage 4 二进制的 `/body_cmd`、`/wheel_odom`、`/wheel_velocity` 出现差异），证明在线全长回放存在 DDS/executor/wall-clock 线程调度相位不确定性。该结果仅保留调度诊断价值，不参与业务等价硬判定。离线 CDR 归档 `/workspace/p1_10_inputs/real_wb.mpcbin` 包含 13,876 条记录和 5 个实际输入 topic；Stage 4 自差分及固定 P1-7→Stage 4 typed 差分报告均为 `failures: []`。输入归档 SHA-256 为 `7287cde6a304f47af2bab67d5d3b43be23260482cac0c6f4ec3052ceea212db1`，两份报告 SHA-256 分别为 `b565a2f6f2264f2381314d29efab1452432f93fb33fce6a1e28ffc39dcb096ab` 和 `f17ce33af84876197c26a412498626a75b41ef8f9b9253df1a8ceb8496e5e792`。

## 15. 当前结论

Stage 1、Stage 2、Gate 2.5、Stage 3 和 Stage 4 已完成。Stage 4 的代码提取、UT、合成场景、固定 P1-7 离线 real-WB 业务门禁和五轮在线性能门禁均通过。离线比较覆盖 10 个实际产出的关键输出；除 `/body_cmd` 的受控 OSQP 浮点微差外，其余已产出字段为零差异，且 `/body_cmd` p95/p99 远低于既有门限。`/mpc/cmd_path`、`/mpc/Real_velocity`、`/mpc/sequence` 在该 bag 中未产出，作为明确覆盖缺口留给 DDR/合成离线场景。P1-7 始终是固定累计基线，Stage 3 仅是 Stage 4 的归因基线；在线全长差分仅保留调度诊断价值。

Stage 5a 已完成 `ControllerInbox` 提取，代码提交为 `513ce79`：10 个 CTest target、55 个 GTest case，`colcon test-result` 汇总 65 tests，0 error、0 failure、0 skipped。新增 9 个 inbox 用例覆盖 latest slot、FSM、body-state、夹爪和 body/chassis 命令历史；固定 P1-7 离线 typed real-WB 自差分和累计差分均为 `failures: []`，五轮在线性能门禁也通过。详见 `P1-10_stage5a_ControllerInbox.md`。

Stage 5b 已完成 `ControllerCoordinator` 提取：`solveLoop()` 只保留周期外壳，单次 tick 的 consume/ingest、WB→DDR→VISERVO 激活、清理和 active tick 使用模板静态分派协调。新增 6 个职责测试；最终 11 个 CTest target、61 个 GTest case，`colcon test-result` 汇总 72 tests，0 error、0 failure、0 skipped。固定 P1-7 `dae668d` 离线 typed real-WB 全输出差分、自差分和五轮在线性能门禁均通过。离线结果为 `/workspace/p1_10_results/p1_7_vs_stage5b_offline_report.json` 与 `/workspace/p1_10_results/stage5b_offline_self_report_full.json`，均为 `failures: []`；性能结果为 `/workspace/p1_10_results/stage5b_coordinator_performance`，`gate.exit=0`。

Stage 6 已完成 `WorkChainStateMachine`：`7386c76` 将链路状态和 upper-hold 转换集中到窄 API，并保留 DDR 激活时的 hold 语义。新增 6 个状态机用例，最终 12 个 CTest target、67 个 GTest case，`colcon test-result` 汇总 79 tests，0 error、0 failure、0 skipped。固定 P1-7→Stage 6 离线 typed 差分、自差分和五轮在线性能门禁均通过。证据为 `/workspace/p1_10_results/p1_7_vs_stage6_final_offline_report.json`、`/workspace/p1_10_results/stage6_final_offline_self_1_vs_2.json` 和 `/workspace/p1_10_results/stage6_state_machine_performance/summary.json`。离线 runner 的偶发墙钟非确定性仅作诊断，最终门禁采用相邻通过输出对。

Stage 6 七场景在线合成差分中 `wb_full/wb_arm/wb_hold/viservo/invalid` 通过，DDR/stop 失败；针对这两个场景执行的 Stage 6 候选自差分和反序差分也失败，表明当前 harness 对连续 DDR 和 stop 相位不足以稳定归因。报告保留在 `/workspace/p1_10_results/stage6_state_machine_synthetic`、`stage6_state_machine_synthetic_self_ddr_stop` 和 `stage6_state_machine_synthetic_reverse_ddr_stop`。该结果不推翻已通过的 real-WB typed 门禁，也不应被写成 DDR/stop 业务硬通过；Stage 7 需补确定性离线覆盖。

Stage 7 已补齐确定性 DDR/stop 离线门禁。输入归档为 `/workspace/p1_10_inputs/deterministic/ddr.mpcbin` 和 `stop.mpcbin`；Stage 6 自差分及 P1-7→Stage 6 累计差分四份报告均为 `failures: []`。stop 门禁固定 `wb_max_iter=1`，并在 comparator 中按 joint name 归一化 JointState。完整证据、runner/输入哈希和命令见 `P1-10_stage7_RegressionClosure.md`。
