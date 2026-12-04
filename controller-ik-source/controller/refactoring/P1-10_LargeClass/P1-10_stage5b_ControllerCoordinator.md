# P1-10 Stage 5b：ControllerCoordinator

**状态**：Stage 5b 已完成本地实现、远端 Release 构建、全量 CTest、固定 P1-7 离线业务门禁和五轮在线性能门禁。

**验证环境**：容器 `9e8356f9265b`，镜像 `rk3588_compile:V1.6`，独立 workspace `/workspace/p1_10_stage5a_ws`。

## 1. 提取边界

`ControllerCoordinator` 接管单次 solve tick 的业务编排：

- odom/body-state/last body command 快照；
- DDR/WB/WB IK/VISERVO slot 的 consume 和 ingest；
- WB → DDR → VISERVO 激活短路顺序；
- `activateIkOverride()` 时点；
- 状态快照和非活动链 pending/holding 清理；
- hold tick 与 active chain tick 调度。

ROS 回调校验、状态机实现、发布流程、急停业务和日志内容仍留在 `MpcController` 或链路类。日志通过静态 lambda 在原时点执行：激活与清理之后、hold/active tick 之前。

## 2. 性能约束

协调器是 `MpcController` 的值成员，`runTick()` 是 header-only 模板：

- 真实链调用保持静态分派，不引入虚函数或 `std::function`；
- 不新增 mutex、heap 对象、消息深拷贝或永久性能埋点；
- 原有 inbox 短临界区、链路内部状态锁和 tick 顺序保持不变；
- `solveLoop()` 只保留周期控制、当前时间、一次 `runTick()` 调用和 sleep。

## 3. UT 证据

新增 `test_controller_coordinator` 6 个 GTest case：

- WB 激活优先并短路 DDR/VISERVO；
- WB `FAILED` 同样短路低优先级链；
- DDR active 清理 WB holding/pending 和 VISERVO pending；
- VISERVO active 清理 WB holding/pending 和 DDR pending；
- 所有 inbox 在激活前 ingest，且只消费一次；
- before-tick 日志时点、hold tick、active tick 顺序不变。

最终 Release 结果：11 个 CTest target、61 个 GTest case；`colcon test-result --verbose` 汇总 72 tests，0 errors，0 failures，0 skipped。

## 4. 离线业务门禁

使用固定累计基线 P1-7 `dae668d`，输入归档为 `/workspace/p1_10_inputs/real_wb.mpcbin`，harness SHA-256 为 `9d9f7d345a33e2dd1677b65665202772b6b8dc826a33842b56003b63c9e928dc`。

- Stage 5b 离线 overlay：`/workspace/p1_10_stage5b_offline`；Release runner SHA-256：`bcd0a8d0461fb7928845ba9a88c6fdb6ed859d25fdc89ca9e0ad190f906b4ad7`。
- 自差分：`/workspace/p1_10_results/stage5b_offline_self_report_full.json`，`failures: []`。
- 固定基线差分：`/workspace/p1_10_results/p1_7_vs_stage5b_offline_report.json`，`failures: []`。
- 10 个实际输出 topic 的 baseline/candidate 帧数完全一致；`/body_cmd` 的数值误差 p95/p99 为 `1.137e-6/9.222e-6`（position）和 `1.423e-5/1.030e-4`（velocity），均低于既有 OSQP 浮点容差；其余字段为零差异。
- 报告 SHA-256：自差分 `f6621b86b1afdd7f0f282c2e772e1f22b1a106de675221ff3c77dcba0c08b740`；固定基线 `2b4417eb1e16c4d4e4b70a0d4d0869ddb3feaa88150b7c99fbf30a0d87aa0a7b`。

## 5. 在线性能门禁

结果目录：`/workspace/p1_10_results/stage5b_coordinator_performance`；五轮顺序为 B-C、C-B、B-C、C-B、B-C，使用真实 bag 的固定 20 s 窗口。

| 指标 | P1-7 baseline | Stage 5b candidate | 结论 |
|---|---:|---:|---|
| CPU p50 | 79.7398% | 79.7370% | 通过 |
| CPU p95 | 109.1636% | 109.1313% | 通过 |
| RSS p50 | 35,536 KiB | 31,680 KiB | 通过 |
| RSS max | 35,804 KiB | 32,124 KiB | 通过 |
| `/body_cmd` period p95 | 20.236837 ms | 20.250066 ms | 通过 |
| `/cmd_vel` period p95 | 20.239515 ms | 20.258052 ms | 通过 |
| `/cmd_vel_stamped` period p95 | 20.241695 ms | 20.236596 ms | 通过 |
| `/wheel_odom` period p95 | 10.077080 ms | 10.072836 ms | 通过 |
| `/wheel_velocity` period p95 | 10.080150 ms | 10.074686 ms | 通过 |

CPU 回退阈值为 5%，RSS 回退阈值为 10%，topic period p95 不超过目标周期的 110%，deadline miss ratio 不超过 0.5%；本轮 `failures: []`，`gate.exit=0`。

## 6. 结论与下一步

Stage 5b 已达到固定 P1-7 累计业务等价、候选自差分和在线性能门禁要求。下一阶段可进入 `WorkChainStateMachine`，但必须保留本报告中的 P1-7 固定基线作为累计门禁；上一阶段仅用于归因。
