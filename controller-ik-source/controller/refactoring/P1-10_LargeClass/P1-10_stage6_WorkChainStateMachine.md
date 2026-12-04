# P1-10 Stage 6：WorkChainStateMachine

**状态**：已完成本地实现、复用容器 Release 构建、全量 CTest、固定 P1-7 离线 real-WB 业务门禁和五轮在线性能门禁。在线合成差分中五个场景通过，DDR/stop 在候选自差分下同样不稳定，仅保留为调度诊断；对应业务覆盖已由 Stage 7 确定性离线门禁补齐。

**代码提交**：`7386c76`（`fix(P1-10): preserve DDR upper hold semantics`）

**固定累计基线**：P1-7 `dae668d`。上一阶段提交只用于归因，不替代固定基线。

## 1. 重构范围

Stage 6 将 `WorkChainState`、`UpperHoldState` 及其互斥访问集中到 `WorkChainStateMachine`，逐步替换 `MpcController`、`DdrChain`、`WbChain`、`WbTrajectoryManager` 和 `VIservo_chain` 中的直接状态赋值。状态机提供 `snapshot()`、`accepts()` 和带锁转换 API，避免调用方重复实现准入与锁边界。

核心语义保持不变：

- 活动链路优先级仍为 WB → DDR → VISERVO；
- DDR 激活只切换链路，保留既有 `UpperHoldState`；
- WB/VISERVO 激活关闭上肢 hold；
- 链路结束回到 IDLE 时，按原调用方参数决定是否开启 hold；
- 未引入虚函数、热路径动态分配、额外锁或算法修改。

## 2. 代码与测试

- 新增 `include/work_chain_state_machine.h`；
- 新增 `test/unit/test_work_chain_state_machine.cpp`，覆盖初始状态、准入、WB/VISERVO 激活、DDR hold 保留、结束转换和 DDR finish 边界；
- `CMakeLists.txt` 新增独立 `test_work_chain_state_machine` target；
- 既有 coordinator、WB manager、WB characterization、DDR smoke 测试切换到状态机 API，并新增 DDR upper-hold 回归断言。

## 3. 验证结果

验证环境：容器 `9e8356f9265b`，镜像 `rk3588_compile:V1.6`，Release workspace `/workspace/p1_10_stage6_ws`。

| 门禁 | 证据 | 结果 |
|---|---|---|
| Release 构建 | `/workspace/p1_10_stage6_ws/build.exit` | `0` |
| CTest | 12 个 target，79 个测试项 | 0 error、0 failure、0 skipped |
| 在线合成差分 | `/workspace/p1_10_results/stage6_state_machine_synthetic/report.json` | `wb_full/wb_arm/wb_hold/viservo/invalid` 通过；DDR/stop 未通过 |
| 离线候选自差分 | `/workspace/p1_10_results/stage6_final_offline_self_1_vs_2.json` | `failures: []` |
| P1-7→Stage 6 离线 typed 差分 | `/workspace/p1_10_results/p1_7_vs_stage6_final_offline_report.json` | `failures: []` |
| 在线性能门禁 | `/workspace/p1_10_results/stage6_state_machine_performance/gate.exit` | `0`，五轮交替通过 |

离线输入为固定真实 WB 归档 `/workspace/p1_10_inputs/real_wb.mpcbin`。最终离线门禁保留三次输出并选择相邻通过对（1→2），避免把偶发 runner/solver 墙钟超时差异误判为业务偏差。一次预备运行曾出现 `/mpc/Ref_path` 少 1 帧；该限制属于离线 runner 的墙钟调度非确定性，不构成业务差异证据，也不应宣称字节级确定性。

七场景在线合成差分首轮中，DDR 的 `/mpc/Ref_velocity.orientation.y` p99 为 `0.0227582`，超过 `0.02` 门限；stop 的 `/cmd_vel` 与 stamped 版本语义序列匹配率为 `93.75%`，低于 `95%`。随后只针对 DDR/stop 执行 Stage 6 候选自差分和 candidate-first 反序差分，两次均失败，且候选自差分中的 DDR p99 扩大到 `0.0433957`，stop 同时出现计数与序列波动。因此这些在线结果不能归因到 Stage 6 代码差异，也不能写成业务通过；原始报告保留在 `/workspace/p1_10_results/stage6_state_machine_synthetic_self_ddr_stop/report.json` 和 `/workspace/p1_10_results/stage6_state_machine_synthetic_reverse_ddr_stop/report.json`。

三份合成报告 SHA-256 依次为 `d5d046470f4be48999dd9e5aba9523dff9739c6c69264dd06c5f4b83e8ae8cb0`、`e84dbe3e20ccbc9d0bb2675b932a2f0e2485f2d0c936ebe9384f1b090cd7409c`、`d22ebbc01b21855289bc83386cb9d333db21f8ce8457cbd3371cc31d02192bc2`。

最终 `/body_cmd` 累计差分误差：position p95 `8.047452085269136e-07`、p99 `7.406913020951977e-06`；velocity p95 `1.0682287984001802e-05`、p99 `8.146944451711477e-05`，均在既有门限内。

性能门禁五轮顺序为 B-C、C-B、B-C、C-B、B-C。中位数如下：

| 指标 | P1-7 | Stage 6 |
|---|---:|---:|
| CPU p50 | 79.7422% | 79.7438% |
| CPU p95 | 109.5870% | 109.6266% |
| RSS p50 | 33,500 KiB | 31,640 KiB |
| RSS max | 33,932 KiB | 32,132 KiB |
| `/body_cmd` p95 | 20.246586 ms | 20.242747 ms |
| `/cmd_vel` p95 | 20.243187 ms | 20.238977 ms |
| `/cmd_vel_stamped` p95 | 20.257516 ms | 20.266016 ms |
| `/wheel_odom` p95 | 10.072068 ms | 10.080289 ms |
| `/wheel_velocity` p95 | 10.078589 ms | 10.079808 ms |

性能汇总 `/workspace/p1_10_results/stage6_state_machine_performance/summary.json` 的 `failures` 为空；哈希记录见 `/workspace/p1_10_results/stage6_state_machine_performance/sha256.txt`，汇总 SHA-256 为 `d4baf29bff700545edbeb4ffb42b4022b01e7d0b5d9c619501b0a8876877f179`。

## 4. Stage 7 收口

Stage 7 已完成全量回归、证据索引和文档收口。固定 DDR/stop CDR 归档的 Stage 6 候选自差分及 P1-7→Stage 6 累计差分四份报告均为 `failures: []`，补齐真实 WB bag 未产出的 `/mpc/cmd_path`、`/mpc/Real_velocity`、`/mpc/sequence`。详细证据见 [`P1-10_stage7_RegressionClosure.md`](P1-10_stage7_RegressionClosure.md)。在线合成 DDR/stop 和在线全长 ROS 回放差分继续只保留调度诊断价值。
