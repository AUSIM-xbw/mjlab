# P1-10 Stage 5a：ControllerInbox

**状态**：Stage 5a 已完成。Release 构建、全量 CTest、固定 P1-7 离线业务门禁和五轮在线性能门禁均通过。

**验证环境**：容器 `9e8356f9265b`，镜像 `rk3588_compile:V1.6`，独立 workspace `/workspace/p1_10_stage5a_ws`。

## 1. 目标与边界

Stage 5a 只提取跨回调/解算/发布线程共享输入的收件箱和命令历史，不迁移 solve tick 的链路选择、激活顺序或状态机转换。`MpcController` 仍保留 ROS 回调校验、链路调用、发布顺序、急停业务和状态机门控。

`ControllerInbox` 负责：

- latest-wins 的 odom、DDR/WB pending、WB IK override 和 VISERVO 输入 slot；
- body-state 增量合并和只读快照；
- FSM 最新状态码快照；
- 夹爪增量更新、限幅、未知关节过滤和 NaN velocity 归零；
- 已发布 body/chassis 命令历史及 body-state 延迟信任。

## 2. 线程与锁不变量

- 每个 latest slot 保持独立 mutex，`consume()` 取出并置空，`snapshot()` 不消费；
- body history 使用 `body_history_mutex_`，chassis history 使用 `chassis_history_mutex_`，两类消费者不会互相阻塞；
- chassis 消息在锁外构造，只在最终 shared_ptr 替换时持有短临界区；
- body-state 使用 copy-on-write，回调完成后以新 shared_ptr 替换，读取线程只持有快照；
- 未在热点路径增加虚函数、永久埋点或链路算法锁。

## 3. 代码变更

- 新增 `include/controller_inbox.h` 和 `src/controller_inbox.cpp`；
- `MpcController` 的回调、solve-loop 前半段、命令历史、夹爪处理和急停输入改用 inbox API；
- `WheelOdomComputer` 通过 `ControllerInbox::bodyStateSnapshot()` 读取反馈；
- `CMakeLists.txt` 将 inbox 加入生产 target，并新增 `test_controller_inbox`；
- 离线 overlay 冒烟确认 `src/controller_inbox.cpp` 自动进入 `mpc_offline_runner` target。

## 4. UT 与远端证据

`test_controller_inbox` 共 9 个 GTest case，覆盖 latest-wins/consume、slot 独立性、snapshot 非消费、FSM overwrite/read、body-state merge、夹爪更新、body/chassis 历史分离和反馈延迟信任。

精确代码提交：`513ce79bf19640ee07ee40f438dc943eca5fa7db`。

最终 Release 结果：

- 10 个 CTest target；
- 55 个 GTest case；
- `colcon test-result --verbose`：65 tests，0 errors，0 failures，0 skipped；
- `test_controller_inbox`：9/9 passed；
- 构建日志：`/workspace/p1_10_stage5a_ws/build.log`；
- 测试日志：`/workspace/p1_10_stage5a_ws/test.log`。

## 5. 离线业务门禁

候选离线 overlay：`/workspace/p1_10_stage5a_offline`，与 P1-7 `dae668d` 使用同一 harness，`harness_sha256` 为 `9d9f7d345a33e2dd1677b65665202772b6b8dc826a33842b56003b63c9e928dc`。候选 runner SHA-256 为 `fb815ee1c453410156d72cb09fed790548ed4435afcffb65a62b4f099f57a814`。

- 输入：`/workspace/p1_10_inputs/real_wb.mpcbin`，SHA-256 `7287cde6a304f47af2bab67d5d3b43be23260482cac0c6f4ec3052ceea212db1`；
- 固定 P1-7 输出 SHA-256：`5298408d29ef0c9d8e2a5c733b5a89f5c21338c508fae03ca781670cdfc94841`，与既有记录一致；
- Stage 5a 自差分和 P1-7→Stage 5a 报告均为 `failures: []`，报告 SHA-256 均为 `b571d096321fff9165cb048abf2bf574ee16178296de1e432baa284642fcaacd`；
- 10 个实际产出 topic 的帧数一致，且所有已比较字段为零数值差异；例如 `/body_cmd`、`/cmd_vel`、`/cmd_vel_stamped` 各 24,093 帧，`/wheel_odom` 和 `/wheel_velocity` 各 12,044 帧。

## 6. 在线性能门禁

真实 bag 前 20 s，B-C、C-B、B-C、C-B、B-C 五轮交替；汇总目录为 `/workspace/p1_10_results/stage5a_inbox_performance`，`summary.json` SHA-256 为 `ecd2d4e4e4e9d0410e56141d49598e94c43aeb586e92cbb3fa657be44e10d6ea`，`failures: []`。

| 指标（五轮中位数） | P1-7 | Stage 5a | 结论 |
|---|---:|---:|---|
| CPU p50 | 79.7712% | 79.7279% | 无回退 |
| CPU p95 | 109.6225% | 99.6855% | 无回退 |
| RSS p50 | 31,696 KiB | 33,756 KiB | +6.50%，门限内 |
| RSS max | 32,136 KiB | 34,052 KiB | +5.96%，门限内 |
| `/body_cmd` p95 | 20.2619 ms | 20.2283 ms | 22 ms 门限内 |
| `/cmd_vel` p95 | 20.2740 ms | 20.2310 ms | 22 ms 门限内 |
| `/cmd_vel_stamped` p95 | 20.2894 ms | 20.2563 ms | 22 ms 门限内 |
| `/wheel_odom` p95 | 10.0768 ms | 10.0832 ms | 11 ms 门限内 |
| `/wheel_velocity` p95 | 10.0785 ms | 10.0879 ms | 11 ms 门限内 |

在线全长差分继续只作调度诊断。Stage 5b `ControllerCoordinator` 可以开始。
