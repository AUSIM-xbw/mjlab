# P1-10 Stage 3：WB 轨迹校验与生命周期拆分

## 1. 目标与边界

Stage 3 将 `WbChain` 中两类职责拆为独立对象：

- `WbTrajectoryValidator`：只处理输入消息的结构校验、数值防护、关节归一化、base path 构造和 IK override 校验；
- `WbTrajectoryManager`：只持有 `pending/running/holding`、时间门控、激活、base goal 和 IK override 生命周期。

以下内容明确不迁移：

- MPC/OSQP、活动关节和 QP 顺序仍由 solve thread 中的 `WbChain/WbMpcSolver` 负责；
- `current_plan_`、`hold_plan_` 和 `plan_mutex_` 仍由 `WbChain` 持有；
- `WbCommandPublisher` 仍只在 publish thread 构造命令；
- topic、消息类型、状态机准入顺序、日志语义和发布顺序不变。

## 2. 重构前后职责

```text
重构前
WbChain
├─ 输入轨迹校验与归一化
├─ pending/running/holding
├─ IK override pending/active/apply
├─ MPC 求解编排
├─ plan snapshot
└─ 发布命令转换

Stage 3 后
WbChain
├─ WbTrajectoryValidator  ─ 输入校验/归一化
├─ WbTrajectoryManager    ─ 轨迹与 IK 生命周期
├─ WbMpcSolver            ─ MPC/OSQP
├─ WbCommandPublisher     ─ 发布命令转换
└─ plan snapshot/求解编排仍由门面持有
```

## 3. 线程、锁与性能约束

- validator 在 ROS callback 所在线程被调用，输出 `WbRuntimeData`，不修改状态机；
- manager 的生命周期数据和 IK pending/active 由 solve thread 消费，不新增 mutex；
- WB 激活仍使用原 `state_machine_mutex_`，`running = pending`、deadzone 复位、状态切换、`finish_sign_published_` 复位及 pending/holding 清理保持在同一临界区；
- manager getter 在头文件内联，`tick()` 先做 active IK 指针快检，仅有 override 时进入应用逻辑；
- manager 作为 `WbChain` 值成员持有，避免 heap 对象和指针间接访问；没有逐拍动态分配、轨迹深拷贝、虚函数或永久性能埋点。

## 4. 单元与集成测试

新增职责级测试：

- `test_wb_trajectory_validator`：6 个 case；
- `test_wb_trajectory_manager`：6 个 case。

manager 用例覆盖：

1. pending 的开始时间门控；
2. 底盘轨迹缺失 odom 时丢弃；
3. arm-only 无 odom 激活；
4. base endpoint goal 传递；
5. 状态不匹配时保持 pending；
6. IK override pending→active→一次性应用；
7. 只有成功激活时在原锁区间复位 finish sign。

最终 Release 构建后：8 个 CTest target，42 个 GTest case；`colcon test-result` 汇总 50 tests，0 error、0 failure、0 skipped。

行为验证：

- Stage 3b 初始版本七个合成场景全部通过；
- 最终锁边界修正后，受影响的 `wb_full`、`wb_arm`、`wb_hold` 再次全部通过；
- 真实 bag 和 `stop` 场景在独立回放中会出现运行相位差；candidate-vs-candidate 自差分可复现，因此保留为测试方法非确定性证据，不修改业务阈值。

## 5. 性能门禁

使用真实 bag 前 20 秒，按 `B-C、C-B、B-C、C-B、B-C` 顺序执行五轮：

- `/proc/<pid>/stat` 每 100 ms 采样 CPU/RSS；
- 统计 `/body_cmd`、`/cmd_vel`、`/cmd_vel_stamped`、`/wheel_odom`、`/wheel_velocity` 周期；
- 跨轮取中位数；CPU 回退门限 5%，RSS 10%，20 Hz topic p95 22 ms，100 Hz topic p95 11 ms，miss ratio 0.5%。

最终门禁以远端 `summary.json` 为准，不在生产代码增加计时埋点。

最终值成员/inline 版本的五轮中位数：

| 指标 | baseline | candidate |
|---|---:|---:|
| CPU p50 | 79.7324% | 79.7292% |
| CPU p95 | 99.6671% | 99.6687% |
| RSS p50 | 33,424 KiB | 33,688 KiB |
| RSS max | 33,920 KiB | 33,964 KiB |
| `/body_cmd` p95 | 20.2905 ms | 20.2170 ms |
| `/wheel_odom` p95 | 10.0838 ms | 10.0856 ms |

汇总失败列表为空。提取过程中的指针持有版本曾触发 CPU p95 采样档位翻转；改为值成员并恢复 inline wrapper 后，最终精确版本复验通过。

## 6. 证据路径

- 构建 workspace：`/workspace/ws`；
- 最终 WB 合成差分：`/workspace/p1_10_results/stage3b_manager_wb_synthetic_post_lock_final`；
- 七场景运行：`/workspace/p1_10_results/stage3b_manager_synthetic_final`；
- `stop` 自差分：`/workspace/p1_10_results/stage3b_manager_stop_self`；
- 20 秒真实差分：`/workspace/p1_10_results/stage3b_manager_real_short_final`；
- 20 秒真实自差分：`/workspace/p1_10_results/stage3b_manager_real_self_short`；
- 中间九轮性能诊断：`/workspace/p1_10_results/stage3b_manager_performance_post_lock_final`；
- 最终值成员/inline 五轮性能：`/workspace/p1_10_results/stage3b_manager_performance_inline_final`。

## 7. 结论

Stage 3 解决了 `WbChain` 同时承担输入校验和轨迹生命周期的职责混杂。拆分后 solver、plan 和 publisher 的线程所有权没有变化，锁边界保持一致，职责级 UT、WB 全节点差分与性能门禁用于防止后续重构破坏该边界。
