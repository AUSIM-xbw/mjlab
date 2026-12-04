# P1-10 Stage 4：ControllerCommandPipeline

**状态**：Stage 4 已完成。固定 P1-7 基线的离线全输出业务门禁通过，在线五轮性能门禁通过；在线全长双节点/同时回放差分仅保留调度诊断价值。跨线程命令历史和夹爪收件箱归入 Stage 5 `ControllerInbox`；底盘死区连续状态继续由发布线程所有者持有。

**归因基线**：Stage 3 `e864de0`。**固定累计基线**：P1-7 `dae668d`。前者用于判断 Stage 4 新增偏差，后者用于判断 P1-10 累计业务等价性。

**验证环境**：容器 `9e8356f9265b`，镜像 `rk3588_compile:V1.6`，workspace `/workspace/ws`，Release。

## 1. 本次职责边界

新增值成员 `ControllerCommandPipeline`，从 `MpcController` 提取四个不依赖 ROS publisher、状态机和跨线程收件箱的发布线程转换：

1. 上肢速度死区；
2. 夹爪归一化位置到电机关节位置的映射；
3. 夹爪 velocity/effort 修正；
4. 未知关节过滤。

`MpcController::publishLoop` 的顺序保持不变：

```text
链路 readControlInto / idle hold
-> recordLastPublishedCommands
-> body-state 锚点更新
-> upper hold 拼接
-> 上肢速度死区             (ControllerCommandPipeline)
-> 外部夹爪收件箱补充        (MpcController)
-> 底盘目标死区 + 4WIS 重解 (MpcController)
-> 夹爪位置映射             (ControllerCommandPipeline)
-> 夹爪 velocity/effort     (ControllerCommandPipeline)
-> 未知关节过滤             (ControllerCommandPipeline)
-> 缺失关节回填             (MpcController)
-> publish
```

本阶段明确未迁移：命令历史 inbox 与 mutex、夹爪 callback/publish 收件箱、`ChassisDeadzoneIK` 的 4WIS 连续舵角历史、WB hold plan 读取和拼接。

边界复审时曾评估把前三组状态继续移入 pipeline，但该方案会使新类同时承担 callback、solve、publish 和 stop callback 的共享状态，重新形成 Large Class，并与 Stage 5 `ControllerInbox` 的职责重复。因此：

- 命令历史和夹爪收件箱放入 Stage 5，与其他 inbox 一并统一所有权和快照 API；
- `ChassisDeadzoneIK` 是发布线程专属、带连续舵角历史的有状态算法，后续如需提取应形成独立 `ChassisDeadzoneController`，不属于纯命令 pipeline；
- WB hold plan 仍属于 WB 链路发布职责，不向控制器 pipeline 迁移。

## 2. 性能与线程约束

- pipeline 是 `MpcController` 值成员，只在构造时 `configure()` 一次；
- 发布热路径没有新增 mutex、虚函数、堆对象或轨迹拷贝；
- pipeline 只保存标量配置和两个既有 atomic 的指针；
- FourWIS、底盘目标死区和 topic 发布逻辑未改变。

## 3. 新增单元测试

新增 `test_controller_command_pipeline`（4 个 GTest case）：

| 用例 | 覆盖的不变量 |
|---|---|
| `AppliesUpperDeadzoneWithoutTouchingChassisOrGripper` | 仅上肢进入死区；底盘、夹爪和 NaN 保留 |
| `MapsOnlyFiniteGripperValues` | 只映射有限夹爪值，普通关节不受影响 |
| `FixesGripperVelocityAndEffortAndNormalizesEffortSize` | 夹爪固定 velocity/effort，非夹爪 effort 为 0 |
| `RemovesUnknownJointsAndKeepsKnownArraysAligned` | 删除未知关节并保持 message 数组对齐 |

首次远端构建发现该独立 target 缺少 `traj_opt` 直接依赖（`mpc_common.h` 间接包含 `traj_anal.h`）；已在 CMake 中显式补全。

## 4. Release 构建与 CTest

Release 构建通过；`9` 个 CTest target、`55 tests`、`0 errors`、`0 failures`、`0 skipped`。

## 5. 全节点差分

首轮七场景结果：`/workspace/p1_10_results/stage4a_pipeline_synthetic`。

- `wb_full`、`wb_arm`、`wb_hold`、`ddr`、`viservo`、`invalid` 通过；
- `stop` 的三路 50 Hz 输出帧数差为 `5.425%`，略高于 5% 门限，数值语义没有报错；
- candidate-vs-candidate 自差分 `stage4a_pipeline_stop_self` 未触发失败；
- 相反启动顺序复跑 `stage4a_pipeline_stop_cf` 时帧数通过，但 `/body_cmd` 语义配对为 `76%`。

失败指标随独立回放顺序变化，且同一候选二进制能出现相同连续值/相位差异。因此不把 `stop` 完整差分写成业务通过，也不放宽阈值；六个确定性场景、职责 UT 和数值转换逻辑均通过。

在线全长真实 bag 的独立双节点回放和同版本自差分均出现随启动顺序变化的输出相位差；该结果归因于 DDS、Executor、三个 wall-clock 线程和 OS 调度，仅作为调度诊断证据。业务等价改由 CDR 保真的离线单线程 runner 判定，固定 P1-7→Stage 4 已通过 typed 全输出差分；相邻 Stage 3→Stage 4 对比仍仅用于归因，不能替代固定累计基线。

## 6. 五轮性能门禁

固定真实 bag `0807_wb_f_xxx4` 的 20 s 窗口，顺序 B-C、C-B、B-C、C-B、B-C。结果：`/workspace/p1_10_results/stage4a_pipeline_performance`。

第 4 轮首次使用 domain 232 且 candidate-first，baseline 被分配到 233；Fast DDS 因端口号过高在 warm-up 退出。日志保留为 `round4.log`，使用安全 domain 重跑为 `round4_retry`。

| 指标（五轮中位数） | P1-7 baseline | Stage 4a candidate | 结论 |
|---|---:|---:|---|
| CPU p50 | 79.8519% | 79.4173% | 无回退 |
| CPU p95 | 109.6391% | 109.1309% | 无回退 |
| RSS p50 | 33,568 KiB | 31,680 KiB | 无回退 |
| RSS max | 34,156 KiB | 31,992 KiB | 无回退 |
| `/body_cmd` p95 | 20.2377 ms | 20.2376 ms | <= 22 ms |
| `/cmd_vel` p95 | 20.2325 ms | 20.2396 ms | <= 22 ms |
| `/cmd_vel_stamped` p95 | 20.2409 ms | 20.2522 ms | <= 22 ms |
| `/wheel_odom` p95 | 10.0649 ms | 10.0649 ms | <= 11 ms |
| `/wheel_velocity` p95 | 10.0745 ms | 10.0744 ms | <= 11 ms |

`summary.json` 的 `failures` 为空。CPU/RSS 门限分别是 +5%/+10%，周期门限为目标周期的 110%，deadline miss ratio 门限为 0.5%。

## 7. 离线全输出业务门禁

### 7.1 输入与复现证据

- 容器：`9e8356f9265b`，镜像：`rk3588_compile:V1.6`。
- 输入归档：`/workspace/p1_10_inputs/real_wb.mpcbin`，13,876 条记录，SHA-256 `7287cde6a304f47af2bab67d5d3b43be23260482cac0c6f4ec3052ceea212db1`。
- manifest：`/workspace/p1_10_inputs/real_wb.mpcbin.manifest.json`，SHA-256 `5879c1af247a37363712ddb1888b33ad72f6a01ec79631c374f80346d6a2d73f`。
- 参数文件：`/workspace/ws/install/mpc_controller/share/mpc_controller/config/MZ2501_V1.0/controller.yaml`，SHA-256 `98d237dc10a49db47532d325077ceba7a32ce2a28468081beccc57452d1efd96`。

执行方式是把同一归档送入 P1-7 与 Stage 4 的临时 overlay runner，再调用 `compare_mpc_offline_outputs.py`。runner 不修改生产节点源码，临时 seam 只关闭后台线程并暴露单步入口。报告路径：

- Stage 4 自差分：`/workspace/p1_10_results/stage4_offline_self_report_full.json`，SHA-256 `b565a2f6f2264f2381314d29efab1452432f93fb33fce6a1e28ffc39dcb096ab`；
- P1-7→Stage 4：`/workspace/p1_10_results/p1_7_vs_stage4_offline_report.json`，SHA-256 `f17ce33af84876197c26a412498626a75b41ef8f9b9253df1a8ceb8496e5e792`。

### 7.2 门禁结果

两份报告均为 `failures: []`。10 个实际产出的关键 topic 帧数和虚拟时间 offset 完全一致：`/body_cmd`、`/cmd_vel`、`/cmd_vel_stamped` 各 24,093；`/mpc/Ref_path` 12,014；`/mpc/Ref_velocity` 1；`/mpc/whole_body_base_path` 1,610；`/mpc_finish_sign` 1,333；`/wheel_odom`、`/wheel_velocity` 各 12,044；`/wheel_odom_path` 21。非数值字段、数组长度/顺序、关节名和状态信号均严格一致。

`/body_cmd` 仅有 OSQP 浮点微差：固定 P1-7→Stage 4 的 position p95/p99 为 `1.1172717773177965e-7` / `7.745947325471514e-6` rad，velocity p95/p99 为 `3.697943503244705e-6` / `1.1352708886558371e-4`，均低于 `0.001/0.005` 和 `0.02/0.15` 门限。输出文件 SHA 只作溯源，不能要求 byte-for-byte 相同。

本 bag 未产出 `/mpc/cmd_path`、`/mpc/Real_velocity`、`/mpc/sequence`；这些 topic 需由 DDR/合成场景覆盖，不能在本次 real-WB 结果中宣称相等。

**Stage 4 最终门禁结论**：固定基线离线业务门禁通过；在线性能门禁通过；在线全长差分仅保留调度诊断价值。Stage 5 可在补充必要的 DDR/合成离线覆盖后继续。
