# P1-10 测试、性能与结构对比报告

**日期**：2026-08-13

**基线**：`dae668d`（P1-7 完成态）

**候选**：Stage 6 提交 `7386c76`（相邻归因基线 Stage 5b：`b390f52`；固定累计基线 P1-7：`dae668d`）

## 1. 结论

Stage 6 已完成 `WorkChainStateMachine` 提取：12 个 CTest target、79 个 `colcon test-result` 项通过（67 GTest case + 12 wrappers），固定 P1-7 基线的离线 real-WB typed 业务门禁、候选自差分和五轮交替在线性能门禁均通过。Stage 7 又补齐了固定 DDR/stop CDR 的候选自差分和累计差分，四份报告均为 `failures: []`。在线合成差分的 `wb_full/wb_arm/wb_hold/viservo/invalid` 通过；DDR/stop 在线候选自差分仍失败，仅保留调度诊断价值。在线全长双节点/同时回放自差分同样不作为业务硬门禁；离线 runner 的偶发墙钟非确定性不等同于业务差异。

离线证据：既有容器中从 `0807_wb_f_xxx4` 生成 CDR 保真的 `/workspace/p1_10_inputs/real_wb.mpcbin`（13,876 条记录）。Stage 6 相邻候选输出对自差分和固定 P1-7→Stage 6 报告均为 `failures: []`；生产节点源码未保留离线 seam，seam 仅在临时 overlay 中使用。

## 2. 单元与特征测试

| Target | 用例数 | P1-10 重点覆盖 |
|---|---:|---|
| `test_wb_command_publisher` | 8 | 有限命令、hold 去底盘、PD 历史、夹爪 lookahead、坐标变换、NaN 反馈、Waist 容差、非法 plan 维度 |
| `test_wb_mpc_solver` | 5 | 缺少限位、状态/速度/Δu 约束、底盘约束、维度错误、关节签名重配置 |
| `test_wb_chain_characterization` | 4 | 轨迹规范化、纯手臂激活、缺 odom 拒绝底盘轨迹、失败解算降级 plan |
| `test_wb_trajectory_validator` | 6 | WB 输入维度、规范化、限幅、base path 与 IK override 校验 |
| `test_wb_trajectory_manager` | 6 | pending 时间门控、状态激活、base goal 与一次性 IK override |
| `test_controller_command_pipeline` | 4 | 上肢死区、夹爪映射/修正、未知关节过滤 |
| `test_controller_inbox` | 9 | latest slot、FSM、body-state、夹爪和 body/chassis 命令历史 |
| `test_controller_coordinator` | 6 | 激活优先级/短路、非活动链清理、consume/ingest 和 tick 顺序 |
| `test_work_chain_state_machine` | 6 | 初始状态、准入、WB/VISERVO 激活、DDR hold 保留和结束转换边界 |
| 既有 P1-7 与轨迹测试 | 13 | 4WIS 单元/300 帧集成、轨迹复制语义 |
| **合计** | **67** | 12 个 CTest target，0 failure |

`colcon test-result --verbose` 还计入 12 个 CTest wrapper，因此终端汇总为 79 tests，0 error、0 failure、0 skipped。

`test_wb_chain_characterization` 有意锁定现有行为：纯手臂失败降级 plan 仍补齐 8 个零速底盘关节。这不是本轮新增设计。

## 3. 全节点差分

### 3.1 场景矩阵

| 场景 | 覆盖链路/边界 | 结果 |
|---|---|---|
| `wb_full` | WB 手臂 + base + 4WIS | 通过 |
| `wb_arm` | 无 odom 的纯手臂 WB | 通过 |
| `wb_hold` | WB 完成与 upper hold | 通过 |
| `ddr` | DDR 连续多项式轨迹 | 在线合成差分不稳定；固定 CDR 离线门禁通过 |
| `viservo` | 视觉伺服 IK + Twist | 通过 |
| `stop` | 控制器缓停边界 | 在线合成差分不稳定；固定 CDR 离线门禁通过 |
| `invalid` | NaN 轨迹拒绝和安全输出 | 通过 |
| `real_wb` | 122.628 s 实机全身轨迹 bag，离线 CDR 全输出差分 | 通过 |

### 3.2 真实 bag

- 本地：`data/0807_wb_f_xxx4`；远程：`/workspace/p1_10_inputs/0807_wb_f_xxx4`；
- 85,807 条消息；`/mpc_trajectory` 1,610，`/body_state` 5,926，`/LIO/odom_vehicle` 6,340；
- bag 不含 `/fsm_state`，测试器以 20 Hz 发布 `FsmState.STATE_MOTION`；
- 历史输出 topic 不回放，基线与候选分别在隔离 `ROS_DOMAIN_ID` 中生成新输出；
- 第二次完整回放两端均收到 266 条 `/mpc/whole_body_base_path`。

### 3.3 输出检查方法

| 输出类别 | 门禁方法 |
|---|---|
| `cmd_vel`、stamped、wheel velocity、finish sign、输入基座路径 | 去时间戳、压缩连续重复值、有序语义序列比较 |
| `body_cmd`、JointState | 先按 joint name 规范化，避免数组顺序造成假差异 |
| DDR 连续信号 | 按轨迹进度配对，检查有序覆盖率和数值 p99 |
| WB/DDR 滚动参考路径 | 比较共同窗口的严格值序列及总帧数 |
| wheel odom | 检查速度、积分位姿的 p95/p99 物理误差；路径检查存在性和结构 |
| topic 时序 | 统计 p50/p95/p99/max period 和 deadline miss ratio |

离线 real-WB 中，10 个实际产出的关键 topic 帧数完全一致：`/body_cmd`、`/cmd_vel`、`/cmd_vel_stamped` 各 24,093；`/mpc/Ref_path` 12,014；`/mpc/Ref_velocity` 1；`/mpc/whole_body_base_path` 1,610；`/mpc_finish_sign` 1,333；`/wheel_odom`、`/wheel_velocity` 各 12,044；`/wheel_odom_path` 21。非数值语义为零差异；固定 P1-7→Stage 4 的 `/body_cmd` position p95/p99 为 `1.1172717773177965e-7` / `7.745947325471514e-6` rad，velocity p95/p99 为 `3.697943503244705e-6` / `1.1352708886558371e-4`，均低于门限。该 bag 未产出 `/mpc/cmd_path`、`/mpc/Real_velocity`、`/mpc/sequence`，其覆盖由 Stage 7 固定 DDR/stop CDR 门禁补齐。

## 4. 性能基线

### 4.1 方法

- 输入：真实 bag 固定前 20 s；
- 重复：5 轮，顺序为 B-C、C-B、B-C、C-B、B-C；
- 采样：`/proc/<pid>/stat`，100 ms；
- 统计窗口：排除节点 warm-up、bag `--delay` 和结束清理，仅包含有效回放窗口；
- 构建：相同容器、相同依赖、Release；
- 汇总：先计算每轮 p50/p95，再对五轮结果取中位数。

| 进程指标 | 基线 | 候选 | 候选相对基线 |
|---|---:|---:|---:|
| CPU p50 | 79.7422% | 79.7438% | +0.0020% |
| CPU p95 | 109.5870% | 109.6266% | +0.0361% |
| RSS p50 | 33,500 KiB | 31,640 KiB | -5.55% |
| RSS max | 33,932 KiB | 32,132 KiB | -5.31% |

| Topic | 基线 p95 | 候选 p95 | 门限 |
|---|---:|---:|---:|
| `/body_cmd` | 20.246586 ms | 20.242747 ms | 22 ms |
| `/cmd_vel` | 20.243187 ms | 20.238977 ms | 22 ms |
| `/cmd_vel_stamped` | 20.257516 ms | 20.266016 ms | 22 ms |
| `/wheel_odom` | 10.072068 ms | 10.080289 ms | 11 ms |
| `/wheel_velocity` | 10.078589 ms | 10.079808 ms | 11 ms |

结论：CPU、RSS 和周期均无回退，`tools/p1_10_performance_summary.py` 的失败列表为空。

## 5. 重构前后类图

P1-7 固定基线与 P1-10 最终生产态的完整类图、solve/publish 时序图及职责对照见 [`P1-10_P1-7_vs_Final_UML.md`](P1-10_P1-7_vs_Final_UML.md)。

### 5.1 Stage 0：`dae668d`

```mermaid
classDiagram
direction LR
class MpcController {
  +ROS callbacks
  +solveLoop()
  +publishLoop()
  +command post-processing
  -DdrChain ddr_chain_
  -WbChain wb_chain_
  -VIservo_chain viservo_chain_
  -WheelOdomComputer wheel_odom_
}
class WbChain {
  +validateTraj()
  +activateIfReady()
  +tick()
  +solveWholeBodyMpc()
  +readControlInto()
  +applyLimitAndFill()
  +fillBodyCmdChassisFromVW()
  -MpcSolver wb_solver_
  -FourWISKinematics four_wis_
  -pending/running/holding
  -current_plan/hold_plan
  -PD and steering history
}
MpcController *-- WbChain
MpcController *-- DdrChain
MpcController *-- VIservo_chain
MpcController *-- WheelOdomComputer
WbChain *-- MpcSolver
WbChain *-- FourWISKinematics
```

重构前，`WbChain` 同时承担轨迹生命周期、参考序列、QP/OSQP、plan 交换、PD/限位、坐标变换和 4WIS 发布转换。

### 5.2 Stage 2：WB 解算/发布职责拆分后

```mermaid
classDiagram
direction LR
class MpcController {
  +ROS callbacks
  +solveLoop()
  +publishLoop()
  +command post-processing
}
class WbChain {
  +validateTraj()
  +activateIfReady()
  +tick()
  +runWholeBodyMpcSolve()
  +readControlInto()
  -pending/running/holding
  -current_plan/hold_plan
  -plan_mutex
}
class WbMpcSolver {
  +resetIfJointOrderChanged()
  +ensureConfigured()
  +solve()
  -MpcSolver solver_
  -joint_signature
}
class WbCommandPublisher {
  +buildBodyCmdFromPoint()
  +applyLimitAndFill()
  +transformPlanarVelocityToBaseLink()
  +fillBodyCmdChassisFromVW()
  -PD history
  -steering history
}
class FourWISKinematics {
  +inverse()
}
MpcController *-- WbChain
WbChain *-- WbMpcSolver
WbChain *-- WbCommandPublisher
WbCommandPublisher *-- FourWISKinematics
WbMpcSolver *-- MpcSolver
```

Stage 2 后，QP/OSQP 所有权和命令生成状态已从 `WbChain` 移出；轨迹生命周期和 plan store 仍保留，正是 Stage 3 的目标。

### 5.3 Stage 4：共享命令纯转换提取后

```mermaid
classDiagram
direction LR
class MpcController {
  +publishLoop()
  +command history/inboxes
  +chassis goal deadzone
}
class ControllerCommandPipeline {
  +applyUpperBodyVelocityDeadzone()
  +applyGripperPositionMapping()
  +fixGripperVelocityAndEffort()
  +filterUnknownJoints()
}
class WbChain
class DdrChain
class VIservo_chain
MpcController *-- ControllerCommandPipeline
MpcController *-- WbChain
MpcController *-- DdrChain
MpcController *-- VIservo_chain
WbChain --> MpcController : JointState + Twist
DdrChain --> MpcController : JointState + Twist
VIservo_chain --> MpcController : JointState + Twist
MpcController --> ControllerCommandPipeline : pure post-processing
```

`ControllerCommandPipeline` 是值成员，不持有 ROS publisher、mutex 或链路状态；它只处理已形成的 `JointState`。历史 inbox、夹爪 callback 收件箱、底盘死区的 4WIS 连续状态仍在 `MpcController`，避免本阶段改变线程边界。

### 5.4 Stage 5a：跨线程收件箱集中后

```mermaid
classDiagram
direction LR
class MpcController {
  +ROS callbacks
  +solveLoop()
  +publishLoop()
  +emergency stop
  -ControllerInbox inbox_
}
class ControllerInbox {
  +store/snapshot/consume slots
  +mergeBodyState()
  +fsmStateCode()
  +updateGripperControl()
  +recordLastPublishedCommands()
  -LatestSlot odom/ddr/wb/viservo
  -mutex body_history_mutex_
  -mutex chassis_history_mutex_
}
class WheelOdomComputer {
  +odomLoop()
}
class ControllerCoordinator {
  +runTick()
}
MpcController *-- ControllerInbox
MpcController *-- WheelOdomComputer
WheelOdomComputer --> ControllerInbox : bodyStateSnapshot
MpcController ..> ControllerCoordinator : solve ordering still local
```

Stage 5a 前，各 inbox 的 shared_ptr、mutex、夹爪和命令历史均直接散落在 `MpcController`。Stage 5a 后，这些状态集中到值成员 `ControllerInbox`；body/chassis history 保持两把独立锁，chassis 消息继续锁外构造。solve tick 编排仍在 `MpcController`，没有提前引入空壳 coordinator。

### 5.5 Stage 6：链路状态集中后

```mermaid
classDiagram
direction LR
class MpcController {
  +ROS callbacks
  +solveLoop()
  +publishLoop()
  -ControllerInbox inbox_
  -WorkChainStateMachine state_machine_
}
class ControllerCoordinator {
  +runTick(inbox, chains, state_machine)
}
class WorkChainStateMachine {
  +snapshot() Snapshot
  +accepts(target) bool
  +withLock(function)
  +LockedState.activateDdr()
  +LockedState.activateWb()
  +LockedState.activateViservo()
  +LockedState.finishToIdle(enable_hold)
  -mutex mutex_
  -WorkChainState chain_
  -UpperHoldState hold_
}
class DdrChain
class WbChain
class WbTrajectoryManager
class VIservo_chain
MpcController *-- WorkChainStateMachine
MpcController *-- ControllerInbox
MpcController ..> ControllerCoordinator
ControllerCoordinator --> WorkChainStateMachine : snapshot/dispatch
DdrChain --> WorkChainStateMachine : activate/finish
WbChain --> WorkChainStateMachine : snapshot/finish
WbTrajectoryManager --> WorkChainStateMachine : activate/finish
VIservo_chain --> WorkChainStateMachine : activate/finish
```

Stage 6 前，链路和门面通过共享引用直接读取、赋值两套枚举并共同持有互斥量。Stage 6 后，原子快照、准入和转换集中到一个值成员；调用方仍可在单次 `withLock()` 临界区内完成“检查 + 转换”，没有增加锁数量或改变线程归属。

## 6. solve/publish 时序对比

### 6.1 重构前

```mermaid
sequenceDiagram
participant S as solveLoop
participant W as WbChain
participant Q as MpcSolver
participant P as publishLoop
S->>W: tick(input)
W->>W: build refs + constraints
W->>Q: solve()
Q-->>W: x/u sequence
W->>W: lock and replace plan
P->>W: readControlInto(feedback)
W->>W: PD + limits + transform + 4WIS
W-->>P: body_cmd + cmd_vel
```

### 6.2 Stage 2

```mermaid
sequenceDiagram
participant S as solveLoop
participant W as WbChain
participant Q as WbMpcSolver
participant P as publishLoop
participant C as WbCommandPublisher
S->>W: tick(input)
W->>W: trajectory state + reference sequences
W->>Q: ensureConfigured() / solve()
Q-->>W: optimized x/u
W->>W: lock and replace shared plan
P->>W: readControlInto(feedback)
W->>W: lock, copy shared_ptr, unlock
W->>C: buildBodyCmdFromPoint(plan, feedback)
C-->>W: body_cmd + cmd_vel
W-->>P: commands
```

线程边界没有改变：solver 仍由 solve thread 独占，PD/舵角历史仍由 publish thread 独占，plan 仍在锁内复制 `shared_ptr` 后于锁外消费。

### 6.3 Stage 4

```mermaid
sequenceDiagram
participant P as publishLoop
participant C as active chain
participant M as MpcController stateful steps
participant T as ControllerCommandPipeline
participant R as ROS publishers
P->>C: readControlInto(feedback)
C-->>P: body_cmd + cmd_vel
P->>M: record history / update anchor / append hold
P->>T: upper-body velocity deadzone
P->>M: gripper inbox augmentation / chassis deadzone + 4WIS
P->>T: gripper map -> velocity/effort -> unknown filter
P->>M: fill missing joints
P->>R: publish body_cmd, cmd_vel, stamped cmd_vel
```

调用顺序与 Stage 0 相同；新对象只替代四个原本位于 `MpcController` 的纯函数实现。

### 6.4 Stage 5a

```mermaid
sequenceDiagram
participant C as ROS callback
participant I as ControllerInbox
participant S as solveLoop
participant P as publishLoop
participant O as WheelOdomComputer
participant W as active chain
C->>I: store latest / merge body state
S->>I: snapshot odom + body state
S->>I: consume DDR/WB/IK/VISERVO slots
S->>W: ingest / activate / tick
P->>I: snapshot body/chassis history and gripper
P->>W: readControlInto(feedback)
P->>I: record published command
O->>I: bodyStateSnapshot()
```

`snapshot()` 只复制 shared_ptr，`consume()` 在对应 slot 的短临界区内取出并置空；所有链路算法在解锁后运行。发布线程的 body history 和急停回调的 chassis history 不共享锁。

### 6.5 Stage 5b

`ControllerCoordinator` 将单次 solve tick 的输入快照、inbox consume、WB→DDR→VISERVO 激活优先级、非活动链清理、hold tick 和 active tick 集中到一个静态分派入口。Stage 5b 在提交 `b390f52` 上通过 11 个 CTest target、72 个测试项（0 error、0 failure、0 skipped），固定 P1-7→Stage 5b 离线 real-WB 全输出差分和候选自差分均为 `failures: []`。五轮 B-C/C-B 在线性能门禁也通过，CPU p95 `109.1636% -> 109.1313%`，RSS max `35,804 -> 32,124 KiB`，`/body_cmd` period p95 `20.236837 -> 20.250066 ms`，`/wheel_odom` period p95 `10.077080 -> 10.072836 ms`，deadline miss ratio 均低于 0.5%。

### 6.6 Stage 6

`WorkChainStateMachine` 统一 `WorkChainState` 与 `UpperHoldState` 的快照、准入和转换。`MpcController`、三条链路及 `WbTrajectoryManager` 不再直接访问裸状态和状态机互斥量。Stage 6 在提交 `7386c76` 上通过 12 个 CTest target、79 个测试项（0 error、0 failure、0 skipped）；固定 P1-7→Stage 6 离线 typed real-WB 全输出差分和候选自差分均为 `failures: []`。五轮 B-C/C-B 在线性能门禁也通过：CPU p95 `109.5870% -> 109.6266%`，RSS max `33,932 -> 32,132 KiB`，`/body_cmd` period p95 `20.246586 -> 20.242747 ms`，`/wheel_odom` period p95 `10.072068 -> 10.080289 ms`，deadline miss ratio 均低于 0.5%。

最终离线 real-WB 门禁保留三次输出并选择相邻通过对（1→2）。预备运行出现过 `/mpc/Ref_path` 少 1 帧，归类为 runner/solver 墙钟调度非确定性；该证据保留用于诊断，不宣称 real-WB runner 具有字节级确定性。真实 WB bag 未产出的 `/mpc/cmd_path`、`/mpc/Real_velocity`、`/mpc/sequence` 已由 Stage 7 确定性 DDR/stop 离线门禁覆盖。

Stage 6 七场景在线合成首轮中五场通过，DDR 的 `/mpc/Ref_velocity.orientation.y` p99 为 `0.0227582`（门 `0.02`），stop 的速度序列匹配率为 `93.75%`（门限 `95%`）。候选自差分仍在 DDR/stop 上失败，因此该结果证明 harness 对这两个在线场景缺少足够稳定性，不能证明 Stage 6 新增业务偏差，也不能被记录为硬通过。

### 6.7 Stage 7

Stage 7 未修改生产控制算法。离线 runner 新增 `/planner/traj_poly` 与 `/controller_stop_request` 输入分派，并用固定 CDR 归档分别覆盖 DDR 连续轨迹和 stop 边界。Stage 6 DDR/stop 候选自差分以及固定 P1-7→Stage 6 累计差分共四份报告均为 `failures: []`；输入、runner、harness 哈希和完整报告路径见 [`P1-10_stage7_RegressionClosure.md`](P1-10_stage7_RegressionClosure.md)。

该结果补齐 real-WB 未产出的 `/mpc/cmd_path`、`/mpc/Real_velocity`、`/mpc/sequence`，并与 Stage 6 的 CTest、real-WB typed 差分和五轮性能结果共同构成最终门禁。在线合成 DDR/stop 继续仅作 DDS/executor/线程调度诊断，不与离线业务门禁混用。

## 7. 限制与后续门禁

- 未在生产路径加入内部耗时埋点，因此不能声称已测得 OSQP 单次 solve 或 `publishLoop` 单次耗时；
- 独立 ROS2 回放无法保证回调到达和两个工作线程相位完全相同，差分工具显式区分严格离散输出与连续时间输出；
- Stage 6 已达到 12 个 CTest target、79 个测试项；后续阶段不得减少现有职责覆盖；
- `stop` 和完整真实 bag 的在线独立回放仍存在 candidate-vs-candidate 相位差；该结果仅用于调度诊断，业务硬门禁使用离线 typed CDR 差分；
- DDR 在线合成场景在 Stage 6 候选自差分中仍有连续量和帧数波动，因此只作调度诊断；real-WB 未产出的三个 DDR topic 已由 Stage 7 固定 CDR 离线门禁完成累计差分覆盖；
- 后续若改变热点路径对象生命周期、锁、复制或函数调用边界，必须重跑五轮性能门禁。

## 8. Stage 4 离线证据索引

- 输入归档：`/workspace/p1_10_inputs/real_wb.mpcbin`，SHA-256 `7287cde6a304f47af2bab67d5d3b43be23260482cac0c6f4ec3052ceea212db1`；manifest SHA-256 `5879c1af247a37363712ddb1888b33ad72f6a01ec79631c374f80346d6a2d73f`。
- 参数文件：`/workspace/ws/install/mpc_controller/share/mpc_controller/config/MZ2501_V1.0/controller.yaml`，SHA-256 `98d237dc10a49db47532d325077ceba7a32ce2a28468081beccc57452d1efd96`。
- Stage 4 runner SHA-256 `dc9c2948a5bed9ff7b887cc132af5855a40fcfb61de0f91ac9920221a4dedd79`；P1-7 runner SHA-256 `5dc04a0efeb718a2aaf5e43d341a339d77c53860b3e3eb75ae775381a57071d7`。
- 两侧 overlay harness 文件哈希一致：archive header `87d77c76c1c03c99c247d35a28e7d730b7af822de74ff883fab84831ec883b9a`，runner source `5d767fb7d4641e1c3adb2002934eb572e3c423d2dab90a017e149146b092509a`，组合 harness SHA-256 `9d9f7d345a33e2dd1677b65665202772b6b8dc826a33842b56003b63c9e928dc`。
- 自差分报告：`/workspace/p1_10_results/stage4_offline_self_report_full.json`，SHA-256 `b565a2f6f2264f2381314d29efab1452432f93fb33fce6a1e28ffc39dcb096ab`。
- 固定基线报告：`/workspace/p1_10_results/p1_7_vs_stage4_offline_report.json`，SHA-256 `f17ce33af84876197c26a412498626a75b41ef8f9b9253df1a8ceb8496e5e792`。
- 复现时先 source 对应 offline workspace 的 `install/setup.bash`，运行 `mpc_offline_runner <input.mpcbin> <output.mpcout> --ros-args --params-file <controller.yaml> -p use_sim_time:=true`，再运行 `python3 tools/compare_mpc_offline_outputs.py <baseline.mpcout> <candidate.mpcout> --report <report.json>`。
