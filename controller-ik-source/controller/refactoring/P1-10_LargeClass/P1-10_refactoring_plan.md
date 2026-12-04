# P1-10 重构实施计划：拆解 MpcController 与 WbChain

## 1. 目标

解决 `MpcController` 和 `WbChain` 的 Large Class、Long Function、职责混杂和状态所有权分散问题，同时满足以下硬约束：

- 业务逻辑和 ROS topic 行为不变；
- solve 100 Hz、publish 200 Hz、wheel odom 100 Hz 的周期不变；
- OSQP 继续由解算线程独占；
- 舵轮连续性和 PD 历史继续由发布线程独占；
- 不在热点路径新增虚调用、互斥锁、深拷贝或逐拍动态分配；
- 保留 `plan_mutex_` 下复制 `shared_ptr`、锁外消费只读 plan 的交换语义；
- 保持 `MpcController::publishLoop` 的命令后处理顺序不变；
- 每一阶段形成可独立编译、测试和回滚的 Git 提交。

## 2. 目标结构

```text
MpcController
├── ControllerInbox
├── ControllerCoordinator
├── WorkChainStateMachine
├── ControllerCommandPipeline
├── DdrChain
├── WbChain
│   ├── WbTrajectoryValidator
│   ├── WbTrajectoryManager
│   ├── WbMpcSolver
│   ├── WbPlanStore
│   └── WbCommandPublisher
├── VIservo_chain
└── WheelOdomComputer
```

该结构是职责方向，不要求一次性引入全部类。只有当提取能减少真实复杂度并且存在明确线程所有权时才创建新对象。

## 3. 不变量

### 3.1 状态机

- 实际激活优先级保持为 `WB -> DDR -> VISERVO`；
- `WorkChainState` 和 `UpperHoldState` 的转换条件、顺序和日志语义不变；
- 在状态机集中之前，链路仍使用当前锁和引用，不在中间阶段混用两套所有权模型。

### 3.2 解算线程

- `pending_`、`running_`、`holding_` 的提升和清理规则不变；
- `wb_solver_`、QP 中间量和关节签名保持 solve-thread exclusive；
- OSQP 创建、reset、warm start、迭代和失败降级顺序不变；
- 提取函数优先使用引用或只读 view，不复制 Eigen 大矩阵和轨迹。

### 3.3 发布线程

- `current_plan_` / `hold_plan_` 仍由 `WbChain` 持有；
- 发布线程在原 `plan_mutex_` 下取得 `shared_ptr` 快照后立即解锁；
- 上肢 PD、限位、夹爪 lookahead、4WIS、舵角历史的执行顺序不变；
- `MpcController` 后处理顺序保持：

```text
record last command
-> upper hold augmentation
-> upper-body velocity deadzone
-> gripper augmentation
-> chassis goal deadzone
-> gripper position mapping
-> gripper velocity/effort fix
-> unknown-joint filter
-> missing-joint fill
-> publish
```

## 4. 实施阶段

| 阶段 | 内容 | 当前状态 | 进入下一阶段的条件 |
|---|---|---|---|
| Stage 0 | 固化分支、基线、依赖版本和远端独立 workspace | 已完成 | `dae668d` 已独立 Release 构建 |
| Stage 1 | 提取 `WbCommandPublisher` | 已完成 | Release 编译、CTest、300 帧回放和节点存活检查已通过 |
| Stage 2 | 提取 `WbMpcSolver` | 已完成 | Release 编译与全量 CTest 已通过 |
| Gate 2.5 | P1-10 UT、全节点差分、真实 bag 和性能基线 | 已完成 | 30 个 GTest case、七个合成场景、完整真实 bag、五轮性能门禁通过 |
| Stage 3 | 提取 `WbTrajectoryValidator/Manager` | 已完成 | 8 个 CTest target、50 tests、WB 合成差分和五轮性能门禁通过 |
| Stage 4 | 提取 `ControllerCommandPipeline` | 已完成 | 9 个 CTest target、55 tests、六个确定性合成场景、固定 P1-7 离线 real-WB 业务门禁和五轮性能门禁通过；在线全长差分仅作调度诊断 |
| Stage 5a | 提取 `ControllerInbox` | 已完成 | 10 个 CTest target、65 tests、固定 P1-7 离线业务和五轮性能门禁通过 |
| Stage 5b | 提取 `ControllerCoordinator` | 已完成 | 11 个 CTest target、72 tests、固定 P1-7 离线业务和五轮性能门禁通过 |
| Stage 6 | 集中 `WorkChainStateMachine`，清理门面类 | 已完成 | 12 个 CTest target、79 tests、固定 P1-7 离线 real-WB typed 差分和五轮性能门禁通过；在线合成五场通过，DDR/stop 自差分不稳定 |
| Stage 7 | 全量回归、性能对比和文档收口 | 已完成 | DDR/stop 确定性离线业务门禁、Stage 6 CTest/性能证据和文档收口完成 |

## 5. 各阶段实施细节

### Stage 0：基线与可追溯构建

1. 本地 Git 分支作为唯一源码真源；
2. 每阶段先提交，再用 `git archive` 传输确定 commit；
3. 编译机创建时间戳 workspace，不覆盖旧 `/workspace/ws`；
4. 记录 controller、依赖仓、镜像、容器、构建命令和测试结果；
5. 使用 Release 参数构建，避免 Debug 与 Release 性能数据混用。

### Stage 1：WbCommandPublisher

提取内容：

- plan 行列校验、发布步和夹爪 lookahead 选择；
- 上肢 PD、关节速度/位置限位和 Waist 容差；
- 世界系速度到 base_link 转换；
- 底盘速度限幅、4WIS 和舵角历史；
- hold plan 去除底盘输出。

保留在 `WbChain`：plan 所有权、`plan_mutex_`、轨迹生命周期、OSQP 和状态机引用。

### Stage 2：WbMpcSolver

先把 `solveWholeBodyMpc` 拆为领域步骤，再移动所有权：

1. 当前状态和参考轨迹准备；
2. 活动关节和 QP 顺序构造；
3. 权重与约束构造；
4. OSQP 调用；
5. 结果解析和失败原因；
6. `WbControlPlan` 构造。

禁止把 publisher 或状态机依赖带入 solver。求解器对象和 Eigen 工作区应长期复用。

### Stage 3：WbTrajectoryValidator/Manager

- Validator 只处理消息结构、NaN/Inf、关节集合、限位和规范化；
- Manager 持有 `pending/running/holding`，处理时间门控、激活和 IK override；
- 不在校验器中发布 topic 或修改状态机；
- 保持轨迹复制次数和当前实现一致或更少。

### Stage 4：ControllerCommandPipeline

把 `MpcController::publishLoop` 中链路输出之后的统一后处理提取为无虚调用的组合对象。保持每一步顺序、关节覆盖优先级和发布条件完全不变。

职责边界：pipeline 只持有纯转换所需的标量配置和既有 atomic 引用。命令历史、夹爪收件箱等跨线程状态归入 Stage 5 `ControllerInbox`；底盘死区的连续舵角状态若需拆分，应形成独立发布线程对象，不塞入 pipeline。

### Stage 5a：ControllerInbox

- Inbox 负责回调写入、锁和快照；
- Coordinator 负责每个 solve tick 的消费顺序和链路选择；
- ROS 回调不直接执行求解；
- 不扩大锁粒度，不让 solve/publish 线程持锁调用链路算法。

Stage 5a 只迁移收件箱、快照和命令历史所有权；solve tick 的消费顺序、链路激活和清理留在 `MpcController`，待 Stage 5b 迁移。

### Stage 5b：ControllerCoordinator

- 迁移 solve tick 的 pending 消费顺序、VISERVO/WB/DDR 激活优先级和非活动链路清理；
- 保留 ROS 回调校验、发布顺序、急停业务和状态机门控在门面或专用状态机 API；
- 不在 coordinator 内持有 ROS publisher，不新增热点锁或深拷贝。

### Stage 6：WorkChainStateMachine

集中状态转换 API，逐一替换链路对外部状态的直接赋值。DDR 激活保留上肢 hold，WB/VISERVO 激活关闭 hold；转换边界由独立 GTest 覆盖。该阶段同时覆盖 P1-11/P1-15，未与 Stage 2 的 OSQP 所有权迁移混在同一提交。详细证据见 [`P1-10_stage6_WorkChainStateMachine.md`](P1-10_stage6_WorkChainStateMachine.md)。

### Stage 7：回归与门禁收口

不修改生产业务逻辑。新增离线输入归档和 runner 输入分派，使用固定 P1-7 与 Stage 6 构建分别运行 DDR/stop，再执行 typed CDR 自差分和累计差分。详细证据见 [`P1-10_stage7_RegressionClosure.md`](P1-10_stage7_RegressionClosure.md)。

## 6. 验证矩阵

每个阶段至少执行：

1. `colcon build --packages-select mpc_controller --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON`；
2. `colcon test --packages-select mpc_controller`；
3. `colcon test-result --verbose`；
4. 4WIS 单元测试和 300 帧 rosbag 集成测试；
5. 本阶段新增的职责级单元测试；
6. 隔离 `ROS_DOMAIN_ID` 启动 `/mpc_node`，检查不会立即退出；
7. 检查关键 topic 的类型、帧数和频率；
8. 对比 solve/publish/odom 周期及 WB 求解、发布耗时；
9. 仅停止本轮启动的 PID，不清理历史 workspace 或容器。

完整的测试矩阵、差分规则、性能门禁以及重构前后类图和时序图见
[`P1-10_test_and_performance_report.md`](P1-10_test_and_performance_report.md)。

## 7. 回滚策略

- 每个阶段一个独立 commit；
- 构建产物与 commit SHA 绑定；
- 失败时回到上一已验证 commit，不在 Docker 源码目录直接修补；
- Stage 1 未完成远端门禁前，不开始 Stage 2。
- Gate 2.5 未通过前，不开始 Stage 3。
