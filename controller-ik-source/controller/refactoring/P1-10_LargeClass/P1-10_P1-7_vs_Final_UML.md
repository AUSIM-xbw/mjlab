# P1-7 基线与 P1-10 最终态 UML 对比

## 1. 对比范围

- P1-7 固定基线：`dae668d`。
- P1-10 生产代码完成态：Stage 6，`7386c76`。
- 当前特性分支中的 Stage 7 只补充隔离测试设施，未改变生产类关系和运行时调用流程，因此不单独绘制。
- 图中不包含 `mpc_offline_runner`、`.mpcbin` 归档工具、差分比较器和临时 overlay seam。
- 每幅图同时提供 Mermaid 和 PlantUML，两种版本表达相同的类关系或消息顺序。

## 2. 类图对比

### 2.1 P1-7 基线：职责集中在两个巨型类

#### Mermaid

```mermaid
classDiagram
direction TB

class MpcController {
  +MpcController()
  -solveLoop()
  -publishLoop()
  -odomLoop()
  -ROS callbacks
  -command post-processing
  -work_chain_state_
  -upper_hold_state_
  -state_machine_mutex_
  -multiple inboxes and mutexes
}

class WbChain {
  +validateTraj()
  +activateIfReady()
  +tick()
  +holdTick()
  +readControlInto()
  -solveWholeBodyMpc()
  -applyLimitAndFill()
  -fillBodyCmdChassisFromVW()
  -pending_ running_ holding_
  -current_plan_ hold_plan_
  -plan_mutex_
  -solver and QP cache
  -PD and steering history
}

class DdrChain {
  +ingestPending()
  +activateIfReady()
  +tick()
  +readControlInto()
}

class VIservo_chain {
  +ingestCmdVel()
  +activateIfReady()
  +tick()
  +readControlInto()
}

class WheelOdomComputer {
  +run()
  -wheel odometry state
}

class MpcSolver {
  +solve()
  -OSQP workspace
}

class FourWISKinematics {
  +inverse()
}

MpcController *-- DdrChain : owns
MpcController *-- WbChain : owns
MpcController *-- VIservo_chain : owns
MpcController *-- WheelOdomComputer : owns
WbChain *-- MpcSolver : solve state
WbChain *-- FourWISKinematics : publish state
```

#### PlantUML

```plantuml
@startuml
title P1-7 基线类图 - 职责集中在两个巨型类
top to bottom direction

skinparam backgroundColor transparent
skinparam shadowing false
skinparam roundcorner 4
skinparam linetype ortho
skinparam packageStyle rectangle
skinparam class {
  BackgroundColor #F8FAFC
  BorderColor #475569
  ArrowColor #64748B
  FontColor #0F172A
}

package "ROS 节点门面" #EAF2F8 {
  class MpcController {
    +MpcController()
    --
    -solveLoop()
    -publishLoop()
    -odomLoop()
    -ROS callbacks
    -command post-processing
    --
    -work_chain_state_
    -upper_hold_state_
    -state_machine_mutex_
    -multiple inboxes and mutexes
  }
}

package "业务链路" #F4F6F7 {
  class DdrChain {
    +ingestPending()
    +activateIfReady()
    +tick()
    +readControlInto()
  }

  class WbChain {
    +validateTraj()
    +activateIfReady()
    +tick()
    +holdTick()
    +readControlInto()
    --
    -solveWholeBodyMpc()
    -applyLimitAndFill()
    -fillBodyCmdChassisFromVW()
    --
    -pending_ / running_ / holding_
    -current_plan_ / hold_plan_
    -plan_mutex_
    -solver and QP cache
    -PD and steering history
  }

  class VIservo_chain {
    +ingestCmdVel()
    +activateIfReady()
    +tick()
    +readControlInto()
  }
}

package "里程计与算法内核" #FDF2E9 {
  class WheelOdomComputer {
    +run()
    -wheel odometry state
  }

  class MpcSolver {
    +solve()
    -OSQP workspace
  }

  class FourWISKinematics {
    +inverse()
  }
}

MpcController *-- DdrChain : owns
MpcController *-- WbChain : owns
MpcController *-- VIservo_chain : owns
MpcController *-- WheelOdomComputer : owns
WbChain *-- MpcSolver : solve state
WbChain *-- FourWISKinematics : publish state

@enduml
```

基线的主要问题不是类的行数本身，而是所有权边界混杂：`MpcController` 同时负责 ROS 接入、跨线程数据、链路调度、状态机和发布后处理；`WbChain` 同时负责轨迹生命周期、MPC 求解、共享 plan 和执行命令构造。

### 2.2 P1-10 最终态：按线程状态和变化原因拆分

#### Mermaid

```mermaid
classDiagram
direction TB

class MpcController {
  +MpcController()
  -solveLoop()
  -publishLoop()
  -ROS callbacks
  -stateful publish orchestration
}

class ControllerInbox {
  +store and snapshot latest slots
  +consume pending inputs
  +bodyStateSnapshot()
  +recordLastPublishedCommands()
  -typed slots with short locks
  -body and chassis history locks
}

class ControllerCoordinator {
  +runTick()
  -clearInactiveChains()
}

class WorkChainStateMachine {
  +snapshot()
  +accepts()
  +withLock()
  -chain_
  -hold_
  -mutex_
}

class ControllerCommandPipeline {
  +applyUpperBodyVelocityDeadzone()
  +applyGripperPositionMapping()
  +fixGripperVelocityAndEffort()
  +filterUnknownJoints()
}

class ChassisDeadzoneIK {
  +kinematics
  +steering history
  +limits and gains
}

class WbChain {
  +validateTraj()
  +activateIfReady()
  +tick()
  +holdTick()
  +readControlInto()
  -current_plan_ hold_plan_
  -plan_mutex_
  -reference construction
}

class WbTrajectoryValidator {
  +validateTraj()
  +validateIkTrajectory()
}

class WbTrajectoryManager {
  +ingestPending()
  +activateIfReady()
  +activateIkOverride()
  +running()
  +holding()
  -pending running holding
}

class WbMpcSolver {
  +resetIfJointOrderChanged()
  +ensureConfigured()
  +solve()
  -joint signature
}

class WbCommandPublisher {
  +buildBodyCmdFromPoint()
  +applyLimitAndFill()
  +fillBodyCmdChassisFromVW()
  -PD and steering history
}

class DdrChain
class VIservo_chain
class WheelOdomComputer
class MpcSolver
class FourWISKinematics

MpcController *-- ControllerInbox : cross-thread data
MpcController *-- ControllerCoordinator : solve orchestration
MpcController *-- WorkChainStateMachine : chain state
MpcController *-- ControllerCommandPipeline : pure transforms
MpcController *-- ChassisDeadzoneIK : stateful deadzone IK
MpcController *-- DdrChain
MpcController *-- WbChain
MpcController *-- VIservo_chain
MpcController *-- WheelOdomComputer

ControllerCoordinator --> ControllerInbox : snapshot and consume
ControllerCoordinator --> WorkChainStateMachine : snapshot and dispatch
WheelOdomComputer --> ControllerInbox : feedback snapshot

WbChain *-- WbTrajectoryValidator
WbChain *-- WbTrajectoryManager
WbChain *-- WbMpcSolver
WbChain *-- WbCommandPublisher
WbTrajectoryManager --> WorkChainStateMachine : atomic transitions
WbMpcSolver *-- MpcSolver : solve-thread state
WbCommandPublisher *-- FourWISKinematics : publish-thread state
```

#### PlantUML

```plantuml
@startuml
title P1-10 最终态类图 - 按线程状态和变化原因拆分
top to bottom direction

skinparam backgroundColor transparent
skinparam shadowing false
skinparam roundcorner 4
skinparam linetype ortho
skinparam packageStyle rectangle
skinparam class {
  BackgroundColor #F8FAFC
  BorderColor #475569
  ArrowColor #64748B
  FontColor #0F172A
}

package "ROS 节点门面" #EAF2F8 {
  class MpcController {
    +MpcController()
    --
    -solveLoop()
    -publishLoop()
    -ROS callbacks
    -stateful publish orchestration
  }
}

package "控制器协作对象" #E8F8F5 {
  class ControllerInbox {
    +storeLatest()
    +snapshotLatest()
    +consumePending()
    +bodyStateSnapshot()
    +recordLastPublishedCommands()
    --
    -typed slots with short locks
    -body and chassis history locks
  }

  class ControllerCoordinator {
    +runTick()
    -clearInactiveChains()
  }

  class WorkChainStateMachine {
    +snapshot()
    +accepts()
    +withLock()
    --
    -chain_
    -hold_
    -mutex_
  }

  class ControllerCommandPipeline {
    +applyUpperBodyVelocityDeadzone()
    +applyGripperPositionMapping()
    +fixGripperVelocityAndEffort()
    +filterUnknownJoints()
  }

  class ChassisDeadzoneIK {
    +kinematics
    +steering history
    +limits and gains
  }
}

package "业务链路" #F4F6F7 {
  class DdrChain

  class WbChain {
    +validateTraj()
    +activateIfReady()
    +tick()
    +holdTick()
    +readControlInto()
    --
    -current_plan_ / hold_plan_
    -plan_mutex_
    -reference construction
  }

  class VIservo_chain
  class WheelOdomComputer
}

package "WB 内部职责" #FCF3CF {
  class WbTrajectoryValidator {
    +validateTraj()
    +validateIkTrajectory()
  }

  class WbTrajectoryManager {
    +ingestPending()
    +activateIfReady()
    +activateIkOverride()
    +running()
    +holding()
    -pending / running / holding
  }

  class WbMpcSolver {
    +resetIfJointOrderChanged()
    +ensureConfigured()
    +solve()
    -joint signature
  }

  class WbCommandPublisher {
    +buildBodyCmdFromPoint()
    +applyLimitAndFill()
    +fillBodyCmdChassisFromVW()
    -PD and steering history
  }
}

package "算法内核" #FDEDEC {
  class MpcSolver
  class FourWISKinematics
}

MpcController *-- ControllerInbox : cross-thread data
MpcController *-- ControllerCoordinator : solve orchestration
MpcController *-- WorkChainStateMachine : chain state
MpcController *-- ControllerCommandPipeline : pure transforms
MpcController *-- ChassisDeadzoneIK : stateful deadzone IK
MpcController *-- DdrChain
MpcController *-- WbChain
MpcController *-- VIservo_chain
MpcController *-- WheelOdomComputer

ControllerCoordinator --> ControllerInbox : snapshot and consume
ControllerCoordinator --> WorkChainStateMachine : snapshot and dispatch
WheelOdomComputer --> ControllerInbox : feedback snapshot

WbChain *-- WbTrajectoryValidator
WbChain *-- WbTrajectoryManager
WbChain *-- WbMpcSolver
WbChain *-- WbCommandPublisher
WbTrajectoryManager --> WorkChainStateMachine : atomic transitions
WbMpcSolver *-- MpcSolver : solve-thread state
WbCommandPublisher *-- FourWISKinematics : publish-thread state

@enduml
```

最终态没有把 `MpcController` 和 `WbChain` 机械拆空。ROS publisher、工作线程入口、发布顺序、plan 交换锁和 WB 参考序列构造仍留在原有业务边界；只迁移了具有明确所有权且能独立验证的职责。

### 2.3 职责与所有权变化

| 关注点 | P1-7 基线 | P1-10 最终态 |
|---|---|---|
| ROS 回调与工作线程入口 | `MpcController` | 仍由 `MpcController` 负责 |
| 跨线程输入及命令历史 | 多组 `shared_ptr + mutex` 散落在 `MpcController` | `ControllerInbox` 的 typed latest slots 和两个独立历史锁 |
| 单次 solve tick 编排 | `MpcController::solveLoop()` 内联完成 | `ControllerCoordinator::runTick()` 统一消费、激活、清理和 dispatch |
| 链路状态和 upper hold | 两个裸枚举及共享互斥量 | `WorkChainStateMachine` 提供快照、准入和单锁转换 |
| WB 轨迹校验 | `WbChain` | `WbTrajectoryValidator` |
| WB 轨迹生命周期 | `WbChain` 的 pending/running/holding | `WbTrajectoryManager` |
| WB MPC/OSQP 状态 | `WbChain` | solve-thread 专属 `WbMpcSolver` |
| WB PD、限位、4WIS 状态 | `WbChain` | publish-thread 专属 `WbCommandPublisher` |
| 三链共享的纯命令转换 | `MpcController` 的成员函数 | 无状态的 `ControllerCommandPipeline` |
| 底盘目标死区后的重解状态 | `MpcController` 内分散成员 | `MpcController` 持有的 `ChassisDeadzoneIK` |
| solve/publish plan 交换 | `WbChain::plan_mutex_` | 仍保留在 `WbChain::plan_mutex_`，线程语义不变 |

## 3. solve/publish 时序对比

### 3.1 P1-7 基线：门面类直接编排，WB 类内部纵向贯通

#### Mermaid

```mermaid
sequenceDiagram
autonumber
participant R as ROS executor
participant M as MpcController
participant S as solveLoop 100 Hz
participant W as WbChain
participant Q as MpcSolver
participant P as publishLoop 200 Hz
participant O as WheelOdom 100 Hz
participant T as ROS topics

R->>M: callbacks(messages)
M->>M: lock and update individual inboxes

loop each solve tick
  S->>M: lock-copy or consume inboxes
  M->>M: lock state machine
  M->>M: WB then DDR then VISERVO activation
  M->>W: ingest / activate / tick(input)
  W->>W: validate and manage trajectory lifecycle
  W->>W: build references and constraints
  W->>Q: solve QP with OSQP
  Q-->>W: optimized x and u
  W->>W: lock and replace shared plan
end

loop each publish tick
  P->>M: snapshot state and feedback
  M->>W: readControlInto(feedback)
  W->>W: copy plan under plan_mutex
  W->>W: PD, limits, transform and 4WIS
  W-->>M: body_cmd and cmd_vel
  M->>M: history, hold, deadzones, gripper and filtering
  M->>T: publish full command outputs
end

loop each odometry tick
  O->>M: read body feedback inbox
  O->>T: publish wheel odometry outputs
end
```

#### PlantUML

```plantuml
@startuml
title P1-7 基线 solve / publish 时序

skinparam backgroundColor transparent
skinparam shadowing false
skinparam roundcorner 4
skinparam sequence {
  ArrowColor #475569
  LifeLineBorderColor #64748B
  LifeLineBackgroundColor #F8FAFC
  ParticipantBorderColor #475569
  ParticipantBackgroundColor #EAF2F8
  ParticipantFontColor #0F172A
  GroupBorderColor #94A3B8
  GroupBackgroundColor #F8FAFC
}

autonumber
participant "ROS executor" as R
participant "MpcController" as M
participant "solveLoop\n100 Hz" as S
participant "WbChain" as W
participant "MpcSolver" as Q
participant "publishLoop\n200 Hz" as P
participant "WheelOdom\n100 Hz" as O
participant "ROS topics" as T

R -> M : callbacks(messages)
M -> M : lock and update individual inboxes

loop each solve tick
  S -> M : lock-copy or consume inboxes
  M -> M : lock state machine
  M -> M : WB then DDR then VISERVO activation
  M -> W : ingest / activate / tick(input)
  W -> W : validate and manage trajectory lifecycle
  W -> W : build references and constraints
  W -> Q : solve QP with OSQP
  Q --> W : optimized x and u
  W -> W : lock and replace shared plan
end

loop each publish tick
  P -> M : snapshot state and feedback
  M -> W : readControlInto(feedback)
  W -> W : copy plan under plan_mutex
  W -> W : PD, limits, transform and 4WIS
  W --> M : body_cmd and cmd_vel
  M -> M : history, hold, deadzones, gripper and filtering
  M -> T : publish full command outputs
end

loop each odometry tick
  O -> M : read body feedback inbox
  O -> T : publish wheel odometry outputs
end

@enduml
```

### 3.2 P1-10 最终态：线程频率与业务顺序不变，职责委托清晰

#### Mermaid

```mermaid
sequenceDiagram
autonumber
participant R as ROS executor
participant M as MpcController
participant I as ControllerInbox
participant S as solveLoop 100 Hz
participant C as ControllerCoordinator
participant F as WorkChainStateMachine
participant W as WbChain
participant L as WbTrajectoryManager
participant Q as WbMpcSolver
participant P as publishLoop 200 Hz
participant B as WbCommandPublisher
participant X as ControllerCommandPipeline
participant O as WheelOdom 100 Hz
participant T as ROS topics

R->>M: callbacks(messages)
M->>I: store typed latest value

loop each solve tick
  S->>C: runTick(inbox, chains, state machine)
  C->>I: snapshot feedback and consume pending inputs
  I-->>C: shared snapshots and pending messages
  C->>W: ingestPending / ingestIkOverride
  C->>W: activateIfReady()
  W->>L: activateIfReady()
  L->>F: withLock(accept and activate WB)
  F-->>L: transition result
  C->>F: snapshot()
  F-->>C: chain and hold state
  Note over C,W: Preserve WB then DDR then VISERVO activation priority
  C->>W: tick(input) or holdTick(input)
  W->>L: running() or holding()
  W->>Q: ensureConfigured() and solve()
  Q-->>W: optimized x and u
  W->>W: replace shared plan under plan_mutex
end

loop each publish tick
  P->>I: snapshot feedback and command history
  P->>F: snapshot active chain and hold state
  P->>W: readControlInto(feedback)
  W->>W: copy shared plan under plan_mutex
  W->>B: applyLimitAndFill(plan, feedback)
  B-->>W: body_cmd and cmd_vel
  W-->>P: body_cmd and cmd_vel
  P->>I: record commands and update hold anchor
  opt upper hold is active
    P->>W: readHoldControlInto(feedback)
    W-->>P: append arm hold command
  end
  P->>X: upper-body velocity deadzone
  P->>I: snapshot and append gripper control
  P->>P: stateful chassis goal deadzone and 4WIS re-solve
  P->>X: gripper map, velocity-effort fix, unknown-joint filter
  P->>P: fill missing joints
  P->>T: publish full command outputs
end

loop each odometry tick
  O->>I: bodyStateSnapshot()
  I-->>O: immutable feedback snapshot
  O->>T: publish wheel odometry outputs
end
```

#### PlantUML

```plantuml
@startuml
title P1-10 最终态 solve / publish 时序

skinparam backgroundColor transparent
skinparam shadowing false
skinparam roundcorner 4
skinparam sequence {
  ArrowColor #475569
  LifeLineBorderColor #64748B
  LifeLineBackgroundColor #F8FAFC
  ParticipantBorderColor #475569
  ParticipantBackgroundColor #E8F8F5
  ParticipantFontColor #0F172A
  GroupBorderColor #94A3B8
  GroupBackgroundColor #F8FAFC
}

autonumber
participant "ROS executor" as R
participant "MpcController" as M
participant "ControllerInbox" as I
participant "solveLoop\n100 Hz" as S
participant "ControllerCoordinator" as C
participant "WorkChainStateMachine" as F
participant "WbChain" as W
participant "WbTrajectoryManager" as L
participant "WbMpcSolver" as Q
participant "publishLoop\n200 Hz" as P
participant "WbCommandPublisher" as B
participant "ControllerCommandPipeline" as X
participant "WheelOdom\n100 Hz" as O
participant "ROS topics" as T

R -> M : callbacks(messages)
M -> I : store typed latest value

loop each solve tick
  S -> C : runTick(inbox, chains, state machine)
  C -> I : snapshot feedback and consume pending inputs
  I --> C : shared snapshots and pending messages
  C -> W : ingestPending / ingestIkOverride
  C -> W : activateIfReady()
  W -> L : activateIfReady()
  L -> F : withLock(accept and activate WB)
  F --> L : transition result
  C -> F : snapshot()
  F --> C : chain and hold state
  note over C, W
    Preserve WB then DDR then VISERVO activation priority
  end note
  C -> W : tick(input) or holdTick(input)
  W -> L : running() or holding()
  W -> Q : ensureConfigured() and solve()
  Q --> W : optimized x and u
  W -> W : replace shared plan under plan_mutex
end

loop each publish tick
  P -> I : snapshot feedback and command history
  P -> F : snapshot active chain and hold state
  P -> W : readControlInto(feedback)
  W -> W : copy shared plan under plan_mutex
  W -> B : applyLimitAndFill(plan, feedback)
  B --> W : body_cmd and cmd_vel
  W --> P : body_cmd and cmd_vel
  P -> I : record commands and update hold anchor
  opt upper hold is active
    P -> W : readHoldControlInto(feedback)
    W --> P : append arm hold command
  end
  P -> X : upper-body velocity deadzone
  P -> I : snapshot and append gripper control
  P -> P : stateful chassis goal deadzone and 4WIS re-solve
  P -> X : gripper map, velocity-effort fix, unknown-joint filter
  P -> P : fill missing joints
  P -> T : publish full command outputs
end

loop each odometry tick
  O -> I : bodyStateSnapshot()
  I --> O : immutable feedback snapshot
  O -> T : publish wheel odometry outputs
end

@enduml
```

时序对比的关键结论是：P1-10 调整了对象间委托关系，没有改变三条链路激活优先级、100/200/100 Hz 线程模型、WB plan 的锁内交换方式或发布后处理顺序。`WbMpcSolver` 仍仅由 solve thread 使用，`WbCommandPublisher` 的 PD/舵角历史仍仅由 publish thread 使用。

## 4. 代码定位

| 图中元素 | P1-7 基线位置 | P1-10 最终态位置 |
|---|---|---|
| 节点门面与循环 | `dae668d:include/mpc.h`、`dae668d:src/mpc.cpp` | `include/mpc.h`、`src/mpc.cpp` |
| WB 主链 | `dae668d:include/wb_chain.h`、`dae668d:src/wb_chain.cpp` | `include/wb_chain.h`、`src/wb_chain.cpp` |
| WB 校验与生命周期 | 位于基线 `WbChain` 内 | `include/wb_trajectory_validator.h`、`include/wb_trajectory_manager.h` |
| WB 求解与命令构造 | 位于基线 `WbChain` 内 | `include/wb_mpc_solver.h`、`include/wb_command_publisher.h` |
| 跨线程输入 | 位于基线 `MpcController` 内 | `include/controller_inbox.h` |
| solve tick 编排 | 位于基线 `MpcController::solveLoop()` 内 | `include/controller_coordinator.h` |
| 链路状态 | 位于基线 `MpcController` 及三条 chain 内 | `include/work_chain_state_machine.h` |
| 共享命令纯转换 | 位于基线 `MpcController` 内 | `include/controller_command_pipeline.h` |
