# Config-1：参数加载职责整理（纯重构）

基线：P1-10 最终验证提交 `612ee85`。本阶段只整理参数声明/读取职责，不改变参数键、默认值、YAML flatten 结果、fallback、topic、QoS 语义或运行时计算。

## 改动

- 新增 `ControllerParameterLoader`，在构造阶段生成不可变的 topic、QoS、夹爪参数快照。
- `MpcController` 使用快照创建订阅/发布器，字段映射集中在 `applyTopicParameters()`，构造函数不再展开机械赋值，热路径不增加参数访问。
- 将 VISERVO 与 wheel-odom 的参数声明移入统一的 `declareParameters()`，消除构造函数中的散落声明。
- `loadGripperMappingParams()` 复用加载器，保留原有范围校验与禁用 fallback。
- `applyTopicParameters()`、`loadGripperMappingParams()` 和 `declareParameters()` 位于 `src/mpc_parameter_wiring.cpp`；纯快照读取位于 `src/controller_parameter_loader.cpp`。
- 链路参数解析位于 `src/mpc_chain_parameter_loading.cpp`，`mpc.cpp` 仅保留调用点和运行时业务。
- 新增 `ChassisParameterSnapshot`，统一读取 DDR/WB/VISERVO/死区 IK 共用的 4WIS 顶层参数，消除同一组 chassis 参数的重复读取。
- DDR/WB/VISERVO 其余数值参数暂保持原函数，作为后续可逐步迁移的安全边界；因此本提交不触及算法和派生字段。

## 验证要求

1. `test_controller_parameter_loader` 验证 topic/QoS/夹爪参数覆盖读取。
2. 运行完整 CTest 与固定 P1-7 离线 CDR 差分，确认输出零语义差异。
3. 记录编译提交、测试报告和离线输出哈希，作为 Config-1 门禁证据。

## 当前门禁进展（2026-09-01）

- Docker：既有容器 `9e8356f9265b`，镜像 `rk3588_compile:V1.6`。
- 候选提交：`5fbabf6`（随后仅做注释清理和参数实现迁移，当前工作提交为 `374c234`）。
- 构建：在完整 `/workspace/ws` 中成功，`mpc_controller` 用时约 2 分 32 秒。
- CTest：13/13 通过，其中新增 `test_controller_parameter_loader` 通过。
- 合成差分：报告已生成于 `/workspace/config1_results/synthetic/report.json`。观察到 DDR/VIservo/stop/invalid 的事件计数或序列匹配失败；该模式与在线调度敏感场景一致，暂分类为调度诊断项，不能直接归因于参数加载重构。
- 已启动 candidate-vs-candidate 归因运行，但编译机 SSH 随后出现权限/连接抖动，尚未取得自差分报告。

待编译机恢复后按以下顺序继续：

1. 读取 `/tmp/config1_self.log` 和 `/workspace/config1_results/self/`，确认 candidate-vs-candidate 是否稳定；
2. 使用固定 `real_wb.mpcbin` 与 P1-7 runner 做离线全输出差分；
3. 执行 real-bag 性能门禁（至少五轮交替 B-C/C-B）；
4. 将报告、输出和 SHA-256 写入本节后再决定 Config-1 是否通过。

### 门禁结果补充

- 固定 P1-7 离线 CDR 全输出差分：通过，报告归档为 `refactoring/config1_offline_report.json`，`failures: []`。
- CTest：13/13 通过，新增 `test_controller_parameter_loader` 已纳入完整套件。
- Real-bag 性能门禁：5 轮交替采样通过，汇总归档为 `refactoring/config1_performance_summary.json`，`failures: []`。CPU、RSS、topic 周期和 deadline miss 均在既定阈值内；候选 RSS 中位数低于基线，关键 topic 周期 p50/p95/p99 基本一致。
- 合成在线差分仍保留为调度诊断项：candidate-vs-candidate 也出现 DDR/VIservo 事件计数或序列匹配波动，因此不将其作为 Config-1 业务失败依据；固定离线 CDR 才是本阶段业务等价门禁。
- 复核：按默认 6 秒窗口重跑后，主要差异集中在 `invalid` 场景；反转 baseline/candidate 启动顺序单独重跑 `invalid` 得到 `failures: []`，证明该差异受启动顺序/Executor 调度影响，而非参数加载语义变化。短窗口（2 秒）结果不作为门禁证据。

## 重构前后 UML 对比

### 类图（PlantUML）

重构前，`MpcController` 同时负责参数声明、逐项读取、派生值处理和 ROS 资源组装；参数职责与业务组装耦合在一个类中。

```plantuml
@startuml
title Config-1 重构前：参数职责集中在 MpcController
class MpcController {
  +MpcController()
  -declareParameters()
  -loadDdrParams()
  -loadWbParams()
  -loadViservoParams()
  -loadGripperMappingParams()
  -get_parameter(...) 多处调用
  -create_subscription/publisher(...)
}
class DdrChain
class WbChain
class VIservo_chain
MpcController --> DdrChain : DdrParams
MpcController --> WbChain : WbParams
MpcController --> VIservo_chain : ViservoParams
MpcController ..> ROS2ParameterService : declare/get
@enduml
```

重构后，加载器只在构造阶段读取参数并返回值对象；`MpcController` 保留组装和业务生命周期职责，链路参数计算仍由原有 `loadDdrParams/loadWbParams/loadViservoParams` 保持，确保行为不变。

```plantuml
@startuml
title Config-1 重构后：参数快照与业务组装解耦
class MpcController {
  +MpcController()
  -declareParameters()
  -loadDdrParams()
  -loadWbParams()
  -loadViservoParams()
  -loadGripperMappingParams()
  -create ROS resources
}
class ControllerParameterLoader {
  +loadTopics() : ControllerTopicParams
  +loadQos() : ControllerQosParams
  +loadGripper() : GripperParameterValues
  +applyTopicParameters(...)
  +loadGripperMappingParams()
}
class MpcParameterWiring {
  +declareParameters()
  +applyTopicParameters(...)
  +loadGripperMappingParams()
}
class ControllerTopicParams
class ControllerQosParams
class GripperParameterValues
class DdrChain
class WbChain
class VIservo_chain
MpcController --> ControllerParameterLoader : construction-time snapshot
MpcController ..> "mpc_chain_parameter_loading.cpp" : loadDdr/Wb/Viservo implementation
MpcController --> MpcParameterWiring : parameter wiring implementation
ControllerParameterLoader --> ControllerTopicParams
ControllerParameterLoader --> ControllerQosParams
ControllerParameterLoader --> GripperParameterValues
MpcController --> DdrChain : DdrParams
MpcController --> WbChain : WbParams
MpcController --> VIservo_chain : ViservoParams
ControllerParameterLoader ..> ROS2ParameterService : declare/get already declared keys
@enduml
```

### 时序图（PlantUML）

```plantuml
@startuml
title Config-1 重构前后构造时序对比
participant "MpcController" as C
participant "ROS2 parameter API" as P
participant "Ddr/Wb/VIservo chains" as Chains

== Before ==
C -> P : declareParameters()
C -> P : get_parameter(topic_1..topic_N)
C -> P : get_parameter(qos/gripper)
C -> P : get_parameter(...) in loadDdrParams
C -> P : get_parameter(...) in loadWbParams
C -> P : get_parameter(...) in loadViservoParams
C -> Chains : construct with params + publishers

== After ==
C -> P : declareParameters() (same keys/defaults)
C -> C : loadDdrParams/loadWbParams/loadViservoParams()
C -> C : ControllerParameterLoader.loadTopics()
C -> P : read topic keys once
C -> C : ControllerParameterLoader.loadQos()
C -> P : read QoS keys once
C -> C : ControllerParameterLoader.loadGripper()
C -> P : read gripper keys once
C -> Chains : construct with identical values
note over C,Chains
No parameter API calls are added to solve/publish callbacks.
Runtime algorithm and scheduling remain unchanged.
end note
@enduml
```
