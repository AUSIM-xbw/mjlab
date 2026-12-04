# IK 分层重构架构设计

2026-11-26 已实现启动选择配置，见 [当前生产 YAML](pipeline_configuration.md)。这与下文尚未实施的 TargetCmd/FSM 路由设计分开。

日期：2026-11-20；目标选帧规则及首批代码更新于 2026-11-21。整体仍为架构设计；已按用户要求实现 `src/preprocess/preprocess.h/.cpp` 单类输入核心及独立 C++ 验证，详见 [实现与接入方案](preprocess/implementation.md)。后续已按用户要求新增统一 Solver 接口及三个独立后端，详见 [Solver 代码状态](solver/implementation.md)。生产三条链路现已通过统一 Solver 接口求解；三条现有输入已接入 Preprocess；正式 TargetCmd ROS 协议、独立发送线程和 FSM 部署路由仍待实施。

2026-11-25 已完成生产功能目录收敛及后处理提取，见 [实际目录与调用链](module_layout.md)。随后已将三条 legacy 链路的缓存/快照组装迁入 Preprocess；正式 TargetCmd/FSM 接线仍未完成。

基线：当前本地 `main`，提交 `c80ee2c9c34079c34ed31233573544f4982b3863`。开始设计时工作树干净；未切换分支、拉取或修改生产代码、配置和测试。

需求来源：[飞书《IK 架构分析 & 隔离方案》](https://morphicrobot.feishu.cn/wiki/DqMww00ueiOMKVkQLgmcKhQhnVd)，读取版本 `1439`，底层文档 `HR6fd6SIAoKgFpxu3xYcMtKMnYe`。已读取正文和 Preprocess、总体架构、Skeleton 三张画板。用户随后指定 [SMR 1390](https://git-mm.morphic.cn/smr/1390) 为协议来源，已核对 e2e_node 与 msgs 的固定提交实现，详见 Preprocess 方案。其他 SMR、外部 Geometric Fabric 仓库及关联部署文档尚未作为本次实现依据。

本地约束以项目 `AGENTS.md` 为准；当前不存在项目级 `CLAUDE.md`。文档与源码存在差异时记录决策项，不借重构默默修正业务行为。

## 设计入口

| 文档 | 内容 |
|---|---|
| [Preprocess 实现方案](preprocess/implementation.md) | FIFO、旧消息适配、TargetCmd、时间选择、快照和并发 |
| [Solver 实现方案](solver/implementation.md) | 统一生命周期、四种求解器、复用整身/单臂核心、候选安全与状态 |
| [Postprocess 实现方案](postprocess/implementation.md) | 指令空间、掩码、头控、不同输出协议与发布确认 |
| [共享契约与运行时](common_runtime.md) | 目录、依赖、数据对象、所有权、reset、线程和配置 |
| [YAML 路由与 FSM 生命周期](routing_configuration.md) | 四后端可配置状态/消息、切换清空、轨迹替换和单执行点 |
| [架构决策记录](decisions.md) | 已确认选择、工程建议及剩余部署输入 |
| [迁移与验证](migration_validation.md) | 旧文件迁移表、分阶段交付、行为回归及完成标准 |

## 从飞书落实的边界

飞书要求的输入 FIFO、统一 `init/step/reset`、`src/common/solver.h/.cpp` 公共接口和 analytic、skeleton、jacobian、RL 分层继续保留，总体图包含 Postprocess 和发送线程。单臂拆分按用户后续确认调整：直接复用现有 WholeBodyKinematic 及其持有的左右 SingleArmKinematic，删除新增的单臂包装和额外实例；整身、腰部、单臂和碰撞类统一去掉 MQ02_ 前缀。

飞书未详细定义 Postprocess、错误类型、发布提交、FSM 协议与线程同步。本方案对应部分是**设计建议**。时间选择以用户 2026-11-21 确认为准：TELEOP 取最新收到的有效 TargetCmd 包最后一帧，不按 stamp 调度；MODEL 取第一个 stamp >= now 的目标帧 i，并按 Solver 需求提供闭区间 [i-n1, i+n2]。反馈只有历史，TargetCmd 同时包含历史和未来目标；过去目标仍可作为窗口上下文。

用户已确认“三条现有链路均纳入拆分设计，TargetCmd 为独立接入阶段，RL 仅保留扩展契约”；接收、求解、发送三个独立线程；连续与 Free 策略保留并共享底层能力。旧版统一未来点提前调度已由上述按 FSM 选帧规则取代。2026-11-21 后续简化：新包替换仅影响 Preprocess 尚未交付的输入；已交付快照顺序完成 Solver → Postprocess → 发送，不再使在途结果失效，也不做求解后/发送前目标时间超时检查。

后续确认：四个后端各自响应的 FSM 状态和接收消息内容由 YAML 配置，不硬编码模式对应关系；TargetCmd 的 WBC 每个时间组只输出一个执行点；Preprocess 内尚未交付的计划可被新轨迹覆盖或在 FSM 切换时清空。本轮不扩展下游取消协议，也不将其作为设计完成前置条件。

## 总体结构

```mermaid
flowchart TD
    IO[ROS 接收适配器 / 控制事件] --> P[Preprocess：校验、缓存、不可变快照]
    P --> S[Solver：analytic / skeleton / jacobian / 未来 RL]
    C[Common：类型、模型、FK、单臂候选、安全检查] --> S
    S --> O[Postprocess：输出约束、头控、协议编码]
    O --> T[Transport：发布冻结消息]
    T --> A[本地发布结果]
    A --> R[执行循环：登记发布结果]
    R --> H[已提交命令历史]
    H --> P
    S -. 原始输出历史：不得作为已发布命令 .-> P
    C --> O
```

执行循环负责调用、会话 reset 和发布历史登记，不是 Preprocess 与 Solver 之间的数据加工层；当前不要求独立 Runtime 框架。实际数据直接流经三层，跨接收/求解/发送线程通过有界缓存与冻结消息交接，不要求每条箭头对应 ROS 话题。不同求解链保留独立调度频率，不能用统一接口强制统一为 50 Hz。

三层通过明确数据对象协作，不互相持有可变内部对象；依赖方向为各层到 common，runtime 组合三层，transport 包含 ROS I/O。业务共享来自复用同一库和同一契约，不来自多个 Solver 共同写一个实例。

## 当前实现与后续目标

| 当前实现（2026-11-25） | 后续边界 |
|---|---|
| `MQ02_Ros` 仅持有腰型/方向/符号值，不创建运动学对象 | Solver 内维护模型与算法状态 |
| `src/main.cpp` 仅 17 行，启动和循环进入 runtime | 正式 TargetCmd/FSM 路由尚未实现 |
| `src/common/robot_model/kinematic.cpp` 保留原有模型、FK、解析与共享采样核心 | 本次不拆改候选生成和选解策略 |
| WBC 原单文件已拆为 runtime、transport/ros、postprocess/wbc | 保留现有 executor 和调度周期 |
| Skeleton mapper/solve 归后端，输入发布归 transport，输出编码归 postprocess，循环和底盘归 runtime | 保留已有自由选解策略 |
| WBC 开关按 general/auto 段选择，可与解析链并行 | 不改为三选一路由 |
| Preprocess 独立核心已实现，生产仍用原输入缓存 | TargetCmd 适配、FSM 路由及独立发送线程待实施 |

普通解析、Skeleton、Jacobian WBC 的“目标有效”“成功”“历史”“输出格式”并不相同。统一基础类型和接口，保留按后端声明的能力与结果变体，避免把所有逻辑塞进包含大量布尔开关的基类。

## 本轮交付与实施边界

2026-11-21 已新增可独立构建的 Preprocess 输入核心；生产主循环后续已迁为统一 Solver 调用，但该输入核心及正式 TargetCmd 仍未接线，部署 YAML 未新增。后续按已确认决策细化配置 schema、正式消息适配、部署映射和迁移阶段。拆分阶段保持 main 的采样顺序、预算、限位、标定、碰撞、输出掩码、时间戳和 reset 行为；TargetCmd/FSM/RL 的新增能力不能混入机械迁移阶段。

不把旧实现中的可疑行为自动升级成新需求。Skeleton 自由求解已获用户明确授权保留，普通 IK 的连续性仍必传；发布相关状态的提交时机差异、来源共享历史仍需差分证据与明确迁移说明。
