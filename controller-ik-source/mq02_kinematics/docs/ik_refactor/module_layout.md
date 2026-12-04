# 生产代码的功能目录（2026-11-25）

本次把已经运行的普通/auto、Skeleton 和 Jacobian WBC 链路按职责拆分。算法、机型 YAML、话题、线程数量与时间策略保持原契约。`main.cpp` 只选择进程标识并调用 `ik::runtime::runApplication`。

## 目录与边界

| 目录 | 负责的功能 | 不负责的功能 |
|---|---|---|
| `src/runtime/` | 启动装配、三条链路的运行循环、Solver 调用、发布后提交历史 | 几何求解、消息字段编码 |
| `src/runtime/startup/` | 配置位置解析、初始 qpos/body_state、rosbag 回放 | 正常目标 IK |
| `src/runtime/reset/` | Reset Action 状态、物理插值、反馈到位确认、Solver seed 重同步 | 直接恢复单臂 theta |
| `src/runtime/chassis/` | 独立底盘控制器、积分、停止及重新锁存 | 取消已完成的 IK 输出 |
| `src/transport/ros/` | ROS 节点与订阅、消息解码、发布、Action 协议回调 | theta/waist 采样、WBC Solve |
| `src/transport/ros/environment/` | 点云/TF 适配、地图快照、实时参考消息解码 | WBC 求解器内部迭代 |
| `src/preprocess/` | 统一目标/反馈 FIFO、增量整理、通用窗口选帧与完整快照 | 尚未实现的正式 TargetCmd 生产适配 |
| `src/solver/{analytic_ik,skeleton_wbc,jacobian_wbc}/` | 三个统一 Solver 后端，Skeleton 映射与选解辅助 | 发布与生命周期调度 |
| `src/postprocess/analytic/` | 逐轴掩码、方向/发布符号、头控、JointState/Trajectory 编码 | 创建 publisher 或自行发送 |
| `src/postprocess/skeleton/` | Skeleton 关节、目标元数据与夹爪输出编码 | 输入缓存和底盘调度 |
| `src/postprocess/wbc/` | WBC 输出窗口、速度字段、平滑、绝对时间、hold/诊断轨迹编码 | 重新求解或检查目标是否过期 |
| `src/solver/analytic_ik/hotel/core/` | 酒店整身/腰/单臂、FK、碰撞与选解；Skeleton 复用 | ROS 入口 |
| `src/solver/analytic_ik/express/core/` | 物流独立运动学、腰部采样、评分、碰撞及 worker pool | 酒店参数或 ROS 缓存 |
| `src/common/robot_model/` | 共享坐标变换、常量及旧安装路径转发头 | 算法实现副本 |
| `src/common/constraints/` | 共用关节耦合限位及旧碰撞头路径转发 | 线程调度 |
| `src/common/config/` | 配置值结构与共享加载/校验 | ROS 发布 |
| `src/common/` | Solver 公共接口、模型描述值、候选评价 | 后端选择 |
| `test/` | 原 src 根目录和 test 中的所有一方 C++ 回归、Python 集成 | 生产逻辑 |

头文件与实现一起放在所属功能目录；项目内统一使用 `runtime/...`、`transport/...`、`common/...` 等 include 路径。原有对外导出的头文件安装时保留目录前缀，私有节点与运行时头文件不新增导出。WBC 节点专属参数读取和 ROS 参数覆盖仍在节点装配函数中。第三方求解库维持原目录，不复制、不改算法。

## 实际调用链

```mermaid
flowchart TD
  Main[main.cpp] --> App[runtime/application.cpp 启动装配]
  App --> A[analytic_runner]
  App --> S[skeleton_runner]
  App --> W[wbc_runner]
  RX[transport/ros 接收与解码] --> Push[Preprocess.pushDecoded]
  Push --> AI[AnalyticPreprocess 目标/夹爪/反馈]
  Push --> SI[SkeletonPreprocess 骨架/odom]
  Push --> WI[WbcPreprocess 反馈/目标/参考/TF/ESDF]
  A --> Take[Preprocess.takePrepared]
  S --> Take
  W --> Take
  AI --> FIFO[Preprocess 统一目标与反馈 FIFO]
  SI --> FIFO
  WI --> FIFO
  FIFO --> Take
  App --> Needs[Solver.init 的窗口需求]
  Needs --> Take
  Take --> Build[适配器从选中窗口组装快照]
  Build --> Frame[prepared.frame + 同帧 publication 上下文]
  Frame --> Solve[Solver.step]
  Solve --> Post[postprocess analytic / skeleton / wbc]
  Frame --> Post
  Post --> TX[transport/ros 发布]
  TX --> H[必要出口成功后 recordPublication]
  H --> Take
  A --> Reset[runtime/reset 物理插值与反馈确认]
  Reset --> AR[Solver.reset 恢复算法状态]
  S --> Chassis[runtime/chassis 独立 tick 与停止]
```

普通与 auto 仍是相同入口代码构建的两个可执行文件，选择同一机型 YAML 中各自的 general 段。启动时普通解析与 Skeleton 二选一，各自持有一个 `ik::Solver`。`pipelines.general/auto.solvers` 显式列出启用的链路，WBC 可以单独运行或与该主链路并行，自己持有 Jacobian 后端。见 [生产配置](pipeline_configuration.md)。

`init` 的模型加载、参数校验及模型描述输出没有改变。Preprocess 将输入组成 `PreparedInput`（`frame` 为完整 Solver 输入，`publication` 为同帧发布上下文），运行循环直接调用 `step(prepared.frame, context)`，后处理生成发布消息，transport 执行发布，必要出口成功后才提交 `SolverState`。`reset` 只重置算法会话；Action 插值、反馈门槛与等待重试仍归 runtime。

## 后处理历史与发送

`AnalyticPostprocess::prepare` 在头控状态副本上计算，返回消息和 `next_head`。transport 在同一锁内完成 prepare → 必要发布 → commit。发布异常不会执行 commit。reset/discard 的 `resetTracking` 清除待确认状态，保留原先约定的已发布头部位置；夹爪单发不提交头部历史。model 与主来源各有一份状态。

WBC 后处理接收本次 Solver 输出和输入快照，保留 `exec_step_s` 与运行周期 `time_step` 的区分。求解耗时只告警；没有增加输出身份/目标过期检查。Skeleton 底盘目标仍只采纳成功发布的参考帧，原 odom 年龄、底盘保持超时与停止分支保留。

## 实施范围

三条现有生产链路已接入 `ik::Preprocess`，缓存和输入组装从 ROS 节点/runtime 迁至 `src/preprocess/adapters/`。输入历史默认 64 项，可在同一 YAML 的 preprocess 段配置；TF 使用反馈 FIFO，ESDF 只留最新一项，已交付帧独立持有地图引用；目标覆盖仅影响下一轮。反馈、夹爪、目标各有独立历史及有效性/事件状态。普通解析和 Skeleton 只消费新目标，WBC 保留周期计算和断流一次停止。

物理 reset、启动反馈等待仍通过 ROS 门面访问 Preprocess 的反馈/控制接口；门面不持有第二份缓存，不调用底层运动学。Solver 仅通过 init/step/reset 调用，实际发布历史仍由执行域持有。三个后处理库、发布协议和现有线程结构保持；本次没有新增发送线程。

三条链路已共用通用前后窗口选择器，当前后端声明均为单点。正式 TargetCmd ROS 消息适配和 FSM YAML 部署路由仍未完成。既有 TargetCmd 选帧核心与测试保留，不能把三条 legacy 链路接入称为新协议上线或实机验证。具体输入快照规则见 [Preprocess 实现](preprocess/implementation.md)。
