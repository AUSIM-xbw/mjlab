> 2026-11-26 后续：hotel / express 已在独立分支完成算法隔离及原分支差分。
> 入口仍为统一 Solver.init/step/reset；详见
> [实现范围、配置与验证记录](hotel_express_isolation.md)。
> 1056 帧数值对照一致；回归结合复测 C++ 55/57、Python 10/12，保留既有失败。

# Solver 实现方案

用户已确认：Analytic IK、Skeleton retarget、Jacobian WBC 三条现有链路纳入设计；RL 只预留接口。保留连续与 Free 两类策略，共享底层能力，不在本次重构中统一 Skeleton 的跟随行为。

四个后端的响应 FSM 状态与接收消息内容均通过 YAML 路由配置，Solver 自身不硬编码 TELEOP/MODEL/MOTION 分配；init 返回能力，装配时据此校验配置。TargetCmd 的按状态选帧由 Preprocess 完成，Solver 声明输入需求。2026-11-21 用户进一步简化：Preprocess 交付快照后，Solver → Postprocess → 发送顺序完成，不再检查当前轨迹身份或目标执行时间，不因新包替换、FSM 切换或目标时间已过而丢弃已交付结果。FSM 切换清理尚未交付的输入；当前帧完成处理及发布历史登记后，再由求解线程串行 reset 会话记忆，不调用物理回零。配置结构见 [路由方案](../routing_configuration.md)。

## 当前生产输入边界（2026-11-26）

三条生产入口均从 `Preprocess.takePrepared` 获取 `PreparedInput`：`frame` 直接送给 `Solver.step`，`publication` 是同一输入事务冻结的后处理上下文。ROS 节点不再拥有 pose/body/odom/reference 缓存；runtime 不再逐字段拼装 AnalyticInput、SkeletonInput 或 JacobianInput。既有 init 返回模型描述、reset 恢复算法状态、物理 reset 独立发布及必要出口成功后提交历史的规则保持。

2026-11-26 三条适配器进一步共用 Preprocess 目标/反馈 FIFO 与通用窗口选择器，删除各自独立最新输入缓存。init 声明的窗口需求在启动时注册，frame.input 包含实际选中窗口，payload/publication 从同一记录组装。当前三个后端仍使用单点需求，Solver 数值实现未改动。

具体实现见 [Preprocess 生产接入](../preprocess/implementation.md) 与 [当前目录图](../module_layout.md)。正式 TargetCmd ROS/FSM 路由和独立发送线程仍待实施，以下按日期保留早期交付记录。

## 2026-11-21 代码交付状态

已新增统一接口 `src/common/solver.h/.cpp`、控制点残差计算 `src/common/candidate_evaluator.h/.cpp`，以及 `analytic_ik`、`skeleton_wbc`、`jacobian_wbc` 三个可独立调用的后端。构建目标为 `ik_common`、`ik_solver_analytic`、`ik_solver_skeleton`、`ik_solver_jacobian`；它们不链接 ROS transport。RL 只有 Backend 枚举扩展位，没有占位推理实现。

用户后续确认直接复用原有整身求解体系，已移除新增单臂包装类及其额外实例、构建项和专用测试。四个现有模型类去掉 MQ02_ 前缀，命名为 WholeBodyKinematic、WaistKinematic、SingleArmKinematic、CollisionChecker；声明、定义、构造函数、调用方和现有测试统一使用新名，不保留旧类名别名。求解策略、参数与历史提交语义保持不变。

```text
AnalyticIkSolver / SkeletonWbcSolver
└── WholeBodyKinematic（每个后端独占自己的模型）
    ├── WaistKinematic
    ├── SingleArmKinematic（左臂）
    ├── SingleArmKinematic（右臂）
    └── CollisionChecker

JacobianWbcSolver
└── embodied_robot_model::WholeBodyIK
```

本批输入边界为已解码的后端值对象：`ik::PreparedFrame` 组合现有 `Preprocess::PreparedFrame` 元数据与只读 `SolverInput` payload。AnalyticInput 沿用旧 wrapper 已标定的解析腕点和完整反馈约定，不对该目标重复做末端标定；SkeletonInput 接受人体数据及 odom，或已有 mapper 输出；JacobianInput 接受具名笛卡尔请求、参考、反馈和只读环境快照。正式 ROS/TargetCmd 对象名、坐标和权限映射适配仍属于独立接入阶段，不能直接将任意 TargetCmd payload 当作这三种输入。当前三个后端声明 n1=n2=0，不静默忽略不匹配的窗口需求。

统一 `init` 返回能力，失败后禁止 step；`step/reset/init` 在实例内串行。`reset` 不产生物理回零命令；普通 reset 清会话记忆，Analytic 在下一有效手臂目标时恢复参考。物理 reset 完成/取消后可通过 `AnalyticResetInput` 提供同帧反馈和已发布腰部位置恢复 seed；反馈不足返回 WaitingFeedback，允许随后重试。结果保留输入票据、源时间、锚点时间和 FSM 用于输出关联，不回查 Preprocess，不按目标时刻、generation 或 epoch 门控输出。`recordPublication(result, published, history)` 只在本地必要出口完整成功后替换只读历史；调用者需先完成本帧发送登记，再启动依赖该输出的下一轮求解。

Analytic 后端已封装初始化/重同步、held、逐腰轴模式、连续双臂/被动腰调用、按来源回零许可和发布历史提案；复用原数值/解析候选、碰撞、排序和预算。Skeleton 复用现有 mapper 与 solveRetargetFrame，保留 Theta/ChassisWaist 和 Free；独立底盘 tick 仍使用现有 RetargetChassisController，不并入人体帧 step。Jacobian 复用 vendored WholeBodyIK，提供累积迭代、完整诊断状态、单个选定状态、lazy-base 首轮记忆提案和环境快照寿命保护；旧 wall timer、参考字段更新和输出编码仍在生产节点，生产迭代求解已通过统一 step 调用。

`gSolverParams` 已移为每个 WholeBodyKinematic 实例的私有值，其持有的左右臂模型获得同模型参数副本；保留显式 loadSolverParams 与只读 solverParams()，重新加载只更新所属模型。WaistReturnGateHistory 由所属模型参数构造或 configure，不能再依赖“最后构造的求解器”的全局参数。Analytic 后端和回放夹具已改为显式绑定。几何/选解实现仍复用 `src/common/robot_model/kinematic.cpp`，新增 `ik_kinematics` 无 ROS 库，旧 `ik_solver_core` 保留 TF 兼容入口。

调用示意（已具备解码后的 analytic_input 与取出的 prepared）：

```cpp
std::unique_ptr<ik::Solver> solver = std::make_unique<ik::AnalyticIkSolver>();
auto options = std::make_shared<ik::AnalyticOptions>();
options->config = YAML::LoadFile(config_path);
auto initialized = solver->init({"analytic", options});
// 只有 initialized.status == Ready 才进入执行循环。
ik::PreparedFrame frame{prepared, analytic_input};
ik::SolverContext context{steady_now_ns, published_history};
auto result = solver->step(frame, context);
// Postprocess 使用 result 和本轮输入处理有效字段；随后由发送线程发送。
// 实际发送完成后，调用者登记发布事实，不在 step 返回时提前提交。
ik::recordPublication(result, all_required_outputs_published, published_history);
```

`test/solver_backends_test.cpp` 覆盖真实后端差分、参数隔离、失败发送不提交、held 生命周期、200/100 ms 门槛、reset、Preprocess 交付后替换/FSM 变化仍继续处理，以及 WBC 累积积分和 lazy-base 首轮提交。生产 main 与 WBC 节点已换接统一 Solver，Postprocess 已于 2026-11-25 提取；正式 Preprocess ROS 适配与独立发送线程仍未迁移，不能据此宣称整条重构流水线或实机验收完成。

### 生产入口统一调用（2026-11-21）

生产调用者持有 `std::unique_ptr<ik::Solver>`，启动时实例化所需后端并调用 `init`，每轮只通过 `step` 发起 IK。main 不再直接调用 theta/waist 采样、单臂 seed 恢复或 `solveRetargetFrame`；WBC 节点不再持有 `WholeBodyIK` 或调用其 `Solve`。

| 生产路径 | 实例与配置 | 输入/输出边界 |
|---|---|---|
| normal / auto | 每个进程一个 AnalyticIkSolver，同一 YAML 的 general_config / auto_general_config | wrapper 快照 → step → 原结果/关节发布器 → recordPublication |
| Skeleton 启用分支 | 一个 SkeletonWbcSolver，同一 YAML 的 retarget 配置 | 已解码人体帧/odom → step（映射和 IK）→ 原 retarget 发布器 → recordPublication |
| Jacobian WBC | 每个 WBC 节点一个 JacobianWbcSolver，同一 YAML 的 whole_body 配置 | 反馈/目标/参考/ESDF 快照 → step（全部内部迭代）→ 原窗口选择、平滑、编码和发布 → recordPublication |

```mermaid
flowchart LR
    A[main：normal / auto] -->|Solver::step| B[AnalyticIkSolver]
    C[main：Skeleton 分支] -->|Solver::step| D[SkeletonWbcSolver]
    E[WBC timer] -->|Solver::step| F[JacobianWbcSolver]
    B --> G[WholeBodyKinematic]
    D --> H[WholeBodyKinematic]
    F --> I[WholeBodyIK]
    B --> J[原有后处理与发布]
    D --> J
    F --> J
    J --> K[recordPublication：登记已发布历史]
```

2026-11-25 收敛后，`MQ02_Ros` 只继承 rclcpp::Node，构造时接收 `Solver::init` 返回的 `WaistIoDescription` 值副本，不再持有 WaistKinematic。main 不再读取底层腰部对象；WBC 节点删除额外 RobotModel，使用 init 返回的 `JacobianModelDescription` 进行反馈和输出关节映射。数值求解模型及 lazy-base 跨帧记忆仅由后端持有。底盘独立速度 tick 不属于 IK 求解，沿用既有控制器。

reset action 的物理插值仍由 main 发布；后端 reset 负责清会话及反馈 seed 恢复。解析连续性、被动腰中心与 WBC 首次内部迭代的滤波记忆均通过状态提案在发布后提交。WBC 保留两种时间步长：exec_step_s 用于请求与累积积分，time_step 用于 lazy-base 和墙钟周期；max_iteration_time_ms 只告警，不截断或丢弃已完成结果。

Skeleton `publish` 不再检查源时间/接收时间是否在求解期间过期；取帧时原有时间戳开关继续生效，非法解仍拒绝。原话题、掩码、时间编码、独立夹爪、反馈年龄及断流速度停止语义保留。没有新增 YAML 文件、FSM 路由器或 RL 实现；本批接的是既有三条生产链，尚未接入正式 TargetCmd。

#### 2026-11-25 外层模型依赖收敛

- `InitResult::model_description` 是拥有自身存储的只读值快照，不含模型指针、几何回调或额外求解入口；reset、重新 init 和 Solver 析构均不改变已返回描述。
- Analytic/Skeleton 返回腰型、反馈方向和发布符号；生产 main 先初始化选中的一个 Solver，再创建消息节点。reset home 校验在后端 init 完成。物理 reset 插值、反馈完成判据和发布继续由 main 执行，seed 恢复继续调用 reset。
- `AnalyticInput::raw_hand_positions` 传入原始操作手控制点；step 根据同帧实测腰位返回 `AnalyticOutput::body_hand_positions`。转换在 held 补齐及求解选解前完成，不以 IK 成功与否决定看手有效性，不使用请求腰位或 held FK 作为操作手。wrapper 只消费这些值和原始快照掩码；臂基座坐标模式未提供转换结果时不猜测 body 系位置。
- Jacobian init 返回关节名称、body_state 名称、参考状态和零状态；外层只复制这些值，不再构造 RobotModel 或读取模型限位。command_limits 由后端自己的模型设置；lazy-base 参数校验也由 init 完成。exec_step_s/time_step 和原后处理窗口保持不变。
- 后端内部继续调用已有几何与求解核心；外层对求解器的执行调用仅有 init/step/reset。`recordPublication` 仍是发布成功后的历史登记，不增加结果身份或目标超时检查。独立底盘 tick 与速度停止逻辑不变。
- 未新增 YAML；正式 Preprocess/TargetCmd 接入、FSM 路由和独立发送线程仍不在本次实现范围。

本次验证（2026-11-25）：

- Release 全量构建通过。使用历史验证相同的真实 logger 提交 `53de5b0591e5301abf335f6a30044ee75dd3c3d1`，在 `/tmp/mq02-solver-boundary-logger/` 构建并关闭自动安装；未修改生产日志接口或安装/部署节点。构建日志 `/tmp/mq02-solver-boundary-build.log`。
- `ctest --output-on-failure -LE 'pytest|lint' -j 2` 执行 52 项 C++ 回归，结合配置夹具定向重跑，50 项通过。新契约覆盖三个后端的描述值、描述在 reset/reinit/析构后的独立性，以及不可达目标仍产生正确看手坐标、禁用手不参与看手。真实 main、物理 reset、被动节点、WBC 状态/关节映射/时间步长、ROS wrapper 和底盘控制契约通过。
- `whole_body_config_contract_test` 的 lazy-base 校验移入 init 后，原夹具其他必填字段缺失导致提前拒绝；已补齐 vehicle_offset 和 input_source，保留原错误内容断言及故意不存在的模型路径，继续确保非法配置先于模型加载被拒绝。未放宽断言。
- 剩余 `analytic_ik_service_analytic_fallback` 报 `replay must retain finite publishable outputs`，`wbc_runtime_additional_test` 报 `guard condition implementation is invalid`，与下方 2026-11-21 记录一致；本次未重新构建旧入口对照，也未为通过它们修改算法、限位或测试数值。日志 `/tmp/mq02-solver-boundary-cpp.log`、`/tmp/mq02-solver-boundary-config-retest.log`。
- 另行运行 8 项相关 Python 集成，全部通过：六项 Skeleton（两机型 Theta、ChassisWaist、时间戳关闭）、normal/auto 头控、物理 reset。未将 Python 计入 C++ 或覆盖率。reset 首次受本机 Python 3.13 消息扩展与 ROS Python 3.10 不兼容影响；换用已有 Python 3.10 消息安装并核对 ResetToHome.action 完全一致后通过。日志 `/tmp/mq02-solver-boundary-integration.log`、`/tmp/mq02-solver-boundary-integration-retest.log`。未重跑其余 Python 用例。
- 测试使用独立 ROS 域、临时 TMPDIR/ament 索引和 logger 配置；临时 logger、URDF 链接已清理。
- 生产入口源码检查没有底层模型对象及直接求解调用；owned-source 范围清单 60 个文件通过，`git diff --check` 通过。未测量新的覆盖率百分比，未进行实机验证。

#### 2026-11-21 生产接线验证记录

- Debug 全量构建通过，日志 `/tmp/ik-step-build-verified.log`。生产入口静态核对已无直接采样、单臂 seed 恢复、retarget 求解或 WholeBodyIK::Solve 调用；三个后端均经基类接口调用。
- `ctest --output-on-failure -LE 'pytest|lint' -j 2` 共 52 项 C++ 用例，结合修正新 reset 测试夹具的非法腰部位置后的定向重跑，50 项通过。涵盖三后端、真实 main、reset action、被动节点、消息/夹爪、WBC 生产节点/时间步长、几何/碰撞/连续性等。剩余两项见下表。
- 另行运行 10 项带 pytest 标签的生产集成用例，8 项通过：Skeleton 的两机型 Theta、ChassisWaist、时间戳关闭共 6 项，以及 normal/auto 头控、物理 reset。其余 2 项在修改前入口同样失败，见下表；Python 未计入 C++ 结果或覆盖率。
- Skeleton 联合模式实测约 289 ms，超过旧测试固定等待的 250 ms；测试改为截止时间内等待对应帧输出与诊断，保留原单次发布、掩码和独立 URDF 数值断言。未修改算法预算或生产时间门槛。
- 自动节点测试需加载包含 auto_analytic_ik_service 的 ament 索引；Python 设置 PYTHONNOUSERSITE=1 避免本机用户 NumPy 与系统 SciPy 冲突。临时 logger/URDF 链接用后清理。
- owned-source 清单 59 文件核验通过，git diff --check 通过。没有实机测试、部署或新的覆盖率百分比。

| 仍未通过的用例 | 核查证据 |
|---|---|
| analytic_ik_service_analytic_fallback（C++） | 仍为已在未修改 HEAD 上复现的 `replay must retain finite publishable outputs` |
| wbc_runtime_additional_test（C++） | 仍在测试更换节点后报 `guard condition implementation is invalid`，与初次后端交付记录一致 |
| analytic_ik_service_target_pose_resync（Python） | 本批入口及修改前 main/wrapper 均失败于“连续输入”断言；实测前一轮含等待约 178 ms，再等待 140 ms，已超过配置 300 ms 的输入间隔门槛，不能把此输出当作无中断证据 |
| analytic_ik_service_waist1_control（Python） | 本批入口及修改前 main/wrapper 均在陈旧 held 首次锚定冻结、rotation yaw 未推进两处相同断言失败；没有为通过测试改变生产 gate、限位或阈值 |

C++ 记录 `/tmp/ik-step-tests.log`、`/tmp/ik-step-backends-ctest.log`；Python 记录 `/tmp/ik-step-integration-retest.log`、`/tmp/ik-step-analytic-integration.log`。修改前对照使用 `/tmp/ik-step-before-ez3dodur` 的 main、ros_wrapper 及头文件，复用本批未改动的几何/候选核心，单独构建为 `/tmp/ik-step-old-main/analytic_ik_service_node`；对照日志为 `/tmp/ik-step-resync-baseline.log`、`/tmp/ik-step-waist-baseline.log`。

### 类简化与重命名验证

全量构建通过，包括三个后端库、normal/auto 生产节点和现有测试目标。与本次修改前快照逐文件核对：除删除单臂包装及其专用测试片段外，C++ 源码和头文件仅替换四个类名，没有算法或参数变更。`ik_common` 归档只包含统一接口和控制点残差计算，已无单臂包装对象文件。

使用 `ctest --output-on-failure -LE 'pytest|lint'` 运行 22 项相关 C++ 回归，21 项通过，包括三后端、Preprocess、retarget、FK、独立 URDF、碰撞、连续性、被动腰和平滑/采样。唯一失败为 `analytic_ik_service_analytic_fallback`，仍是初次交付时已在未修改 HEAD 上复现的 `replay must retain finite publishable outputs`；不宣称全量测试通过，本次未重复执行其余未受影响的节点回归。

覆盖范围清单同步移除两个包装文件，当前 59 个生产文件核验通过；未重新测量覆盖率。构建日志为 `/tmp/ik-class-rename-build.log`，相关 C++ 回归日志为 `/tmp/ik-class-rename-tests.log`。

### 初次后端交付验证记录（本次简化前）

- ROS Humble / Debug 全量构建通过；使用真实 logger `53de5b0591e5301abf335f6a30044ee75dd3c3d1` 在临时目录构建，未向旧 logger 注入兼容宏或修改生产 main 的日志调用。
- `analytic_ik_service_solver_backends` 通过，包含三个真实后端；Preprocess 回归通过。
- C++ 回归使用 `ctest --output-on-failure -LE 'pytest|lint' -j 2`。补齐任务 TMPDIR、morphi_msgs 运行时库、ament 索引和临时 logger 配置后，共 52 项 C++ 用例中 48 项通过（含单独重跑），4 项仍失败，见下表。未宣称全量回归通过。
- 修复原有 head_follow_hand Python CTest 入口缺少 `pytest` 标签的问题；项目 11 个 Python 测试入口均保留该标签，不计入上述 C++ 结果。
- owned-source 清单核验通过，共 61 个生产文件；这只是覆盖范围清单核验，没有生成本批覆盖率百分比。Solver 本批未执行 sanitizer 或实机测试。

| 未通过用例 | 本批核查结果 |
|---|---|
| analytic_ik_service_analytic_fallback | 用未修改的 HEAD `c80ee2c` 的源码/头文件、相同配置和夹具独立构建，仍触发 `replay must retain finite publishable outputs`；未调整阈值或断言 |
| reset_feedback_contract_test | 在进程退出析构阶段 double-free；gdb 栈位于系统 `liboctomap.so.1.9`，ldd 同时显示系统和 cmeel 两套 OctoMap |
| analytic_node_event_test | 无机型启动的错误分支已正确报错，随后同样 double-free，导致“正常拒绝启动”退出码断言失败 |
| wbc_runtime_additional_test | 报 `guard condition implementation is invalid`；该测试及其 whole_body_mode/embodied 核心本批未改动，仍需单独排查旧节点生命周期 |

构建/测试日志保留于 `/tmp/mq02-solver-final-build.log`、`/tmp/mq02-solver-full-test.log`、`/tmp/mq02-solver-runtime-retest.log`、`/tmp/mq02-solver-main-retest.log`；旧解析基线记录在 `/tmp/mq02-solver-baseline/`。真实 main、reset action、passive node 在补齐环境后通过，不把首次环境错误归因于 Solver 算法。

## 统一接口

按飞书要求，统一 Solver 定义放在 `src/common/solver.h/.cpp`，具体求解器位于 `src/solver/<backend>/`。

| 接口概念 | 输入 | 输出及失败语义 |
|---|---|---|
| init | YAML 路径/已解析配置视图、模型资源、后端依赖 | 已验证能力、输入窗口要求及只读模型描述（腰部转换值或关节布局/默认状态）；失败不启动半配置实例 |
| step | 不可变 PreparedFrame、只读已提交历史版本 | SolverResult 与状态提案；逐臂失败和整帧失败区分，不发布 |
| reset | 原因、反馈/已发布快照、epoch | 清理/重建算法内存的结果；失败保留等待同步，不产生物理 home 运动 |
| capability 描述 | 初始化结果的一部分 | 支持的输入、控制模式、腰型、反馈历史数量、目标前后窗口需求、输出格式和调度方式 |

接口仍以 `init/step/reset` 为核心；能力描述可作为 init 的返回元数据，不强迫运行时反复动态探测。提交由 runtime 的 StateStore 处理，step 不能假设自己返回即已发送。需要模型隐状态的后端可返回 opaque state 提案；同一执行域不允许并发 step/reset。

输入不是直接传 Preprocess 对象，而是其输出值，避免 Solver 依赖缓存实现或 ROS 回调。普通解析与 Skeleton 接收不同目标 payload，Jacobian 接收具名笛卡尔任务和只读环境/参考快照；公共接口不要求后端接受自己不支持的字段。

TargetCmd 的 TELEOP 输入为最新有效包最后一帧；MODEL 输入为以首个 stamp >= now 的帧 i 为锚点的闭区间 [i-n1,i+n2]。n1/n2 由所选 Solver 声明，可为零；目标窗口可含过去和未来目标，反馈历史只有已接收状态。窗口内过去目标用于算法上下文，不作为补执行请求；不能把未来目标当未来实测反馈，也不能不经能力声明静默忽略所需窗口。输入窗口不改变“每锚点一个执行点”的输出约束。

## 公共能力分解

| 公共组件 | 现有位置 / 复用方式 | 共享内容 |
|---|---|---|
| WholeBodyKinematic / WaistKinematic | `kinematic.h/.cpp`，后端直接使用整身模型 | 腰型、肩位、标定、坐标变换、双臂与腰部采样、组合安全检查 |
| SingleArmKinematic | `kinematic.h/.cpp`，由整身模型持有左右臂实例 | 解析分支生成、完整 FK、theta 恢复、耦合限位基础能力 |
| CandidateEvaluator | 原跟随残差与碰撞辅助 | 原控制点 ep/eo、有限性、限位、球壳和碰撞几何计算 |
| CollisionChecker | `self_collision_check.*`，由整身模型持有 | 胶囊、夹爪、共享底盘球与明确豁免规则 |
| Result/History types | `WholeBodySolveResult` 等 | 逐臂结果与不可变历史契约 |

`solveWithThetaSampling` 同时处理双臂目标、肩部变换与组合检查，继续由 WholeBodyKinematic 提供。单臂解析、FK 和 theta 恢复直接使用它持有的 SingleArmKinematic；不为这些已有能力增加包装层或额外模型实例。

接口应显式区分请求原控制点、解析腕点和候选 FK，原目标误差在正确控制点计算。ep 单位 m、eo 单位 rad；未计算返回明确不可用，不能以零误差表示失败。几何裁剪结果保留 reachClamped。

原 `gSolverParams` 全局变量已按本批代码移为实例参数；碰撞检查器仍由所属后端独占，按本轮腰位计算，不在实例间共享。后端 init 后不暴露配置修改入口；旧公开模型的显式加载接口保留。后续进一步拆模型与工作区时仍只能共享只读资源。

## 连续版与 Free 版的准确差异

基线依据：`src/common/robot_model/kinematic.cpp` 的 `solveWithThetaSampling`（2270 起）、`solveWithThetaSamplingImpl`（2284 起）、`solveWithThetaSamplingFree`（4652 起），及 `src/solver/skeleton_wbc/retarget_solver.cpp`。

| 比较项 | solveWithThetaSampling | solveWithThetaSamplingFree |
|---|---|---|
| 使用方 | 普通/auto 解析、被动腰试解 | 当前 Skeleton theta；其相关底盘腰搜索保留原专用路径 |
| 关节参考 | 必传 ArmCommandContinuity，来自发布历史或可信初始化反馈 | 复制传入 jointCmd 作为距离选优参考；不是完全无参考 |
| 单帧步长 | 每关节实际数值差不超过配置 maxJointStep；不以 2π 抹平跳变 | 无该硬门槛，可能直接跳到较远分支 |
| 候选 | 每 theta 收集有限原始解析分支，统一安全筛选 | 各 theta 调用现有单臂 solve，再比较已选解析/近似候选 |
| 无可用解析候选 | 在限位/连续性窗口内投影和局部数值优化，两个起点，有界回溯 | buildApproximateSolution 生成限位投影近似候选，按 approximateErrorThreshold 准入 |
| 排序 | 已到达优先；加权距离最小锚点的容差带内比较真实控制点误差 | 解析优先；距离比较，近似距离平局再比较近似误差，使用原逐对比较 |
| 无进展 | 可重验安全保持，区分 Held / TargetLimited / Reject | 没有连续版那套渐进推进/保持协议 |
| 最终双臂组合 | 冲突时尝试安全单臂推进，再考虑保持 | 保留现有 sample 检查及夹爪启用后的最终重验；不能宣称与连续版等价 |
| 结果 | success 可包含有限保持/受限推进；另有 TargetReached | exact/approximate 与误差；调用者另判 valid/exact |

两者都保留原模型、限位和已有碰撞逻辑；Free 不表示无限制运动，也不表示经过了连续版完全相同的安全路径。两者的 exact 都不能单独证明到达未裁剪目标。

用户确认的落点是两个明确策略类，不能新增一个普通 IK 可调用的 `disable_continuity=true` 总开关。公共几何工具迁移时保持调用模式，Free 的旧近似阈值及逐对排序只存在于 Skeleton 兼容策略，不把它恢复到普通连续 IK。将来若要统一需另做行为迁移。

## AnalyticIkSolver

内部建议分为连续双臂跟随、被动腰采样、目标/反馈同步、held 锚点和回零许可五个组件。Runtime 负责何时调用，算法组件负责本轮用什么目标和候选。

每轮先处理输入事件标记与初始化/resync，再由选定同一反馈快照准备连续性参考和腰位。主动模式用实测腰位求手臂，目标腰位只影响发布；全局 hold 固定 reset；被动模式使用候选腰假设，active 升降用当前实测高度参与几何、上游高度独立发布。不能把“求解几何腰位”和“最终命令腰位”合并成一个数组。

单手被动控制时，另一手以 <=200 ms 的最新有效完整反馈 FK 建立固定 body 目标，参与普通双臂求解。锚点建立后不逐帧重建；建立失败冻结全部腰（含 active 升降）并只求操作侧；双手无效清 held，允许独立主动升降。200 ms 首次门槛与中断重同步 100 ms 分开。

保持既有顺序：收集全部解析候选 → 原始候选限位/连续性/碰撞筛选 → 无可用解析才投影与数值兜底 → 最终双臂组合重验。数值预算、theta 网格、腰部候选预算不增加，hold/reject 不推进 seed。

被动试解使用同一发布历史的副本，保留 main 的位置优先/姿态决胜恢复和当前联合平滑回零策略。return_gate 的原操作手窗口按来源隔离，held 不投收手票；A OR B 仅许可中心真正到达后的可选回零，不限制非精确恢复。

碰撞检查留在 Solver 和公共约束库，不能等 Postprocess 才检查选中候选。夹爪由候选完整七轴 FK 还原，底盘球固定在 base_link，采样/数值/保持/最终组合都保留原检查。Postprocess 不通过关节平滑或裁剪破坏已验证组合。

## SkeletonWbcSolver

组合已有 Human2RobotRetarget mapper、solveRetargetFrame 与底盘/腰搜索。骨架几何、控制器末端标定、odom 到 world/body 转换属于该后端；Preprocess 只负责帧合法性与缓存，不承载人体映射算法。

保留 Theta / ChassisWaist 两种已有模式、Free 策略、使能语义与 RetargetSolverState 的发布后提交；不强制新增 body_state 初始化，不把 IK 输出 NaN 写回下次参考。底盘 lazy filter 的时间更新与停止边沿单独封装，不能因仅共享一个 step 接口删除其独立 tick。

vendored human2robot 及 SOURCE.json 优先原样复用；本次接口适配置于本仓后端边界。确需改 vendored 时另列差分与来源哈希，不能复制第二套同名实现。

## JacobianWbcSolver

从 WholeBodyIKDeployNode 提取模型构建、请求构造、NullspaceSolver 调用、active-set、迭代积分和求解相关 lazy-base 过程；保留 Pinocchio/vendored core。地图更新线程/点云解码留接收适配，step 获取一致环境快照，不在数值迭代中等待 TF 或更新地图。

`iteration_step_scale`、速度限制、迭代步长、关节可动掩码及界外恢复全部保留在 solver 内；积分结果同时供下一内部迭代和轨迹输出使用，不能搬到 Postprocess 后再回传改变迭代语义。输出完整迭代记录及关节/底盘速度信息，后处理只选择输出窗口并沿用既有平滑与时间编码。

原 wall timer、request dt、积分 dt、输出栅格和 lazy-base dt 各自保留；统一接口不自动统一时基。TargetCmd 的 TELEOP 末帧/MODEL 前后窗口读取是新增来源策略，legacy WBC 的定时求解/超时行为单独保留。

TargetCmd 每个选中锚点只输出一个执行点；Solver 可保留完整内部迭代，结果带锚点身份、FSM 及可执行选定状态，MODEL 保留锚点执行时刻。完整迭代只供诊断，n1/n2 输入窗口也不展开成执行轨迹。TELEOP 输出时间编码独立待明确。MODEL 保留锚点时间用于编码，但求解后和发送前均不检查目标时间是否已过。

TargetCmd 腰权限关闭时必须使用实测几何并禁止该轴运动/输出；不能求解时允许腰动、到输出时才写 NaN。解析路径也不能把关闭权限映射为 legacy `disabled/hold` 并发 reset home。MZ2603 的 yaw/pitch/roll 与 lift/pitch/yaw 权限位不一一对应，须有显式能力映射；未定义的 lift/roll 处理列为决策项。

## RlWbcSolver 扩展点

只设计 init 的模型版本/运行设备、输入 schema 与历史需求、step 的推理与结果、reset 的 hidden state 清理。没有权重、归一化、动作空间和控制频率依据，不添加空 .cpp 或伪推理。未来接入必须声明其输出可否被现有 Postprocess 安全承接，以及算法记忆与实际发布结果的提交关系；不增加目标时间过期丢弃机制。

## 验收

相同配置、反馈、输入事件和已提交历史下，新旧后端应保持候选结果/状态/seed、输出有效位和求解预算一致。分别验证连续与 Free，不能用 Free 的成功率证明连续版等价；覆盖独立 URDF、碰撞、held、回零、最长保持/恢复、retarget、WBC 迭代与字段更新。新加双实例不同配置回归，证明全局参数迁移后互不污染。

## 功能目录收敛（2026-11-25）

见 [实际目录与生产调用链](../module_layout.md)。本次只拆分职责和移动文件；原模型、约束、采样及数值断言保留。`main.cpp` 委托 runtime；ROS 接收/发布与后处理构建分离。reset 与底盘支链仍保留独立的物理控制语义，不增加发送前取消或目标超时门控。验证结果：

- Release 全量构建通过，日志 `/tmp/mq02-layout-build-final.log`。机型 YAML 和第三方源码没有变更；共享模型/约束文件与 HEAD 对照，仅 include 和路径注释有变化。
- 53 项 C++ CTest（排除 pytest/lint）有 51 项通过；新增 `postprocess_publication_test` 通过。两项未通过仍为 `analytic_ik_service_analytic_fallback` 的有限输出断言、`wbc_runtime_additional_test` 的 guard condition 错误，错误文本与前次一致。本轮未重建这两项旧算法/executor 基线。日志 `/tmp/mq02-layout-cpp-tests.log`。
- 全部 11 项 Python 集成有 9 项通过：六项 Skeleton、头控、物理 reset、目标中断重同步。`waist1_control` 的陈旧 held 首次锚定冻结断言失败，与既有记录同类；本轮首次扩展执行的 `passive_waist` 在左右 held 的同一冻结断言失败，其修改前入口对照见下方。没有放宽数值断言。日志 `/tmp/mq02-layout-python-tests.log`。
- 独立 `IK_PREPROCESS_ONLY=ON` 构建/测试通过。保留原导出头文件集合、按新目录前缀安装后，独立外部 CMake 工程 `find_package(analytic_ik_service)`、包含模型/约束/TF 头、链接并运行通过。日志 `/tmp/mq02-layout-preprocess.log`、`/tmp/mq02-layout-export-consumer.log`。
- 覆盖率范围清单更新为 92 个生产文件，路径与声明头哈希校验通过；未重新测量覆盖率。测试均为本机离线/合成 ROS 输入，不代表实机验收。

修改前入口对照：从本次修改前 HEAD `2a492a8` 取出原 `src/main.cpp`、`src/ros_wrapper.cpp` 和头文件，在 `/tmp/mq02-layout-baseline/` 编译独立二进制，复用已核对未改算法的 Solver/模型库。仅执行 `passive_waist` 的 `test_rotation_left_held`、`test_rotation_right_held` 两个失败场景，均在相同 `assert_allclose(command[:3], frozen)` 处得到 `[NaN, NaN, NaN]` 对 `[0.17, 0.17, 0.17]` 的失败。这是入口对照，不是重建整个旧仓库。日志 `/tmp/mq02-layout-baseline-build.log`、`/tmp/mq02-layout-passive-baseline.log`。不修改本次范围外的 held 算法，也不修改断言。


## Preprocess 生产接入验证（2026-11-25）

本轮将三条输入缓存与组帧迁入 Preprocess adapters；运行循环直接消费完整 frame 与 publication。与迁移前工作树快照 `/tmp/mq02-preprocess-before` 逐文件对照，solver、common/robot_model、common/constraints、postprocess、runtime/reset、runtime/chassis 的文件内容未改动。

- Release 全量构建通过，日志 `/tmp/mq02-preprocess-build-verified.log`。继续使用前述真实 logger 与 ROS Humble 环境，未新增 YAML 或放宽限位/断言。
- C++ CTest 排除 pytest/lint 共 54 项，52 项通过；新增 `analytic_ik_service_preprocess_pipeline` 通过。失败仍为 `analytic_ik_service_analytic_fallback` 的 `replay must retain finite publishable outputs` 与 `wbc_runtime_additional_test` 的 guard condition implementation is invalid；与迁移前记录同名、同断言/错误，本轮不将其改为通过。日志 `/tmp/mq02-preprocess-cpp-tests.log`。
- `IK_PREPROCESS_ONLY=ON` 独立构建和原核心测试通过，日志 `/tmp/mq02-preprocess-standalone.log`。安装到新前缀 `/tmp/mq02-preprocess-install` 后，独立工程包含 `preprocess/input_adapter.h`、链接导出的 `ik_preprocess`，注册适配器/入队/取快照并运行成功；日志 `/tmp/mq02-preprocess-export-consumer.log`。
- 新回归检查快照隔离、两个来源的公平消费与夹爪隔离、无效反馈 FIFO 和原有效时间保留、Skeleton 输入去重与独立夹爪，以及 WBC 周期/前馈/参考回退/一次停止和恢复 reset。现有节点事件、物理 reset、被动节点、实时参考和 WBC 时间步长 C++ 回归均通过。
- 覆盖清单与当前一方生产源码集合一致；本轮未重新采集覆盖率，不据 manifest 校验宣称覆盖率达标。上述验证均不代表实机部署或实机验收。

- Python CTest 初跑 11 项中 8 项通过（`/tmp/mq02-preprocess-python-tests.log`）。六项 Skeleton、头看手、目标中断重同步通过；`waist1_control` 与 `passive_waist` 重现旧记录中的 held 冻结 NaN 断言。另有一次 `reset_to_home` 物流子例报告 `pending pose replayed after reset completion`：随后保持代码和断言不变，物流定向复测通过（`/tmp/mq02-preprocess-reset-probe.log`），整组 4 个 reset 子例复测全部通过（`/tmp/mq02-preprocess-reset-retest.log`）。旧 HEAD 入口的同一物流定向测试也通过（`/tmp/mq02-preprocess-reset-baseline.log`）。首次 reset 失败未再次复现，不能将话题到达顺序推测写成已确认根因，也不能将初跑记成全通过。
- 验证结束后移除本轮临时 logger 配置和相邻 robot_urdf 软链接，保留 `/tmp` 日志用于复核；未部署、未提交 Git。

## 生产 YAML 链路选择整理（2026-11-26）

主 YAML 顶部新增 `pipelines.general/auto.solvers`，显式选择 analytic_ik、skeleton_wbc、jacobian_wbc 或支持的并行组合；空列表禁用入口。解析与 Skeleton 互斥，两个入口不能重复拥有共享 Skeleton/WBC。新格式与旧 `run_whole_body` / `retarget.enabled` 混用拒绝启动，无新段的外部旧配置保持原 additive WBC 行为。

Runtime 现在支持真正 WBC-only 启动，不构造解析/Skeleton Solver 或 MQ02_Ros，也不要求解析配置段。并行场景先验证两条链路的配置、模型和 ROS 传输，再启动 WBC executor。构造及 executor 仍排除解析 CPU 4–7；普通/Skeleton 的 step、物理 reset、独立底盘和发布历史规则保持原样。

五份机型主配置默认仍为普通/auto 解析。结构化比对确认，除了选择字段迁移和三份 WBC 配置增加独立 `whole_body_ik_deploy_node` 节点名，其余 YAML 值完全一致，包括模型、限位、标定及算法数值参数。没有新增 YAML 文件。字段位置和可复制组合见 [生产配置说明](../pipeline_configuration.md)。

验证结果：

- Release 全量构建通过：`/tmp/mq02-pipeline-build.log`。
- 相关 C++ 回归 **12/12** 通过：配置选择契约、五机型默认选择、旧配置兼容、WBC 配置/运行、实际生产入口事件/物理 reset/被动链路、Skeleton 时间校验、Preprocess 快照和 Solver 后端。日志 `/tmp/mq02-pipeline-cpp-tests.log`。
- Python 集成 **4/4** 通过：新增生产入口选择、V1.2/V1.0 Skeleton 输入集成、头看手入口。日志 `/tmp/mq02-pipeline-python-tests.log`。
- 新增 `pipeline_startup_test.py` 使用临时 YAML、独立 ROS 域和隔离话题，验证两个可执行入口分别仅启动 WBC、解析/WBC 显式并行、禁用入口及混用新旧字段的具体拒绝原因。WBC-only 配置刻意不含解析配置段；按截止时间等待真实节点订阅可见，退出回收子进程。这是无目标输入的启动验证，不是运动闭环测试。
- 覆盖率源码清单已纳入新配置头，共 104 个自有生产文件；清单校验通过，未重新测量覆盖率百分比。
- `git diff --check` 通过。本次未重跑全量测试集，不覆盖或撤销前文记录的已有失败，也没有实机验证。

## 生产 FIFO 统一（2026-11-26）

三条现有链路的输入记录统一进入 Preprocess 的目标/反馈 FIFO，经同一个窗口选择器交付；适配器不再维护旁路最新目标、完整反馈或 WBC 实时输入状态。部分更新读取前一记录并产生新记录，Skeleton 在合帧规则之后记录已接纳夹爪。实际窗口、类型化记录和反馈视图进入 frame.input，后端 payload 与 publication 使用同一快照。配置仍在现有五份主 YAML 中，新增可选 preprocess 容量段；没有新增配置文件。

与本批修改前 HEAD 对照，src/solver、common/robot_model、common/constraints、postprocess、runtime/reset、runtime/chassis 及三个 runner 内容均未改变。startup 只增加 init 窗口需求注册；ROS 只增加容量配置及 WBC 输入时间元数据。五份 YAML 结构化对比确认，除新增 preprocess 容量段外，所有原值一致。

验证记录：

- Release 全量构建通过，日志 `/tmp/mq02-fifo-build-final.log`。继续使用前文真实 logger/ROS Humble 环境，链接保留已有 Boost 版本冲突告警。
- C++ CTest 排除 pytest/lint **53/55** 通过，日志 `/tmp/mq02-fifo-cpp-tests.log`。两项失败仍为 `analytic_ik_service_analytic_fallback` 的 `replay must retain finite publishable outputs` 和 `wbc_runtime_additional_test` 的 `guard condition implementation is invalid`，与前文基线记录相同；本批没有修改这些算法或放宽断言。
- 通用核心新增类型化历史/未来窗口、缺失窗口、流式消费/周期复用、会话清空、FIFO 淘汰和交付快照寿命回归。生产回归检查三条链路的真实窗口、后端历史需求接线、坏反馈不刷新有效年龄、WBC 部分累积/重复周期不推进前馈、Skeleton 待合帧夹爪溢出仍保留已接纳值；全部通过。
- `IK_PREPROCESS_ONLY=ON` 独立构建与核心测试通过，日志 `/tmp/mq02-fifo-core-final.log`。安装到 `/tmp/mq02-fifo-install` 后，外部 CMake 消费工程通过导出接口注册通道、写入类型化记录、选窗并检查记录值，编译运行通过；日志 `/tmp/mq02-fifo-consumer.log`。
- 覆盖范围清单与 104 个生产文件一致；移除未再使用的 InputHistory 头并纳入 FIFO 配置头。核对仅含声明的 wbc_runtime.h 后刷新其上一批遗留的清单哈希，生产头本身未改。本批没有重新测量覆盖率百分比。
- Python CTest **10/12** 通过，日志 `/tmp/mq02-fifo-python-tests.log`。启动选择、六项 Skeleton、头控、完整物理 reset 与目标中断重同步通过。`waist1_control` 在 `test_control_sources_and_held_arm_freeze` 重现 `NaN != 0.2199999988079071`；`passive_waist` 的左右 held 子例重现 `[NaN, NaN, NaN]` 对 `[0.17, 0.17, 0.17]` 的冻结断言。失败类型、位置及预期值与前文修改前对照一致；两个 anchored equivalence 子例通过。未修改这些测试或数值容差，不声称全量通过。
- `git diff --check`、覆盖清单路径/声明哈希及 YAML 值对比通过。临时 logger 配置与相邻 robot_urdf 软链接在测试结束后移除；没有实机部署或实机验证。
