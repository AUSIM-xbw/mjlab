# 共享契约与运行时设计

状态：整体为设计建议。2026-11-21 已创建 `src/preprocess/preprocess.h/.cpp` 单类核心，当前阶段的 PreparedFrame 等值类型嵌套在 `ik::Preprocess` 内。用户后续简化为 Preprocess → Solver → Postprocess → 发送；不做交付后的轨迹身份检查、在途取消或目标时间超时丢弃。下文 Runtime 仅指薄执行循环的装配、串行调用及发布登记职责，不要求独立框架；统一 Solver 和三个后端已新增代码，直接复用现有整身/单臂模型，不另建单臂包装，见 solver/implementation；2026-11-25 已提取生产 runtime/transport/postprocess，三条现有输入已接入 Preprocess，实际文件和边界见 [功能目录说明](module_layout.md)。本文件中的通用 TargetCmd/FSM/发送线程装配仍为拟定。

## 目标目录与构建边界

按用户要求，三个业务模块各有目录；保留飞书明确指定的 common 文件位置。建议模块头源同目录，通过 CMake target 的 include 路径使用；若未来需安装外部 SDK，再单独制定导出规则。

```text
src/
  common/
    solver.h / solver.cpp              统一生命周期与能力声明
    pipeline_types.h                  阶段间值对象、状态码、时间和身份
    candidate_evaluator.h / .cpp       控制点残差
    robot_model/                       腰/臂模型、标定、坐标变换
    constraints/                       耦合限位、自碰撞、公共检查
    config/                            验证后的配置、旧 YAML 适配
  preprocess/
    preprocess.h / .cpp                反馈历史/目标窗口需求注册与快照组装
    buffers/                          有界历史 FIFO、最新事件邮箱
    adapters/                         pose/gripper/body/skeleton/TargetCmd 解释
    trajectory/                       目标 FIFO、FSM 选帧与前后窗口
  solver/
    analytic_ik/                       连续双臂、被动腰、held 和回零许可
    skeleton_wbc/                      骨架映射、自由 theta/底盘腰搜索策略
    jacobian_wbc/                      现有数值 WBC、迭代与积分
    rl_wbc/                            未来模块；本次仅设计契约
  postprocess/
    analytic/                         符号、逐轴掩码、头控、解析输出
    skeleton/                         retarget 输出、底盘输出策略
    wbc/                              轨迹取窗、平滑和输出协议
  runtime/
    pipeline_runner.*                  执行域与调度
    reset_coordinator.*                物理 reset 与 seed 恢复
    state_store.*                     历史版本和提交
    route_policy.*                    来源/后端/出口关系
  transport/ros/
    input_adapter.*                   订阅、callback group、接收入口时间
    output_adapter.*                  publisher 与本地发送结果
    action_adapter.*                  reset action 协议
  main.cpp                            配置选择与对象装配
```

每个目录对应清晰构建目标：`ik_common`、`ik_preprocess`、`ik_solver_analytic`、`ik_solver_skeleton`、`ik_solver_jacobian`、`ik_postprocess`、`ik_runtime`、`ik_ros_transport`。目标名称最终随仓库命名习惯确认。

核心类型/FK/候选生成不依赖 rclcpp。ROS 消息在 transport 边界转为值对象；TF 查找、点云转换等 ROS 能力留在适配层，将带坐标系与版本的结果交给上层。Jacobian 后端独立链接 Pinocchio/vendored 数值模型，Skeleton 独立链接 human2robot，避免解析核心被迫依赖它们。第一阶段可沿用原构建依赖，最终按目标收敛。

`common` 只容纳多后端共享的稳定能力。现有 `src/common/robot_model/kinematic.h` 与 `src/common/robot_model/kinematic.cpp` 提供 WholeBodyKinematic、WaistKinematic 和 SingleArmKinematic，整身模型直接持有左右臂模型；无需在公共层再创建独立单臂实例。CollisionChecker 继续位于 `self_collision_check.*`。

## 阶段间数据契约

| 拟定对象 | 必须携带的内容 | 禁止的隐式行为 |
|---|---|---|
| InputEnvelope | 来源、接收序号、入口 steady 时间、可选源 stamp、来源会话/epoch、消息类型 | 以 stamp 代替事件 ID；改写零/重复 stamp |
| FeedbackSnapshot | 完整反馈、其原接收时间、最新消息是否有效、序号、坐标系 | 坏帧到来后给旧完整帧刷新年龄 |
| PreparedFrame | 输入身份、FSM、选择时 now、目标锚点及窗口内索引、n1/n2 与实际数量/缺失状态、generation/epoch、原始与转换目标、字段有效位、选定反馈及历史、控制事件 | 在 solver 内回读最新 ROS 缓存；跨计划拼窗；伪造未来反馈 |
| SolverContext | 只读已提交历史及版本、模型、选中配置、计算时间上下文 | 修改另一路求解实例的内存 |
| SolverResult | 来源/帧身份、逐臂状态、候选命令或轨迹、目标误差、候选 seed、提交提案 | 将“有可发布命令”等同“达到原目标” |
| OutputPlan | 最终线缆空间值、逐字段掩码、路由、消息时间、头控提案、对应历史版本 | 发送时重新取目标、再做 IK 或拼入新夹爪 |
| PublicationReceipt | 帧 ID、路由、epoch、各必要 publisher 调用结果、最终值/掩码 | 声称 ROS publish 返回代表实机已收到或到位 |

数值单位显式约定：位置 m、角 rad、速度 m/s 或 rad/s、力 N、力矩 N·m；配置中的手臂限位“度”只在原配置转换边界处理一次。内部未提供字段优先用有效位/optional 表达，ROS 出口按原协议输出 NaN。

PreparedFrame 和历史读取返回拥有稳定寿命的值快照或不可变共享快照；不得暴露 `deque` 元素引用让接收回调淘汰后悬空。浮点精度迁移阶段保留原 float/double 边界，避免顺手全改 double 导致选解排序变化。

结果使用明确变体：解析关节结果、Skeleton 结果、WBC 迭代轨迹。共享状态字段在外层，后端细节在各自 payload 中；不把 WBC 22 槽输出强行塞进解析 17 轴数组。

## 状态所有权

| 状态 | 所有者 | 更新时机 |
|---|---|---|
| 原始消息 FIFO、最新事件 pending、接收中断锁存 | Preprocess，每来源隔离 | callback 入队及消费事务 |
| TargetCmd 目标序列、窗口及锚点票据 | Preprocess，每来源/发布实例/generation/epoch 隔离 | 新包替换、FSM 清空与按当前状态选帧；目标上下文保留不等于重复执行 |
| 当前选中后端、reset/初始化阶段、执行域 epoch | Runtime | 控制事件与阶段转换 |
| theta/连续性参考、被动采样中心和方向等命令相关历史 | Runtime 的执行域 StateStore；Solver 读取并返回提案 | 对应命令完成本地发布后 |
| held 锚点、首次初始化等待、回零输入窗口等事件相关状态 | 对应 Solver 会话状态 | 已消费事件驱动；与发布历史分开，reset/resync 按规则清理 |
| 原始 solver 输出历史 | Preprocess 的带状态结果 FIFO | 每次 step 结束；明确区分未发布/已发布 |
| 头部选择/区域/速度历史 | Postprocess；提交受 Runtime 协调 | 输入确认按原语义推进，实际输出历史仅发送后提交 |
| 数值模型只读参数和碰撞几何 | Common 的模型上下文 | 初始化完成后只读 |
| WBC 迭代 scratch、热启动/滤波记忆 | Jacobian 会话 | 保留当前算法约定，区分迭代内更新与跨帧提交 |

“所有状态都等发布后才更新”并不正确：接收端松手/无效帧锁存及阶段切换必须即时生效。只有声称代表已发布指令的状态才受发布确认约束。回零和区域确认的输入计数、发布成功计数分别存放。

来源与执行域也不是同一概念。当前 main 的 model/auto 目标、夹爪、头控与 return_gate 分源，但 `ArmCommandContinuity`、held、腰部发布中心仍属于同一执行域；统一接口接入后由 Analytic 后端及其发布历史提案维护，主循环只持有已提交的只读历史。第一阶段按此事实建模；新增 YAML 路由显式声明执行域，同域记录真实发布事实，路由会话保留各自输入状态。FSM 切换清空 Preprocess 中旧会话尚未交付内容，当前帧完成后新会话按后端初始化规则重建，不直接复制两份历史宣称等价，也不把新包替换误作每次重置连续性。

## 调度、线程和提交

用户已确认同一流水线必须独立接收、求解、发送线程。建议同进程组合，不拆成三个 ROS 节点；WBC 原独立执行域保留，线程数量不必全进程恰好三个。

执行顺序：接收线程入队；求解线程在同一 FSM/epoch 下选帧取快照 → 处理控制状态 → step → postprocess；发送线程处理冻结消息 → 返回 receipt；求解线程提交历史并回送 Preprocess。TargetCmd 在 TELEOP 取最新有效包末帧，在 MODEL 以本轮 now 定位首个 stamp >= now 的 i 并取 [i-n1,i+n2]；不再统一等待提前量，不重复处理同一锚点。正常解析无新 pose 不重复 step；独立夹爪事件可绕过 solver。reset 和 legacy WBC 保持各自已有驱动机制。

每个执行域初期只允许一个未确认 OutputPlan：求解线程在收到发送结果前不启动依赖该输出的新 step；接收线程继续合并新输入。不同执行域可独立运行。这样不必让后续帧猜测前一帧是否真的发送，也不需要回滚多个推测结果。等待 receipt 有截止期限，超时进入明确故障状态，不阻止接收新输入和停止控制事件。

发送队列有界，消息、路由和本轮时间字段在后处理时冻结，发送线程按交付顺序处理；不因当前 generation/epoch 变化或目标执行时间已过而丢弃。FSM 切换只清理 Preprocess 尚未交付输入，当前帧完成处理与发布结果登记后，再串行 reset 后端并处理新会话。物理 reset/退出沿用各自明确控制流程，不用轨迹替换机制代替。

同一 OutputPlan 的 JointState、JointTrajectory、result 等消息冻结在一起；ROS 多话题不能原子提交。receipt 记录必要出口的逐项结果；部分发布失败不得宣称完整成功或自动重发旧目标。建议停止该执行域正常推进、保持独立安全事件通道，并用新鲜反馈重同步；此新增故障策略需在实现阶段通过故障注入冻结，保留 legacy 发布顺序的迁移阶段不暗改 `/ik_result` 时序。

接收仅做轻量解码/校验/缓存与通知，不调用求解、重型 TF 等待或发布。单消费者短锁取值，求解期间不持缓存锁。解析 CPU 4–7、WBC 构造及线程排除该范围、接收线程排除该范围，均保留完整掩码回读；正常退出与异常退出都 cancel/join 后再关闭日志。

## reset、初始化和来源切换

统一 Solver 的 `reset` 表示刷新算法内存，**不等同物理 reset_to_home action**。物理动作由 ResetCoordinator 负责纯关节插值、反馈到位判断及完成/取消/超时；不调用 IK，也不以“发布 home”代替“反馈到位”。

接收关闭/重新开放与在途 callback 的入口时间检查原子实施；discard pose 不清夹爪。首次 seed/held 建立保留 200 ms 门槛；目标中断重同步使用 <=100 ms 最新有效完整反馈，同快照双臂一起提交；两类门槛不合并。稳态时间、失败丢帧、伸直微弯副本规则沿用 main。

FSM 适配器只输出有类型的控制事件。用户已确认四后端的响应状态与输入消息内容由 YAML 配置；TELEOP/MODEL/MOTION 不硬绑定后端，TargetCmd 的状态选帧规则独立于后端分配。状态切换推进输入 epoch，清除 Preprocess 中旧会话尚未交付的目标及窗口；新轨迹推进来源 generation，覆盖该来源尚未交付计划。已经交付的快照继续完成求解、后处理和发送，输出后不重新放回待执行目标缓存。已发布历史不回滚。完整字段、冲突检查与切换顺序见 [YAML 路由设计](routing_configuration.md)。原 WBC 并行参考/诊断输出按角色明确区分，不因增加 FSM 配置被误判为争用命令。

## 配置与扩展

保留原 YAML 与 general/auto 选择器，将已验证配置拆成不可变视图；新增 `ik_pipeline` 路由段作为设计提案，描述四类后端的 FSM 状态、输入端点与内容选择、调度和输出。缺少新段时由兼容适配器保留旧部署；新段启用后严格验证路由与后端能力，不用默认值吞异常，也不允许 YAML 绕过普通 IK 连续性或其他算法约束。

后端声明所需输入、各反馈历史长度 N、MODEL 目标历史 n1/未来 n2 及窗口不足处理能力、支持的腰型、位置/速度/力矩能力、reset 初始化需求、输出类型。反馈只提供历史；目标窗口完整长度为 n1+1+n2。启动时检查请求与能力是否匹配，TELEOP 单帧输入不能隐式满足强制多帧后端。RL 没有模型和推理配置时明确不可用；不能用空实现返回成功。新增后端不应修改已有三层的数据缓存内部结构。
