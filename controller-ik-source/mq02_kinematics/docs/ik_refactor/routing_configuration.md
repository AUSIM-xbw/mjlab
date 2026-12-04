# YAML 路由与 FSM 生命周期设计

当前已实现的启动选择使用 `pipelines.general/auto.solvers`，见 [生产 YAML 说明](pipeline_configuration.md)。本文其余部分是 TargetCmd/FSM 路由设计，不是该启动选择的配置格式。

用户确认：`analytic`、`skeleton`、`RL-wbc`、`jacobian_wbc` 四种模式都可在 YAML 配置各自响应的 `fsm_state` 和接收消息内容。2026-11-21 更新：TargetCmd 在 TELEOP 取最新有效包末帧，在 MODEL 按 now 定位并提供 Solver 所需前后窗口；每个选中锚点只对应一个执行点。本轮覆盖 Preprocess 交付前的计划替换与 FSM 清空；交付后顺序求解、后处理和发送，不取消在途结果或做目标时间超时检查，不涉及下游实现。

以下字段是配置结构提案，不是已支持的生产参数。本轮不创建或修改生产 YAML。

## 配置分层

建议新增 `ik_pipeline` 段，将公共消息入口、FSM 解码和后端路由分开声明。旧 general/auto 配置继续负责原算法参数，通过兼容适配器映射到流水线；没有新段时保留既有部署行为，避免拆分阶段改变旧节点路由。

| 拟定 YAML 字段 | 含义与校验 |
|---|---|
| `ik_pipeline.fsm.topic` / `message_type` | FSM 消息来源与真实 ROS 类型，不能猜测 topic 或整数状态值 |
| `ik_pipeline.fsm.state_field` / `state_map` | 由注册适配器解释状态字段；状态名/编码映射显式，未知状态不激活目标路由 |
| `ik_pipeline.inputs.<input_id>.topic` / `message_type` | 物理输入端点；同 topic 声明不同 ROS 类型拒绝启动 |
| `ik_pipeline.inputs.<input_id>.adapter` | 已注册的解码器，如 legacy pose、Skeleton、TargetCmd、body_state；不执行 YAML 指定的任意代码 |
| `ik_pipeline.inputs.<input_id>.role` | 区分目标、反馈、辅助参考、FSM 控制事件；反馈可持续更新，不受目标路由门控影响 |
| `ik_pipeline.inputs.<input_id>.qos` | 与协议匹配的 QoS；TargetCmd 保留 reliable / volatile / keep_last(1) |
| `ik_pipeline.solvers.<instance_id>.backend` | 后端身份：`analytic`、`skeleton`、`RL-wbc`、`jacobian_wbc`；不将这些名称与 TargetCmd.control_mode 混用 |
| `ik_pipeline.solvers.<instance_id>.enabled` | 是否装配实例；RL 仅可描述配置，未提供实现时启用须报后端不可用 |
| `ik_pipeline.solvers.<instance_id>.algorithm_config` | 引用已验证的机型/算法参数视图，不复制标定与限位 |
| `ik_pipeline.solvers.<instance_id>.history_requirements` | 反馈等状态的历史长度 N；只有历史，不声明未来反馈 |
| `ik_pipeline.solvers.<instance_id>.target_window_requirements` | MODEL 的 TargetCmd 历史 n1、未来 n2 及窗口不足处理能力；非负整数，完整窗口 n1+1+n2；配置须满足后端最低要求 |
| `ik_pipeline.solvers.<instance_id>.routes[]` | 该实例可声明多个独立路由，每项指定响应状态和输入选择条件 |
| `routes[].id` / `fsm_states` | 稳定路由 ID 与允许状态集合；空集合表示不响应，不能隐式当作任意状态 |
| `routes[].target_inputs` / `feedback_inputs` | 引用公共输入 ID，禁止靠后端名称猜订阅话题 |
| `routes[].selector.control_modes` | 对 TargetCmd 按 EEF/EEF_ChassisVel/WBC_Chassis 过滤；旧消息不伪造此字段 |
| `routes[].content` | 具名对象、position/velocity/effort/夹爪字段、frame/TCP 映射和所需完整性；legacy 用受测适配器解释槽位 |
| `routes[].schedule` | 保留 legacy 新事件与已有 WBC tick；TargetCmd 的 TELEOP 新包取末帧，MODEL 每轮按实际 now 取首个 stamp >= now 的锚点及窗口；不再要求 solve_lead_time_sec，不用提前量平移查询时间 |
| `routes[].execution_domain` / `command_resource` | 状态提交域与命令资源身份，用来发现不同 topic 实际争用同一执行资源 |
| `routes[].output_profile` / `outputs` / `output_role` | 对应解析/Skeleton/WBC 编码、topic 与命令/参考/诊断角色；不默默改旧输出格式 |

`fsm_states` 可以给任一后端配置任意已定义状态；不硬编码 TELEOP 只能 analytic、MODEL 只能 Jacobian。但 TargetCmd 的 TELEOP/MODEL 选帧语义按用户确认固定，不能因换后端改变；同一实例响应两种状态时分别使用对应读取规则。文档统一使用 TELEOP，部署中的实际状态枚举由 state_map 显式映射，不猜测旧文中的 TELEOPT 是否为真实枚举。选择 EEF 或 WBC_Chassis 的后端由 YAML 决定，但必须通过能力校验：配置一个名称不能让后端自动获得底盘 Pose、速度或力矩求解能力。

同一后端允许多个实例，例如分别服务 model 与 auto；只共享不可变模型资源。不同实例的输入计划、算法内存、receipt 归属明确，不能共用可变全局求解参数。

## 接收消息内容的边界

“可配置接收内容”包括 topic/type、来源、control_mode、对象名称、需要的字段和坐标解释。不能只配置一个 topic 后默认消费整包所有字段，也不能通过配置静默抛弃后端不支持的控制意图。

目标帧结构由适配器定义：legacy PoseArray 的腰/手槽位遵循原契约，Skeleton 的关节点映射使用现有 mapper，TargetCmd 按 name 和每项 frame 解析。YAML 引用这些已有结构定义，不能将任意数组索引解释器变成另一套未验证的运动学逻辑。

TargetCmd 必须先对完整 bundle 校验、检查序号及替换语义，再依据当前路由选择内容。即使本路由只用夹爪，也不能忽略同包非法 mode 或掩码；空包也不能因没有具名对象被过滤掉。若同一包需要多个输出组件协作，路由声明为同一执行域的一次处理，禁止各消费者独立推进同一计划版本。

共用 topic 可只建立一个 transport 接收入口，解码后按路由分发不可变事件；各路由的 pending/消费票据隔离，不能某个 solver 一次 take 导致其他合法消费者漏帧。消息历史中可记录未激活路由的数据以供诊断，但不得在路由激活后当作新目标回放。

## 激活与冲突检查

Preprocess 按确定的 FSM 快照和路由配置选择输入；目标准入在接收和领取快照时检查，交付后不再做发送前路由/身份门控。没有匹配路由时不交付新目标；反馈和诊断仍可工作。当前帧使用冻结的原路由完成处理，新会话在当前帧结束后启用。

建议对同一命令资源的多路由采用“歧义拒绝”规则：若 FSM 集合、输入选择条件及命令所有权重叠，配置报错；无法静态确定的动态冲突则不执行有歧义目标并报告原因，不靠声明顺序抢先，也不新增隐式优先级。只有显式不同资源、参考输出或诊断输出才能并行。这是配置校验建议，不要求修改原 WBC 并行参考链路。

新配置启用前检查完整性、合法状态、输入引用、消息适配器、后端能力、坐标系/名字映射、输出布局与时间语义。未知 backend、启用未实现 RL、给连续解析路由选择 Free 策略均拒绝。

配置首版启动时加载，不增加运行时热重载。不能在求解过程中原地修改路由；未来热重载如有需求另行设计。

## FSM 切换时显式清空

每次有效状态发生变化，推进输入 epoch 并清空 Preprocess 中旧会话尚未交付的目标；即使同一路由响应前后两个状态，也不复用缓存内旧未来计划。重复同状态不反复清空。已经交付的当前帧继续处理，不因切换丢弃。

1. 接收侧原子更新状态/epoch，关闭旧目标准入，锁存切换事件并唤醒运行时；使用 callback 入口信息拒绝在旧 epoch 进入、稍后才获得锁的目标。
2. 清空 Preprocess 中受影响且尚未交付的 legacy pending pose、TargetCmd 空间/夹爪计划、定时待处理项和目标派生缓存。这里是 FSM 路由退出，不沿用“reset discard pose 不清夹爪”的不同语义；body_state、IMU 等真实传感历史不清除。
3. 当前已交付快照顺序完成 Solver、Postprocess 和发送，不使其结果或状态提案因 FSM 变化失效。新输入仍可进入 Preprocess，待当前帧结束后再领取。
4. 当前帧完成本地发布后登记实际结果及命令历史；发送失败沿用故障处理，不把未发布命令登记为成功。无需检查结果是否属于最新输入 epoch。
5. 当前帧处理及发布结果登记结束后，由求解线程清理退出后端的 held、输入确认和会话记忆，并调用统一 reset 建立新会话。step/reset 串行；这不是物理 reset_to_home，不产生回零动作。
6. 新状态只准入切换后新收到的目标。普通连续后端以该模式已有的新鲜反馈/初始化规则建立参考；Skeleton 保持原输入/odom 依赖，不统一强加 body_state；不同后端不互相继承不兼容的数值记忆。

序号水位按发布实例保留，不因 FSM 来回切换而把同一实例旧 chunk 当新计划接受。允许真正发布实例重启的规则仍由来源会话识别，不根据较小序号猜测。未识别状态进入无激活目标路由并执行旧计划清理，等待下一有效状态和新目标。

## 新轨迹替换与 FSM 清空的区别

新 bundle 只推进其来源计划 generation，原子替换 Preprocess 中该来源尚未交付的空间与夹爪目标，不作废已交付结果，不重置已发布历史或其他来源的计划。FSM 切换清理输入缓存中的旧会话计划。结果可进入已发布历史，但不能回填成待执行目标。

这里的可替换计划仅指 Preprocess 尚未交付的目标，不含正在求解或已算好待发送的帧。窗口不跨 generation/epoch 混用；过去或已消费目标可保留为 MODEL 上下文，但不重新执行。本轮不设计外部撤销/ACK。持续速度目标移除或路由退出时仍产生既定停止事件，与当前帧输出按顺序处理，避免先停止后由当前帧重新恢复速度。

## TargetCmd 的 WBC 单执行点

用户已确认同一目标锚点只产生一个执行点；MODEL 执行时间保持锚点 t，n1/n2 窗口仅为算法输入，不展开为多个输出点。TELEOP 使用最新包末帧，输出时间编码独立待明确。一个帧中的手臂/底盘/夹爪内容同组处理，不把内部迭代当成多个目标事件。

内部仍可完整迭代，输出选择一个已成功计算、符合配置与约束的结果；选点策略和底盘速度取样沿用受测后端能力，组内最终位置和速度必须有明确的一致性检查。内部积分 dt 不因单点输出而重写，postprocess 按所选状态的输出协议编码。若迭代全部失败，按后端失败语义报告，不伪造执行点；已产生有效执行点时，不因新包替换、FSM 切换或目标时间已过而丢弃。

完整迭代轨迹可以继续发布到诊断出口，明确为非执行轨迹、保持诊断时间语义；不能转发到命令 topic 变成多个执行点。旧非 TargetCmd WBC 多点协议继续保留。

## 设计验收

配置矩阵覆盖四种后端的 FSM 集合与输入组合、相同 topic 多路由、冲突配置、字段与 frame 不支持、RL 不可用；运行时覆盖 A→B→A、不匹配状态、重复状态、交付后切换/新包到达仍完成当前帧、当前帧登记后串行 reset、重复 receipt、旧 chunk 重放及不同执行域隔离。补充同后端 TELEOP/MODEL 选帧差异、n1/n2 与反馈 N 的独立声明、窗口不足及版本隔离。TargetCmd WBC 同组多项只产生一个执行点，目标窗口与诊断多点不进入多点执行出口。
