# Preprocess 实现方案

范围：三条现有链路的输入整理与历史共享，以及新增 TargetCmd 接入。2026-11-21 按用户要求开始代码实现：输入缓存、TargetCmd 选帧与快照核心已收敛到单个 `ik::Preprocess` 类；2026-11-25 三条现有生产链路已接入，正式 TargetCmd ROS 协议及 FSM 部署路由仍待实施。

## 生产 FIFO 与统一选帧（2026-11-26）

三条生产链路共用 `Preprocess` 内的目标/反馈 FIFO 与四参数 `takePrepared(source, solver, ros_now, steady_now)`。适配器只保留配置、事件锁存、消费游标及告警状态；不再维护 `targets_`、`current_body_state_`、WBC `input_state_` / `current_state_` / `reference_state_` 等独立最新输入缓存。`FeedbackStore` 的最近完整反馈也由保留的 FIFO 反向查询，不在 FIFO 外永久保存。

```mermaid
flowchart TD
  Init[Solver.init 返回窗口需求和只读模型描述] --> Register[注册适配器通道及 SolverRequirements]
  ROS[ROS 接收与消息解码] --> Ingress[pushDecoded 校验与增量整理]
  Ingress --> FIFO[Preprocess 目标与反馈 FIFO]
  FIFO --> Select[通用 takePrepared 选锚点和历史/未来窗口]
  Register --> Select
  Select --> Build[适配器从选中记录组装 payload 和 publication]
  Build --> Step[Solver.step prepared.frame]
  Step --> Post[Postprocess]
  Post --> Pub[必要出口发布]
  Pub --> History[实际发布成功后提交历史]
```

| 链路 | FIFO 数据 | 选帧与组装 |
|---|---|---|
| Analytic | primary/model 各自 pose、gripper；analytic/body 完整或无效反馈记录 | 两来源按原规则轮转，选最新未消费 pose；同锁选择夹爪与反馈，组装 AnalyticInput 和发布上下文；无新 pose 不重复求解 |
| Skeleton | skeleton 骨架、base_odom、chassis_odom、已接纳 gripper | 选最新未消费骨架；从同一批反馈视图取 odom 与夹爪；保留原取帧时间校验和独立底盘控制 |
| Jacobian WBC | jacobian 目标及入队时算出的前馈；body 累积反馈、reference、gripper、base_target、TF、environment | 显式 `reuse_target=true` 周期复用目标锚点；各通道从选中视图合成 JacobianInput，同步提供 publication |

注册阶段将 `Solver.init().capabilities.requirements` 的 n1/n2 和反馈需求合入适配器通道声明。当前三个后端仍声明 n1=n2=0，保持单点算法；扩大后端需求后，生产选帧会返回对应窗口，上下文的 payload 编码和算法使用仍由相应适配器及后端实现。生产流使用 `LatestArrival`，未来窗口不会凭空补帧；带未来计划的核心支持 `AtOrAfterNow`，原 TargetCmd 则继续由 FSM 选择末帧或 `stamp >= now`。本次没有接入正式 TargetCmd ROS 消息或 FSM YAML 部署路由。

`prepared.frame.input.targets/feedback/anchor_offset/sequence` 是真实选帧结果，`payload` 和 `publication` 从该结果组装；不再只填写身份元数据。目标流按到达顺序追加，同会话可取历史；TargetCmd 新包仍整包替换，不跨 generation/epoch 拼窗。窗口不足返回实际计数，默认不交付；显式允许短窗口才继续。普通解析窗口不足时按原主循环截止时间重试，新 pose 可提前唤醒，不忙循环。

所有 FIFO 容量由同一主 YAML 的 `preprocess.target_capacity/feedback_capacity` 配置，缺省均为 64。超容量从头淘汰；容量小于 Solver 声明的完整窗口在注册时拒绝。ESDF 单独固定为 1 项，已交付帧持有只读地图引用。FIFO 是输入历史，不是补跑旧遥操目标的执行队列。

增量整理只读取前一个 FIFO 记录并生成新记录：WBC 部分关节/参考字段、夹爪部分更新和前馈滤波都不再依赖旁路缓存。WBC 反馈保留逐关节 observed/updated/field_sequence，完整累积状态仍可用于原周期求解；坏到达保留记录但不刷新有效反馈的接收年龄。实时参考的有效时间按原逐字段接受规则更新。前馈只在新目标入队时推进，重复求解同一锚点不重复滤波。Skeleton 的已接纳夹爪 FIFO 位于原 40 ms 合帧规则之后，待合帧原始消息不能覆盖该值，即使原始历史已溢出。

Analytic 坏反馈保留实际无效槽；最近完整反馈只从仍保留的 FIFO 查找，若被淘汰则返回缺失，不能从隐藏缓存恢复。原有 100/200 ms 新鲜度和最新有效位检查继续由相应启动、reset、算法路径执行。无反馈仍允许独立夹爪发布。WBC 原有累积反馈语义不同于 Analytic 的整帧有效语义，不额外加入整帧新鲜度门槛。

多通道入队整理、选帧与组装共用执行域输入锁；锁在返回快照前释放，求解及发布不持锁。类型化记录由 `shared_ptr<const FrameData>` 独立保有，FIFO 淘汰、新输入、会话清空均不能改变已交付内容。三个生产循环已串行执行，使用 `reserve_delivery=false`，不额外建立票据调度器；通用核心默认仍保留 take/release 预留机制。两者都不使用 `isCurrent` 作为求解后/发布前门控。

`getBodyStateSnapshot` / `takeTargetPose` 等旧门面仅用于启动、物理 reset 和兼容测试，内部也查询同一 FIFO。Solver seed、消费游标、断流事件与实际发布历史属于控制状态，继续保留。物理 reset 插值、底盘独立 tick、WBC 断流一次停止/恢复 reset、发布掩码和必要出口成功才提交历史的语义不变；不新增发送线程。

生产回归 `test/preprocess_pipeline_test.cpp` 检查三条链路的真实选帧元数据、快照寿命、来源隔离、坏反馈年龄及淘汰、声明历史窗口、夹爪合帧与溢出、WBC 部分累积/周期复用/断流恢复。通用核心回归另覆盖前后窗口、整包替换、消费与会话隔离。验证结果见 [Solver 验证记录](../solver/implementation.md)。

## 本轮单类实现与接入方案

实现文件为 [preprocess.h](../../../src/preprocess/preprocess.h) 与 [preprocess.cpp](../../../src/preprocess/preprocess.cpp)，构建目标为 `ik_preprocess`，仅依赖 C++17 标准库与线程库。原通用核心的输入/输出类型和缓存仍在该类内定义；后续生产接入使用上述独立适配器承载三种不同消息语义。

当前环境未发现正式 TargetCmd/TargetState 消息头，因此核心接收 transport 解码后的 `TargetBatch/TargetItem` 值对象，不复制或注册同名私有 ROS 消息。ROS 适配层应从锁定版本的真实消息取值，将空间目标及独立夹爪按各自绝对 stamp 合并成非递减的 items；核心再把同 stamp 多对象/多字段合成 `TargetFrame`。模型名字、允许 frame、字段和控制模式由构造配置显式提供，核心不猜机型或执行 TF。`pose` 为 xyz+xyzw，`twist` 为线速度+角速度，`wrench` 为力+力矩，`joint_position` 当前用于 [0,1] 夹爪；四元数平方范数与 1 的差不得超过 1e-6，不在输入端悄悄归一化。

| 接口 | 本轮实现 |
|---|---|
| `Preprocess(Config)` | 注册来源/对象能力、容量、反馈 schema、Solver 的 n1/n2 与各反馈 N；非法配置、重复身份、容量不足在构造时抛 `invalid_argument` |
| `bindPublisher(source, publisher)` | 由 runtime 显式绑定可信发布实例；变更实例清目标并重建该实例序号水位，不根据小序号猜重启；来源所有权冲突由外层拒绝 |
| `setFsmState(state)` | TELEOP/MODEL/Inactive 切换推进 epoch、清各来源目标与控制锁存；同状态重复设置不清空；保留反馈和同发布实例序号水位 |
| `captureIngress(source, publisher)` | callback 入口传入 MessageInfo 中的真实 publisher 身份，核对所有权并捕获 source/publisher/binding/epoch；延迟 callback 必须使用该入口票据，不能在入队前重取票据 |
| `pushTarget(token, batch)` | 先在局部校验/合帧，再持锁检查入口及序号，原子替换整包；空包返回 Cleared；坏包不改旧计划或水位 |
| `pushFeedback(channel, sample)` | 每个已注册 topic/来源/类型使用独立 channel；固定维数的有限数据入有界历史，无效帧占真实槽位且不刷新最近完整反馈年龄 |
| `latchEvents(token, bits)` | 锁存 InvalidHand/Released/Interrupted/InputClosed 接收事件，后续有效目标覆盖不能清除；成功取帧才移交给 Solver |
| `takePrepared(source, solver, ros_now, steady_now)` | TELEOP 末帧或 MODEL lower_bound 选点及窗口；一次锁内冻结目标、反馈、元信息与事件；Ready 才领取一次性 ticket |
| `isCurrent(ticket)` / `release(ticket)` | 现有接口分别检查缓存计划/会话身份、结束处理尝试；新设计不使用 isCurrent 作为求解后或发送前门控。release 不重排锚点，不提交已发布历史 |

每个执行域一个实例，类内单递归 mutex 保护 FIFO 与控制状态。新包校验在缓存锁外完成；锁内只执行有界数据操作，不调用 Solver、publisher 或用户回调。`PreparedFrame` 是独立值快照，类型化记录共享不可变所有权，调用方作为只读值传递；即使原 FIFO 淘汰或计划替换，快照寿命仍稳定。每域最多一个未 release 的票据。现有代码中新包/FSM 切换会使 isCurrent 返回 false，但不释放计算槽；该查询结果不再用于下游取消，已交付帧继续处理。生产循环的预留策略见上文。

MODEL 使用 `lower_bound(stamp >= now)`，窗口保留原顺序和 model_step；历史/未来不足返回真实窗口及计数，默认 TargetWindowMissing，不消费锚点。后端显式声明 `allow_partial_target_window` 才能接受短窗口。TELEOP 始终只有一帧，n1/n2 是 MODEL 专用需求。已消费锚点返回 AlreadyConsumed，不为了绕过去重选择更远的帧；无合格锚点返回 NoAnchor。MODEL 检测 ROS 时间回跳时推进 epoch 并清计划，返回 ClockRewound，需新的入口 token 和新序号目标。

反馈历史按最新入队优先排列，保留零/重复/倒序源 stamp；`max_age_ns` 检查最近完整反馈的 steady 年龄，`require_latest_valid` 决定是否禁止以坏帧前的完整反馈启动求解。窗口内每帧有效位保留给算法，核心不擅自删坏帧补好帧。历史不足/最新无效/完整反馈超龄分别返回 FeedbackMissing/FeedbackInvalid/FeedbackStale，所需 channel 的快照仍附在结果中。结构错误或非有限反馈作为 invalid 帧记录，避免坏帧被静默忽略；不会复制超出 schema 长度的无效 payload。

发送边界（2026-11-21 用户简化）：Preprocess 只负责交付前的校验、选帧和缓存替换。快照交付后，Solver 求解结果直接进入 Postprocess 和发送；不再调用 isCurrent 门控输出，不引入轨迹替换发送屏障，不按目标执行时间丢弃结果。实际发送结果与已发布历史仍需登记。核心不实现速度 watchdog、停止消息、输出时间编码或 legacy 40 ms 夹爪合帧，也未替换现有 ROS 主循环。持续速度停止仍按原契约处理；与当前已交付输出串行安排，不能先停止再由旧帧恢复速度。

调用顺序：配置并绑定发布者 → 设置 FSM → callback 捕获入口 token 并提交解码目标/反馈 → 求解线程 takePrepared → Ready 时将快照交给 Solver → Postprocess → 发送并登记结果 → release。算法失败沿用逐字段有效性与原发布规则；失败尝试也须 release，不重新排队锚点。入口 token 仍约束输入缓存准入；实际 FSM topic/编码、YAML 解析及正式消息适配由外层注入。

独立验证命令（zsh，从仓库根目录执行）：

```zsh
cmake -S . -B /tmp/mq02-preprocess-build \
  -DIK_PREPROCESS_ONLY=ON -DBUILD_TESTING=ON -DCMAKE_BUILD_TYPE=Debug
cmake --build /tmp/mq02-preprocess-build -j2
ctest --test-dir /tmp/mq02-preprocess-build --output-on-failure -LE 'pytest|lint'
```

[preprocess_test.cpp](../../../test/preprocess_test.cpp) 直接链接同一生产类，覆盖配置拒绝、TELEOP 末帧、MODEL 等于边界与过去上下文、窗口两端不足/显式部分窗口、同时间多 frame/字段合并、坏包原子拒绝、反馈年龄与坏帧、来源隔离、FSM、空包、发布实例切换、ROS 回跳、控制事件锁存、并发快照。已通过独立 Debug 构建/CTest 及 AddressSanitizer+UndefinedBehaviorSanitizer 验证；这不是节点接线或实机验证。

## 已确认的选帧要求

2026-11-21 用户更新：`fsm_state=TELEOP` 时取最新收到的有效 TargetCmd 包的最后一帧，不按时间戳选点，直接交给 IK；`fsm_state=MODEL` 时按当前时间寻找第一个不早于当前时间的目标帧 i，按所选 Solver 的历史需求 n1 和未来需求 n2 提供闭区间 `TargetCmd[i-n1, i+n2]`。新 bundle 整包替换该来源未执行计划的规则保留。

本次更新覆盖此前“所有 TargetCmd 只按提前量求解严格未来点、到期即删除”的统一规则。反馈数据只有历史帧；TargetCmd 是包含过去与未来目标的序列，历史目标可作为算法上下文，不能因已过时就从所需窗口中删除。

四类后端响应的 FSM 状态及接收消息内容由 YAML 配置，见 [路由方案](../routing_configuration.md)。FSM 切换显式清空 Preprocess 中旧控制会话尚未交付的目标；本轮不要求下游取消接口。

## 责任与组成

Preprocess 接收 transport 解码后的事件，完成结构校验、来源隔离、缓存和不可变快照组装。它不求 IK、不做腰部策略、不决定成功、不生成最终关节命令。

| 组件（拟定） | 责任 | 输入 → 输出 |
|---|---|---|
| DataFIFO | 有界历史存储，按入队顺序读取最新 N 帧 | 单类数据 → 带原始时间/有效性的历史视图 |
| 消费游标 | 标识已消费的 FIFO 目标/夹爪 | 单帧事件 → 至多一次处理的快照 |
| FeedbackStore | 仅保存反馈 FIFO；查询时派生最近完整记录和最新有效位 | body_state → FeedbackSnapshot |
| StreamLatch | 锁存无效手、松手、目标间断、关闭接收事件 | 接收事件 → 不被后续好帧覆盖的控制标记 |
| TrajectoryPlan | 每来源/发布实例的 TargetCmd 有界目标 FIFO、计划版本与时间索引 | 新 bundle → 当前目标序列 |
| TargetFrameSelector | TELEOP 取最新包最后帧；MODEL 按 now 定位 i 并读取前后窗口 | FSM、目标序列、now、n1/n2 → 选帧票据 |
| SnapshotAssembler | 根据后端需求拼出同轮目标窗口、反馈及历史 | 票据、反馈、历史 → PreparedFrame |

ROS callback 的订阅、QoS 与 MessageInfo 归 transport；Preprocess 不继承 Node。历史缓存不是执行队列：普通 IK 仍只处理新事件，不能因为存在历史 FIFO 就逐条补跑旧 pose。

## FIFO 契约

每个 topic/来源/数据类型独立缓存，包括 body_state、IMU、odom、骨架帧、solver 原始输出与已发布结果。只为实际后端声明的输入创建缓存，不强制现有解析 IK 等待 IMU。

后端初始化时分别声明反馈历史长度 N，以及 MODEL 目标窗口的 n1/n2（均为非负整数，完整目标窗口长度为 n1+1+n2）。`fifo_size` 表示配置基础容量，`fifo_capacity` 至少满足所有已注册消费者的最大需求，并受显式内存上限约束；容量不足或配置越界在启动时失败，不无限扩容。普通历史队满淘汰最早入队数据；TargetCmd 容量需要覆盖目标窗口与受支持计划长度，超大包整包拒绝，不能悄悄截断成另一条计划。

反馈等普通历史按“最新入队向前 N 帧”读取，不按 header.stamp 排序；不提供未来反馈或用预测数据冒充反馈。时间信息仍保留给使用方判断新鲜度；“不按时间索引”不等于“没有反馈年龄检查”。TargetCmd 使用独立的目标序列读取契约：TELEOP 最新包末帧，MODEL 时间锚点及前后窗口。历史或未来窗口不足返回实际数量/缺失状态，由能力契约决定等待或拒绝，不能重复边界帧、补零、外推或静默缩窗后声称满足需求。

入队检查采用每类策略，不能统一拒绝所有零/重复/倒序源 stamp：legacy pose 明确保留这些值，Skeleton 有自身校验，TargetCmd 有独立计划序号与时间约束。body/IMU 时间对齐按飞书列为后续扩展，不在本次机械拆分中新增拒绝条件。

solver 原始结果历史保留 `published=false`，已发布结果另有 receipt/epoch/历史版本。算法可以声明需要原始输出，但连续性、回零中心和头控实际指令不能误用未发布结果。

## legacy 接入与快照

| 输入 | 必须保留的行为 |
|---|---|
| `/target_pose` 与 auto/model 单帧入口 | 来源隔离、同源只保留最新值、正常无新事件不求解、不改变 Header |
| `/target_gripper` | JointState，默认左右 `[1,1]`；model 的旧入口仍是 Float64MultiArray |
| pose/夹爪合帧 | 40 ms steady 接收活跃窗口；窗口内 pending 等同源 pose；不阻塞其他来源 |
| `/body_state` | 保存最近完整帧原时间、最新帧有效位和 sequence；同轮 seed/held/腰参考共用一份 |
| PICO skeleton | 原输入校验、夹持使能、odom 依赖及独立时间规则，不加入普通 IK 首帧 body_state 依赖 |
| WBC 实时参考/点云/TF | 有效字段独立更新，保留坐标系、地图版本、原无效字段语义 |

已消费快照之后到达的新夹爪或 pose 留给下一轮。门控关闭/开放检查 callback 入口 steady 时间，旧在途 callback 不得穿过 reset 边界。重同步与无效手锁存独立于 latest mailbox，即便发生“无效→有效”覆盖也不会丢事件。

原始手控制点位置与解析目标分别保留：头控只能用本轮原始 EE，held FK 不得伪装成原始输入。坐标转换调用 common 的受测模型接口，工具标定只应用一次；需要候选腰位的变换留给 Solver，不能在输入端提前固定。

## TargetCmd 正式协议依据

已核对 [SMR 1390](https://git-mm.morphic.cn/smr/1390) 中：

- e2e_node !299，提交 `902186ce3c0c93667937bc3db28249d934a89601` 的 `docs/target_cmd_output.md`、`docs/execution_control.md`、`include/model_node/target_cmd_builder.hpp`。
- msgs !362，提交 `a97b71515df383b5b182252d2a2caf363ec015a3` 的 `morphi_msgs/msg/TargetCmd.msg`、`TargetState.msg`。
- 读取时 SMR 为 open，不能视作当前 main 已具备该消息依赖。实施时锁定兼容消息版本，不复制同名私有消息规避依赖。

| 字段/对象 | 正式语义与接收要求 |
|---|---|
| topic / QoS | `/model/target_cmd`；发布端 reliable、volatile、keep_last(1)，接收端匹配 |
| header.stamp | 整包下发时间 P，不是点执行时间原点；bundle frame_id 不使用 |
| observation_stamp | 观测原点 H，只追踪，不二次重排 |
| chunk_sequence | 同一发布实例递增，按来源与发布实例隔离 |
| control_mode | `EEF`、`EEF_ChassisVel`、`WBC_Chassis`；`JointArm` 走原关节链，不送 IK TargetCmd |
| waist | lift=1、pitch=2、yaw=4，高五位保留；关闭轴仍参与实测几何，但不得下发该轴命令 |
| TargetState | 每项自带绝对执行 stamp、frame_id、原 model_step、name；非空数组长度与 name 相同 |
| 同时刻多项 | 手臂和底盘可在不同坐标系，必须收集同 stamp 的全部项 |
| 腰/手名称 | 手臂目标名来自模型配置的 target_left/right_link，不能在 IK 写死为猜测的 link8/link9 |
| 底盘 | `base_link`；WBC 为 Pose，EEF_ChassisVel 为 Twist；位置/速度互不冒充 |
| 夹爪 | `Lgripper_Joint`、`Rgripper_Joint`，position `[0,1]`，按自身绝对 stamp 配对 |

数组按时间非递减，允许同 stamp；不能要求严格递增后误删底盘项。model_step 原样保存，裁剪后不重编号，夹爪没有 model_step，不写入 frame_id。

同一时间组内同名对象的不同字段允许合并；同一字段重复定义或坐标系冲突建议整包拒绝并保留旧计划。模式、未知名称、非法长度/四元数、非有限值、非法腰掩码、时间越界等先完整校验，再原子替换；与 legacy 的 NaN 失效协议分别处理。

`root.rhf` 是发布端约定的水平参考系，不意味着存在同名 TF。接收端必须配置其几何定义/适配器，不能别名成 vehicle/base_link。没有受支持 frame/目标或后端能力时报告具体错误，不静默丢掉底盘/速度/effort。

## 按 FSM 选择目标及算法窗口

本文的 `TargetCmd[i]` 表示适配后的第 i 个目标帧：将同一 stamp 的全部 TargetState 与该时刻夹爪组成一个时间组，再按包内时间非递减顺序建立索引。手臂/底盘可以保留各自 frame_id；不能把同 stamp 的多项误计成多帧。每帧缺失字段保持 absent，不从其他时刻自动填入。n1/n2 按这种目标帧计数，与原 model_step 无关；model_step 不重编号。

| FSM | 锚点选择 | 交给 Solver 的目标输入 |
|---|---|---|
| TELEOP | 取最新收到且校验通过的非空包的最后一帧；“最新包”按接收与来源序号确定，不按源 stamp 比大小 | 单帧 `TargetCmd[last]`，收到新事件后供下一轮 IK 消费 |
| MODEL | 固定本轮 now，取 `i = min { j : TargetCmd[j].stamp >= now }` | 闭区间 `TargetCmd[i-n1, i+n2]`，含 n1 个前序帧、锚点本身、n2 个后续帧 |

TELEOP 不等待目标时间到达，也不因该帧 stamp 在过去或未来而拒绝计算；不把整个包逐帧补跑。取快照后到达的新包留给下一轮，不取消当前已交付快照的求解和输出。无新事件不重复求解同一末帧；空包沿用清空/停止语义，不能回退到旧包末帧。

MODEL 使用与上游一致的 ROS 时钟，单轮 now 固定、按整数纳秒比较。steady 仅用于接收超时、耗时及线程等待，不与源时间 epoch 比较。`stamp == now` 必须可作为输入锚点，不能沿用旧版 `stamp > now` 条件；不再以 `t - solve_lead_time` 作为这条输入路径的必备启动条件，唤醒后的每轮都按实际 now 重新定位。没有不早于 now 的帧就没有可用锚点，等待后续目标，不取最后一个过时帧兜底。

n1/n2 由当前选中的 Solver 声明；其他反馈数据分别按其历史长度 N 提供。前序 n1 帧是相对锚点的序列历史，不等于全部已经执行，也不保证其 stamp 都早于 now；后续 n2 帧是算法的未来目标上下文。整个窗口供一次算法调用，不授权逐帧补执行。保留一个锚点对应一个执行点，窗口内其他帧和内部迭代不会自动成为额外输出。

工程方案：窗口从当前来源、发布实例、generation 和 epoch 的同一序列中一次性截取，不自动拼接旧计划以补足 n1/n2。窗口越界时显式给出所需和实际数量；严格要求完整窗口的后端本轮不求解，只有声明支持部分窗口的能力契约才允许不足输入。反馈历史与目标窗口不是互相替代的数据。

例：目标帧时间为 `100/133/166/199 ms`，now 为 `120 ms`，n1=1、n2=2，则 i 指向 `133 ms`，送入算法的是 `[100,133,166,199]` 四帧。`100 ms` 虽早于 now，仍作为历史上下文保留；now 恰好为 `133 ms` 时仍选择同一锚点。TELEOP 则直接取该最新包的 `199 ms` 帧，不等待 199 ms。

### 缓存寿命、票据与输出边界

1. 新包完整校验后以新 generation 原子替换来源尚未交付的目标序列；FSM 切换以 epoch 清空缓存中的旧会话计划及目标窗口。两者都不取消已交付 Solver 或已进入发送队列的帧，不向下游建立取消标记。
2. MODEL 中早于 now 的目标失去锚点资格，但仍可能属于 n1 历史窗口。缓存淘汰按窗口需求和有界容量执行，不能将“不可作为执行锚点”实现成“立即删除数据”。已发送/已丢弃帧也可在同 generation 内作为上下文读取，不因此再次执行。
3. 锚点领取与 pending / in-flight / sent / dropped 状态切换原子完成，一组最多一个在途票据。重复唤醒若定位到已处理的同一锚点，不重复求解，也不为绕过去重而提前选择更远的锚点；等待 now 推进或新包事件。替换或处理失败不能无条件退回 pending 形成反复求解。
4. PreparedFrame 冻结 FSM、选择时 now、锚点身份/窗口内索引、n1/n2、实际数量/缺失状态、generation、epoch、目标窗口和反馈历史。求解不回读最新缓存；新包不抢占数值计算；已交付快照的结果继续后处理和发送，按实际发布结果提交命令历史。
5. MODEL 输出保留锚点原执行时间 t；不在求解完成或发送前再次比较 t 与 now，不因迟到丢弃或改写 t。输入的 stamp >= now 只用于 Preprocess 选帧。TELEOP 输出 Header/time_from_start 编码仍需独立明确，不能自行推定为改写 now 或沿用 MODEL 执行时间。

这些新规则只针对 TargetCmd。旧 PoseArray 继续按新接收事件求解并原样透传 stamp，不因重构套用 MODEL 窗口规则。

## 替换、清空、来源与故障

发布实例身份可使用 transport 提供的 DDS publisher 标识结合已配置来源，不能只靠 frame_id。重启后的序号回到 1 仅在已识别的新发布实例中接受，不能猜“较小编号就是重启”；同一实例不因 FSM 切换重置序号水位。逻辑来源与后端归属由 YAML 路由确定，发布实例身份和控制 epoch 分别记录；多发布者争用同一命令资源时拒绝歧义，不隐式按接收先后抢占。

高序号空包清理来源空间和夹爪计划，产生该来源持续速度归零事件；只带夹爪的新包也会替换旧空间计划，被移除的持续速度必须停止。清空不是手臂回零、不伪造夹爪默认动作。旧号空包不能清掉新计划。

速度还需接收端独立 watchdog，应覆盖发布端崩溃而未送空包的场景；持续时间/截止配置必须显式有限，不能依赖无限保持最后速度。只终止本来源拥有的速度通道，不能持续向共享出口发零压制新来源。

MODEL 时钟前跳时重定位锚点，跳过的旧点不补执行，但按 n1 保留所需历史；回跳建议使旧目标会话失效并等待新包，防止已执行项重新获得锚点资格。收到新包时全部 stamp 早于 now，仍应替换旧计划并终止被移除的持续速度，报告没有可用 MODEL 锚点，不恢复旧计划。TELEOP 不使用此时间筛选，仍取最新有效非空包末帧。

## 验收

除原 wrapper/stream/loop/retarget/WBC 输入测试外，新增 FIFO 顺序与不足、容量、并发快照寿命、来源隔离及 YAML 路由选择；TargetCmd 同时刻多 frame、多字段、独立夹爪、整包替换、空包、发布实例重启、FSM 来回切换不重放旧 chunk 及取消后的 IK 速度停止输出回归。选帧单独覆盖：TELEOP 最新包末帧及过去/未来 stamp 均可求解；MODEL 的 >= 边界、n1/n2 为零、完整闭区间、两端不足、无可用锚点、过去目标保留为上下文、反馈无未来帧、重复唤醒不重算同一锚点、替换时不混用窗口、ROS 跳时，以及快照交付后发生替换、FSM 切换或目标时间已过仍继续下游处理。全部使用可注入时钟，不能靠固定 sleep 碰运气。
