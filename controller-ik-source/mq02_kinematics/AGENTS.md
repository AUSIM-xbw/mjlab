# Project Notes

优先维护项目级 `CLAUDE.md`；如果未来同时存在 `CLAUDE.md` 和本文件，以 `CLAUDE.md` 为准。

## Local Rules

- 2026-11-26 SMR 1871 / !237 静态检查修复只涉及四个测试文件：回放和几何一致性
  入口捕获标准/未知异常、stderr 报错并非零退出；样本/结果标量与名称提供默认值。
  保留全部数值、断言、生产配置及源时间计算顺序，不用 suppress 绕过诊断。
  按 CI 工具提交 5c20782 的原扫描函数及 Cppcheck 2.22.0（Python 包 cppcheck
  1.5.3）复现 8 条阻塞，修复后四文件通过；相关 C++ 3/3、22 组 1056 帧差分、
  四种回放程序的 8 个参数/缺配置失败路径通过。未重跑全量测试或验证实机。

- 2026-11-26 remote-merge/1859 的 IK 冲突采用当前 ce28945 隔离实现，解冲突分支
  codex/rm1859-ik-isolation 以 db58fd5 为第一父提交，合并包含 main@c80ee2c 的
  隔离分支。禁止恢复旧 express 独立 Runtime/EMA/跳变拒绝/下游代次取消，数值
  核心仍双后端独立。保留初始化 bag 与安装规则；SMR 仅包含本仓，目标为
  br_feature_demo_express，不直接 merge。取舍及验收见 solver/rm1859_resolution.md。
  合并工作区 Release 全量构建、1056 帧差分、10 项定向 CTest、独立核心 1 项、
  安装 bag 校验和 MZ2501 general/auto 74 个节点事件对照均通过；未重跑全量测试。

- 2026-11-26 MZ2501 V1.2 对照 main@c80ee2c 与当前 ce28945：原 main 的 106 个
  源码/构建/配置文件按 Git blob 校验，独立编译两个实际节点，不复用迁移版求解库。
  general/auto 数值核心共 96 帧、生产节点共 74 个事件的三个出口逐字段一致；
  成功/受限结果、NaN、零/重复/倒序源时间、单手 held、反馈重同步与无目标不重发
  均纳入，含 20 帧成功双臂、模拟反馈随命令更新。节点测试只改临时名称/话题，
  不改生产数值参数；原分支对照入口为 test/analytic_isolation/compare_hotel_nodes.py。
  本轮未改生产求解代码，未重跑全量套件；不把有限合成差分当作任意输入、
  ROS 竞争时序、物理 reset 插值或实机等价证明。详见 hotel_express_isolation.md。

- 2026-11-26 用户随后授权 MZ2501 V1.2 双臂 RViz，复用 tools/rviz_interact 通用入口，
  读取当前 hotel 主 YAML 和用户 mq02_urdf 的 MZ2501_V1.2 URDF。控制点为 link8，
  general 被动角轴与 active 升降语义保留；升降目标固定配置 reset home 0.16 m。
  每侧只更新 publishable 输出，有限难目标可能返回保持/近似，不能伪称失败或到达。
  独立测试域的双臂/非法输入/近似/恢复/空闲验证及 GUI 检查通过；不称实机验证。

- 2026-11-26 用户授权 MZ2603 V1.1 本地 RViz 双臂交互。模型最终指定为
  mq02_urdf origin/br_feature_demo_express@17edbc4 的 MZ2603_V1.1，不能以 main
  的 V1.0.1/V1.0.2 替代。tools/rviz_interact 通过生产 FIFO/标定及统一 Solver.step，
  不访问底层 IK 对象，不改生产配置。实际 TCP 使用独立 URDF FK；被动杆件复用
  描述包运动学。仅新 POSE_UPDATE 求解，近似接受不称到达，失败不提交历史。
  采用独立 localhost ROS 域和模拟反馈，关闭仅回收自身子进程；不得向正在交互的
  用户域发送测试目标或重启。构建、独立消息回归及 GUI 检查通过，不称实机验证。
  操作/来源与验证边界见 tools/rviz_interact/README.md。

- 2026-11-26 用户授权 hotel/express 隔离整合，新分支 codex/ik-hotel-express-isolation。
  沿用 3733cbd 的 Preprocess → Solver → Postprocess，工厂按同一主 YAML 的
  analytic_ik.implementation 选择 hotel / express。酒店核心位于
  src/solver/analytic_ik/hotel/core，Skeleton 继续复用；物流位于 express/core，
  独立 ik::express_core 命名空间及每模型参数，不恢复 MQ02_ 类名前缀。
  用户进一步确认只要求相同完整快照下求解结果与原分支一致；保持当前共用
  Preprocess，不迁入物流旧 Runtime 的跳变拒绝、EMA、输入 TF 或独立 worker。
  生产物流配置删除旧预处理三个专用参数，避免静默无效。物流轨迹保留源时间
  +20 ms，由共用 Postprocess 根据 init 描述处理；独立夹爪/reset/初始化不偏移。
  单手最终碰撞只用交付反馈；不恢复求解后回读、身份取消或目标时间门控。
  物流历史按来源隔离、实际发布提交；失败发送和失败 seed 不能消费中断状态。
  main@c80ee2c / express@db58fd5 为固定差分基线，测试原版须独立编译；
  旧酒店算法物流测试使用 test/fixtures/hotel 原配置，禁止放宽数值断言。
  详见 docs/ik_refactor/solver/hotel_express_isolation.md；不宣称 ROS 时序完全等价
  或实机验证，不据本地实现声称远端 MR 已更新/合并。
  本轮 Release 全量构建、1056 帧独立原分支差分、独立核心/安装消费通过；
  C++ 初跑 52/56，修正两项历史配置夹具并新增物流真实节点测试后结合复测
  55/57；Python 初跑 9/12，头控按物流 +20 ms 精确配对后复测为 10/12。
  剩余四项 CTest 失败与既有记录一致。真实 Unix 时间的运动历史必须保留
  sec/nanosec 分别转换再相加的计算顺序，不能先将总纳秒转 double。

- 2026-11-26 用户授权三条生产链路统一 FIFO 选帧：所有持久输入记录存于 Preprocess
  的目标/反馈 FIFO，适配器只保留配置、事件锁存、消费游标与告警状态。禁止恢复
  独立 targets/current_body_state/input_state/reference_state 或最近完整反馈缓存。
  部分字段合并、前馈滤波读取前一 FIFO 记录并入队新记录；WBC 累积反馈保留逐字段
  来源标记，周期复用不重复推进前馈。Skeleton 已接纳夹爪单独作为 FIFO 通道，保留
  原 40 ms 合帧延迟，不能让待合帧事件挤掉已接纳值。Analytic 坏反馈不刷新完整反馈
  年龄，完整记录淘汰即缺失；启动/reset getter 也从同一 FIFO 查询。
  Solver.init 的窗口需求注册至通用选择器，prepared.frame.input 携带真实窗口；
  payload/publication 从同一选中记录组装。当前后端 n1=n2=0，普通/Skeleton 新目标
  才算，WBC 显式周期复用。流式追加与 TargetCmd 整包替换分开，不跨会话拼窗。
  同一主 YAML 新增可选 preprocess.target_capacity/feedback_capacity，默认 64，
  ESDF 固定 1；不足以容纳声明窗口拒绝启动。生产循环已串行，不额外预留票据槽，
  通用核心默认 take/release 保留；禁止用身份/目标时间取消已交付结果。
  物理 reset、独立底盘控制、数值算法及发布后提交历史不变；未新增发送线程、正式
  TargetCmd ROS/FSM 路由。全量构建、独立核心/安装消费通过；C++ 53/55、Python
  10/12，四项失败与已有记录一致。详见 solver/implementation.md，不宣称实机验证。

- 2026-11-26 用户授权整理生产 YAML：启动选择统一为 `pipelines.general/auto.solvers`，
  值为 analytic_ik / skeleton_wbc / jacobian_wbc；前两者互斥，WBC 可独立或并行。
  [] 禁用入口。Skeleton/WBC 各只允许一个入口拥有；两入口显式配置，未知/重复项报错。
  无 pipelines 的外部旧配置保留 additive WBC 行为；新段与 run_whole_body/retarget.enabled
  混用即拒绝。--retarget 仅覆盖当前已有解析/Skeleton 主链，WBC-only/空链拒绝。
  五份机型主 YAML 默认仍为解析，模型/求解数值参数不变；三份 WBC 配置显式使用
  独立节点名 whole_body_ik_deploy_node。模型/限位/标定保持原段结构，
  不把 Skeleton 外部映射/参考数据说成已内联。WBC-only 不构造解析节点/模型，构造与
  executor 保持排除 CPU 4–7；并行 WBC 在主链参数/模型/传输验证后才启动 executor。
  配置说明见 docs/ik_refactor/pipeline_configuration.md；本次不实现 FSM/TargetCmd
  路由、RL 或独立发送线程，不修改物理 reset、底盘控制及发布历史语义。
  Release 全量构建、12 项相关 C++ 回归与 4 项 Python 集成通过；只属离线/节点验证，
  本批未重跑全量测试集，既有失败记录仍保留于 solver/implementation.md。

- 2026-11-25 用户授权 Preprocess → Solver → Postprocess 生产接入：三条输入缓存
  已迁入 src/preprocess/adapters；ROS callback 只解码并 pushDecoded，正常 runner
  通过 takePrepared 获取完整 frame 与同帧 publication，不重新读取实时缓存拼 payload。
  Analytic 按来源隔离 pose/gripper，坏反馈保留 FIFO 槽但不刷新完整反馈年龄；Skeleton
  冻结骨架/odom/共享夹爪；WBC 保留部分反馈累积、前馈估计、实时参考、显式底盘目标、
  TF/ESDF 快照与周期求解。输入历史默认 64 项，资源历史最新 1 项；不是补跑旧目标。
  已交付值不受后续接收覆盖影响，不增求解后身份/目标过期门控。WBC 断流一次 hold、
  恢复时串行 reset；物理 reset 和底盘独立 tick 保留。实际必要出口发布成功才提交
  Solver/头控历史。旧 ROS getter 仅转发 Preprocess，用于启动/reset/兼容测试。
  核心 IK_PREPROCESS_ONLY 仍无 ROS/model 依赖；生产适配器是独立构建目标。
  无新增 YAML/发送线程；正式 TargetCmd ROS/FSM 路由仍未实现，不宣称实机验证。
  本轮全量构建、独立核心及安装接口消费通过；C++ 52/54，通过项含生产快照回归。
  Python 初跑 8/11；reset 物流初跑异常未复现，定向及整组 4 子例复测通过，根因未确认。
  其他两项 Python held 冻结失败与旧记录一致。完整结果见 solver/implementation.md，
  不修改断言或将初跑写成全通过。

- 2026-11-25 用户授权功能目录收敛：main 仅保留 runApplication 入口；启动、普通/
  Skeleton/WBC 循环、物理 reset 与底盘控制归 src/runtime，ROS 输入/输出/Action
  协议归 src/transport/ros，消息构建、掩码、头控与 WBC 平滑归 src/postprocess。
  共享模型/约束/配置分别归 src/common/robot_model、constraints、config；头文件与
  实现同目录，安装保留模块前缀，C++ 测试统一归 test。Analytic 后处理 prepare 只
  提案，必要发布成功后 commit；model/主来源隔离，夹爪不提交头控历史。外层继续
  只通过 Solver init/step/reset，禁止恢复底层求解调用。物理 reset 和底盘独立
  停止规则不变；无新增 YAML/发送线程，正式 Preprocess/TargetCmd/FSM 接线未完成。
  当前目录与调用链见 docs/ik_refactor/module_layout.md。全量构建通过；53 项 C++
  回归 51 项通过，11 项 Python 集成 9 项通过。失败和修改前入口对照记录于
  solver/implementation.md，不称全量测试通过，不据离线测试宣称实机验证。

- 2026-11-25 用户授权消除外层底层模型依赖：main、MQ02_Ros 和 WBC 节点不再
  持有或调用 WaistKinematic/WholeBodyKinematic/RobotModel；只通过 Solver 的
  init/step/reset 执行求解器。init 返回拥有自身存储的只读模型描述，消息节点只
  复制腰型/方向/发布符号，WBC 只读取关节映射及默认状态。禁止在外层重复构造模型
  或读取 command_limits；模型限位及 reset home 校验由后端完成。原始操作手位置
  随 AnalyticInput 传入，step 使用同帧实测腰位返回 body_hand_positions；看手有效性
  不依赖 IK 成败，不使用 held 目标。arm-base 发布缺少转换结果时不得猜测坐标。
  物理 reset 插值和底盘独立控制/停止逻辑继续保留；发布成功后才提交历史，禁止
  恢复下游轨迹身份/目标过期门控。无新增 YAML；未完成正式 Preprocess/TargetCmd、
  FSM 路由及独立发送线程。本条覆盖此前 wrapper 保留 WaistKinematic 的阶段性记录。
  本次 Release 全量构建通过，52 项 C++ 回归结合配置夹具重跑有 50 项通过；8 项
  相关 Python 集成全部通过。配置拒绝夹具补齐其他必填字段，保留具体错误断言及
  不存在的模型路径；不得恢复外层滤波器对象以绕开 init。剩余两项错误、真实 logger
  版本和临时测试环境证据见 solver/implementation.md，不称全量回归通过。

- 2026-11-21 用户授权生产入口统一调用：main 的普通/auto、Skeleton 分支与
  WholeBodyIKDeployNode 均持有 ik::Solver，通过 init/step/reset 调用。
  禁止在这些入口恢复直接 theta/waist 采样、单臂 theta 恢复、solveRetargetFrame 或
  WholeBodyIK::Solve 调用；这些实现留在各后端。MQ02_Ros 不再继承 WholeBodyKinematic，
  只保留输入/输出转换用 WaistKinematic。物理 reset 插值仍由 main 发布，后端通过
  AnalyticResetInput 恢复 seed；WaitingFeedback 可重试。必要出口发布成功才提交历史。
  WBC 的 exec_step_s（求解/积分）与 time_step（lazy-base/周期）分别保留；迭代耗时
  阈值只告警。Skeleton 发布端不再做求解后目标过期检查，取帧校验、反馈年龄和原有
  速度停止继续保留。无新增 YAML；Preprocess 正式 ROS/TargetCmd 适配、FSM 路由、
  独立 Postprocess/发送线程仍未完成，不能把统一 Solver 接线称为全架构迁移完成。
  本批构建通过，52 项 C++ 回归结合重跑 50 项通过，10 项 Python 集成 8 项通过；
  剩余失败与修改前入口对照证据见 solver/implementation.md。Skeleton 异步集成按
  截止时间等待同帧输出和诊断，不以固定 250 ms 睡眠冒充求解完成；数值断言不放宽。

- 2026-11-21 用户后续确认复用原有整身/单臂求解体系：删除新增的单臂包装类及其独立
  实例、构建项和专用测试；Analytic/Skeleton 直接使用 WholeBodyKinematic，由它持有
  WaistKinematic、左右 SingleArmKinematic 和 CollisionChecker。这四个类统一去掉
  MQ02_ 前缀，不保留旧名别名；仅改命名和移除冗余包装，不改变算法、参数与发布历史语义。
  本次全量构建通过，22 项相关 C++ 回归 21 项通过；analytic_fallback 仍为已确认的
  旧基线断言失败，详见 solver/implementation.md，不将本次结果写成全量回归通过。

- 2026-11-21 用户授权生成 Solver 代码：新增 src/common/solver，
  src/solver 下 analytic_ik、skeleton_wbc、jacobian_wbc 三个后端；RL 只保留扩展枚举。
  输入为不可变 Preprocess 元数据和已解码的后端 payload；正式 TargetCmd 坐标/权限
  适配及生产流水线换接未完成，不把库级测试称为实机或全链路验证。
  init/step/reset 串行；结果不做当前 generation/epoch 或目标时间门控。
  recordPublication 仅在必要出口实际发布成功后提交只读历史，下一轮用已提交参考。
  gSolverParams 已移为每模型私有参数，单臂持有同模型副本；WaistReturnGateHistory
  必须从所属模型 solverParams().waistIk 构造/configure，不能恢复可变全局依赖。
  新后端回归为 analytic_ik_service_solver_backends；现有生产候选排序、预算与模型
  仍复用原核心，Skeleton Free 不开放给普通解析。底盘独立 tick 与既有停止逻辑保留。
  本批全量构建、新后端回归通过；52 项 C++ 用例 48 项通过，未通过项及 HEAD
  基线/OctoMap 析构/旧 WBC guard condition 证据记录于 solver/implementation.md。
  不为这些失败放宽生产限位、碰撞或测试断言；head_follow_hand Python 入口补齐 pytest 标签。

- 2026-11-20 IK 分层重构以架构设计起步，入口为 `docs/ik_refactor/README.md`。
  2026-11-21 用户授权单类实现，新增 `src/preprocess/preprocess.h/.cpp` 中的
  `ik::Preprocess` 与 `ik_preprocess` 构建目标：无 ROS 依赖的解码值输入、目标合帧、
  FSM 选帧/窗口、反馈历史、事件锁存及票据失效。`IK_PREPROCESS_ONLY=ON` 可独立
  构建验证；尚未接入生产 callback/main，不把此前整套设计声明为已经实现。
  `isCurrent` 是现有缓存身份查询；2026-11-21 后续用户简化后不再作为下游发送门控。
  正式消息适配、速度停止、YAML 路由、legacy 夹爪合帧及发布历史提交仍由对应层负责。
  用户确认三条现有链路及 TargetCmd 纳入设计，RL 仅预留接口；独立接收/求解/发送
  线程。2026-11-21 更新 TargetCmd 选帧：TELEOP 取最新有效包最后一帧，不按时间戳
  调度；MODEL 按本轮 now 找首个 stamp >= now 的帧 i，按 Solver 的历史 n1/未来 n2
  提供闭区间 [i-n1,i+n2]。反馈只有历史帧，目标序列包含未来帧；过去目标可留作
  算法上下文，不能到期即从窗口删除。此规则覆盖旧统一未来点提前调度；新包仍
  整包替换来源未执行计划，不跨 generation/epoch 拼窗，不补跑上下文帧。
  MODEL 输出保留锚点 t，后续用户明确取消完成/发送前目标时效检查；TELEOP 同样不做该门控，
  输出时间字段编码单列待定，不能擅自沿用 MODEL 或改写 now。
  用户明确保留 Skeleton 当前 Free 与普通连续两类选解策略，仅共享底层能力；
  此例外仅限 Skeleton 现有路径，不放开普通 IK 的必传连续性契约。
  四模式 analytic/skeleton/RL-wbc/jacobian_wbc 各自响应的 fsm_state 与接收消息
  内容通过 YAML 配置；TargetCmd 每时间组只输出一个执行点，内部迭代可保留诊断。
  2026-11-21 后续用户明确简化为 Preprocess → Solver → Postprocess → 发送。
  新轨迹覆盖/FSM 清空仅影响 Preprocess 尚未交付的输入；已交付帧不因新包、FSM
  变化或目标时间已过而取消，不再做 Solver 后/发送前轨迹身份和目标超时检查。
  generation/epoch 可保留用于输入缓存和追踪，不建立轨迹替换发送屏障；当前帧完成
  处理及发布登记后再串行 reset 会话。反馈年龄、算法安全约束、物理 reset 与既有
  速度停止语义保留；历史仍按实际发布提交。不将下游取消接口作为本轮前置条件。
  字段和生命周期见 `docs/ik_refactor/routing_configuration.md`，不把设计当成已实现行为。

- 2026-11-17 rbm-1479（main → br_develop_platform）解冲突仅合并双方文档记录；
  保留 main 的 EVT2/头控/被动恢复说明及 platform 的测试契约和独立 URDF 判据。
  生产左 TCP X `+0.0002` m 与 URDF 期望 `-0.0001849` m 分别记录，
  不通过解冲突修改标定、生产限位、求解策略或测试容差。

- 2026-11-12 合并物流到 main 时，按用户要求保留 main 的被动恢复位置优先、
  姿态决胜与回零许可；不引入物流 7e92f96 的加权任务范数、质量等价带及
  恢复候选平滑优先。其他物流功能独立保留，不能因合并恢复该已否决策略。
  历史吸引/平滑夹具不提供操作手接收历史，须在内存中关闭 return_gate；
  专用回零许可回归显式开启，不能为修测试关闭生产许可或放宽断言。
  头控与回零许可共用同一帧 received_at；源时间戳透传后，跨话题按 stamp
  配对的集成夹具须逐帧设置独立 stamp，零/重复 stamp 契约由 wrapper 单测覆盖。

- 可选 `waist_ik.return_gate` 缺段/关闭保留旧行为；开启时只限制中心真正到达目标后的
  可选回零，不限制非精确恢复，不重置原回零确认，不增加 IK 预算。A 为任一操作手
  回收，B 为全部 solve 手臂（含 held）在参考零腰位通过原球壳检查，许可为 A OR B。
  新窗口/计数按原始操作掩码及 model/auto 来源隔离；失效事件须在接收端锁存，不能
  被后续有效帧覆盖；reset/重同步/冻结/退出被动/超时清理，松手后重新积累。
  每次以当前参考肩重算整个目标窗口，active 高度来自 body_state；不能用各帧不同
  肩位置计算的历史距离推断收手。窗口每步外移 <= noise 且净收进 > noise 才计连续
  趋势，首窗口计 N 帧；净收进 >= D_min 或连续覆盖 >= max_wait_frames 后允许。
  静止不可累计触发；held 不投收手票，所有最终候选仍检查 held。几何通过不能称
  完整 IK 可解；保留关闭对照、接收覆盖事件和录包自由回放验证。
  2026-11-11 按用户要求，MZ2501 V1.0/V1.1/V1.2 统一更新 return_gate 试用参数：
  显式开启，窗口为 50 帧、噪声容差为 0.0005 m、慢速等待为 500 帧。
  2026-11-12 三款酒店机型统一使用累计距离 0.100 m、smooth_return_reward=1.5、
  zero_improve_epsilon=0.015。
  MZ2603 及缺段/关闭时的兼容行为不变，关闭对照须显式关闭。

- 碰撞几何结构体的标量成员须提供默认初始化；半径仍由 YAML 显式赋值并
  校验为有限正数，不能用默认值替代缺失或非法配置。

- MZ2501 三款普通/auto 解析 IK 通过 `self_collision_check.gripper_capsules`
  配置 left/right 的 p1/p2/radius，单位 m，局部 frame 为该侧输入 target_pose
  控制末端。实际几何必须用候选完整七轴 FK 乘末端标定逆变换得到；禁止用
  请求目标、前臂方向或旧位姿代替，数值/投影/保持/最终组合都要重验。
  同侧夹爪与前臂/上臂一律豁免；检查身体、底盘、对侧前臂及对侧夹爪。
  缺段保持旧行为，显式非法几何/末端标定拒绝启动，缺有效 FK 拒绝候选。
  默认使用用户 V1.2 调参同步的 p1=[0,0,0.01]、p2=[0,0,0.20]、r=0.025 m，
  属于简化包络，不代表完整 STL 或实机最大开度；不改夹爪独立发布、
  reset 或 WBC。修改时运行 gripper_collision_test 并同步 IK 可视化。

- MZ2501 V1.0/V1.1/V1.2 普通/auto 解析 IK 使用
  `self_collision_check.chassis_spheres_link: base_link` 引用同型号 `links`
  中的全部固定底盘球；不复制球参数，不修改 WBC 任务，不叠加其 safety_distance。
  2026-11-03 按用户要求，共享球组前 11 个底盘周缘球相对原始值沿 base_link
  -X 后移 0.05 m，普通/auto/WBC 同步生效；后 4 个柱子球、全部半径及 y/z 不变。
  后续调整共享几何须明确影响三条链路，不能把柱子球一起平移。
  球心在 base_link 下，不能跟随腰部变换；原胶囊和掩码规则保持不变。
  显式引用的 link/球组非法须拒绝启动，不得被旧半径加载的默认回退吞掉。
  底盘检查涵盖解析/数值/保持候选，夹爪需另配置 gripper_capsules；
  不代表 reset、主动腰或扫掠保护。
  修改球引用或检查逻辑时运行 chassis_collision_test 及既有碰撞/连续性回归。

- WBC 实时参考回归需检查混合消息中有效字段独立更新、无效字段保留旧值，
  XY 跳变超阈值只拒绝 XY，其他有效字段仍可更新时间戳。
- 环境地图回归区分负坐标体素和质心，并以有截止时间的等待验证异步快照；
  点云转换回归覆盖字段、字节序、行填充、非有限点及 TF 变换。
- 真实节点事件测试使用临时配置、独立 ROS 域和按进程隔离的话题，并提供完整
  合成反馈；退出时回收子进程，不将离线结果视作实机验证。
- DDS 发现或 reset 结果不代表 pose 门控已开放。值/掩码探针可在原截止时间内
  重发新事件，单次事件发布回归仍保持单发；cmd/result 分属两个话题，须共同等待。
  受限推进夹具先断言真实求解产生 TargetLimited，不用固定的小关节扰动假定受限。
- WBC 配置验证检查预期异常内容，使用独立 ROS 域及话题，避免其他启动错误
  被误判为配置正确拒绝。
- 节点级 reset 与被动 held 回归使用隔离话题和合成反馈；held 末端由独立 URDF
  计算，reset 发布 home 不等于反馈已达标，不据这些回归宣称实机验证。
- gcovr JSON 中同一源码行可能因测试重命名入口而存在多个函数上下文；仓库
  物理行覆盖按文件和行号求并集，并同时保留工具原始统计与源文件清单。
- 目标中断同步由实际选中 general/auto 段的 `target_pose_resync_timeout_sec`
  控制，默认 0.3 s、有限正值，严格超过阈值触发；使用 steady 接收间隔，
  model/auto 分别计时，中断标记不得因接收缓存被覆盖而丢失。
  下一条新目标仅可用 <=100 ms、最新消息有效的完整有限 body_state 同步双臂
  reference/theta 和被动腰中心，清除 held/方向/增量/确认；同快照完成双臂
  seed 后再提交，失败保持待同步、丢弃目标，夹爪仍可独立发布。无目标不重发。
  纯中断不依赖外部接管信号或姿态差阈值，不改变首次初始化/reset/普通 held 的
  200 ms 门槛。新单手 held 必须从同步反馈重新 FK 锚定，禁止保留旧空间目标。
- C++ UT 使用 `ctest --output-on-failure -LE 'pytest|lint'`；所有 Python CTest 入口必须带 `pytest` 标签，其他标签不得覆盖它。Python 用例不执行或计入 C++ 覆盖率。

- `geometry_boundary_test` 核对 J6/J7 耦合限位的单位与对称性、位姿向量边界及物流腰部物理轴顺序；不替代独立 URDF 几何一致性回归。
- 夹爪单发按来源遵守 40 ms pose 接收活跃窗口（steady clock，非 header 时间）：
  窗口内保留 pending 等下一帧 pose 合并，满 40 ms 或从未收到 pose 才允许单发。
  延后的夹爪不得阻塞另一来源 pose；reset/seed 恢复显式 discard pose 时清窗口。
  不增加输出话题、不重发旧手臂目标、不改变正常 IK 失败与发布掩码。

- 使用 zsh 示例命令。
- 几何一致性测试必须使用独立的 URDF 逐关节 origin/axis 链，不能把解析模型的
  简化公式再写一遍称为完整 URDF 真值。配置与 FK 同时修改时必须先证明旧实现失败。
- 几何测试与历史 bag 测试须显式固定所需的内存限位夹具；生产限位裁剪另行验证，
  FK 对比双方使用同一有效姿态。不得通过放宽生产 YAML 修复测试；MZ2603 独立
  URDF 位置容差经用户确认改为 0.4 mm，以容纳现有左端约 0.38 mm 差异，姿态
  容差不变；不据此宣称两套几何一致或实机精度达标。
  ROS executor 的异步回调检查使用有截止时间的等待；测试断言直接写 stderr，
  不依赖生产日志初始化。
- URDF 测试的 `Joint::prismatic` 默认初始化为 false；读取夹具时仍按实际关节类型赋值。
- 修改代码后同步更新项目目录下的 `readme.md` 和本文件。
- 不使用 CRLF 行结束符。
- 静态检查清理保留接口、值快照语义及求解回退顺序；先用 CI 同版本、同参数复现，
  不为消除误报删除会在调用间更新的状态判断。旧提交已有不等于未使用；
  仅仓内未读的公开成员也不能未经接口核实直接删除。
- RK3588/RK3588S 的 MZ2603 Express 普通解析入口在 CPU 0–3 初始化日志和通信，接收、
  取帧、回零流程及发布也运行在 CPU 0–3。一个绑在 CPU 6 的常驻线程串行拥有
  Solver。主线程同步交接现有 Solver 参数，一次处理一个调用，
  延续同帧发布成功后提交历史的顺序。启动须回读相应掩码。
- 其他普通/auto 解析线程共用逻辑 CPU 4–7，启动和 WBC 构造后恢复均须回读完整掩码。
  WBC 构造阶段及执行线程排除同一范围，不能只在 executor 启动后改掩码，
  否则构造阶段创建的后台线程会继承解析掩码。不据亲和性宣称独占或实机实时性。
- MZ2501 V1.0/V1.1/V1.2 左右臂 J4 的物理关节限位均为 [-122, 8] deg（约 [-2.12930, 0.13963] rad）；手臂
  `joint_lower_bound` / `joint_upper_bound` 使用度，第四项分别为
  -122 / 8。不得把弧度值直接写入这些字段，也不额外乘 direction。
- 当前节点没有 OpenMP 调用或编译依赖；不要注入伪造的 `omp.h` 或 `_OPENMP` 宏来通过构建。未来引入并行代码时应显式声明并验证 OpenMP 工具链依赖。
- 提交配置时区分功能变更与用户本地测试值：本次 V1.2 的 `initial_from_body_state`、
  `initial_at_qpos` 等初始化测试改动只留本地。2026-11-07 用户明确要求的 V1.2
  general/auto 被动模式及 auto 升降 passive 属于本分支配置，须提交并同步默认值回归。
  头看手开发的物流 general 段 `enable_head_follow_hand`、`initial_from_body_state`、
  `initial_at_qpos` 本地布尔改动同样不提交，其他参数按用户要求提交。
- 大文件超过 500 行时，先用 `rg` 定位再读取相关片段。
- C++ 修改遵循本仓库现有风格，默认 4 空格缩进、禁止 Tab。
- 新增复杂逻辑需要写清楚约束和失败语义，避免复述代码表面行为。
- 参数注释使用直接的业务用语，明确触发条件及单位；跟踪手切换与区域切换分别说明。
- 头部控制属于本 IK 仓，不能迁到 controller。四款 general/auto 均提供独立且默认关闭的
  `enable_head_compensation` / `enable_head_follow_hand`。酒店恒为 21 槽；物流两开关均关
  保持 19 槽，任一开启才追加 `Head1_Joint`（pitch）、`Head2_Joint`（yaw）。不扩展原
  17 轴反馈、reset/rosbag qpos 或成功判据，原 19 槽字段及掩码不变、两输出话题一致。
  共享四参数迁至顶层 `head_control`：pitch/yaw_base_position 和 joint_lower/upper_bound，
  单位 rad、数组按 pitch/yaw；仅旧 `head_compensation` 单段兼容，双段出现必须报错。
  零位有限且在限位内，限位有限、有序并包含零；显式坏配置即使关闭功能也拒绝启动。
  酒店保留 base[-0.2,0]、限位[-0.6,-0.65]/[0.15,0.65]；物流按用户要求设置
  base[-0.2,0]、限位[-0.5,-1.50]/[0.15,1.50]，yaw 对称、pitch 保持原值，
  不等于实机方向/机械限位或板端验证，不得按 URDF 头名推断符号或新增 direction 参数。
  补偿使用同帧最终 Waist2 与 yaw 轴（lift Waist3、rotation Waist1），在限位、掩码和
  direction/output_sign 之后读取，不再乘符号，不从旧腰命令或 body_state 回填。
  头部为“零位－腰补偿＋看手偏移”，零位只加一次，最终统一限位；开启看手时最终 yaw
  限速。只开补偿保留逐轴非有限腰令对应头三字段 NaN 的行为；均关酒店两头发零。
  头看手只用本轮有效原始 target_pose EE 的 body 系 Y，禁止用腕点或 held FK；输入
  有效性与 IK 是否成功分离。按 |Y| 选跟踪手，另一手与当前手的 |Y| 差严格超过
  switch_y_hysteresis（默认0.03 m）并在连续新目标中保持0.20 s才切换；当前跟踪手
  失效且另一手有效立即换。steady 接收计时，中断清确认且不积累速度额度；
  model/auto 状态隔离。仅保留左、中、右三个区域，不提供连续映射或五区域模式。
  酒店保留中心[-0.15,0.15] m、区域迟滞0.03 m、最终yaw速度0.5 rad/s；
  物流生产默认关闭头控，中心[-0.30,0.30] m、区域迟滞0.05 m、速度3.0 rad/s；
  switch/zone 确认均为0.05 s，保留已合入物流分支的调参。
  只按中心区两个边界分区，负Y侧/中心/正Y侧分别读取 head_follow_hand 的
  negative_y_yaw_position、head_control.yaw_base_position、positive_y_yaw_position。
  两侧参数为腰部零位下的名义 yaw 绝对位置（rad），不是偏移，也不从限位推算；
  看手偏移为所选名义位置减 yaw 零位，开启补偿后再减同帧最终腰 yaw，零位不得重复叠加。
  两侧位置必须有限且各自在 yaw 软件限位内，不强制符号或相对零位的排序。
  酒店初始两侧位置[-0.325,0.325]、物流[-0.5,0.5] rad；区内移动不改变目标角。max_y_range已删除且
  出现时须明确拒绝启动，避免旧参数被误认为仍然生效。
  `switch_*` 仅选择跟踪手；独立 `zone_y_hysteresis` / `zone_confirm_sec`
  控制区域切换，首次中心区，首次有效手也须确认；严格跨过当前区域对应方向边界
  加迟滞且同一候选持续满足才切换区域，跨越两侧时可确认后直接切换。
  候选变化、条件中断、无有效手及中断/discard清区域待确认；换跟踪手清区域待确认但
  保留已确认区域，两层确认可顺序累计。重复/倒序接收时间清待确认，不积累速度额度。
  中心区边界有限、包含零且宽度为正；区域迟滞非负且严格小于中心区宽度的一半，
  以便两侧均能返回中心；启用时八项必须显式完整且有限，显式部分配置或坏值关闭时也拒绝启动。
  开启看手且双手无效时保持最后实际发布两头指令并暂停补偿，未知腰轴保持对应有限头值；
  无历史从配置零位起步。恢复有手后从保持值限速跟随，未发布不得提前提交头部历史。
  夹爪单发两头 NaN且不更新状态；reset 暂停看手、清选择/确认并在实际reset发布时
  清区域至中心，保留原腰补偿并更新
  后续起点；有效头槽 velocity/effort 为0。没有新目标不重发，不增加头部定时器或话题。
- `waist_control_mode` 选择全局腰部模式，`hold` 优先固定三轴 reset home。
  MZ2501 升降轴由 `waist1_mode` 独立选择：`disabled` 与 `hold` 等效，最终发布值
  等于 `reset_home_waist_qpos[0]`；`active` 读取 `/target_pose` 的
  `poses[2].position.z`，缺少有效高度时发布 `NaN`；`passive` 参与被动采样。
  全局 `operator_active` 与逐轴 `passive` 的组合必须拒绝启动；全局 `hold`
  覆盖任意逐轴模式。MZ2501 的旧 `waist1_enabled` 不做兼容映射，出现即拒绝启动。
  Waist2/3 保留 `waist2_enabled` / `waist3_enabled` gate：false 时固定对应 reset
  值，true 时服从全局主动/被动模式。MZ2603 rotation 使用 `waist1_enabled`
  控制 yaw，与 Waist2/3 一样：false 固定 reset、退出被动采样并强制有效发布；
  true 服从全局模式，主动模式缺少腰姿态时仍输出 NaN。两种 general 段均按
  `waist_shoulder.waist_type` 选择参数 schema，rotation 拒绝 `waist1_mode`，
  不得通过参数名称猜测腰型或改变 MZ2501 的四态语义。
  旧 YAML 的 `sample_waist1/2/3` 必须报错禁用，不能静默忽略后改变实机行为。
- MZ2501 V1.0/V1.1 的 general 保留 `operator_active + waist1_mode: active`，
  auto 保留 `operator_passive + waist1_mode: hold`，升降固定 reset，仅角轴参与被动采样。
  2026-11-07 用户要求 V1.2 general/auto 均为 `operator_passive`；general 的
  `waist1_mode: active` 保留独立上游高度，auto 改为 `waist1_mode: passive`，三腰参与采样。
  三款的 `waist2_enabled` / `waist3_enabled` 均为 true，不新增 `/target_waist_lift` 依赖。
- 主动模式下手臂 IK 使用 `/body_state` 的当前腰位；上游腰目标只用于发布。
  被动模式下 IK 使用腰部采样假设；其中 Waist1 为 `active` 时固定本轮实测高度，
  仅采样 Waist2/3，上游高度独立发布且不得被采样返回值覆盖；`disabled` / `hold`
  固定 reset 高度。内部 `waistJointEnabled` 表示采样许可，不能把主动高度记入
  被动选解的运动方向历史。主动升降跟踪存在动态误差，不能宣称 held arm 全程精确锁定。
- `target_pose_arms_in_arm_base_link` 默认 `false`：关闭时保持当前 body-frame 目标解释；打开时将左、右手目标按 `Larm_base_link`、`Rarm_base_link` 解释，并通过固定 `waist03_link -> arm_base_link -> analytic shoulder` 变换后再进入 IK。该开关只改变手臂目标坐标系，不改变 `/body_state` 腰部参考。
- 普通 IK 主循环无新目标时按实际选中 general/auto 段的 `main_loop_rate_hz` 兜底检查，两段独立配置，
  缺省及四款生产配置均为 50 Hz。非法值拒绝启动；等待保留纳秒精度，reset/seed 等待
  与超时告警共用所选周期。此参数不改变 retarget/WBC 调度，不保证板端实时频率，
  不得因提高轮询频率恢复旧目标重复求解或发布。
  正常等待须由已缓存的新 pose 提前唤醒，该频率不是输出上限；截止时间为本轮起点加周期，
  不得改成发布后再睡满周期。求解不抢占，同来源仅保留最新值。
- 正常 IK 只消费新的 `/target_pose`；不要恢复“收到过一次目标后按循环频率重复发布旧目标”的逻辑。
- 正常 pose 输出的两个 IK Header 与单点绝对 `time_from_start` 透传同一被消费
  快照的 `source_stamp`；stamp 与目标内容同锁缓存/复制，不得在发布时回读最新缓存。
  optional 缺省仅表示没有 pose 源事件；显式零值、重复、倒序、未来时间不改写。
  reset/初始化/独立夹爪及 pose 失败后的夹爪单发保留当前事件时间，不冒用旧 pose。
  不复制 pose.frame_id，不改 steady 接收超时与来源隔离。实际发布空档看接收/发布
  观测，不能用透传后的 Header 间隔代替；下游混合时间排序与预览须另行验证。
  `hold` / `disabled` 同样由消息触发，不在无新 pose 时定频重发 reset。
- `/target_pose` 未覆盖的腰部和手臂关节输出 `NaN`，不要用 `/body_state` 或上一条 cmd 填充这些输出位。
  唯一例外是 `operator_passive` 单手遥操的 held arm：必须用新鲜 `/body_state` 关节反馈做
  解析 FK，锁定其 body 系末端目标，并显式放行该侧 IK 补偿关节；不得直接把反馈关节值当
  命令填充。主动模式、hold 模式和 held arm 安全回退仍保持 `NaN`。
- `publish_target_joint_cmd` 的腰部强制有效掩码必须逐关节传递：MZ2501 Waist1
  的 `disabled` / `hold` 强制发布 reset home，`active` 依赖有效高度，不得因
  全局被动而误放行；Waist2/3 主动模式依赖 orientation，关闭 gate 时强制 reset。
  只收到双手目标时，
  不得因 Waist1 的 hold 值而解除 Waist2/3 的 NaN 掩码，否则反馈腰角会经
  `waist_joint_output_sign` 变为反向指令。被动求解轴与全局 hold 可以强制有效。
- `/target_gripper` 使用 `sensor_msgs/msg/JointState` 独立触发发布，默认左右夹爪 `position` 为 `[1, 1]`；不得因 `/target_pose` 缺失或 IK 失败而抑制夹爪值。
- 任一手臂 IK 失败时仅该侧 7 个手臂关节输出 `NaN`；夹爪和其他已成功或有效的目标仍须发布。
  经过限位/胶囊检查的邻域跟随或保持允许发布有限命令，
  但 `/ik_result` 仍报告该侧 0，不能混淆原目标求解与可发布回退。
- 每个 theta 收集全部有限解析分支，先检查原始解析候选；没有可用解析候选才投影和数值优化。
  各阶段统一检查限位/连续性/碰撞和比较真实
  控制点误差；禁止先按旧越限误差或 raw 最近距离淘汰候选后再重复选解。
  连续性比较实际数值差，不能用 `minAngleDiff` 把 2*pi 的发布跳变抹掉。
- `arm_continuity_max_joint_step` 必须显式提供有限的 (0, pi] 值，缺省/0/非法值
  必须拒绝启动，不能被配置异常回退吞掉。MZ2603 V1.0 与 MZ2501 V1.0/V1.1/V1.2
  默认配 0.1 rad、双臂 orientation_weight=0.2；主动/hold/被动均接入。历史由 main 在
  发布成功后提交，首次有效求解以反馈锚定，reset/失去有效求解目标时清空；
  操作员退出使能但有 FK 锚点补齐时保留参考，缺帧不清空或重复发布。
  连续路径按每条手臂先收集全部原始解析候选，有可用候选则禁止执行数值优化；
  只有没有可用解析候选时才运行投影及两个起点的数值兜底，投影不得标为解析。
  各阶段内优先真正到达原目标的安全候选，否则
  使用原 target_pose 控制点真实误差 `position_weight*p² + orientation_weight*angle²`
  有改善的候选。各层最终按加权关节距离优先：J1/J2/J3 使用 shoulder_joint_weight，
  以全体最小开方距离为锚，在 joint_distance_tie_break_epsilon 带内比较末端误差。
  禁止逐对 epsilon 比较累计放宽距离带；未到达目标的保持只作无进展回退，不能以零距离参选。
  已到达的安全原始解析解可不严格改善，避免静止目标误入数值兜底。
  优化起点仍取误差最低的投影解，防止距离排序提前削弱候选生成能力。
  目标和 FK 必须同时乘末端偏置的逆，不能混用腕点与 link9。
  旧越限量近似准入及 approximate_error_threshold 已删除；actual FK 评分继续使用
  approximate_ik 下的两项权重，需有限非负且不同时为零。
  仅在兜底阶段从上一指令和最佳解析投影各做最多 12 次阻尼局部优化、每方向最多 8 次回溯；
  Newton/梯度都失败时，追加 7 关节正负坐标方向，每方向 8 个步长 0.05/2^k rad (k=0..7)，
  选安全且误差改善最多的候选；每个停滞迭代最多追加 112 次尝试，不扩大外层迭代预算。
  始终投影到同一个发布参考的步长/限位交集，并重验真实误差和胶囊。不得恢复
  8 次 SE(3) 中间目标或位置/姿态分别单调的门槛。数值跟随保留输入 seed。
  J6/J7 耦合在 canonical 空间依投影后的 J6 重算，交集为空时先缩回 J6。
  length_lower/upper 的球壳裕度不能被数值路径绕过；历史已越界允许保持/恢复，
  不得加重，也不能因此把 reset home 直接拒绝。解析 REMOTE_CONTROL 保持原样。
  最终双臂组合须重新检查，冲突时先试安全的单臂推进组合，同样按加权距离优先、
  容差内比较误差改善量；无进展才重验保持。
  `TargetLimited`/`Held` 都不得标 exact，保持或拒绝不得推进 seed；失败侧仍 NaN。
  有限预算不能证明无解，不能仅凭步长降低就宣称解决跟随，必须统计最长保持及恢复。
- 公开整身 solveWithThetaSampling / solveWithWaistSampling 的首参数为必传
  `const ArmCommandContinuity&`，不提供缺省/null 或关闭连续性的兼容入口。
  不保留绕过该契约的整身 solve/sampleSolve；底层单臂解析接口只生成几何候选。
  底层解析几何、FK 和不调用 IK 的 reset 不要求发布历史。
- 被动连续试解使用正式 theta 步长、完整邻域搜索和同一只读发布历史；独立关闭诊断，
  不得在首个精确解处提前退出 theta 采样。正式候选、回退和中心比较
  必须从相同命令/seed 快照出发。发布成功才提交腰部及双臂历史，mask 包含 held 补偿侧。
  held 只表示目标来自反馈 FK，不得开启额外严格模式；补齐目标后与普通双手共用
  解析、投影、数值恢复、组合安全检查及发布规则。不能因 !exact 额外冻结全腰。
  TargetReached 统一检查原控制点未加权 FK 残差（1e-5 m/1e-4 rad）及原始
  球壳，供回零确认使用，不改变 Exact/TargetLimited 含义。
- 单轮已调用 `publish_target_joint_cmd` 时不得再调用 `publish_gripper_cmd`；期间新到达的夹爪事件保留到下一轮发布。
- auto 实例的 `enable_model_input` 开启时，model/auto 的目标、夹爪和 pending 事件必须隔离；model 仅发布 `/model/ik_joint_trajectory_cmd` 和 `/model/ik_result`，不得镜像到 auto 输出。复用求解器但不混用目标缓存。
- 模型侧只保证无腰目标时输出 NaN；model 路由沿用原 IK 腰部模式、采样、reset 和发布掩码，不强制三腰 NaN。model 夹爪为 Float64MultiArray[左,右]，auto 原 JointState 契约不变。
- IK 诊断日志只能观察求解过程，不得改变采样、候选排序、限位、碰撞或近似解判定；诊断日志使用限频策略，避免按 theta 样本刷屏。
- 臂形角推荐区间由 YAML 的 `recommended_*_theta_*` 配置决定（当前两款机型左臂为 `[-0.1, pi/2]`、右臂为 `[1.47, pi]`）；求解结束或 reset 后更新下一轮 theta seed 时，必须先把 `2*pi` 边界附近的等价角投影回推荐区间，再按区间边界收敛；不要先统一归一化到 `[0, 2*pi)` 后普通 `clamp`，否则左臂 near-zero seed 会低频跳到 `pi/2` 分支。
- 被动腰部 IK 的试解一律传入关节指令与 theta seed 的副本，只有被采纳的腰部假设才用真实变量做正式求解；否则未被采纳的试解会污染 seed 与发布值。
- `operator_passive` 仅一侧目标有效时，另一侧必须以 200 ms 内的新鲜 `/body_state` 反馈
  经 `forwardBodyTargetPose()` 锚定解析控制点，并与有效侧共同参与腰部候选的可达性、精确性
  和发布。锚定后将 H 当作普通有效双臂目标，允许公共规则认可的安全渐进恢复与保持，
  不保证每帧精确空间锁定。仅无法建立可信 H 时必须恢复
  采样前 theta/关节状态、冻结全腰到上一次实际发布的命令、只解算有效侧；
  冻结包括 `waist1_mode: active` 的高度，不能被本轮上游高度覆盖。
  收到两侧手臂目标均无效的帧时，必须清空两侧 held target 及相关告警状态；双臂输出
  NaN，允许独立主动升降，不作为 held-arm 安全失败。再次单手遥操时按新鲜反馈重新锚定，
  禁止复用升降前的旧空间目标。连续单手遥操期间仍须保留原锚点以补偿腰部运动，
  不能每帧重建；没有新 target_pose 不等于收到双手无效帧，不另加超时清理。
  该状态在 reset 和退出被动模式时也清空。适用于 MZ2603 与 MZ2501 全系列被动模式，
  不按机型或左右侧分叉；连续性与腰部历史按补齐后的求解有效掩码维护，仅目标来源
  在操作员/FK 间切换不清空历史。反馈年龄用于首次锚定，不能因已有 H 后反馈变旧
  恢复旧的 held 专用冻结。限位、碰撞、连续性及普通失败处理仍生效。
- `solveWithThetaSampling` 返回的 success 同时覆盖精确解与近似解。需要区分二者时用 `WholeBodySolveResult` 的 `leftExact`/`rightExact`，不要拿 success 当"精确可达"。
- `REMOTE_CONTROL` 已定义，所以超出臂长的目标会被 `solve()` 静默径向裁剪到可达球面，之后只要关节限位满足就报精确解。**`leftExact` 为真不代表手真的到达了目标**——判断真正可达必须同时要求 `!leftReachClamped`。这条裁剪是遥操作的有意设计，不要为了修可达性判据去改 `solve()` 或取消 `REMOTE_CONTROL`；只在需要真实可达性的判据处附加 `reachClamped` 检查。
- 被动腰部 IK 的可达欠缺量在 `solve()` 之外被解析复刻了一份（为了免 IK 地评估全部候选）。两处判据必须保持一致，由测试 `checkAnalyticDeficitMatchesSolverFlag` 锁定；改动任一处都要跑这条测试。
- 双臂可达欠缺量用**取最大**合成，不是求和：可行性要求两臂同时够得到，且求和会接受「牺牲一臂换取另一臂」的无效取舍。
- 两款腰型只保留腰臂联合平滑策略；不恢复历史策略枚举或隐藏回退入口。
  `passive_preference`（任何值）、`zero_cost_equivalence`、`motion_tie_epsilon`
  为已删除配置，出现须明确拒绝腰部求解器，不静默映射。被动采样必须使用逐槽位配置。
  全局 hold/主动模式不进入被动选解；MZ2603 general/auto 默认继续 hold。
  `WaistSelectionHistory` 由主循环持有，试解只读、最终发布后提交；普通保持保留方向，
  reset、有效求解手臂组合变化、异常冻结和超过 200 ms 的目标中断清空方向与确认。
  缺少发布历史必须拒绝求解。公共候选排序仍用于粗搜索、平局裁决和恢复，不能因旧名称
  删除；全部几何不可达保留 0.5 mm 欠缺等价带且必须严格改善中心。
- MZ2501 V1.0/V1.1/V1.2 与 MZ2603 V1.0 被动选解统一为 `joint_smooth_return`，
  不提供策略选择键。模式、初始化及 reset 值保持原样。保留硬约束及非精确恢复，精确候选
  按真实腰臂指令峰值/分组均方增量/变周期增量变化软评分。固定归一化为腰角 0.02 rad、
  被动升降 0.5 mm、手臂 0.1 rad，肩部均方项沿用 shoulder_joint_weight；不是限幅。
  MZ2501 V1.0/V1.1/V1.2 的 pitch/yaw 采样步长自 2026-10-28 起均为 0.005 rad，
  对应 sample_step_waist2/3；V1.0/V1.1 角轴搜索半径为 0.04 rad，V1.2 为 0.02 rad。
  MZ2603 角轴步长保持 0.02 rad，
  不随酒店系列调整；固定评分归一化仍为 0.02 rad，不能随网格步长一起缩小。
  显式插零点的旧网格回归须在内存固定 0.02 rad，不能依赖生产默认网格来制造缺零点。
  回零需连续精确发布历史满足帧数和 steady 时间（默认 3 帧、300 ms），恢复可达不等待。
  回零保留原改善门槛和逐轴单调要求，以有界收益比较同帧中心解；可延迟或不回零。
  新增六项 zero_return_confirm_sec / smooth_mean_weight / smooth_delta_weight /
  smooth_return_reward / smooth_return_hysteresis / smooth_refine_samples 必须显式合法，
  YAML 异常不得回退成半套可运行配置。默认 0.30/0.25/0.5/0.5/0.05/3，四款配置均显式提供；
  2026-11-06 用户 V1.2 捡垃圾调参将 smooth_return_reward 单独改为 2.0。
  非中心总预算为 V1.2 的 12、其余三款的 6，均包含默认最多 3 次完整细化试解；
  恢复先寻找粗精确解，中心精确时分别先试最多 9/3 个粗点。回零的 1/2、1/4、1/8 点
  从整个粗网格生成，覆盖单轴/组合方向及几何
  失败粗点到安全中心的内点。粗优胜方向细化不能胜过保持时，必须转试其他轴组合，不能
  因单方向收益不足而留下未利用次数。重复/改善不足/几何不可达点不消耗 IK 预算；细化
  点不足时用剩余次数继续未试粗点。腰部运动估计仅安排其他方向的探测次序，不替代真实
  双臂联合评分或硬约束。全部试解只读同一发布快照，不插值关节结果、不放松
  公共限位/碰撞/连续性检查、不缩小恢复窗口；失败保留安全粗解/中心。
  跨帧增量只在发布成功后提交，普通保持提交零增量，冻结/切换/reset/目标中断清空。
  主动高度不参与被动运动评分或方向历史。无新目标仍不重复求解或发布。
  新策略回归包含 passive_joint_smoothing_test 和录包自由回放，报告冻结及最长保持、
  held FK、操作侧跟随、回零余量及求解预算；不得仅凭反向变少或桌面计时宣称实机改善。
- MZ2501 V1.2 的升降采样半径/步长为 0.04/0.02 m，运动权重为 [800,1,1]、
  吸引权重为 [800,4,4]；V1.0/V1.1 保留各自配置。运动权重只影响粗探测、同分及
  部分恢复选择，最终联合平滑仍固定升降 0.5 mm、腰角 0.02 rad 的归一化。
  V1.2 的 auto 自 2026-11-07 按用户要求使用 passive，启用高度采样与吸引；
  general 升降保持 active，不修改左臂零偏或末端标定。默认值回归按机型区分。
- MZ2501 V1.0/V1.1/V1.2 在 `general_config` / `auto_general_config` 的 `waist3_enabled` 后声明
  `attraction_target_waist1/2/3`，默认 `[0.16,0,0]`，表示与 reset 相同的最终关节命令
  空间，单位 m/rad/rad。三目标来自节点实际选中的 generalConfig，启动时统一除以
  direction，转换后再校验运动学限位并传给采样器；不得再套用 output_sign。
  显式目标独立于 reset，建议配置与 reset 逐位一致。旧版本非零 pitch 配置若要保留
  旧行为须取反迁移，默认零值不变。回归必须覆盖配置到最终发布，不能只验证内部 IK。
  三项全缺失保留旧行为（高度 reset/direction、角度零），部分缺失/非法值/超限必须
  拒绝启动；独立目标仅支持 lift 槽位采样配置。参数加载不得被旧 YAML 异常回退吞掉。
  V1.0/V1.1 吸引权重为 [1600,1,1]，V1.2 为 [800,4,4]，评分使用各轴相对目标误差；显式目标下未参与采样/零权重
  轴不计代价、不做单调限制、不补目标点。Waist1 `active` 不受高度吸引，
  `disabled` / `hold` 仍固定 reset，不能改为吸引目标。
  恢复可达时允许远离目标；两款腰型共用逐槽位采样配置。机型同步仅限被动控制策略参数，
  不得复制各自的几何、零位标定、末端变换和关节限位。移除旧策略测试时，必须保留
  独立几何、恢复、held 目标锚定及跟踪误差和发布坐标转换的安全断言；回放基线来自固定旧提交。
  纯高度误差下零位容差/改善门槛：V1.0/V1.1 为 0.25/0.375 mm，V1.2 约
  0.354/0.530 mm，均不是实机精度；混合误差按完整加权范数判定。
- MZ2603 配置使用 `waist_control_mode` 和 `waist1/2/3_enabled`，酒店 lift 的
  Waist1 仍使用 `waist1_mode`。两款共用 `attraction_target_waist*` 及 `waist_ik`
  的逐槽位范围/步长/权重；物流三个槽位分别为
  yaw/pitch/roll，单位均为 rad，目标 `[0,0,0]`、权重 `[1,1,1]`，不复制升降权重1600。
  两个 general 段独立选择模式，MZ2603 默认均为 hold，逐轴开关为
  [true,true,false]；生产默认值测试须同步。不要在新 YAML 叠加 `enable/sample_roll`。
  采样核心的中心、候选、限位、方向历史统一按 Waist1/2/3。公开采样接口保留 rotation
  物理 roll/pitch/yaw 入参，在入口交换一次；结果 `waist1/2/3` 为槽位，兼容 RPY 字段为
  物理角。禁止限位检查直接把物理 RPY 喂给槽位接口（非对称 yaw/roll 限位会裁错轴）。
  rotation 省略吸引目标时使用三轴零角，忽略兼容参数 resetHeight。
  槽位范围、步长、运动/吸引权重均须为有限数；NaN/Inf 必须禁用求解器。
- 所有被动腰部策略的非精确恢复共用实际 FK 残差，不能恢复旧越限量误差评分。
  从试解最终关节经 `forwardBodyTargetPose()` 与未裁剪的 body 系解析目标比较，
  不再次应用 TCP 偏置。双臂分别取最大位置(m)/姿态(rad)残差；稳定策略以同一最小位置值为锚，
  在 1e-6 m 数值等价带内选最小姿态误差，不混单位、不用逐对 epsilon 排序。
  几何欠缺为 0 只是可能可达，不能屏蔽有实际改善的裁剪候选。正式恢复候选须相对
  同快照、同 theta 步长的正式中心有位置改善，或位置不退化超过 1e-6 m 且姿态改善
  超过 1e-6 rad；失败恢复原关节与 seed。非中心预算不变，全部几何不可达仍用原
  deficit 策略，主动控腰保持原规则，held 补齐后复用普通双臂求解。回归应覆盖左右各自
  越界后返回、另一手目标全程固定，以及腕点位置正确但姿态受限的停滞情况。
- 物流版（MZ2603，`waist_type: "rotation"`）腰部三个关节的物理定义是 **Waist1=yaw、
  Waist2=pitch、Waist3=roll**（不是按名字顺序的 roll/pitch/yaw）。`WaistKinematic::
  forward()`/`clampJoints()` 的三个形参始终按 **Waist1/Waist2/Waist3 槽位**排列，rotation
  模式下第 1 个形参（历史上叫 `height`）承载物理量 yaw、第 3 个形参（`yaw`）承载物理量
  roll；调用方凡是以"物理概念" roll/pitch/yaw 命名变量（如被动腰部 IK 采样器、
  `bodyWaistRotationToRollPitchYaw()` 的返回值、main.cpp 的 `lastPublished{Roll,Pitch,
  Yaw}`），喂给这些槽位化接口时必须交换第 1、3 个实参。`bodyWaistRotationToRollPitchYaw()`
  的公式已经是按正确顺序 `Rz(yaw)*Ry(pitch)*Rx(roll)` 写的，不要因为看到"height"/"roll"
  字面命名就假设它们对应 Waist1；改动这条链路上任何一处都要跑
  `kinematic_forward_consistency_test` 的 `checkRotationWaistForwardInverseRoundTrip`。
- 机型选择没有默认值，且**不要给它加默认值**。优先级从高到低：命令行 `--cfg-dir` /
  `cfg_dir:=`（值是含 `analytic_ik_service_node.yaml` 的**目录**、且须为绝对路径，节点自己拼
  `/analytic_ik_service_node.yaml`）；
  环境变量 `MQ02_ROBOT_MODEL`（取值是 `config/` 下的型号目录名）；
  都没有则 `LOG_ERROR` 并以 1 退出。启动失败的原因只落在
  `/data/logs/analytic_ik_service_node.log`——morphilog 的 `enable_console` 在部署配置
  （`/robot/config/hand/morphilog_config.yaml`）里是关闭的，终端只有 `exited with failure 1`。
  两款机型的腰部关节定义、连杆尺寸、关节限位完全不同，静默加载错型号会把错误的运动学
  直接发到实机上；宁可启动失败。`config/` 是唯一配置来源，`cfg/`、`cfg_backup/` 已删除
  （需要历史值时 `git show main:cfg_backup/general_config.yaml`）。
- `waist_joint_direction` 与 `waistJointOutputSign`（`waist_joint_output_sign`）是**两个
  独立概念，禁止合并、禁止当作"多余的符号"清理**。前者参与「物理量 <-> 关节值」双向换算，
  会影响手臂 IK 的腰部参考帧（`main.cpp` 里 `currentWaist* = currentWaistJointState /
  direction`）；后者只在 `publish_joint_cmd` 这一唯一发布出口对最终值逐位相乘，不参与任何
  运动学换算。存在的原因是历史 `main` 分支通过 `publish_joint_cmd` 里一处索引错位
  （pitch 乘 `direction[0]`、yaw 乘 `direction[1]`）无意间实现了对酒店版 Waist3 的全局
  取反，并以此形态通过了长期实机验证；合并时把该净发布行为显式化，酒店配 `[1,1,-1]`，
  物流及其余型号缺省 `[1,1,1]`。不要据此声称 ROS 话题层的命令与反馈应反号：真机
  `/ik_joint_cmd -> /body_cmd -> /body_state` 数值接近。被动腰部求解结果属于运动学槽位，进入
  `publish_target_joint_cmd` 前必须除以 `waist_joint_output_sign`；否则腰部最终命令可以保持
  不动，但双臂会在相反的 Waist3 假设下求解。主动/hold 路径保留历史发布输入语义，不得套用
  这层被动转换。改动该链路要跑 `ros_wrapper_gripper_test` 的
  `waistOutputSignIsAppliedAtPublishBoundary` 和
  `passiveWaistKinematicTargetSurvivesPublishBoundary`。
- rosbag2 的 `SerializedBagMessage` 接收时间戳字段在 Humble 叫 `time_stamp`、Jazzy 改名为
  `recv_timestamp`。板端（RK3588 / `rk3588_compile` 镜像）是 Humble，开发机是 Jazzy，所以
  `main.cpp` 用 `rosbagRecvTimestamp()` 的编译期字段探测同时兼容两边；直接写死任一字段名都会
  让另一边编译失败。该 helper 只取值，不改变回放语义。
- `waist_shoulder` 限位使用最终关节命令空间，与 reset/吸引目标同号。加载时按槽位
  除以 direction，再取 min/max 得到内部运动学区间；须先检查原始 lower<=upper 和有限性，
  不能用交换端点掩盖坏配置。FK、被动采样与吸引校验共用内部限位。
  三款 MZ2501 的默认 pitch 区间为 `[-1.57, 0.0]` rad；双向符号测试须显式设置双向夹具。
  正常发布前，被动用 `clampJoints`；主动/hold 用 `clampPublishInput` 在乘 output_sign
  后的运动学空间裁剪并除回。不能把主动发布输入直接当运动学位置，否则 yaw 非对称
  限位反向；不能仅在最终发布出口裁剪被动腰，否则会破坏双臂 IK 的姿态一致性。
  回归必须包含 pitch 正负单边区间、yaw 非对称区间和最终 ROS 发布结果。
- `reset_to_home` 是**纯关节空间线性插值，不调用 IK**；夹爪在插值期间保持当前值。
  启动时必须检查所选 generalConfig 的三轴 home 有限且处于最终关节限位内，超限拒绝
  而不静默裁剪。reset 插值过程不新增限位裁剪，允许从限位外反馈连续返回合法 home。
  MZ2603 V1.0 的初始双臂命令必须与 reset home 保持一致：左臂为
  `[0.09,0.18,0.16,-1.67,-1.60,0.17,-0.13]`，右臂为
  `[-0.09,-0.18,-0.16,1.67,1.60,-0.17,-0.13]`；修改任一组时须同步对应的
  `left/right_joint_cmd` 与 `reset_home_left/right_qpos`。
  腰部 `reset_home_waist_qpos` 是录制得到的最终 `/ik_joint_cmd` 命令空间值，不是
  `publish_joint_cmd` 的发布前内部输入；reset 插值前必须把当前 `/body_state` 腰部反馈和
  home 目标都按 `waist_joint_output_sign` 反补偿成内部关节空间，保证第一帧最终命令贴住
  当前反馈、终点最终 `/ik_joint_cmd` 与配置逐位一致。reset 起点必须
  优先来自最新 `/body_state` 的真实反馈，只有反馈不可用时才回退内部命令缓存；不要改回
  直接使用 `waistJointCmd`，否则腰部在遥操作运动后会因为缓存滞后而在 reset 第一帧
  瞬间跳回 home。
  酒店 V1.0/V1.1 保留旧 home（J4=-0.53807163，肩腕距约 0.555018 m）。
  V1.2 的前臂长为 0.240 m，同一旧 home 肩腕距约 0.559767 m，不能再按 18 µm
  解释其球壳超界。2026-11-06 V1.2 首版 general 双臂 home 的 J4=-0.63379854、
  肩腕距约 0.552 m。2026-11-07 用户采用在首版基础上双手沿 body 系 Z 仅上移
  25 mm 的 home：J4=-0.87565249，肩腕距约 0.527 m；X/Y 和末端方向保持不变，
  不采用向前 10 mm 或额外外展方案。仅同步 general 段双臂 reset，不改初始化、
  reset 时长/判据或输入门控，不放宽 length_upper、限位或碰撞；auto 全零 home 不变。
  V1.2 同次同步 smooth_return_reward=2.0、zero_improve_epsilon=0.02、
  zero_weight_waist2/3=4.0；2026-11-07 显式将 V1.2 general/auto 均设为
  operator_passive，general 升降 active、auto 升降 passive，初始化保持不变，
  不将这些 reset/策略参数扩散到 V1.0/V1.1 或物流。reset 后静止新目标回归使用
  passive_joint_smoothing_test 的生产配置入口；历史 bag/策略夹具须独立固定旧参数。

- reset 默认 2.7 s 插值、4 s 总超时；插值结束后持续发布 home，只有每轮最新
  `/body_state` 连续 5 次为新的达标反馈才成功（接收年龄 <=200 ms，且在插值结束后
  接收）。转动关节用 rad，lift 的 Waist1 单独用 m；最大误差不得混单位，未知误差
  不得报零。reset 每轮包括退出当轮丢弃 pending pose，但不得消费独立夹爪事件。
  时间期限使用 steady clock；保持 action 显式时长覆盖默认值的接口语义。
- reset 成功时继续从最终 home 指令同步双臂 theta seed；超时或取消后首次正常 IK
  必须先从 200 ms 内新鲜 `/body_state` 关节反馈反推双臂 seed，不能沿用复位前的采样
  窗口。home 伸直退化时使用同轮新鲜到位反馈；仅明确的伸直退化允许在反馈副本上
  将内部肘角设为正的 0.001 rad（限位不足时缩小），经现有 FK/反推构造 seed。
  物理扰动方向由 jointDirection 和零位转换决定，不按左右硬编码，不直接使用旧 seed。
  虚拟肘偏移至少 10 um；副本只求 seed，不发布、不写连续性参考，不调用会裁剪的 solve。
  双臂候选一起提交；反馈陈旧、无效、其他退化或微弯构造失败时保留两侧旧值并等待，
  丢弃期间 pending pose，但仍允许独立夹爪事件。实际输出继续经过原连续性/限位/碰撞检查。

- WBC `iteration_step_scale` 必须在 NullspaceSolver 后、所有夹子前生效，active-set
  重算同样如此；`velocity_gain` 保持 1.0。`publish_period_s` 只改 request dt、积分、
  发布栅格与平滑 dt，不改 wall timer、超时判据或 lazy_base 滤波器 dt。
- `/mpc_trajectory` 点时间为 header 同钟的绝对源时间，首点等于 header，使用整数纳秒；
  hold/平滑/尾窗必须一致，诊断 `/full_wbc_mpc_trajectory` 刻意保留相对时间。
- `chassis_vel_start_iter` 仅移动 rm_ctrn 三轴速度取样，不移动手臂、腰、底盘位置与时间；
  默认 -1。索引及整段发布窗口必须位于实际执行迭代内；单点窗口宽 1，禁用迭代时只有一次。
  V1.2 使用参考分支的 10 次/1 点/33 ms/alpha=2/提前索引2，其余机型保守默认。
  不复制 1028best 的 TF/外部底盘目标与 retarget 开关，也不移植参考配置未开启的实验策略。
- WBC 的17轴参考姿态及三腰 `jointLimits` lower/upper 按用户选择对齐特性分支
  `19fc42a` 对应机型；V1.0/V1.2 为升降[0.03,0.27] m、pitch[-1.5,0.1] rad、
  yaw[-1,1] rad，pitch参考-0.2。V1.1保持该分支对应值。不要重加头/轮参考，
  不把这些WBC值覆盖到解析IK的 `waist_shoulder`、reset home或几何标定；速度上限不变。
- WBC 界外恢复只放行求解器已有的向内命令，保留速度上限；最终夹子不能给零命令或屏蔽
  关节制造恢复运动。积分允许违规量减少的界外步。改动须跑 timebase 与 joint runtime 回归，
  仓内 URDF 缺失必须失败，不能以 SKIP 成功。同步 vendored SOURCE.json。
- WBC 回归入口须捕获 setup 异常并返回非零，临时文件析构清理不得抛异常；
  静态检查修复不得改变生产求解/发布逻辑或屏蔽告警。
- WBC 的 MZ2501 三款配置只选三腰+双臂 17 轴；头部和八个轮关节不在当前
  目标/碰撞链及 MPC 输出中，不得重新要求其名字、反馈、限位或参考回归，不能通过
  全局速度缩放间接影响求解。新增头/轮任务或碰撞球时须重新评估依赖。
- WBC `activeJoints[].urdfName` 为稳定内部身份；参与轴用完整的
  `urdfParentLink`/`urdfChildLink`/`urdfJointType` 结构绑定兼容纯 joint 改名，
  `bodyStateName` 保持反馈身份。Pinocchio 映射须在配置选择/解析后按同一顺序重建；
  不得按 URDF 顺序、模糊前缀猜测，也不得把 URDF 实际改名泄漏到 MPC 发布身份。
  必要轴缺失、结构不符、重复映射及功能 link 的未选可动祖先必须失败；不靠删除
  校验来静默冻结必要轴。改动要跑 `wbc_joint_compatibility_test` 与
  `wbc_joint_runtime_test`，同步 vendored `SOURCE.json` 哈希和 local_patches。

## Directory Structure

```text
mq02_kinematics/
├── AGENTS.md
├── readme.md
├── CMakeLists.txt
├── package.xml
├── bag/
│   └── initial/
├── casadi_func/
├── config/
│   ├── MZ2501_V1.0/
│   │   └── analytic_ik_service_node.yaml
│   ├── MZ2501_V1.1/
│   │   └── analytic_ik_service_node.yaml
│   ├── MZ2501_V1.2/
│   │   └── analytic_ik_service_node.yaml
│   ├── MZ2603_V1.0/
│   │   └── analytic_ik_service_node.yaml
│   └── MZ2603_V1.1/
│       └── analytic_ik_service_node.yaml
├── include/
│   ├── analytic_ik_config.h
│   ├── arm67_joint_limit.hpp
│   ├── cpu_affinity.h
│   ├── general_config.h
│   ├── head_control.h
│   ├── global_params.h
│   ├── kinematic.h
│   ├── kinematic_utils.h
│   ├── loop_timing.h
│   ├── target_pose_stream_history.h
│   ├── morphilog_init_utils.h
│   ├── rosbag_initial_state.h
│   ├── ros_wrapper.h
│   ├── rotation_euler.h
│   ├── self_collision_check.h
│   ├── tf_search_utils.h
│   ├── transform.h
│   ├── transform_utils.h
│   └── utils.h
├── src/
│   ├── preprocess/
│   │   ├── preprocess.h
│   │   └── preprocess.cpp
│   ├── kinematic.cpp
│   ├── main.cpp
│   ├── ros_wrapper.cpp
│   ├── self_collision_check.cpp
│   ├── chassis_collision_test.cpp
│   ├── gripper_collision_test.cpp
│   ├── tf_search_utils.cpp
│   ├── transform_utils.cpp
│   ├── approximate_branch_selection_test.cpp
│   ├── arm_command_continuity_test.cpp
│   ├── arm_distance_preference_test.cpp
│   ├── cpu_affinity_test.cpp
│   ├── head_control_test.cpp
│   ├── passive_arm_continuity_test.cpp
│   └── *_test.cpp
├── test/
│   ├── preprocess_test.cpp
│   ├── head_follow_hand_test.py

│   ├── analytic_node_event_test.cpp
│   ├── analytic_passive_node_test.cpp
│   ├── analytic_reset_action_test.cpp
│   ├── main_runtime_contract_test.cpp
│   ├── *_contract_test.cpp
│   ├── whole_body_*_test.cpp
│   ├── coverage_owned.py
│   ├── coverage_scope.json
│   ├── coverage_unique_lines.py
│   ├── target_pose_resync_test.py
│   ├── passive_waist_test.py
│   ├── reset_to_home_test.py
│   ├── waist1_control_test.py
│   └── fixtures/
│       ├── mz2501_v1_2_urdf_chain.yaml
│       └── mz2603_v1_0_urdf_chain.yaml
└── tasks/
    ├── archive/
    │   └── main-20261105.md  # main 已完成集成记录，保留原文
    └── todo.md
```

MZ2603 shoulder adaptation uses optional `shoulder_offset` (`joint2_offset`,
`left_joint2_offset`, `right_joint2_offset`, radians). Both shoulder transforms are
`raw_waist_T_shoulder * Ry(joint2_offset)`.
Physical J2 commands are converted to canonical J2 internally by subtracting the side offset;
canonical limits are physical YAML limits shifted by subtracting the same offset, and results
are converted back to physical angles by adding the offset. Missing offsets retain zero-offset
MZ2501 behaviour.

`joint_zero_offset` 是可选的逐关节物理零位标定（弧度）：解析前从反馈和物理限位中扣除，
解算后加回指令；缺省为全零，长度不等于 `num_joints` 或含非有限值必须拒绝启动。
MZ2501 V1.2 使用 `robot_urdf` main `bb9b07d` 的对称双臂安装几何，左臂
`joint_zero_offset` 显式全零，`target_pose_link8_T_ee` 不再吸收旧 `0.032419` rad
安装角，左侧 Y 平移为零；不得恢复旧单侧补偿。更换 URDF 几何时必须成套核对零偏、
末端变换和独立原始关节夹具，不能只改一个数值；保留通用逐关节零偏支持。
V1.2 retarget 期望输入与夹具反算使用所选配置的显式末端矩阵，不沿用历史 mapping
中的默认矩阵。集成测试需提供新鲜私有里程计，仍不提供 body_state；三项 V1.2
集成检查必须按真实成功退出判定，不恢复旧 WILL_FAIL 掩盖回归。

MZ2603 的 J1/J2 轴不共点：`shoulder_inter_axis_translation` 按米配置，并按
`R1(q1) * T(t12) * R2(q2)` 在 J1 旋转后、J2 旋转前应用。MZ2603 的
`waist_shoulder.*.p` 已展开同一 15 mm 偏置，禁止重复计入。MZ2501 未配置该字段时按零平移
处理，现有行为不变。`length_upper` 仍约束移除轴间平移后的二连杆有效目标，并继续由
`l1`/`l2` 的有效臂长语义决定。

MZ2603 rotation 腰部还包含 `base_link_X_waist`（base 系固定 X 偏置）和
`pitch_roll_axis_distance`（pitch 后、roll 前的局部 Z 平移），缺省均为零。
`base_link_Z_waist` 始终是零腰位总高度，正解为
`T(x0,0,z0-d)*Rz(yaw)*Ry(pitch)*T(0,0,d)*Rx(roll)`；禁止把 `d` 重复计入高度，
或把它放到 roll 后。lift 不使用这两个字段，旧 rotation 缺省保持原计算路径。
`MZ2603_V1.1` 是 EVT2 的 IK 名称，对应 `robot_urdf/main` 的
`bb9b07dec2933454cb7fc80ff0a7f97d2c9bdbc8` 中 `MZ2603_V1.0.2`。
仅相对 IK V1.0 将左右肩 p.z 增加 0.03 m 至 0.391008887，并设置
`base_link_Z_waist=0.1410506350947`（0.06345+0.0726006350947+0.005 m）。
URDF waist03 的局部 +Y 对应解析腰坐标 +Z；5 mm 轴距已包含在总高内，不重复补偿。
臂长、安装角、轴间距、link9 标定、限位、方向和控制模式沿用 V1.0；
新增并联腰部随动关节仅供显示，不扩展 IK 控制轴，不连带改旧型号或 URDF 名称。
验证需对照该版本原始 URDF 全链并区分既存左 TCP 约 0.3849 mm 偏差，
不能以只修改两版 URDF 的对比替代生产配置 FK 验证，也不能放宽测试阈值掩盖偏差。

本次 UT SMR 撤回生产校准变更，左侧 `target_pose_link8_T_ee` X 已恢复 merge-base 的 `+0.0002` m，右侧仍为 `-0.0002` m；这不表示旧几何正确，也不再声称回退配置通过当前真实 URDF 验证。独立 URDF 测试及断言保持不变，可能暴露该真实缺陷；`-0.0001849` m 校准修正须移至独立业务 MR 验证。
左右 `l2=0.26404` 来自实际 URDF；link8→解析腕点的 URDF 期望 X 平移左 `-0.0001849`、右
`-0.0002`，link8 的 Z 为 `-0.064`。当前 MZ2603 使用 link9 控制点，沿 link8 局部 Z
外延 0.15 m，因此生产 `target_pose_link8_T_ee` 的 Z 为 `-0.214`（键名是历史命名）。
不要将此末端局部偏置挪到 body/肩坐标系，也不要为通过测试改回 link8 的配置值。
完整 URDF 回归测试的末端必须按机型显式选择：MZ2603 为 link9，MZ2501 V1.2 为 link8。
MZ2603 夹具包含 21 个原始关节（原 19 个加左右 link8→link9 固定关节），
带来源 SHA256；改变该夹具前先
左右 `l2=0.26404` 来自实际 URDF；当前物流目标为 link9，历史字段
`target_pose_link8_T_ee` 存 link9→解析腕点，URDF 期望 X 左 `-0.0001849`、右 `-0.0002`（回退生产左 X 为 `+0.0002`），
Z 均为 `-0.214`。link8→link9 为局部 Z +0.15 m，故 link8 单独才用 `-0.064`；
不得把正确的 link9 配置改回 link8，也不要把局部偏置挪到 body/肩坐标系。
完整物流 URDF 回归使用 21 个同源原始关节的快照（含 link9 和来源 SHA256）；改变夹具前先
对照 robot_urdf 原文件。MZ2603 几何一致性的位置容差保留用户确认的 0.4 mm，
姿态容差保持 1e-4 rad；不得在分支合并时恢复为 20 µm。该容差不代表真机精度，
也不替代节点 held 跟踪测试的独立判据。MZ2501 V1.2 的位置容差仍为 0.1 mm。
MZ2501 V1.2 独立夹具来源是 `robot_urdf/urdf/MZ2501_V1.2/robot_description.urdf`，
来源提交 `bb9b07dec2933454cb7fc80ff0a7f97d2c9bdbc8`，源文件 SHA256 为
`7ccd640bbcbe1fc0a41bb8ac8afc8c2a5dd604a7e778132fc280456a00a67c32`；23 个腰臂关节
逐字段对照原始 URDF，不能从解析模型反推。V1.2 回归保留 1024 个固定种子的纯 FK
姿态及录包姿态的重复使能验证；不得用任意 FK 姿态强求碰撞/球壳可达。其几何参数只属于
V1.2，禁止未经各自 URDF 核对直接复制到 V1.0/V1.1；改动腰高、`l2`、零位或末端变换时必须跑
`analytic_ik_service_mz2501_v1_2_urdf_consistency`。

## Feature 分支的补充约束

- 操作员被动控制腰模式下，参与采样的腰轴来自解算，固定轴来自 reset hold；
  MZ2501 `waist1_mode: active` 是独立上游高度命令，仍须保留高度有效性掩码。
  `publish_target_joint_cmd` 的逐轴 `force_waist_valid` 必须区分这三类来源，
  无法建立 held 锚点时的安全冻结优先；手臂与夹爪的掩码规则保持不变。

- C++ 边界回归包括 `geometry_boundary_test` 与 `reset_feedback_contract_test`；后者直接验证生产入口的 reset 辅助逻辑，不替代独立 URDF 真值一致性检查。
- 更新物流 URDF 夹具时核对当前 `robot_description.urdf` 的源摘要及每个 origin/axis；reset 入口测试链接实际遥操与全身运行时依赖。
## 解析输入执行器约束

- 普通/auto 输入订阅 group 先显式绑定独立 InputExecutor，再把节点加入主 executor；
  默认 group 和 reset action 留在主线程，不允许后台 spin 整个节点。PICO retarget
  与独立 wrapper 使用保留原执行方式。接收线程只写缓存，不调用求解或发布。
- pose 条件变量与 pending 共用 `target_pose_mutex_`，成功缓存目标后解锁再通知；
  等待不消费快照，不新增队列或事件副本。反馈/夹爪不唤醒；reset 与 reset 后 seed
  恢复仍保留固定周期和接收门控，不能被新 pose 提前驱动或绕过。
- reset 接受时关闭并清理 pose，退出当轮和 seed 恢复等待保持关闭；恢复正常循环时
  原子清理并开放。该门控针对回调接收时刻，不承诺过滤尚在网络/DDS 中的旧数据。
  反馈和夹爪持续接收；不得用 pose discard 清掉夹爪 pending。
- 夹爪按同来源最新值合并，并遵守 40 ms pose 接收窗口。取出快照后到达的新事件
  必须留给下一轮；每轮最多一次发布。model/auto 在正常路径及 seed 恢复分支均隔离，
  model 目标不得改写普通 reset 使用的夹爪缓存。
- InputExecutor 生命周期必须 cancel/join，在关闭日志前停止接收线程，异常退出同样
  保证回收。MZ2603 Express 普通接收线程继承已校验的 CPU 0–3，其他入口排除逻辑
  CPU 4–7 并验证，失败告警。独立 Solver 线程也须在关闭日志前回收。

- reset 重新开放时记录 steady 时刻，拒绝入口时刻早于此时刻的在途 pose 回调，
  防止等待缓存锁的旧回调穿过关闭/开放边界。不得把回调入口时间当 DDS 源时间。
- 每轮 IK 的腰臂反馈和 held-arm 新鲜度判断共用一个快照；普通 IK 允许读取上次
  完整反馈，但必须保留原接收时间和最新消息无效标记。先取快照再取 now，避免
  独立接收更新造成“未来时间”的伪失效。

首次有效手臂目标到来时，必须从接收年龄不超过 200 ms 的完整有限 `/body_state`
快照反推双臂 theta seed，且要求该快照的 latest_message_valid 为真；不能用坏帧前的
完整反馈完成首次初始化。复用 `recoverThetaSeedFromJoint` 的伸直微弯恢复及推荐区间
投影；双臂成功后一起提交。同一份真实反馈用于首次连续性参考，微弯副本不发布、
不写入参考。初始化失败丢弃当轮目标并等待下一条新目标，夹爪仍可独立发布；无手臂
目标不消耗初始化状态，成功后不逐帧重建。复位流程不提前消耗首次遥操初始化状态。

连续性参考小幅越限时，仅在求解器局部副本将越限关节收至最近边界内侧
（裕度 min(1e-5 rad, 区间宽度/2)），合法关节不动；耦合 J7 用修正后的 J6 重算边界。
修正量及最终候选都必须满足相对原始真实参考的 arm_continuity_max_joint_step，
投影同时取真实/修正参考步长交集。超过单帧预算仍失败，不引入多帧越限恢复。
保留候选限位、球壳及碰撞检查，不修改反馈、发布历史或限位 YAML；修正后的回退
若发生实际移动应标 TargetLimited，不能标 Held 或 Exact。

- 物流原始 URDF 左夹爪局部偏置为 33.6151 mm，左侧 link9→解析腕点 X 为 -0.1849 mm；右侧保留 -0.2 mm。FK/URDF 比较要求夹具姿态不被裁剪；旧 bag 恢复夹具显式使用 692117e 前的限位，生产限位不变。

- whole_body_helpers_test 链接生产 whole_body_mode，验证逐字段参考接收、frame/jump/NaN/重复输入、体素负坐标/溢出与地图初始化失败路径；不执行 Python。

- whole_body_point_cloud_test 链接生产 PointCloudToWorldMatrix，核对 FLOAT32/FLOAT64、大小端、非有限点过滤、缺字段/越界缓冲与真实静态 TF 坐标变换。

- retarget_chassis_contract_test 链接生产 pico_retarget/LazyBaseFilter，核对首帧无冲刺、异常输入不改状态、SE(2) 坐标映射、dt 限幅、速度上限与 reset 重锁存；生产稳定性和速度约束不能为通过测试放宽。

- tf_searcher_contract_test 链接实际 ik_solver_core，通过 ROS TF 广播和单线程 executor 验证静态/逆变换、显式时间插值、最新帧和缺失/未来帧失败；消息交付仅有有界超时，不依赖固定 sleep。

- whole_body_config_contract_test 核对逐节点 WBC 开关和真实 CreateWholeBodyNode 启动拒绝；断言具体配置错误发生在模型文件加载前，不把任意异常计为测试成功。

- matrix_conversion_contract_test 验证生产 transform.h 的相对坐标变换，以及 Eigen 自身的列优先内存布局、空矩阵形状和结构零；不验证 CasADi 转换。utils.h 未被生产源文件引用或安装，覆盖率范围中显式归类为未引用头文件；若生产代码开始引用它，范围审计必须失败。

- WBC 配置拒绝回归同时检查 input_source 的 joint_jacobian_scale、feedforward 和 task_weights 的具体错误；测试夹具不能把模型文件缺失误计为字段拒绝通过。

- rotation_euler_contract_test 核对四元数/矩阵构造一致性、xyz 的独立 Eigen 重构及奇异姿态、单位和非法序列拒绝；不能据此宣称其他序列的轴约定均已验证。

- whole_body_runtime_contract_test 使用本仓生产 YAML 与相邻 robot_urdf 原始模型，执行实际 CreateWholeBodyNode、反馈和轨迹；只替换部署文件/话题，保留限位、碰撞、迭代及平滑参数。核对 NaN hub、腰部速度单位、夹爪部分更新、完整迭代轨迹时间及未请求手臂的 NaN 目标。

- main_runtime_contract_test 使用实际生产可执行程序与物流生产 YAML，在独立话题/配置夹具验证夹爪、双臂受限推进的实际误差改善与非成功状态和 reset 拒绝、超时、取消、到位；独立反馈不回显发布命令，生产时长/限位不修改，子进程有界停止并回收。
