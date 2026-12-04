# Postprocess 实现方案

范围：独立目录中的输出业务层。按用户确认，求解线程完成 Postprocess 生成冻结 OutputPlan，独立发送线程执行 ROS 发布并回传本地结果。

## 责任与边界

Postprocess 将 SolverResult 转成既有各协议输出，集中处理逐轴有效性、发布空间转换、头控、轨迹窗口与消息时间。它不搜索 IK、不改变腰部采样、不根据最新反馈悄悄填补缺失目标。

建议包含 AnalyticCommandPostprocessor、SkeletonPostprocessor、WbcTrajectoryPostprocessor 三个实现，以及共享的输出时间编码与字段检查。不同 wire layout 通过后端输出类型选择，不能使用一个固定数组长度统一所有接口。

处理步骤：读取本轮 SolverResult → 计算该协议输出字段 → 应用已有输出转换与掩码 → 基于最终值计算头控/轨迹 → 冻结 OutputPlan → 交发送线程。任何会改变求解几何的约束必须已在 Solver 处理，不能末尾“修好”越限手臂并保留 exact 标记。

## 解析链输出

| 项目 | 实现约束 |
|---|---|
| 腰部空间 | 区分物理反馈、运动学槽位、发布前输入和最终命令；沿用 direction/output_sign 的现有边界且各作用一次 |
| 主动/hold/被动 | 保留 clampJoints / clampPublishInput 的区别；被动候选几何不能被末尾修改 |
| 有效掩码 | 每腰轴独立；Waist1 hold 不能放开 Waist2/3；没有目标不从 body_state 填有限输出 |
| held arm | 仅 Solver 明确产生有效补偿结果时放行；不直接发布反馈关节 |
| 单侧失败 | 只该侧七轴 NaN，另一成功侧与有效夹爪继续输出 |
| Held/TargetLimited | 可发布经检查有限值，但 `/ik_result` 对该侧为 0 |
| 布局 | 酒店 21 槽；物流两头控均关 19 槽，任一开启才附加 pitch/yaw 两头 |
| model 路由 | 只到 model 对应命令/result，不镜像到 auto；夹爪来源保持一致 |

普通 pose 的两个 IK Header 和单点绝对 time_from_start 来自同一已消费 source_stamp，包括零、重复、倒序、未来值；不复制 pose.frame_id。reset、初始化、独立夹爪及 pose 失败后的夹爪单发使用当次事件时间，不冒用 pose stamp。

MODEL TargetCmd 输出使用选中锚点的绝对执行时间 t，不能用 bundle header、observation_stamp 或发送时刻替换；输入 n1/n2 窗口不产生额外执行点。TELEOP 取最新有效包末帧计算，不按源 stamp 判过期；其 Header/time_from_start 编码是独立待定协议项，见 decisions 的 D13。MODEL 仅保留时间编码，不做求解后或发送前截止检查；TELEOP 输入选择与 legacy 源 stamp 透传分别处理。

同轮最多一次关节命令发布计划。夹爪单发绕过 Solver，非夹爪字段 NaN；发送已冻结计划时新到夹爪保留到下轮，不能在发送线程临时拼入。单个时间组只有夹爪时不创建空 IK 请求。

## 头部控制

复用 `head_control.h` 的语义并独立封装。目标来自原始有效手 EE，跟踪手切换与区域确认分开；model/auto 状态隔离。head 的腰补偿读取同一 OutputPlan 中完成限位、掩码、direction/output_sign 后的最终腰值，不再乘符号。

“零位－腰补偿＋看手偏移”只加一次零位；看手开启时最终 yaw 限速。无有效手保持最后实际发布的头部值并暂停补偿；无历史从配置零位起步。夹爪单发头部 NaN且不推进历史。reset 保留原补偿并在真实 reset 发布时更新起点、清区域。

异步发送要求区分计算提案和已发布历史：头部实际角度/速度额度只能在匹配 receipt 后提交，未成功发布的结果不能推进；输入确认状态按原收到事件的时间语义处理。发送线程不持有 HeadController，也不自己再次计算。

## Skeleton 输出

保留 makeRetargetMessage 的 36 字段结构：底盘/腰/臂 20 槽、夹爪 2 槽、同帧 world arm08 目标 14 字段。保留原 header/frame、禁用字段 NaN 与诊断模式；夹爪单发仅两夹爪有限，不发歧义的全 NaN 松手帧。

底盘速度支链保留原新鲜度、lazy filter、限速和停止边沿。由 runtime 的该支链 tick 驱动输出提案，已发布 retarget 帧才能更新其目标寿命；不能从未发送的 SolverResult 延长持续速度。

## WBC 输出

从 WholeBodyIKDeployNode 提取既有轨迹打包、尾窗选择、加速度平滑、hold 输出及诊断输出。不把数值积分搬到此层；沿用积分后的状态，避免发布值与 solver 内下一步状态不同。

`/mpc_trajectory` 按现有身份布局输出（当前链含底盘三速度、17 腰臂轴和夹爪）；保留不存在/未请求字段的 NaN。`activeJoints[].urdfName`、bodyStateName 和发布身份不混用，不能按 URDF 顺序重新排列。

MPC 点 time_from_start 是绝对源时间、首点等于 header，使用整数纳秒；`/full_wbc_mpc_trajectory` 诊断保持相对迭代时间。chassis_vel_start_iter 只改变底盘速度取样，不移动手臂/腰/底盘位置和时间。保留原 publish_last_m_points、平滑 dt、实际迭代长度检查及界外恢复语义。

TargetCmd 每个选中锚点只输出一个执行点，MODEL 时间为锚点原始绝对执行时刻；TELEOP 的时间编码独立待明确。后端仍可多次迭代，由 Postprocess 编码一个成功的选定结果，不把输入前后窗口或内部积分时间展开成多个执行点；完整迭代保留为非执行诊断。旧非 TargetCmd WBC 多点输出行为不变，新增来源不能照搬旧多点输出分支。具体分层见 [路由与时间映射](../routing_configuration.md)。

位置/速度/effort 分开携带，不能把笛卡尔 wrench 直接写为关节 torque。当前后端不支持力矩目标时在能力校验阶段明确拒绝，不装作已经执行。

## 发送线程与发布事务

发送线程处理冻结消息及既有停止控制事件。每执行域最多一个未确认计划，队列有界，按交付顺序发送；不依据当前 epoch/generation 取消已交付结果，不比较 MODEL 锚点 t 与发送时 now。帧标识只用于关联发布结果、避免重复登记，输出路由使用本轮冻结值。

同一计划的必要出口完成本地 publish 后，receipt 返回最终命令/掩码与身份；求解线程在开始下一帧前提交连续性、腰部、seed 和头控实际输出历史。ROS publish 返回不是外部 ACK；不向 e2e_node 引入申请权限或确认服务。

若发送部分失败，完整成功不得成立；具体恢复见 common_runtime 的故障策略。诊断消息失败不能默认为手臂未发布而盲目重试。必须记录每个实际调用的结果，无法证明下游收到的范围时进入重同步，不根据失败日志猜测。

## IK 内部计划覆盖与清空

2026-11-21 用户简化：轨迹覆盖与 FSM 清空只作用于 Preprocess 尚未交付的目标。已交付 Solver 的输入完成求解后，继续 Postprocess 和发送；不再检查当前计划身份、generation/epoch 或目标执行时间，不取消已求解但未发送的输出。

已经完成 IK 输出的消息登记发布事实，不能用清空输入缓存回滚历史。本轮不设计下游撤回、覆盖或 ACK 接口，不引入轨迹替换发送屏障。FSM 后端 reset 在当前帧处理及发布登记结束后串行执行，再处理新会话输入。物理 reset、既有反馈新鲜度与持续速度停止契约仍分别保留。

`EEF_ChassisVel` 的速度停止和 `WBC_Chassis` 的底盘控制不能串用未经确认的 topic；0 速度仅作用于本来源拥有的通道，旧来源取消不能覆盖新来源的命令。

## 验收

对相同 SolverResult 和输入快照比较新旧 wire 输出：名称、顺序、有限/NaN 掩码、Header、绝对/相对时间、头控、result、路由及夹爪单发。异步回归覆盖发送失败、重复 receipt、已交付帧在新包/FSM 变化后继续发送、MODEL 在发送时目标时间已过仍保留 t 输出；未成功发布不提交命令历史。TargetCmd 同组多项及 n1/n2 上下文只生成锚点的一个执行点，完整迭代仅进入诊断出口；TELEOP 时间编码待 D13 明确后补齐。验收到 IK 发布边界，不包含下游执行或取消能力证明。
