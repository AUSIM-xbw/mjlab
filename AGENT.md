# MZ2603 IK+MPC 蒸馏

在 mjlab 的 MZ2603 V1.1 上复现真机 IK+MPC 遥操的闭环跟踪能力。
底层控制、物理仿真、真实数据采集和质检已经验收。当前进入统一Policy蒸馏，
输出16轴关节加速度，复用已验收的动作执行接口。
[策略主干方案与本地接续任务](docs/mz2603_policy_plan.md)。
[当前架构和使用说明](docs/mz2603_distillation.md) ·
[验收报告](reports/mz2603_pipeline_alignment/REPORT.md) ·
[历史设计](IK+MPC蒸馏方案.md)

## 控制契约

- 16 轴按关节名对齐，顺序为腰部 Yaw/Pitch、左臂 1–7、右臂 1–7。
  Waist3 Roll 固定为 0。仿真完整模型仍包含头部和内部腰部电机。
- 50 Hz Target Pose 保留源时间戳和可用时间，包含双手和可选腰部目标。
  Express IK 原样透传源时间戳。头部 FK 属于反馈记录。
- MPC 每 5 ms 决策一次，80 ms 播放延迟，正常预测时域 60 ms。决策
  t 的参考窗口为 t−80 ms 至 t−20 ms。沿用原 SharedTrajectory 的
  Hermite 插值、冻结边界和控制回退。
- Teacher 给出候选加速度。独立 Native Executor 使用原积分、各轴限幅
  和 TargetFeedforward 输出 q/v/effort，将实际终点 q/v、applied_a、
  终点时间和序号提交给 Teacher。mjlab 用该指令推进 5 个 1 ms 物理步。

## 数据与验收

- 用真实 Target Pose 和对应初态回放。记录当拍可用的原始目标、IK 结果、
  MPC 实际参考网格、候选和执行加速度、积分状态、body_cmd 及 body_state。
  按采集时的原始时间轴存储和质检。拟合时延只用于评估。
- 采集和质检分别运行。质检分类为 `valid`、`valid_difficult` 和
  `invalid`。连续 Episode 内的文件分片共享同一份控制器历史。
- 查验 Native 的直通和分离路径，再对照同版本 ROS 节点，分别记录结果。
  更换控制器版本时同时核对时间、IK 门控、前馈配置和生效关节范围。
- 复用团队维护的资产、执行器和并联腰部配置。评估闭环误差时分开报告
  指令到反馈、末端跟踪、限幅、制动、碰撞和时延。
  [仿真配置](docs/mz2603.md) · [碰撞定义](docs/mz2603_collision.md)
