# 当前生产 YAML：链路选择与配置索引

2026-11-26 已实现。每个机型仍只有一个主配置文件 `config/<机型>/analytic_ik_service_node.yaml`，两个可执行入口可通过相同 `--cfg-dir` 读取同一份文件。Skeleton 的映射和参考姿态仍是已有外部数据文件，WBC 仍读取外部 URDF。

解析链路还需在同一 YAML 中声明算法实现：

```yaml
analytic_ik:
  implementation: hotel  # MZ2501；MZ2603 使用 express
```

`hotel` 与 `express` 共用现有 Preprocess / Postprocess；启动时构造对应的 Solver。
物流数值参数保留 `wbs_solver` 结构，缺少显式 express 选择器时拒绝加载此结构。
酒店原参数结构不变。详见 [两套算法隔离与验证](solver/hotel_express_isolation.md)。

## 1. 先选运行的链路

```yaml
pipelines:
  general:                      # analytic_ik_service_node
    solvers: [analytic_ik]
  auto:                         # auto_analytic_ik_service_node
    solvers: [analytic_ik]
```

这是五份机型配置的默认值。修改后重启对应入口才生效，不支持运行时热切换。

| 单个入口的 solvers | 运行行为 |
|---|---|
| `[analytic_ik]` | 仅解析链路 |
| `[skeleton_wbc]` | 仅 Skeleton 链路 |
| `[jacobian_wbc]` | 仅 Jacobian WBC，不构造解析/Skeleton Solver 或 MQ02_Ros |
| `[analytic_ik, jacobian_wbc]` | 解析与 WBC 显式并行 |
| `[skeleton_wbc, jacobian_wbc]` | Skeleton 与 WBC 显式并行 |
| `[]` | 该入口直接正常退出，不创建 ROS 传输节点和 Solver |

列表只表示启用集合，不是执行顺序。解析和 Skeleton 共用一条主循环，不能同时列出。Jacobian 有独立 executor；单独运行时由当前线程 spin。

由于 Skeleton 和 WBC 分别只有一份共享输入/输出配置，两个入口不能同时声明同一个 Skeleton 或 WBC 后端，启动时拒绝这种配置。两个入口可以分别声明解析链路，它们读取各自的 general 段。该校验针对同一份配置，不能防止用户重复启动同一入口或使用不同文件产生话题冲突。

新格式要求 `general`、`auto` 两个入口和各自的 `solvers` 显式存在。未知入口、未知字段、未知/RL Solver、重复 Solver、解析和 Skeleton 同时启用均报错。未启用后端不要求补齐其配置；启用后仍执行原有后端参数与模型校验。

## 2. 各后端到哪里配置

| 职责 | YAML 段 | 使用者 |
|---|---|---|
| 输入 FIFO 容量 | `preprocess.target_capacity/feedback_capacity` | 各执行域 Preprocess |
| 启动选择 | `pipelines.general/auto.solvers` | Runtime |
| 普通入口输入/输出、初始化/reset、腰部模式 | `general_config` | 普通解析；Skeleton 复用该入口的基础配置 |
| auto 入口输入/输出、初始化/reset、腰部模式 | `auto_general_config` | auto 解析；Skeleton 复用该入口的基础配置 |
| 解析候选、连续性、腰部采样参数 | `solver_params.solver_params` | Analytic / Skeleton |
| 解析模型、标定、限位、碰撞 | `waist_shoulder`、`left_arm`、`right_arm`、`self_collision_check` 等 | 共享运动学后端 |
| 头控参数 | `head_control`、`head_follow_hand` | 解析输出处理；开关在对应 general 段 |
| 骨架输入/输出、映射、theta/chassis-waist 模式、周期、底盘支链 | `retarget` | Skeleton |
| URDF、坐标系、输入、WBC 参数、输出/平滑 | `whole_body.deploy_config` | Jacobian WBC |
| WBC 节点名称 | `whole_body.node_name` | WBC ROS 节点 |
| WBC 模型结构、限位、碰撞球、参考 | 顶层 `activeJoints`、`command_limits`、`jointLimits`、`links`、`reference_state`、`selfCollision` | RobotModel |

模型参数继续使用既有字段格式。尤其 WBC 模型直接从文件根读取，不能仅通过移动 YAML 缩进迁入 `whole_body`。这次整理只改变选择入口及配置说明，模型和求解数值参数保持不变；三份已有 WBC 配置补齐 `whole_body.node_name: whole_body_ik_deploy_node`，避免普通入口并行 WBC 时节点重名。

Skeleton 当前加载器仅接受 MZ2501 V1.0/V1.2 的 lift 配置；其他机型不能仅修改选择列表就获得支持。当前 MZ2603 配置没有 WBC 模型/部署段，选择 WBC 前需要提供与机型匹配的完整配置，不能复制酒店模型充当物流模型。

## 3. 常用组合

以下替换现有文件顶部的整个 `pipelines` 段，其他配置保留，不要追加第二个同名段。

普通解析 + auto 单独 WBC：

```yaml
pipelines:
  general:
    solvers: [analytic_ik]
  auto:
    solvers: [jacobian_wbc]
```

只运行 Skeleton（启动普通入口）：

```yaml
pipelines:
  general:
    solvers: [skeleton_wbc]
  auto:
    solvers: []
```

auto 内同时运行解析与 WBC：

```yaml
pipelines:
  general:
    solvers: [analytic_ik]
  auto:
    solvers: [analytic_ik, jacobian_wbc]
```

WBC 的输入由 `whole_body.deploy_config.input_source` 决定，输出由 `topic_names` 决定，不受解析的 `enable_model_input` 控制。两条链路并行时各自发布；若解析也打开 model 输入，可以同时消费同一目标源，但不会因此合并输出。

启动示例（zsh；先加载实际构建安装环境）：

```zsh
cfg_dir=/home/robot/.codex/worktrees/49f0/mq02_kinematics/config/MZ2501_V1.2
ros2 run analytic_ik_service analytic_ik_service_node --cfg-dir "$cfg_dir"
# auto 是另一个进程；按需要另行启动：
ros2 run auto_analytic_ik_service auto_analytic_ik_service_node --cfg-dir "$cfg_dir"
```

`--cfg-dir` 接收目录，程序在目录下读取固定名称的主 YAML。

## 4. 周期、输入与输出语义

- Analytic：`general_config.main_loop_rate_hz` / `auto_general_config.main_loop_rate_hz` 是兜底检查频率。新 pose 可提前唤醒，没有新目标不重复求解。
- Skeleton：`retarget.rate_hz` 是轮询频率，只消费新的有效骨架帧。`check_timestamp` / `input_timeout_sec` 仅在交付前校验，求解后不再检查目标时效。
- Jacobian：`whole_body.deploy_config.ik_options.time_step` 是定时周期及 lazy-base 步长；`publish_period_s` 是积分/输出点间隔，0 时沿用 `time_step`。保留原有输入断流停止与恢复 reset。
- 所有后端仍通过 `init/step/reset` 调用。Postprocess 与必要出口实际发布后才提交历史；不增加求解后轨迹身份、目标过期门控。
- 物理 reset、底盘独立控制、已有输出掩码和算法约束不变。没有引入 TargetCmd/FSM 部署路由、独立发送线程或 RL 实现。

### 输入 FIFO 容量

同一个主配置文件增加可选段，不为各 Solver 新建 YAML：

```yaml
preprocess:
  target_capacity: 64      # 每个目标来源保留的到达帧数
  feedback_capacity: 64    # 每个反馈/辅助输入通道保留的记录数
```

缺段时两项均为 64；零、负数、非整数、未知/重复字段拒绝。ESDF 通道固定 1 项，不受此值放大。容量必须容纳 Solver 声明的目标 n1+1+n2 与反馈窗口，否则启动失败。窗口需求来自 Solver.init，不能通过 YAML 容量配置改变算法需求。容量不足时不保留 FIFO 外的最新有效副本；坏反馈挤出完整反馈后，相关路径按缺失反馈处理。物理 reset 和反馈年龄要求不变。

## 5. 旧配置迁移

没有 `pipelines` 的外部旧配置继续兼容：`retarget.enabled` / `--retarget` 选择 Skeleton，当前 general 段的 `run_whole_body: true` 仍表示额外并行 WBC。

一旦声明 `pipelines`，必须删除两个 general 段内的 `run_whole_body` 和 `retarget.enabled`，即使值为 false 也拒绝混用。五份仓库主 YAML 已完成迁移。

`--retarget` 保留为显式调试覆盖：只将当前入口的解析主链换成 Skeleton，并保留所选的并行 WBC；WBC-only 或空列表时拒绝该参数，也不能覆盖两个入口的共享后端唯一归属检查。生产选择应写入 YAML。

## 6. 验证

`pipeline_config_test` 覆盖独占/并行/禁用、入口隔离、旧配置兼容、CLI 覆盖、非法与冲突选择、五个机型默认值。实际构建及生产入口验证结果记录于 `solver/implementation.md`；不将配置验证称为实机验证。
