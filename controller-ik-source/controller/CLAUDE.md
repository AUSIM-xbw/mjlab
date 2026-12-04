# MPC Controller 开发指南

先读这里，再改工程文件。

## 架构概览

本工程是基于 `mpc_base` 的整机 MPC 控制器。求解器（QP/OSQP）已拆解到独立的 `mpc_base` 包中，本工程通过 `mpc_base::mpc_base` 链接并调用其求解接口。控制逻辑按「链路」组织：

- **DDR 链路**（`DdrChain`）：纯底盘（差速/舵轮）轨迹跟踪
- **整身链路**（`WbChain`，Whole-Body）：底盘 + 手臂 + 腰部联合求解
- **视觉伺服链路**（`VIservo_chain`，VISERVO）：接收上游已求解的关节角轨迹（`ik_joint_trajectory_cmd`）+ 底盘 v/w（通过可配置话题订阅，默认 `cmd_vel_controller`），上肢走发布线程 PD、底盘走 v/w 直接逆解。**不做运动学求解**，只负责转发 + PD 校正
- 三套链路由 `MpcController`（节点 `mpc_node`）统一调度，按状态机切换

## 文件地图

```
controller/   (ROS2 包名: mpc_controller)
├── CLAUDE.md
├── AGENTS.md -> CLAUDE.md      # 项目规则单一入口的兼容链接
├── CMakeLists.txt
├── package.xml
├── README.md
├── DEPLOY_RK3588.md
├── config/
│   ├── MZ2501_V0.5/
│   │   └── controller.yaml      # MZ2501_V0.5 运行配置
│   ├── MZ2501_V1.0/
│   │   └── controller.yaml      # MZ2501_V1.0 运行配置
│   └── morphilog_config.yaml    # 日志库配置
├── launch/
│   └── mpc_real.launch.py
├── include/
│   ├── force_control/brake_diagnostics.hpp # 单轴刹车快照、独立计数与日志格式
│   ├── mpc.h                    # MpcController 节点声明
│   ├── mpc_common.h             # 共享类型/枚举/常量
│   ├── ddr_chain.h             # DdrChain 声明
│   ├── wb_chain.h              # WbChain 声明
│   ├── wb_trajectory_validator.h # WB 输入轨迹与 IK override 校验/归一化
│   ├── wb_trajectory_manager.h # WB pending/running/holding 生命周期
│   ├── wb_mpc_solver.h         # WB 解算线程 OSQP/MPC 所有权与约束构造
│   ├── wb_command_publisher.h  # WB 发布线程命令构造与发布历史
│   ├── controller_command_pipeline.h # 控制器发布后处理的纯转换步骤
│   ├── controller_inbox.h           # 跨线程输入、命令历史和快照 API
│   ├── controller_coordinator.h     # solve tick 消费、激活、清理与 tick 编排
│   ├── work_chain_state_machine.h   # 链路状态与上肢 hold 的集中准入/转换 API
│   ├── viservo_chain.h         # VIservo_chain 声明
│   ├── osqp_solver.h           # OSQP 封装 (本地副本)
│   └── traj_anal.h             # 轨迹解析 (gcopter/minco)
├── src/
│   ├── main.cpp                # 节点入口
│   ├── mpc.cpp                 # MpcController 主实现 (构造、调度与发布流程)
│   ├── mpc_command_post_processing.cpp # 发布线程后处理、夹爪补全与底盘 deadzone
│   ├── mpc_ros_io.cpp          # ROS 订阅/发布器装配与回调适配
│   ├── mpc_common.cpp          # 共享常量定义 (关节名数组等)
│   ├── ddr_chain.cpp           # DDR 链路实现
│   ├── wb_chain.cpp            # 整身链路实现
│   ├── wb_trajectory_validator.cpp # WB 轨迹校验与规范化
│   ├── wb_trajectory_manager.cpp # WB 轨迹生命周期与 IK override
│   ├── wb_mpc_solver.cpp       # WB 求解器缓存、上下界与 Δu 约束
│   ├── wb_command_publisher.cpp# WB 发布线程命令构造与 4WIS 逆解
│   ├── controller_command_pipeline.cpp # 上肢死区、夹爪映射/修正和未知关节过滤
│   ├── controller_inbox.cpp          # latest slot、body-state、夹爪和命令历史实现
│   ├── viservo_chain.cpp       # 视觉伺服链路实现 (接收关节角 + PD + 底盘逆解)
│   └── osqp_solver_self_test.cpp  # 独立自测 (不参与 mpc 构建)
├── tools/
│   ├── check_mpc_trajectory.py # 离线校验 rosbag 里 /mpc_trajectory 的 NaN/限位
│   ├── prepare_mpc_offline_overlay.py # 在临时归档树生成离线 callback seam（不修改生产源码）
│   ├── create_mpc_deterministic_scenarios.py # 生成固定 DDR/stop CDR .mpcbin 输入
│   └── compare_mpc_offline_outputs.py # 对离线输出执行 typed topic 差分
├── tasks/todo.md              # 当前诊断改动与验证记录
└── logit_and_constructionmd/   # 设计与流程文档 (见下)
```

## 每个文件的作用

- `CMakeLists.txt`：定义 `mpc` 可执行程序。源文件包括 `main.cpp`、`mpc.cpp`、三条链路、WB validator/manager/solver/publisher、`wheel_odom.cpp` 和 `four_wis_kinematics.cpp`，链接 `mpc_base::mpc_base`、PCL、`libmorphilog.a`、pthread。`osqp_solver_self_test.cpp` 未被任何 target 引用，不参与构建。
- `package.xml`：ROS2 包依赖声明，关键依赖：`traj_opt`、`osqp`、`osqp-eigen`、`mpc_base`
- `README.md`：工程使用说明，含外部 `ddr_nav` 依赖和启动顺序
- `DEPLOY_RK3588.md`：RK3588 平台部署步骤
- `config/MZ2501_V0.5/controller.yaml`：MZ2501_V0.5 运行配置，分 `controller_stage1` 和 `controller_stage2`
- `config/MZ2501_V1.0/controller.yaml`：MZ2501_V1.0 运行配置，分 `controller_stage1` 和 `controller_stage2`
- `config/morphilog_config.yaml`：morphilog 日志库配置
- `launch/mpc_real.launch.py`：按 `robot_version` 读取对应版本目录下的 `controller.yaml`，展平两个 stage 后注入 `mpc` 节点
- `src/main.cpp`：节点入口，创建并 spin `MpcController`
- `src/mpc.cpp`：MPC 节点构造、调度、链路切换和发布流程编排
- `src/mpc_command_post_processing.cpp`：发布线程的 feedback 快照、命令历史、夹爪合并与缺失关节补齐，以及底盘目标 deadzone 和 4WIS 重解
- `src/mpc_ros_io.cpp`：节点 ROS graph 装配（订阅、发布器和 QoS）以及轨迹、状态、VISERVO、停止请求等回调适配；仍由 `MpcController` 持有相关状态和业务逻辑
- `src/mpc_common.cpp`：共享常量（如 `kSteerJointNames` / `kHubJointNames` 等关节名数组）
- `src/ddr_chain.cpp` / `include/ddr_chain.h`：DDR（底盘）链路求解与发布
- `src/wb_chain.cpp` / `include/wb_chain.h`：整身链路门面与求解编排，继续持有 plan 所有权；轨迹校验、生命周期和发布命令分别委托给下列职责对象
- `src/wb_trajectory_validator.cpp` / `include/wb_trajectory_validator.h`：callback 输入预处理、维度/NaN/限位校验、canonical joint 归一化、base path 和 IK override 校验
- `src/wb_trajectory_manager.cpp` / `include/wb_trajectory_manager.h`：solve-thread 专属的 `pending/running/holding` 生命周期、时间门控、状态激活、base goal 传递和一次性 IK override；不求解、不发布、不持有 plan mutex
- `src/wb_mpc_solver.cpp` / `include/wb_mpc_solver.h`：解算线程专属的 MPC/OSQP 实例、关节签名缓存、上下界和 Δu 约束构造
- `src/wb_command_publisher.cpp` / `include/wb_command_publisher.h`：发布线程专属的上肢 PD/限位、底盘 4WIS 逆解、舵角历史和 plan 到 `JointState/Twist` 的转换
- `src/controller_command_pipeline.cpp` / `include/controller_command_pipeline.h`：所有链路共享的纯发布后处理：上肢速度死区、夹爪位置映射、夹爪 velocity/effort 修正、未知关节过滤；不持有 ROS publisher、状态机或跨线程 inbox
- `src/controller_inbox.cpp` / `include/controller_inbox.h`：跨回调、solve、publish 和 wheel odom 线程共享的 latest slot、body-state merge、FSM/夹爪快照及 body/chassis 命令历史；body/chassis history 使用独立锁，避免扩大临界区
- `include/controller_coordinator.h`：header-only 静态分派的 solve tick 编排；负责 inbox consume/ingest、WB→DDR→VISERVO 激活、非活动链清理和 active tick，不持有 ROS publisher、不新增锁或虚调用
- `include/work_chain_state_machine.h`：集中持有 `WorkChainState`、`UpperHoldState` 和互斥量，提供快照、准入及带锁转换 API；DDR 激活保留 upper hold，WB/VISERVO 激活关闭 hold
- `src/viservo_chain.cpp` / `include/viservo_chain.h`：视觉伺服链路，接收上游关节角 + 发布线程 PD + 底盘 v/w 逆解（不做运动学求解）
- `include/mpc_common.h`：`MPCState` / `TrajPoint` / `WorkChainState`（含 `VISERVO_ACTIVE`）/ `UpperHoldState` / `ActivateResult` / `ViservoControlPlan` 等共享类型
- `include/osqp_solver.h`：OSQP 求解器封装
- `include/traj_anal.h`：轨迹解析工具，封装 `gcopter/minco`
- `tools/check_mpc_trajectory.py`：离线工具，从 rosbag 读取 `/mpc_trajectory`，检查 NaN 与位置/速度限位违例
- `tools/prepare_mpc_offline_overlay.py`：仅对临时 `git archive` 树生成测试 seam；生产 `mpc` 源码不保留 seam。
- `tools/create_mpc_deterministic_scenarios.py`：生成不依赖 DDS/rosbag wall-clock 顺序的固定 DDR、stop CDR 归档，供 P1-10 离线业务门禁复用。
- `tools/compare_mpc_offline_outputs.py`：比较 `.mpcout` 输出；`JointState` 按 joint name 归一化后比较 position/velocity/effort，其余 topic 使用类型化字段规则。

## 夹爪控制与映射

夹爪有两个来源：

1. **MPC 求解**：如果轨迹（`/mpc_trajectory`）中包含 `Lgripper_Joint` / `Rgripper_Joint`，WB 链路会对它们求解，使用独立的 gripper 权重参数（见下方"夹爪独立权重"）。
2. **外部注入**：订阅 `/mpc_gripper_ctrl`，在发布前注入到 `body_cmd`。

### 夹爪独立权重（MPC 求解）

从 2024-06-27 起，夹爪在 MPC 求解中使用独立的权重参数，不再与手臂共享。

**2026-07-02 更新：** 支持三段式权重，可在预测时域内对前期/中期/后期应用不同权重。

- **识别机制**：通过 `gripper_kind()` lambda 函数识别（`wb_chain.cpp`）
  ```cpp
  auto gripper_kind = [](const std::string& n) -> int {
      if (n == "Lgripper_Joint") return 0;
      if (n == "Rgripper_Joint") return 1;
      return -1;  // 非夹爪关节
  };
  ```
- **权重配置**：在 `controller.yaml` 的 `whole_body_mpc.gripper` 下：
  ```yaml
  gripper:
    # 三段式权重（默认启用）
    enable_staged_weights: true
    stage_boundaries: [10, 20]        # 分段点
    matrix_q_stage_0: [1000000.0]     # 前期权重
    matrix_q_stage_1: [1000000.0]     # 中期权重
    matrix_q_stage_2: [1000000.0]     # 后期权重
    
    # 两段式权重（后向兼容，enable_staged_weights=false时使用）
    matrix_q: [1000000.0]
    matrix_q_terminal: [10000000.0]
    
    matrix_r: [1.5]
    matrix_rd: [0.05]
  ```
- **三段式机制**：详见 `logit_and_constructionmd/夹爪三段式权重机制.md`
- **与 arm 的区别**：
  - gripper 使用独立权重，`wb_gripper_matrix_*`
  - arm 权重不再影响 gripper（`arm_sub` 索引不再包含 gripper）
  - gripper 可以有独立的 terminal 权重（类似 arm，不同于底盘）
- **与底盘的区别**：
  - gripper 可以部分缺席（不强制"全有或全无"），像 arm 一样灵活
  - gripper 的限位从 `body_joint_limit_map` 查找，像 arm 一样

### 外部注入（`augmentWithGripperCtrl`）

订阅 `/mpc_gripper_ctrl`，在发布前补充 `body_cmd` 中**不存在**的夹爪关节：

- **优先级**：MPC 求解的夹爪指令优先，外部注入只补充缺失的
- **缺失 velocity 补 0**

### 量纲映射（`applyGripperPositionMapping`）

把归一化的模型夹爪指令线性映射到电机关节量。参数在 `controller.yaml` 的 `whole_body_mpc.gripper_mapping`（`enabled` / `input_min` / `input_max` / `output_min` / `output_max`），由 `loadGripperMappingParams` 在构造时加载并校验（input_span 非零、output 有限，非法则禁用并告警）。映射只匹配夹爪关节、`std::isfinite` 跳过 NaN、`std::clamp` 限幅，仅对 `body_cmd` 中实际存在的夹爪关节生效。

`publishLoop` 发布前顺序：`augmentWithGripperCtrl` → `applyChassisGoalDeadzone` → `applyGripperPositionMapping` → publish。三者作用关节集合互不重叠（死区只冻 8 个底盘电机 steer+hub，夹爪映射只动 2 个夹爪关节），顺序不影响正确性。

## 设计与流程文档

`logit_and_constructionmd/` 集中存放设计说明与代码流程梳理。改动核心逻辑（状态机、回调、调度顺序、链路转换、链路求解、夹爪通路）后，应同步更新或新增对应文档。

现有文档：

- `IK与MPC蒸馏接口使用说明.md` 说明教师加速度采集、外部加速度执行和 C++ 调用。

- `流式参考短缺制动与恢复.md`：未超时短缺时连续制动、从已下发端点重新连接，以及保持原输入超时行为的边界。

- `单轴刹车诊断日志.md`：SharedTrajectory 实际 brake 的原因、原始 OSQP 证据、逐轴计数和时间对齐；整帧完成并释放共享锁后，由独立线程输出日志。

- `MODEL底盘速度接入.md`：独立 Twist 入口、MODEL epoch/超时与底盘发布优先级及隔离验证。

- `加速度MPC预测网格与终点目标输出.md`：force 加速度 MPC 的 IK/控制双网格、控制保持等式和未来终点目标语义。

- `状态机与代码执行流程.md`：两套状态机（`WorkChainState`：`IDLE`/`DDR_ACTIVE`/`WB_ACTIVE`/`VISERVO_ACTIVE`；`UpperHoldState`：`HOLD_OFF`/`HOLD_ON`）、三个链路的接收回调、`solveLoop`/`publishLoop` 的调度顺序，以及各链路何时判断结束并转换状态
- `三线程跨线程读写与同步机制.md`：主线程 / 求解线程 / 发布线程之间的共享数据（含 `gripper_ctrl_inbox_`、VISERVO 收件箱等）跨线程读写与加锁约定
- `整身链路数值限位与NaN防护机制.md`：整身链路从启动配置、轨迹接收、OSQP 前 body_state 校验、QP 约束构建、解算到发布前各阶段的数值限位与 NaN 防护，含 Waist 特殊容差通道和已知防护空白
- `整身链路求解失败原因日志说明.md`：整身链路求解失败的日志含义与排查指引
- `VISERVO视觉伺服链路架构.md`：第三条链路 VISERVO 的状态机集成（FsmState accept set 门控）、三线程数据流（收件箱+在用副本双份成员）、接收关节角轨迹校验（NaN 丢弃/clamp）、发布线程 PD 控制与底盘逆解、清场，以及已移除的 IK 集成历史记录
- `夹爪三段式权重机制.md`：夹爪MPC权重的三段式分段机制，支持在预测时域内对前期/中期/后期应用不同权重，包含架构设计、配置指南、调参建议和性能分析

新增文档约定：

- 文件放在本目录下，用能体现主题的中文名（如「xxx与yyy.md」）
- 新增后在「现有文档」列表里补一行：`文件名` + 一句话作用
- 文档内引用代码时标注 `mpc.cpp:行号`，便于对照

## 构建

```bash
colcon build --packages-select mpc_controller
```

依赖 `mpc_base`（同工作区 `src/mpc_base`，需先构建或在 `CMAKE_PREFIX_PATH` 中可见）。

## 启动

```bash
ros2 launch mpc_controller mpc_real.launch.py
```

## 参数约定

- 各机型 YAML 都声明启动参数 `forcectrl_processor.enabled: true`。设为 false 时，
  普通和停机命令统一在 `src/mpc.cpp` 的发布入口将整条 `/body_cmd.effort` 填为零。
  该开关独立于 `force_mode` 的轨迹和链路选择。
- `forcectrl_processor.waist_feedforward.enabled` 独立控制腰部三轴前馈。MZ2603
  机型 YAML 设为 true，其余机型及未配置时为 false。
  V1.1 的 `dynamics_mode: target_feedforward` 要求完整的 17 轴目标 q/v/a，双臂与腰部共用
  一次 RNEA。气弹簧按目标 pitch 和 roll 计算，再应用 URDF effort 限幅。发布层执行反馈故障掩码。
  V1.0 的计算力矩路径使用实测腰部 q 和零 v/a 作为手臂上下文，并允许用反馈补齐部分腰部前馈参考。
  两版 `waist_feedforward.spring_total_force_n` 均为 1011.9 N。
  参考和反馈要求见 `validation_tests/force_preview/FORCE_CONTROL.md`。

- MODEL 独立底盘速度入口为 `model_chassis.cmd_vel_topic`（默认 `/model/cmd_vel`），
  只接收 STATE_MODEL；FSM 锁下缓存并用 epoch 隔离，steady 接收静默达到
  `model_chassis.cmd_timeout_sec`（默认 0.2 s）后保持零速，不恢复旧 WB 底盘目标。
  独立 `model_chassis.cmd_vel_linear_deadband/cmd_vel_angular_deadband` 默认分别为 0.01 m/s、
  0.05 rad/s；线速度分别判断 vx/vy，复用 VISERVO 的逐轴严格小于死区，限幅后、逆解前处理。
  发布线程复用 `solveChassisMotorsFromVW`，接管时避开 goal deadzone 和 X 舵角覆盖，
  保留上肢 joint/IK 来源。`controller_stop_request` 在缺少反馈时也清零模型速度。
  SERVO_ALIGN 的 `/model/cmd_vel_viservo` 保持原准入。详见 `logit_and_constructionmd/MODEL底盘速度接入.md`。

- MZ2501 V0.5/V1.0/V1.2 的 `Head2_Joint` 使用 `dq_max: 2.0` rad/s、
  `ddq_max: 5.0` rad/s²；同步调整头部跟踪限速时保留各型号原有位置限位。
- VLA EEF 独立订阅 `viservo.model_ik_topic`（默认 `/model/ik_joint_trajectory_cmd`）。
  `ControllerInbox` 在原 FSM mutex 下选择每个 MODEL epoch 的唯一 joint/IK 来源，
  `ControllerCoordinator` 在 MODEL 仅消费对应 model IK，不复用 auto/manual 目标。
  边界清 inbox、solve 线程清 plan；最终发布拒绝旧 epoch。
  VISERVO 保留 hotel 的 `WorkChainStateMachine`、PD/力控后端和发布线程 reset 请求。
  model 原始 IK 进入已配置的 trajectory processor，PD 不覆盖其拥有的关节。
  模型侧只保证无腰部目标时输出 NaN，controller 不新增最终腰部 NaN 掩码；
  历史补齐、保持及后处理由原有运控策略负责。
- 每个版本目录下的 `controller.yaml` 顶层必须包含：
  - `controller_stage1`
  - `controller_stage2`
- `launch/mpc_real.launch.py` 会把两个 stage 展平成 `a.b.c` 形式参数再传给节点
- `if_mpc` 由 launch 统一注入为 `True`
- `use_sim_time` 由 launch 参数注入，不写死在 YAML 里
- **夹爪 MPC 权重参数**在 `controller_stage1.whole_body_mpc.gripper` 下（`matrix_q`/`matrix_r`/`matrix_rd`/`matrix_q_terminal`，两个夹爪共用一个值）
- 夹爪映射参数在 `controller_stage1` 的 `whole_body_mpc.gripper_mapping` 下
- VISERVO 参数在 `controller_stage1.viservo` 下（PD 增益 `body_velocity_feedback_kp`/`body_velocity_feedback_kd`、底盘超时 `chassis_cmd_timeout_sec`、底盘速度指令话题名 `cmd_vel_topic` 默认 `cmd_vel_controller`）；上肢限位复用 `whole_body_mpc.joint_limits`，底盘参数复用 `controller_stage2`
- 仓库里不再保留旧的 `mpc3ms*.yaml` 配置文件

force VISERVO 的时间配置集中在 `viservo.force_control.timing`：
`input_period_sec`、`prediction_period_sec`、`prediction_horizon_sec`、`control_period_sec`、
`preview_buffer_margin_sec`。MZ2603 为 20/20/40/20/20 ms，timestamp_buffered 模式。
2026-10-22 将调参文件合并到 controller.yaml，launch 和板端均只加载此文件；不再提供 force_tracking_config 参数。
新 input/control 参数名优先于旧 dt1_sec/dt2_sec；发布线程和配置加载共用周期解析。
独立预测参数只用于 timestamp_buffered，修改后需重启。详见型号 README 和预测网格文档。

## 代码约定

- 单轴刹车诊断必须在失败结果被 brake 覆盖前保存标量快照；只记录实际命令路径
  brake，不把自然耗尽 hold、未seed或profile可停止性探针混为执行刹车。
  首次/原因变化逐轴记录，持续故障计数，coalesced epoch/sequence不重复计数。
  整帧完成且释放共享锁后，将日志快照移交有界队列，格式化和打印在独立线程执行。
  诊断改动不得改控制判据或参数。

- `MpcController` 节点名是 `mpc_node`
- 节点依赖 `declare_parameter + get_parameter`，参数名必须和 launch 展平后的键一致
- `robot_version` 目前支持 `MZ2501_V0.5` 和 `MZ2501_V1.0`
- `controller_stage1` 主要放 MPC、轨迹、夹爪映射参数
- `controller_stage2` 主要放底盘逆解和舵轮参数
- 求解逻辑在 `mpc_base` 包中，本工程通过链路类（`DdrChain` / `WbChain`）调用，不要在本工程内重复实现求解器。VISERVO 链路（`VIservo_chain`）不做运动学求解，只负责接收上游关节角并转发
- VISERVO 参数在 `controller_stage1.viservo` 下（PD 增益 `body_velocity_feedback_kp`/`body_velocity_feedback_kd`、底盘超时 `chassis_cmd_timeout_sec`、底盘速度指令话题名 `cmd_vel_topic` 默认 `cmd_vel_controller`）；上肢限位复用 `whole_body_mpc.joint_limits`，底盘参数复用 `controller_stage2`
- 改 `config/`、`launch/`、`package.xml` 时，优先同步检查 `README.md` 和这里的说明
```

### 2026-10-31 MODEL 下的 joint 与 EEF 两条链路

启用 force_mode 与 batch_trajectory.enabled 时，MODEL 同时提供 joint 的 `/mpc_trajectory`（Batch）和 EEF 的 `/model/ik_joint_trajectory_cmd`（独立 ModelIk 流式来源）两个入口。每次进入 MODEL 后，首条成功接纳的有效输入确定本次来源；重复 FSM 消息保留来源与曲线，退出 MODEL 释放来源并清除未执行目标。切换 joint/EEF 来源需退出并重新进入 MODEL，不新增控制空间选择参数。

model IK 接收单点，保留 header.stamp 的绝对时间语义，沿用共享轨迹播放延迟、加速度限制、夹爪和缺省关节保持。先复用现有关节限位 clamp，再提交共享轨迹；NaN/未知关节经校验过滤，不补零。无效或早于本次状态切换的输入不认领来源；IK 已认领时，joint 输入不能改写共享曲线。

此修改基于 207 对应版本 a56ee519。编译、隔离验证与部署状态单独记录。

## 2026-11-14 腰部限位同步

MZ2603 V1.0/V1.1 的 Waist1 joint_limits 为 [-0.5, 0.5] rad；配套 URDF 同范围，trajectory_position_clamp 两侧 delta 和 stopping_position_margin 均为 0。两款腰部轨迹参数统一：yaw 2 rad/s、16 rad/s²，pitch 1.6 rad/s、8 rad/s²，roll 4 rad/s、40 rad/s²；yaw/pitch 启用停止距离限制，roll 保持关闭。必须与配套 URDF 一起部署。
