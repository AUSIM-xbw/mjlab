# `br_feature_ut` 业务变更调研与迁移计划

## 1. 文档目的

本文档描述如何把主干业务线 `br_feature_ut` 在共同祖先之后的有效改动，迁移到重构分支
`0918-merged`，同时保持重构分支已经建立的线程所有权、对象边界和测试门禁。

本文档只制定迁移方案，不包含业务代码迁移。

迁移执行状态、实际提交、测试命令和证据统一记录在
[`br_feature_ut_migration_progress.md`](br_feature_ut_migration_progress.md)。计划描述“应该怎么做”，
进度日志描述“实际做了什么、验证结果是什么”，两者不得混用。

## 2. 基线与证据

### 2.1 Git 基线

| 角色 | 提交 | 说明 |
|---|---|---|
| 共同祖先 | `9dc57af` | 两条开发线最后一个共同提交 |
| 重构目标分支 | `0918-merged` / `da32cde` | 本工程当前迁移目标 |
| 主干业务分支 | `br_feature_ut` / `1492b8d` | 迁移来源 |
| 主干等价提交 | `main` / `1284666` | 与 `1492b8d` tree hash 完全一致 |
| 非力控业务里程碑 | `de11145` | 已包含 9 月 12 日前的非力控功能，可作为非力控行为 oracle |
| 力控最终里程碑 | `1492b8d` | 包含力控、MZ2603 和最终配置，可作为最终行为 oracle |

迁移期间同时维护三种不同用途的基线，禁止混用：

| 基线角色 | 初始值 | 用途 |
|---|---|---|
| 固定兼容基线 | `da32cde` | 判断 feature-disabled 路径是否保持当前重构版本行为；整个迁移期间不移动 |
| 业务行为 oracle | 非力控 `de11145`；Force `1492b8d` | 判断新增业务语义是否与主干最终行为一致 |
| 相邻归因基线 | 上一个已完整通过门禁的迁移阶段提交 | 只用于定位本阶段引入的差异，不能替代固定兼容基线或业务 oracle |

每份差分报告必须明确写出比较双方属于哪一种角色。不能把“相邻阶段无差异”写成对
`da32cde` 的累计兼容通过，也不能把 `de11145`/`1492b8d` 的旧架构实现细节当作目标架构。

`9dc57af..1492b8d` 共 49 个可见提交，其中大量为 merge。最终有效树相对祖先涉及
27 个文件，约新增 8887 行、删除 226 行。新增量主要来自：

- `src/force_control/trajectory_processor.cpp`：约 4440 行；
- `src/force_control/forcectrl_processor.cpp`：约 1102 行；
- `src/force_control/config.cpp`：约 474 行；
- 三套机型配置和两个速度分析工具。

### 2.2 当前可验证状态

重构分支当前 CMake 注册 14 个测试 target。现有 build 中 13/14 通过，唯一失败为：

```text
WbTrajectoryValidatorTest.ExpandsSinglePointToPredictionHorizon
```

实际误差为 `1.0000000827e-9`，断言容差为 `1e-9`。这是测试浮点边界问题，但在迁移开始前必须
形成明确处理，不能带着未登记的红色基线推进。

主干业务分支只注册了原有 `test_traj_anal_copy`，新增的安全发布、滤波、相对模式、加速度限制和
力控均没有随分支提供 CMake UT。当前开发机编译最终主干时还缺少 `pinocchioConfig.cmake`，因此最终
力控版本暂时不能作为可执行 oracle，需先补齐依赖。

## 3. 主干在共同祖先之后做了什么

### 3.1 改动清单

| 功能域 | 主要提交 | 最终行为 | 当前重构分支状态 |
|---|---|---|---|
| 安全发布 | `9cfa54e`, `67e2023` | 所有关键 publisher 捕获 `RCLError/std::exception/...`，按 topic 每秒限流打印消息摘要，避免发布异常杀死工作线程 | 未迁移 |
| 夹爪默认 effort | `2af112c` | MZ2501 V1.x 默认夹爪 effort 从 `1.0` 改为 `0.015` | 未迁移 |
| WB cmd_vel 死区 | `c885030` | WB 底盘命令进入 4WIS 前应用线/角速度死区 | QP chassis 分支和参数框架已存在；`rm_ctrl_cmd_vel` 直通分支及配置值仍需同步 |
| WB/VISERVO 直通速度平滑 | `0895096`, `cf1fdf3`, `e5ba1b1`, `d43f966` | 一阶低通后再做加速度限幅和死区；WB 只作用于 `rm_ctrl_cmd_vel` 直通分支，VISERVO 作用于直接底盘指令 | 未迁移 |
| MODEL 态 X 形舵轮 | `a97dee5`, `89dad61`, `d43f966`, `2109812` | FSM 为 `STATE_MODEL` 时覆盖四个 steer target 为 X 形，并使用较软的 PD、反馈和速度限幅；hub 命令保持 | 未迁移 |
| gripper NaN 可丢弃 | `d0cc07d` | WB/VISERVO 在 body feedback 为 NaN 时允许丢弃 gripper，而不是中止整拍 | 部分通用 NaN 处理已存在；WB active-joint 路径仍缺 gripper 例外 |
| 固定 `/body_cmd` 顺序 | `59c6a6c` | 最终发布前按固定 29 关节顺序重排；未知尾部关节保持原相对顺序；重复关节只发一次 | 未迁移 |
| MZ2603 V1.0 | `9d5566f` 及 9 月配置提交 | 增加 MZ2603 配置、更新几何/方向/限位/频率/力控参数；MZ2501 V1.0 重命名为 V1.2 | 未迁移 |
| WB 相对位姿模式 | `e2b2980`, `0157f0e`, `0f37071` | 轨迹接收时记录全局 origin；WB solve 使用局部位姿；发布 path 和终点死区转回 map；默认关闭 | 未迁移 |
| VISERVO 上肢加速度限制 | `96425dc`, `80465dc` | 发布侧 PD 速度指令增加 `ddq_max * dt` 限幅；最终白名单只对 `Waist1_Joint` 生效 | 未迁移 |
| 全局里程计话题 | `3535c93` | 三套真机配置的 `odom_topic` 改为 `/LIO/global_vehicle` | 未迁移 |
| 力控集成 | `f1bd2b4` | VISERVO 可切换 trajectory backend；新增多 worker jerk-limited MPC；最终命令统一经过 Pinocchio 动力学 effort 后处理 | 未迁移 |
| Morphilog 接口更新 | `f1bd2b4` | `main.cpp` 改用显式 Config、rcutils output handler 和 `shutdown()` | 未迁移；需独立验证部署环境兼容性 |

### 3.2 速度平滑的精确语义

主干的 WB 和 VISERVO 各保存一份发布线程历史：

1. 初次进入时从零速度开始；
2. 计算实际 wall-clock `dt`，非法或非正 `dt` 按零处理；
3. `dt` 被 `dt_cap_sec` 截断；
4. 先执行一阶低通：`alpha = dt / (tau + dt)`；
5. 再按 `max_accel_x/y` 和 `max_domega` 限制单拍增量；
6. 最后应用 deadband；
7. 离开对应直通模式或清理 VISERVO plan 时重置历史。

WB 的平滑只作用于没有 base QP 维度、使用 `rm_ctrl_cmd_vel` 的分支，不能误加到 WB MPC 正常输出。

### 3.3 MODEL X 舵轮的精确语义

最终实现使用以下物理目标：

```text
LF = -atan2(width, length)
RF = +atan2(width, length)
RR = -atan2(width, length)
LR = +atan2(width, length)
```

它在最终 publish 后处理阶段覆盖 steer position/velocity，保持已有 hub 命令；缺少底盘关节时补齐。
控制参数目前硬编码为 `kp=2.0`、`kd=0.12`、最大速度 `1.20 rad/s`。历史使用函数内 static，
这不符合重构分支的显式所有权风格，迁移时应改为 publish-thread-owned 对象，但保持数值行为。

### 3.4 相对模式的精确语义

相对模式只影响 WB：

- DDR 和 VISERVO 始终使用全局 odom；
- WB 轨迹回调时记录当前 map 位姿为 origin；
- solve thread 看到的是 `origin` 坐标系下的相对位姿；
- WB path 可视化重新变换到 map；
- WB plan 的 goal 在 publish 侧重新变换到 map 后再做终点死区判断；
- 世界/局部速度转 `base_link` 时使用当前相对 yaw；
- 默认配置关闭。

主干是在轨迹校验前记录 origin。为保持可比性，首版迁移应保留这一时机并用测试固定；如果希望改为
“仅接受成功的轨迹才更新 origin”，应另开行为变更，不与迁移混合。

### 3.5 VISERVO 加速度限制

最终实现不是对所有上肢关节统一限加速度，而是白名单：

```text
Waist1_Joint
```

算法位于 publish-side PD 命令生成后：

```text
dq_cmd = clamp(dq_cmd, -dq_max, dq_max)
dq_cmd = clamp(dq_cmd, last_dq - ddq_max * dt,
                        last_dq + ddq_max * dt)
```

若预测位置越界并退回 `dq_ref`，仍会再次执行同一加速度限制。关节列表或数量变化、plan 清理时必须重置
速度历史，避免将旧关节索引的历史套到新列表。

### 3.6 力控子系统

力控由两个不同组件组成，不能混为一个功能：

#### `TrajectoryProcessor`

- 只在 VISERVO `upper_body_control_mode=force` 时构造；
- 原始 IK 和原始 body state 在旧 VISERVO 校验/PD 路径之前送入；
- 对配置的 active groups 取得 q/dq/ddq 所有权；
- 每个关节运行 jerk-limited MPC，使用 OSQP v1 C API；
- 默认 3 个 planning worker；
- body state 无效时对所属 group 输出 NaN，fail closed；
- solver 暂态失败时短暂消费已验证计划尾段，随后进入确定性制动；
- 退出/重新进入 VISERVO 时清空执行 epoch，从新鲜实测位置重新播种。

#### `ForcectrlProcessor`

- 是 Controller 级最终后处理，不只属于 VISERVO；
- 观察原始 body state；
- 使用 Pinocchio 和 URDF 计算 gravity/bias/full-dynamics effort；
- V1 只允许覆盖双臂 14DoF 的 effort，不能修改 name/position/velocity 或其他关节；
- body state 缺失、超时或动力学输入非法时，将受控手臂 effort 置 NaN；
- residual compensation 默认关闭；关闭时动量观测器不运行；
- `enabled=false` 必须严格 bypass。

#### 控制权分流

力控模式下，`TrajectoryProcessor` 所有的关节必须从旧 VISERVO PD 输入中剔除，否则同一关节会被两套
控制器重复处理。最终 `BodyCmdAux` 只携带本 publish tick 的加速度，不允许跨 tick 缓存。

### 3.7 配置最终态

| 配置 | WB 平滑 | VISERVO 平滑 | VISERVO backend | Force effort | 里程计 |
|---|---:|---:|---|---:|---|
| MZ2501 V0.5 | 关闭 | 关闭 | PD | 关闭 | `/LIO/global_vehicle` |
| MZ2501 V1.2 | 开启 | 开启 | PD | 关闭 | `/LIO/global_vehicle` |
| MZ2603 V1.0 | 开启 | 开启 | Force | 开启 | `/LIO/global_vehicle` |

主干同时把 launch 默认机型改成 MZ2603 V1.0。这是部署默认值变化，不是普通配置同步，必须独立验收。

## 4. 迁移原则

1. 不直接 cherry-pick 主干业务提交。主干仍是旧巨型类结构，冲突解决会把旧所有权重新带回。
2. 以最终业务语义迁移，不复刻中间提交中的错误方向、临时参数和重复实现。
3. 默认关闭的新功能必须对 `da32cde` 输出保持等价。
4. 非力控功能以 `de11145` 为行为 oracle；力控以 `1492b8d` 为行为 oracle。
5. 继续保持 solve/publish 所有权：滤波、PD、速度历史属于 publish thread；solver 属于其明确执行线程。
6. 跨线程只使用 Inbox、不可变 plan 或明确的窄接口，不恢复散落的 `shared_ptr + mutex`。
7. 每个阶段单独提交、单独测试、可以单独回滚；配置启用和代码引入分开提交。
8. 不把顺手重构、参数调优和业务迁移混在同一个提交。
9. 一次只迁移一个窄职责；先用最低层 characterization UT 冻结行为，再改实现。
10. 离线 callback/单步调度 seam 只能由 `prepare_mpc_offline_overlay.py` 注入临时
    `git archive` 源码树，不得进入生产头文件、生产 target 或部署产物。
11. 保持热点路径形态：不新增无必要的锁、虚调用、逐拍分配或 Eigen 大对象深拷贝。
12. 保持完整发布顺序：`record → hold → deadzone → gripper → chassis IK → filter → fill →
    canonical order → Force effort post-process → publish`。若阶段需要改变该顺序，必须作为有意行为差异单独审批。

## 5. 迁移阶段总览

| 阶段 | 内容 | 风险 | 主要门禁 |
|---|---|---:|---|
| 0 | 基线固定、oracle、依赖与测试基建 | 中 | 全量 CTest 可解释、三套基线可构建 |
| 1 | 安全发布、固定输出顺序 | 中 | UT + 发布异常 IT + 离线差分 |
| 2 | WB/VISERVO 直通速度平滑和死区 | 中 | 数学 UT + 场景 IT + cmd/body 同源检查 |
| 3 | MODEL X 舵轮 | 中 | 状态/PD UT + MODEL 场景 IT |
| 4 | WB 相对位姿模式和可视化 | 高 | 坐标变换 UT + 非零 origin IT |
| 5 | VISERVO robustness：NaN/加速度限制 | 中 | 关节历史 UT + VISERVO IT |
| 6 | 机型配置、话题和 launch 默认值 | 高 | 参数 schema + 三机型 launch smoke |
| 7 | 力控库与 Controller/VISERVO 集成 | 很高 | 专项 UT/IT、并发、性能、HIL |
| 8 | 最终累计回归与发布验收 | 很高 | CDR、真实 bag、性能、板端矩阵 |

### 5.1 分阶段强制测试矩阵

每个阶段都必须同时具备 UT 和 IT。若某阶段主要修改配置或构建系统，UT 可以是配置/schema/纯函数测试，
IT 必须实际启动或链接目标组件；不接受以“无业务代码”为理由省略任一层。

| 阶段 | 必须新增或扩展的 UT | 必须执行的 IT | 必须归档的证据 |
|---|---|---|---|
| 0 基线 | 时间量化测试、配置 loader smoke | 三个独立 workspace 构建；baseline 自差分 | CTest XML、build log、archive manifest/hash、自差分报告 |
| 1 发布/顺序 | safe publish 异常矩阵；command canonical sort | ROS context 关闭/发布异常；固定 CDR strict-order 差分 | 异常日志、CTest XML、typed diff report |
| 2 速度平滑 | smoother 数学、时间、reset、disabled 测试 | WB 直通和 VISERVO 阶跃/超时；cmd_vel/body_cmd 同源 | 波形数据、边界断言、oracle 差分 |
| 3 MODEL X | 符号、PD、反馈 fallback、重入测试 | FSM MODEL 进入/退出；hub 保持；200 Hz 连续输出 | JointState 序列、目标/反馈误差报告 |
| 4 WB relative | 坐标往返、角度 wrap、path/goal 变换 | 非零 origin、重复轨迹、无 odom、on/off 对比 | path/goal typed diff、坐标误差报告 |
| 5 VISERVO robustness | gripper NaN、ddq whitelist、历史 reset | 连续 IK 阶跃、NaN feedback、FSM 快速重入 | 每拍 dq/ddq 约束报告、VISERVO CDR diff |
| 6 配置/机型 | YAML schema、参数声明、joint/URDF 校验 | 三机型 launch smoke、参数 dump、topic/QoS 检查 | 每机型参数 manifest、launch log、topic graph |
| 7 Force | config、A/B/C、solver fallback、worker、dynamics、fail-closed | PD/Force 切换、链路进退、stale input、HIL、并发/性能 | CTest、sanitizer、Force typed diff、HIL 和性能报告 |
| 8 收口 | 全量 UT 和覆盖率 | 全场景 CDR、真实 bag、五轮性能、三机型板端矩阵 | 最终总报告、失败清单为空、发布签字记录 |

每阶段测试必须遵守以下共同规则：

1. UT 先于 IT；UT 不通过时不得用 IT 结果覆盖问题。
2. IT 至少包含一个正常路径、一个边界/失效路径和一个 feature-disabled 兼容路径。
3. 对业务行为有 oracle 的阶段必须做 typed differential，不只检查“节点未退出”。
4. 测试命令、环境、输入 hash、结果和报告路径必须写入进度日志。
5. 阶段状态只有在 UT、IT、累计回归和证据归档全部完成后才能标记为 `DONE`。
6. 若测试暂时不可执行，阶段只能标记为 `BLOCKED`，不得写成“完成但待验证”。

### 5.2 每阶段固定门禁顺序

每个阶段按确定性从高到低执行，前一项硬门禁失败时不得用后一项结果覆盖：

1. 直接受影响的 GTest target；
2. 包级全量 CTest，并分别报告 CTest wrapper 数和底层 GTest case 数；
3. 适用的全节点合成场景：`wb_full`、`wb_arm`、`wb_hold`、`ddr`、`viservo`、`stop`、
   `invalid`，新增业务场景在此矩阵扩展；
4. 固定 `.mpcbin` + 虚拟时间的离线 typed CDR 累计差分；
5. 变更行为被真实 bag 覆盖时，执行真实 bag 业务差分，并把未产出的 topic 写成覆盖缺口；
6. 可能影响调度、锁、分配或热点工作的阶段，执行至少五轮 B-C/C-B 交替性能门禁；
7. 在线全长回放仅作 DDS/Executor/wall-clock 调度诊断。候选自差分不稳定时，不能用它推翻固定
   CDR 业务结论，也不能写成业务通过。

新增或扩展测试时，必须先在阶段报告记录测试契约：target/case、职责或分支、确定性 fixture、期望
输出/状态、线程/锁/时间性质、覆盖 topic、尚缺负例。测试源、CMake 注册、直接依赖、fixture hash、
固定基线与候选测试数量差异必须同阶段归档。文件存在但未注册到 CTest 的测试不计入硬门禁。

### 5.3 证据目录与判定规则

每阶段使用独立结果目录，至少包含 `build.log`、`build.exit`、`test-result.txt`、原始输出、
`report.json`、`metadata.json`、`sha256.txt` 和最终 `gate.exit`/decision。长命令开始前把下一条准确命令
写入进度日志；中断恢复时先检查进程、日志和 exit marker，不重复启动。

固定归档必须记录输入、manifest、参数、harness 源码、runner 可执行文件、输出与报告的 SHA-256。
typed comparator 必须按 joint name 规范化 `JointState`，完整比较 position/velocity/effort；topic 缺失是
覆盖缺口，不是零差异。业务与性能必须分开运行、分开判定、分开归档。

## 6. 分阶段实施步骤

## 阶段 0：固定可比较基线

### 0.1 建立三个独立 workspace

- `reconstruction-baseline`：`da32cde`；
- `business-nonforce-oracle`：`de11145`；
- `business-final-oracle`：`1492b8d`。

三个 workspace 必须使用相同编译类型、ROS 环境、依赖版本和测试输入。禁止在同一 build/install 目录切换
提交，以免旧对象文件污染结果。

### 0.2 处理当前红色测试

- 单独提交测试修正，不改生产逻辑；
- 优先把时间断言改为按 sec/nanosec 精确检查，或使用明确覆盖纳秒量化误差的容差；
- 修正后重跑 14 个 target 和 `colcon test-result --verbose`；
- 将原始失败输出和修正理由归档。

### 0.3 补齐 oracle 构建依赖

- 安装/提供 Pinocchio CMake package；
- 确认 OSQP 是 v1 API 且 `OSQPFloat=double`；
- 确认 `ament_index_cpp`、Morphilog 头文件和库版本；
- 准备可用于测试的固定 URDF，不依赖板端 `/device_info`；
- 记录编译器、ROS、Eigen、Pinocchio、OSQP 和 URDF hash。

### 0.4 固化输入和输出

复用现有：

- `real_wb.mpcbin`；
- `ddr.mpcbin`；
- `stop.mpcbin`。

新增：

- VISERVO PD：manual/auto IK、三路 cmd_vel、FSM 进入退出、超时；
- MODEL X：FSM MODEL + 完整/缺失 steer feedback；
- WB relative：非零 x/y/yaw origin、重复轨迹和无 odom；
- gripper NaN；
- Force：新鲜/超时 body state、正常/超时 target、solver 故障和链路退出。

所有离线 runner 均由精确提交的 `git archive` 临时树生成。baseline/candidate 必须使用同一份
`mpc_offline_archive.hpp`、`mpc_offline_runner.cpp` 和 overlay 生成器，并分别记录 harness/runner hash；
禁止为了迁移方便把 `offlineSolveStep()`、`offlinePublishStep()` 或 `offlineWheelOdomStep()` 留在生产源码。

阶段 0 同时建立统一证据根目录和 checkpoint，记录实际 ROS 发行版、编译器、Release/BUILD_TESTING
选项、依赖 overlay、三套 workspace、参数/输入 hash、已完成门禁、失败门禁及下一条准确命令。

### 阶段 0 UT/IT

- UT：现有 14 targets 全绿；配置 loader 对现有两套 YAML 全部可加载。
- IT：当前重构自身重复运行的离线输出相同；在线自差分只记录调度波动，不作为硬门禁。

### 阶段 0 退出条件

- 三个 workspace 都能干净构建；若最终 oracle 仍因依赖不能构建，阶段 7 不允许开始。
- 当前重构测试全绿或每个已知失败都有书面 waiver。
- 所有新增 archive 有 manifest、输入计数和 SHA-256。

## 阶段 1：安全发布与确定性输出

### 1.1 安全发布

- 以窄的 ROS I/O 边界引入 `safe_publish` 能力，不把异常处理、日志限流或 publisher 所有权塞入
  `ControllerCommandPipeline` 等纯转换对象；
- 保持按 topic 1 秒限流、消息摘要和 null publisher 处理；
- 替换以下直接 publish：
  - `MpcController::publishLoop` 的 body/cmd_vel/stamped；
  - `createPublishers` 的初始 `Ref_velocity`；
  - DDR/WB 诊断、path、sequence、finish sign；
  - wheel odom 三个 publisher；
- 不改变 topic、QoS、消息内容和原发布顺序。

### 1.2 固定输出顺序

- 把 `kBodyCmdPublishJointOrder` 加入公共常量；
- 将排序实现为 `ControllerCommandPipeline` 的纯转换，而不是重新塞回 `MpcController`；
- 排序位置固定在 filter/fill 之后、Force 后处理之前；
- 重复关节保留第一次出现项；不在 canonical list 的关节按输入顺序追加。

### 1.3 测试

UT：

- `describePublishMessage` 覆盖 JointState/Twist/Path/nonfinite；
- null publisher 返回 false；
- fake publisher 分别抛出 `RCLError`、`std::exception` 和未知异常，调用不得逃逸；
- 限流 key 按 topic 隔离；
- body command 排序、缺数组补 NaN、重复项、未知尾项和空消息；
- `ControllerCommandPipeline` 其他转换顺序不受影响。

IT：

- 节点发布过程中销毁/关闭 ROS context，工作线程不得因 publish 异常 `std::terminate`；
- 同一 CDR 输入对比迁移前后，除 JointState 元素顺序外数值完全相同；
- 增加 strict-order comparator，目标顺序必须与 `de11145` 相同。

### 1.4 退出条件

- 全部 publish call site 有清单审计；有意保留的直接 publish 必须说明原因。
- 无异常路径的输出内容、数量和周期无回退。

## 阶段 2：WB/VISERVO 直通速度平滑

### 2.1 提取共享组件

新增 publish-thread-owned `DirectCmdVelSmoother`：

- 配置包含 enabled/tau/dt_cap/max accel/deadband；
- `update(target, now_sec)` 显式传时间，便于确定性 UT；
- `reset()` 明确清除历史；
- 不持 ROS publisher、锁或 clock。

不要把主干中 WB/VISERVO 两份重复函数原样复制。

### 2.2 WB 接入

- 所有权放到 `WbCommandPublisher`；
- 只在 `plan.rm_ctrl_cmd_vel` 直通分支调用；
- 正常 WB QP chassis 输出保持原行为；
- 离开直通分支时 reset；
- 平滑后应用既有 deadband，再进入 4WIS。

### 2.3 VISERVO 接入

- 在 `VIservo_chain` 发布侧持有 smoother，或先提取 VISERVO command publisher 后持有；
- chassis plan 超时归零仍先由 solve-side plan 决定，publish 再平滑到零；
- `clearPlan()` 和离开 chassis 分支时 reset；
- 同一份平滑结果同时用于 4WIS 和 `/cmd_vel`。

### 2.4 参数

- 在 `mpc_parameter_wiring.cpp` 声明；
- 在 `mpc_chain_parameter_loading.cpp` 校验非负值；
- 默认全部 disabled/zero-effect；
- 本阶段先不改变现有 YAML 的启用值。

### 2.5 测试

UT：

- disabled 严格透传；
- 首拍从零开始；
- tau=0、dt=0、负 dt、NaN dt、dt cap；
- x/y/yaw 三轴独立加速度限制；
- deadband 位于平滑之后；
- reset 后不继承历史；
- WB 仅 `rm_ctrl_cmd_vel` 分支生效；
- VISERVO clear/超时/重入历史正确。

IT：

- WB arm-only + `rm_ctrl_cmd_vel` 阶跃；
- WB 正常 base MPC 在 feature disabled/enabled 时均不被 smoother 修改；
- VISERVO cmd_vel 阶跃、反向、消息停止和恢复；
- `/cmd_vel` 与 `/body_cmd` 逆解出的 chassis 速度同源；
- 与 `de11145` 使用相同配置做数值差分。

## 阶段 3：MODEL X 舵轮

### 3.1 实现

- 新增 publish-thread-owned `ModelXSteerController`；
- 将主干 static 历史改为对象成员；
- 输入为 FSM code、底盘几何、body feedback 和当前 body command；
- 输出只覆盖四个 steer position/velocity，保持 hub 值；
- 非 MODEL 态 reset entry history；
- 保留主干最终符号、PD 数值和缺反馈 fallback。

### 3.2 接入位置

在 `applyChassisGoalDeadzone` 之后、filter/fill/sort 之前调用。这样 MODEL X 是最终 steer target 覆盖者，
与主干一致。

### 3.3 测试

UT：

- 四轮符号和 `atan2(width,length)`；
- 反馈优先、command fallback、最终 desired fallback；
- 首拍无 D 项；连续拍 D 项；速度上限和静止死区；
- 非 MODEL 不改消息；退出重入清历史；
- 缺失 steer/hub 时补齐且 hub 初始化为零；已有 hub 不改变。

IT：

- FSM 进入 MODEL 后 200 Hz 输出稳定 X 形；
- 切离 MODEL 后恢复活动 chain 的 4WIS 输出；
- `/cmd_vel` 不被 X 形覆盖逻辑修改；
- 对比 `de11145` 的最终 steer 数值和顺序。

## 阶段 4：WB 相对位姿模式

### 4.1 所有权设计

新增窄职责 `WbRelativeFrame`：

- callback context：记录 origin；
- odom callback：更新 relative odom；
- solve thread：取得 relative odom snapshot；
- publish/validator：取得 origin snapshot，用于 goal/path 转 map；
- 内部单锁保护 origin 和 relative state；
- 纯变换函数独立、无 ROS。

不要将四个新字段和 mutex 重新散放进 `MpcController`。

### 4.2 接入

- 参数默认 false；
- `WholeBodyTrajCallback` 按主干时机记录 origin，并通知 WB validator/path publisher；
- coordinator 给 DDR 传全局状态、给 WB 传选择后的全局/相对状态；
- `WbTrajectoryValidator` 发布 whole-body base path 时转回 map；
- `WbChain` 生成参考 path 时转回 map；
- `WbCommandPublisher` world/local 到 base_link 使用相对 yaw；
- `updateFeedbackAndState` 中把 WB goal 转回 map，再进入 chassis deadzone。

### 4.3 测试

UT：

- 原点平移、90°/任意 yaw 旋转、角度跨 ±π；
- global→relative→global 往返；
- path position/orientation 变换；
- velocity 到 base_link 的 relative yaw；
- goal 转 map；
- disabled、无 origin 和重复 origin。

IT：

- 在非零 map 位姿发送同一局部轨迹，输出 path/goal 必须平移旋转正确；
- 两次轨迹之间 origin 更新，不继承上一次；
- 没有 odom 时按主干 fallback 到 global，并产生受控告警；
- relative=false 对 `da32cde` 离线输出零差异；
- relative=true 对 `de11145` 对应场景做 typed 差分。

## 阶段 5：VISERVO robustness

### 5.1 gripper NaN

- WB active-joint builder 将 gripper 与 head 一样视为可丢弃关节；
- VISERVO tick/ref 构建保持相同规则；
- 非 gripper/head 的 NaN 仍按原规则失败，不能扩大豁免范围。

### 5.2 加速度限制

- 发布侧增加 last velocity、last timestamp 和有效标志；
- 保留最终白名单仅 `Waist1_Joint`；
- 关节列表/顺序变化立即重置历史；
- `clearPlan()`、退出 VISERVO、force ownership 切换时重置；
- actual dt 非法时 fallback 到 `wb_dt`，再 fallback 到 `0.01`；
- 速度限幅、加速度限幅、未来位置检查的顺序与主干最终态一致。

### 5.3 测试

UT：

- WB/VISERVO gripper NaN 被丢弃，arm NaN 仍失败；
- Waist1 正反向 `ddq_max` 限制；
- 非白名单关节只做 `dq_max`；
- 首拍、dt fallback、关节 reorder、clear/re-entry；
- 位置风险 fallback 后仍满足 acceleration bound。

IT：

- VISERVO 连续阶跃 IK，验证每拍 `|dq[k]-dq[k-1]| <= ddq_max*dt + tolerance`；
- gripper feedback NaN 时双臂仍持续输出；
- FSM 快速退出/重入不出现旧速度尖峰；
- 与 `de11145` 的 VISERVO archive 差分。

## 阶段 6：机型配置与部署默认值

### 6.1 配置迁移方法

不能整文件覆盖。应生成逐 key 的语义清单，将主干值应用到重构分支当前参数 schema：

- 新功能参数；
- joint limit/geometry/sign 参数；
- gripper effort；
- solve/publish 频率；
- odom topic；
- force 配置；
- 纯注释/格式变化不参与迁移评审。

### 6.2 文件策略

- 新增 `MZ2603_V1.0/controller.yaml`；
- 新增正式 `MZ2501_V1.2/controller.yaml`；
- 建议至少一个发布周期保留 `MZ2501_V1.0` 兼容文件或显式报错迁移提示，不直接静默删除；
- launch 默认值从 MZ2501 改到 MZ2603 单独提交，便于快速回滚。

### 6.3 参数启用顺序

1. 先合入全部参数但保持新功能关闭；
2. MZ2501 V0.5 保持 PD/平滑/force 关闭；
3. MZ2501 V1.2 开启 WB/VISERVO 平滑，Force 保持关闭；
4. MZ2603 首先以 PD + Force processor disabled 启动；
5. 阶段 7 完成后才切换 MZ2603 为 trajectory force + effort enabled；
6. 最后才修改 launch 默认机型。

### 6.4 测试

UT/静态检查：

- 三套 YAML 可解析；
- 每个 YAML key 都有声明和 loader 消费；
- enum、非负值、joint group、重复 joint、限位上下界校验；
- MZ2603 URDF 中包含配置的所有 joint；
- topic 必须是预期的全局/相对名。

IT：

- 每套 robot_version 完成 launch smoke；
- 参数 dump 与预期 manifest 比较；
- `/LIO/global_vehicle` QoS/数据存在性；
- V1.0 兼容策略验证；
- launch 默认值变更单独做部署审批。

## 阶段 7：力控迁移

力控必须拆成多个可验证子阶段，禁止一次性把约 6000 行源码和 Controller 接线合入。

### 7A：依赖与独立库

- 引入 `force_control/config.hpp`、`trajectory_processor.hpp`、`forcectrl_processor.hpp`；
- 建立两个独立 library target；
- 添加 `ament_index_cpp`、Pinocchio、Threads、OSQP v1 依赖；
- 保持 Controller 尚未调用，默认生产行为不变；
- 固定 `OSQPFloat=double` 构建断言；
- 使用测试 URDF，不能让 UT 依赖 `/device_info`。

说明：首轮迁移优先保持主干算法文件原貌并加 characterization test，不在同一阶段拆分
`trajectory_processor.cpp` 的 4000 多行内部实现。后续结构优化另立任务。

### 7B：配置 loader

- 将 ROS 参数声明/解析留在配置边界；
- 算法对象只接收解析后的 value object；
- 对 worker_count、频率、timeout、solver budget、group/joint 重复、limits 和 dynamics mode 做 fail-fast；
- `enabled=false` 时不解析 URDF、不构造 Pinocchio runtime。

### 7C：TrajectoryProcessor 接入 VISERVO

- raw IK 在 legacy validation 前提交；
- raw body state 在 ControllerInbox merge 前提交；
- 建立 trajectory-owned joint set；
- owned joint 从 legacy VISERVO PD 路径剔除；
- `readControlInto` 合并 trajectory output 和 legacy 非 owned joints；
- `BodyCmdAux` 只活一个 publish tick；
- owned joint 缺失时保持 NaN fail-closed，禁止从 last command 补回；
- upper velocity deadzone 和 gripper修正跳过 trajectory-owned joints。

生命周期不能在持有 `WorkChainStateMachine` mutex 时等待 worker 或取得 trajectory 内部锁。建议由
`ControllerCoordinator` 在状态快照后产生 enter/leave edge，锁外调用 `setActive()`。这也修复主干通过
`clearPlan()` 隐式控制生命周期、容易形成锁序耦合的问题，但不得改变进入/退出时机。

### 7D：ForcectrlProcessor 最终后处理

- `BodyStateCallback` 将原始 body state 提交给 processor；
- publish pipeline 在 filter/fill/sort 后调用 processor；
- 验证只改变双臂 effort；
- stale/missing/nonfinite body state 对受控 effort 输出 NaN；
- acceleration frame 缺失时 full dynamics 按主干规则退化为 bias；
- residual compensation 默认关闭；
- disabled 时 body command 必须逐字段不变。

### 7E：力控 UT

配置：

- 合法三机型配置；非法 mode、timeout、worker count、重复 joint、缺 limits、无效 URDF。

TrajectoryProcessor：

- inactive、activate、deactivate、re-entry；
- A（无有效 body）→B（实测保持）→C（新鲜目标跟踪）状态转换；
- stale target、stale body state、部分 group 无效；
- q/dq/ddq/jerk 约束；
- OSQP solved、超时、结构失败、短 fallback、确定性 braking、连续成功恢复；
- 1 worker 与 3 worker 输出一致；
- 析构可唤醒并 join worker；
- 并发 submit/process/setActive stress；
- NaN fail-closed 和 owned joint 顺序。

ForcectrlProcessor：

- disabled 严格 bypass；
- gravity、bias、full dynamics；
- acceleration frame 完整/缺失/错序/NaN；
- body state 缺失、超时和维度错误；
- effort limit clamp；
- 只修改双臂 effort；
- residual disabled 不运行 observer；enabled 时 torque/rate fraction 均受限；
- 左臂/右臂/全臂 domain 的部分可用语义。

### 7F：力控 IT/HIL

- PD 模式对 `da32cde` 输出零差异；
- Force 模式与 `1492b8d` 在相同 URDF/OSQP/输入下做 q/dq/ddq/effort typed 差分；
- VISERVO 进入、退出、快速重入、target timeout、body timeout；
- WB/DDR/IDLE 命令经过 ForcectrlProcessor 时只改变允许的 effort；
- publish loop 50/200 Hz 两种配置下 deadline 和 worker 完成时间；
- ASan/UBSan；并发部分增加 TSan 构建；
- 板端先启用 trajectory backend、关闭 effort；确认稳定后再开启 effort；
- effort 开启前必须有急停、关节限位和台架/HIL 验收，不直接在完整机器人动作场景首测。

### 阶段 7 退出条件

- 不允许以“能编译、节点能启动”作为完成标准；
- 所有 fail-closed、worker 生命周期和 effort 所有权测试通过；
- 真实 URDF hash 与部署机型匹配；
- CPU/RSS/deadline 门禁通过；
- MZ2603 才允许把配置切到 `upper_body_control_mode=force` 和 effort enabled。

## 阶段 8：累计回归与发布验收

### 8.1 UT

- 全量 CTest；
- 新增 target 不得依赖测试顺序；
- 单测总数和覆盖模块写入报告；
- 对核心纯组件生成覆盖率：smoother、relative transform、MODEL X、trajectory planner、force processor。

### 8.2 离线 IT

执行两类差分：

1. **兼容性差分**：所有新功能关闭，candidate 对 `da32cde`；要求除明确的固定输出顺序外零语义差异。
2. **业务差分**：按主干配置启用功能：
   - 非力控场景对 `de11145`；
   - 力控场景对 `1492b8d`。

场景矩阵：

| 场景 | 关键断言 |
|---|---|
| DDR | path/finish/body/cmd_vel、safe publish |
| WB full | MPC、deadband、顺序、终点 |
| WB arm-only | rm cmd_vel 平滑、gripper、hold |
| WB relative | path/goal/map-base 变换 |
| VISERVO PD | 平滑、超时、ddq、FSM |
| VISERVO Force | owned joints、A/B/C、fallback、effort |
| MODEL | X steer、hub 保持、重入 |
| stop | 原 stop 轨迹和状态转换 |
| invalid | NaN、维度错误、未知关节、fail closed |
| IDLE/HOLD | hold anchor 不自跟随、历史不被污染 |

### 8.3 在线 IT 与性能

- 相同真实 bag 做五轮 baseline/candidate 交替先运行；
- CPU 回退不超过 5%；
- RSS 回退不超过 10%；
- topic p95 不超过目标周期 110%；
- deadline miss ratio 不超过 0.5%；
- Force worker 需额外报告每 tick solve p50/p95/p99/max 和 fallback 计数；
- 在线 candidate-vs-candidate 若仍受 DDS 相位影响，只作诊断，不能替代固定 CDR 门禁。

### 8.4 板端矩阵

| 机型 | 必测模式 |
|---|---|
| MZ2501 V0.5 | DDR、WB、VISERVO PD、stop、IDLE hold |
| MZ2501 V1.2 | 平滑、MODEL X、WB relative on/off、gripper |
| MZ2603 V1.0 | 上述全部 + trajectory force + effort + timeout/fail-closed |

## 7. 推荐提交拆分

建议至少形成以下独立提交：

1. `test(migration): stabilize baseline and add feature archives`
2. `feat(publish): add guarded publishing`
3. `feat(command): canonicalize body command publish order`
4. `feat(chassis): add reusable direct cmd velocity smoother`
5. `feat(model): add publish-owned X steer controller`
6. `feat(wb): add relative frame mode`
7. `feat(viservo): tolerate gripper NaN and limit Waist1 acceleration`
8. `config(controller): add V1.2 and MZ2603 parameter sets`
9. `build(force): add isolated force-control libraries and dependencies`
10. `test(force): characterize trajectory and effort processors`
11. `feat(viservo): integrate trajectory-owned force backend`
12. `feat(force): add final effort post-processing`
13. `config(force): enable validated MZ2603 force profile`
14. `launch(controller): switch validated default robot version`
15. `test(migration): close cumulative CDR and performance gates`

不要把配置启用、算法迁移和 launch 默认值改变压进同一个提交。

## 8. 回滚策略

- 安全发布和排序可以按单提交回滚；
- 平滑、相对模式、Force 均必须有运行时配置开关；
- MODEL X 以 FSM 门控，另建议增加独立 enable 参数以便板端快速关闭；
- 保留 MZ2501 V1.0 兼容入口，直到部署清单确认全部升级；
- Force 的一级回滚是配置切回 `upper_body_control_mode=pd`、`forcectrl_processor.enabled=false`；
- 二级回滚是回退 Force integration commits，而不回退已验证的非力控功能；
- 每个阶段保留上一阶段的离线输出和性能报告，回滚后必须重新跑对应 smoke。

## 9. 已知风险与迁移时必须回答的问题

1. 最终业务 oracle 当前缺 Pinocchio，依赖未解决前无法证明 Force 等价。
2. 主干 Force 代码体量大但无随仓 UT，必须先补 characterization，不能直接信任实现。
3. 当前重构 publish history 在最终后处理前记录；Force、MODEL X、sort 都不得无意改变 hold/history 合约。
4. 主干 MODEL X 使用 static 历史；迁移必须改成显式 publish-thread 所有权并验证重入。
5. 主干 relative origin 在校验前更新；是否以后改变属于单独产品决策。
6. MZ2603 把 Force 默认开启，同时 launch 默认机型也改为 MZ2603，部署风险必须分两步释放。
7. `/emergency_stop` 当前仍是 no-op。Force 上板前需要确认外部安全链路；修复急停属于独立工作，不应偷偷混入迁移。
8. Morphilog API 更新是否为运行环境硬依赖尚未证明，应单独构建/启动验证。
9. V1.0→V1.2 是路径级 breaking change，需要部署方确认兼容窗口。

## 10. 完成定义

只有同时满足以下条件，才能认为迁移完成：

- 主干有效功能全部映射到重构架构，没有恢复旧巨型类所有权；
- 新功能关闭时与 `da32cde` 兼容；
- 非力控功能与 `de11145` 的固定输入行为一致；
- 力控功能与 `1492b8d` 的固定输入行为一致或每个有意差异均有批准记录；
- UT、固定 CDR、在线 IT、性能和三机型板端矩阵全部通过；
- 所有配置键、默认值、topic、QoS 和 launch 默认值均有审计清单；
- Force worker、状态切换和 fail-closed 路径有确定性测试；
- 每阶段可独立回滚，并保留测试证据和提交映射。

## 11. 主干非 merge 提交追溯表

下表用于追溯来源，不代表推荐 cherry-pick 顺序。merge 提交只承担分支汇入，未单独作为迁移单元。

| 提交 | 日期 | 原提交说明 | 最终归属/处理 |
|---|---|---|---|
| `9cfa54e` | 08-04 | publish防挂 | 安全发布初版 |
| `2af112c` | 08-05 | 夹爪默认effort 0.015 | 机型配置 |
| `c885030` | 08-05 | mpc_trajectory内部cmd_vel死区 | WB deadband；重构分支已部分具备 |
| `67e2023` | 08-05 | `_` | `publish_debug` 收口并更名为 `safe_publish` |
| `014a20e` | 08-05 | `_` | MZ2501 V1.0 参数增量，按最终 YAML 审计 |
| `0895096` | 08-06 | wbc cmd_vel滤波顺滑 | WB 直通速度 smoother |
| `cf1fdf3` | 08-06 | viservo链路也加入滤波死区 | VISERVO smoother/deadband |
| `e5ba1b1` | 08-06 | `_` | MZ2501 V1.0 平滑参数迭代，只取最终值 |
| `a97dee5` | 08-06 | vla chassis x | MODEL X 初版 |
| `44f679d` | 08-06 | `_` | MZ2501 V1.0 参数迭代，只取最终值 |
| `89dad61` | 08-06 | `_` | MODEL X 行为迭代 |
| `d43f966` | 08-06 | 修复Vla底盘x | MODEL X 反馈/PD修复和 V1.x 平滑启用 |
| `028d66c` | 08-07 | `_` | 参数/诊断迭代，按最终树归并，不独立迁移 |
| `2109812` | 08-09 | Vla x_steer需求 | MODEL X 最终需求和分析工具更新 |
| `d0cc07d` | 08-13 | 夹爪反馈nan可drop | WB/VISERVO gripper NaN 例外 |
| `59c6a6c` | 08-17 | 输出顺序固定 | canonical `/body_cmd` 顺序 |
| `9d5566f` | 08-29 | add MZ2603 V1.0 configuration | 新机型配置初版 |
| `09e8786` | 09-02 | 底盘滤波yaw加速度放开 | 三机型 `max_domega` 参数更新 |
| `67d2400` | 09-05 | 更新参数 | MZ2501 V1.x 参数更新 |
| `ef8a95e` | 09-05 | update controller settings | MZ2603 参数更新 |
| `e2b2980` | 09-07 | 改了相对模式待测试 | WB relative mode 初版 |
| `0157f0e` | 09-07 | 可视化 | relative path 转回 map |
| `0f37071` | 09-07 | 修复朝向错误，默认使用绝对位姿 | relative yaw 修复，默认关闭 |
| `96425dc` | 09-07 | viservo加上加速度限制 | VISERVO ddq limit 初版 |
| `dd2fe48` | 09-08 | update MZ2603 MPC joint limits | MZ2603 限位更新 |
| `ef5f013` | 09-08 | 更新腰1控制参数 | MZ2501 V1.x Waist1 参数 |
| `43bb8bb` | 09-08 | sync MZ2603 board joint limits | MZ2603 板端限位同步 |
| `80465dc` | 09-11 | viservo链路加速限制白名单机制 | ddq limit 最终仅 Waist1 |
| `3535c93` | 09-12 | use global vehicle odometry topic | `/LIO/global_vehicle` |
| `f1bd2b4` | 09-15 | integrate force control into demo express | Force trajectory、effort、构建和日志接口 |
