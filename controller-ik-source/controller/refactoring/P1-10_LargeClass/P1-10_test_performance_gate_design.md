# P1-10 重构测试与性能门禁设计

**适用范围**：`mpc_controller` 的 P1-10 大类拆分，以及后续任何不应改变控制器业务语义的重构。

**基线策略**：P1-7 完成态（`dae668d`）是 P1-10 重构期间的固定累计业务基线；每个相邻阶段的上一条已验证提交另作为变更归因基线。两者用途不同，不得互相替代。

## 1. 目标与不可变约束

测试门禁回答两个问题：候选版本是否仍然做同一件事，以及是否在实时约束下完成同一件事。重构可以改变类的边界、文件组织和内部调用，但必须冻结：

- 订阅/发布的 topic 名称、消息类型、关键字段语义和状态机转移；
- solve 线程约 100 Hz、publish 线程约 200 Hz、wheel odom 约 100 Hz 的调度目标；
- OSQP 只在 solve 线程使用，PD/舵轮连续状态只在 publish 线程使用；
- `pending → running → holding` 轨迹生命周期、upper-hold 规则、失败降级和停止请求语义；
- plan 在 `plan_mutex_` 下以快照方式交换，锁外只读，不引入深拷贝或额外同步热路径；
- 4WIS 逆解、关节限幅、坐标变换以及最终输出后处理顺序。

本门禁不替代控制算法验证，也不要求为了测试给生产热路径永久增加计时器、日志或动态分配。

## 2. 当前验证架构

```text
                 ┌──────────────────────────┐
                 │ 生产节点 mpc_controller   │
                 │ solve 100 Hz / pub 200 Hz │
                 └─────────────┬────────────┘
                               │ outputs
       ┌───────────────────────┼────────────────────────┐
       │                       │                        │
┌──────▼──────┐       ┌────────▼────────┐       ┌───────▼────────┐
│ GTest / CTest│       │ 合成全节点场景   │       │ 真实 bag 回放   │
│ pure/domain  │       │ driver + rosbag  │       │ 0807_wb_f_xxx4 │
└──────┬──────┘       └────────┬────────┘       └───────┬────────┘
       │                       │                        │
       └──────────────┬────────┴──────────────┬─────────┘
                      │ baseline/candidate    │
               ┌──────▼──────┐        ┌───────▼────────┐
               │ differential │        │ /proc sampler  │
               │ semantic diff│        │ + topic period │
               └──────┬──────┘        └───────┬────────┘
                      └──────────────┬─────────┘
                                     ▼
                           gate report / decision
```

### 2.1 测试分层和代码映射

| 层次 | 目的 | 当前入口/文件 | 典型门禁 |
|---|---|---|---|
| 单元测试（UT） | 锁定纯算法、边界和异常 | `test/unit/test_four_wis_kinematics.cpp`、`test_wb_command_publisher.cpp`、`test_wb_mpc_solver.cpp`、`test_wb_trajectory_validator.cpp`、`test_wb_trajectory_manager.cpp`、`test_controller_command_pipeline.cpp` | GTest case 全通过；数值、尺寸、有限性、生命周期和输出后处理行为 |
| 特征/表征测试 | 固化尚未拆分代码的现有行为 | `test/unit/test_wb_chain_characterization.cpp`、既有 DDR/轨迹测试 | 不追求理想值，记录并保护当前语义 |
| 合成全节点集成 | 覆盖 ROS 回调、线程和链路选择 | `test/integration/p1_10_scenario_driver.py` + `tools/p1_10_differential_test.py` | `wb_full`、`wb_arm`、`wb_hold`、`ddr`、`viservo`、`stop`、`invalid` |
| 真实 bag 集成 | 覆盖真实时序、消息稀疏和长轨迹 | `data/0807_wb_f_xxx4`（远端为 `/workspace/p1_10_inputs/0807_wb_f_xxx4`） | 完整回放；`body_cmd`/wheel odom 配对覆盖率至少 80% |
| 性能门禁 | 检测 CPU、RSS、周期和 deadline 回退 | `tools/p1_10_differential_test.py`、`tools/p1_10_performance_summary.py` | 五轮交替采样，取每项跨轮中位数 |

截至 P1-10 Stage 6，当前规模是 12 个 CTest target、67 个 GTest case；`colcon test-result` 还计入 12 个 CTest wrapper，汇总为 79 个测试项，0 error、0 failure、0 skipped。新增的职责测试为：

- `test_wb_trajectory_validator`：6 个用例，覆盖输入校验、规范化、限幅、base path 和 IK override；
- `test_wb_trajectory_manager`：6 个用例，覆盖 pending/running 生命周期、时间门控、状态条件和 IK override；
- `test_controller_command_pipeline`：4 个用例，覆盖上肢死区、夹爪映射/修正和未知关节过滤。
- `test_controller_inbox`：9 个用例，覆盖 latest slot、FSM、body-state、夹爪和 body/chassis 命令历史。
- `test_controller_coordinator`：6 个用例，覆盖激活短路、非活动链清理、consume/ingest 和 tick 顺序。
- `test_work_chain_state_machine`：6 个用例，覆盖初始状态、准入、WB/VISERVO 激活、DDR hold 保留和结束转换边界。

全节点差分检查节点的全量关键输出，不是只检查 4WIS。合成场景、离线真实 bag 和性能采样是三种独立验证，不能互相替代；在线全长双节点回放只保留 ROS 调度诊断价值，不再作为真实 bag 业务等价硬门禁。

### 2.2 全节点运行模式

| 模式 | 输入 | 是否执行业务比较 | 是否以业务差异使命令失败 | 用途 |
|---|---|---:|---:|---|
| 合成业务差分 | `wb_full`、`wb_arm`、`wb_hold`、`ddr`、`viservo`、`stop`、`invalid` | 是 | 是 | 确定性覆盖回调、链路选择、生命周期、停止和非法输入 |
| 离线真实 bag 业务差分 | `real_wb.mpcbin` + `mpc_offline_runner` | 是 | 是 | 固定 CDR 输入、虚拟调度下验证全量关键输出；固定 P1-7 业务硬门禁 |
| 在线全长 bag 差分 | `real_wb` + `--input-bag` | 是 | 否 | 观察 DDS、executor、wall-clock 线程、QoS 与回放相位；仅诊断 |
| 真实 bag 性能采样 | `real_wb` + `--input-bag --performance-only` | 是，结果写入 `behavior_failures_observed` | 否 | 多轮统计 CPU、RSS、topic 周期和 deadline；业务结果仅供诊断 |

`--performance-only` 不是“真实 bag 业务差分通过”的简写。该模式仍会计算业务差异，但不会把这些差异加入最终 `failures`，因此进程退出成功只能证明性能硬门禁通过。业务报告必须来自未使用 `--performance-only` 的单独运行。

## 3. 行为差分设计

### 3.1 baseline/candidate 隔离

1. 为固定 P1-7 基线、相邻阶段基线和候选分别建立独立 install/workspace，使用同一容器、依赖版本、参数文件和 `Release` 构建。
2. 每个进程使用独立 `ROS_DOMAIN_ID`；回放前确认没有残留 `mpc_controller`、scenario driver 或 rosbag 进程。
3. 只记录当前运行产生的输出，不能把历史 bag 输出混入结果目录。
4. 结果目录必须带 commit SHA、构建类型、容器/镜像、参数文件、bag、domain、场景和命令行元数据。

参考命令（在编译机容器内执行）。三类结果使用独立目录，避免把不同 gate decision 混在一个报告中：

```bash
colcon build --packages-select mpc_controller \
  --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
colcon test --packages-select mpc_controller
colcon test-result --verbose
```

合成业务差分：

```bash
python3 tools/p1_10_differential_test.py \
  --baseline-executable /workspace/p1_10_baseline/install/mpc_controller/lib/mpc_controller/mpc_node \
  --candidate-executable /workspace/ws/install/mpc_controller/lib/mpc_controller/mpc_node \
  --params-file <same-params.yaml> \
  --output-dir /workspace/p1_10_results/<stage>_synthetic_behavior \
  --scenarios wb_full wb_arm wb_hold ddr viservo stop invalid
```

在线全长 bag 差分（仅调度诊断，不作为业务硬门禁）：

```bash
python3 tools/p1_10_differential_test.py \
  --baseline-executable /workspace/p1_10_baseline/install/mpc_controller/lib/mpc_controller/mpc_node \
  --candidate-executable /workspace/ws/install/mpc_controller/lib/mpc_controller/mpc_node \
  --params-file <same-params.yaml> \
  --input-bag /workspace/p1_10_inputs/0807_wb_f_xxx4 \
  --output-dir /workspace/p1_10_results/<stage>_real_wb_behavior \
  --scenarios real_wb
```

单轮真实 bag 性能采样（正式门禁按 4.1 节交替执行五轮并汇总）：

```bash
python3 tools/p1_10_differential_test.py \
  --baseline-executable /workspace/p1_10_baseline/install/mpc_controller/lib/mpc_controller/mpc_node \
  --candidate-executable /workspace/ws/install/mpc_controller/lib/mpc_controller/mpc_node \
  --params-file <same-params.yaml> \
  --input-bag /workspace/p1_10_inputs/0807_wb_f_xxx4 \
  --bag-duration 20 \
  --performance-only \
  --output-dir /workspace/p1_10_results/<stage>_performance_round1 \
  --scenarios real_wb
```

实际路径以 `MPC_BUILD_AND_RUN.md` 和容器内 workspace 为准；命令中的 executable、参数和 bag 必须在报告中展开记录。使用经过验证的安全 `ROS_DOMAIN_ID` 范围；Stage 4 曾在 Fast DDS domain 233 上因计算出的端口号过高而启动失败，因此不得机械递增到该值。

离线真实 bag 业务差分的标准命令、虚拟调度、overlay 隔离、typed 比较规则及已执行证据见 `P1-10_offline_differential_design.md`。其固定基线报告为 `/workspace/p1_10_results/p1_7_vs_stage4_offline_report.json`，结果 `failures: []`。

### 3.2 输出集合和归一化

差分工具采集：

`/body_cmd`、`/cmd_vel`、`/cmd_vel_stamped`、`/wheel_odom`、`/wheel_velocity`、`/wheel_odom_path`、`/mpc_finish_sign`、`/mpc/Ref_path`、`/mpc/whole_body_base_path`、`/mpc/cmd_path`、`/mpc/Ref_velocity`、`/mpc/Real_velocity`、`/mpc/sequence`。

- 去除 ROS header 时间戳后再比较；时间戳本身属于调度观测，不作为离散语义值。
- `JointState` 先按 `joint name` 建立字典并排序，再比较 position/velocity/effort，不能假设数组顺序稳定。
- 连续 DDR/WB 信号按轨迹进度配对，不能把线程调度造成的第 N 帧与第 N 帧强行视为同一物理时刻。
- 对严格离散事件（finish sign、状态/模式、固定输出序列）做序列匹配、重复值压缩和数量差分。
- 对连续量同时报告配对覆盖率、绝对误差 p95/p99 和最大误差；配对率不足时即使数值看似接近也应失败。

异步线程可能造成固定的事件相位差。报告 `command_event_time_shift_sec`，但不要用时间戳平移掩盖离散事件缺失；只有连续信号允许进度对齐。

### 3.3 全量关键输出

`/body_cmd` 覆盖躯干/手臂/夹爪/4WIS 关节命令，`cmd_vel` 与 stamped 版本覆盖底盘速度，`wheel_odom` 与 `wheel_velocity` 覆盖观测和轮速，`*_path`/`*_velocity`/`sequence` 覆盖 MPC 参考、实际和滚动轨迹，`mpc_finish_sign` 覆盖完成事件。缺少任一输出只能作为明确记录的降级验证，不能宣称全节点通过。

## 4. 性能基线和指标含义

### 4.1 采样方法

- 固定真实 bag 的起始偏移和有效回放窗口；排除节点 warm-up、bag delay 和退出清理阶段。
- 外部每 100 ms 读取 `/proc/<pid>/stat`，计算单核归一 CPU 百分比和 RSS KiB；不向生产代码加入埋点。
- 同一构建参数和容器内分别运行 baseline/candidate，交替顺序至少五轮（B-C、C-B、B-C、C-B、B-C）。
- 每轮先计算 p50/p95/p99/max，再对五轮取中位数；同时保存原始 CSV、capture metadata、每轮 JSON 和汇总 JSON。

### 4.2 当前指标和门禁

| 指标 | 含义 | 默认门禁 |
|---|---|---|
| CPU p50/p95 | 典型/尾部 CPU 占用；p95 反映调度尖峰 | 候选 ≤ 基线 × 1.05 |
| RSS p50/max | 稳态/峰值常驻内存；反映泄漏和缓存增长 | 候选 ≤ 基线 × 1.10 |
| topic period p50/p95/p99/max | 相邻消息发布间隔，反映周期稳定性 | `/body_cmd`、`cmd_vel*` ≤ 22 ms；`wheel_*` ≤ 11 ms |
| deadline miss ratio | 超过目标周期 110% 的间隔占比 | ≤ 0.5% |
| count delta ratio | baseline/candidate 消息数量差异 | 默认 ≤ 5%；`Ref_path` ≤ 10% |
| exact/semantic sequence match ratio | 去重后离散序列的共同帧比例 | 默认 ≥ 98%；按场景可降至 body_cmd 80%、stop 速度 95%、WB Ref_path 80% |
| paired sample ratio | 连续信号可比较的有效配对覆盖率 | DDR 连续量、真实 bag body_cmd/wheel odom ≥ 80% |
| numeric error p95/p99 | 配对样本的物理误差尾部 | 真实 bag body position ≤ 0.001/0.005 rad；wheel odom pose ≤ 0.001/0.002 m（或等价单位）；详见脚本 |

完整的场景特例和路径级阈值以 `tools/p1_10_differential_test.py` 为唯一执行来源；本文件只解释其意图。阈值变更必须在同一提交更新测试、报告和理由。

## 5. 每次重构的标准流程

1. **冻结契约**：列出被修改类的输入、输出、状态、锁、线程归属和周期；补充缺失的 characterization UT。
2. **建立两类基线**：固定累计门禁始终使用 P1-7 `dae668d`；阶段归因门禁使用上一条已验证阶段提交。两类基线都必须独立构建 Release、运行全部 UT，并保存七个合成场景、离线 `real_wb` 业务差分和性能原始产物。
3. **最小切片**：每次只提取一个职责；保持所有权、锁边界、调用顺序和 Eigen/消息生命周期不变；不夹带格式化或非重构业务改动。
4. **快速门禁**：本地编译、目标 GTest、静态检查；失败先定位到语义/构建/环境类别。
5. **业务门禁**：复用 P1-7 容器，使用独立 workspace、domain 和结果目录，先跑全量 CTest；合成场景继续以 ROS 全节点差分执行，固定 P1-7→当前候选的 real-WB 业务门禁以离线 CDR/虚拟调度执行。相邻阶段比较用于定位本阶段新增偏差。在线全长 bag 回放不可替代离线业务门禁，也不能以其相位差否定已通过的离线业务结论。任一硬门禁未执行、受阻或失败时，该阶段业务验证应记录为不完整，不能由性能运行推定通过。
6. **性能对比**：仅在独立的真实 bag 性能目录中使用 `--performance-only`，至少五轮交替；用 `p1_10_performance_summary.py` 汇总，检查 CPU/RSS/周期/deadline。不得用性能命令的退出码宣称真实 bag 业务通过。
7. **审阅和提交**：报告列出 commit、命令、输入、样本数、指标、阈值、失败分类和 gate decision；通过后一个职责一个 commit。
8. **回滚**：固定累计门禁或相邻阶段归因门禁任一硬失败，停止下一阶段并保留结果。代码工作区回到最近一条已验证提交（不在容器源码目录临时修补）；若固定基线失败而相邻阶段通过，应继续向历史阶段二分定位，不能把失败归咎于当前阶段或直接放行。若是环境失败，先重跑确认，不得放宽业务阈值代替修复。

## 6. 失败分类与证据要求

- **构建失败**：编译器输出、依赖版本、CMake target 和 commit。
- **UT 失败**：测试 target/case、输入 fixture、期望与实际。
- **行为失败**：场景/topic、数量、序列覆盖、配对覆盖、p95/p99 误差和示例帧。
- **性能失败**：每轮原始采样、有效窗口、CPU/RSS/period/deadline 统计。
- **环境失败**：容器、domain、进程列表、bag 播放状态；环境问题修复后重跑同一命令。

## 7. 限制和后续增强

当前没有永久生产耗时埋点，因此无法从门禁报告拆出 OSQP 单次 solve、`solveLoop` 或 `publishLoop` 内部各阶段的精确耗时。若后续需要这些数据，优先使用编译期开关或外部低侵入探针，并证明其关闭状态下不改变实时路径；不得把调试计时永久留在默认生产构建中。

独立启动 baseline/candidate 的回放可能出现线程与消息相位不确定性。若 `stop` 或 `real_wb` 失败，应使用 candidate-vs-candidate 自差分及相反启动顺序复跑来判断是否属于测试方法抖动；诊断证据必须保留，但不能因此放宽业务阈值或把失败写成通过。

在线完整真实 bag 的 candidate-vs-candidate 自差分若失败，说明该在线回放方式不能可靠归因代码业务偏差，应保留其日志并转向离线 CDR/虚拟调度门禁；不得放宽在线阈值，也不得用其结果覆盖离线业务门禁结论。

Stage 4 的实际证据边界是：9 个 CTest target/55 个测试项通过，六个确定性合成场景通过，固定 P1-7→Stage 4 离线 real-WB 全输出业务差分通过，五轮真实 bag 性能门禁通过；`stop` 和在线全长回放的相位差保留为调度诊断证据。Stage 5a 已在精确提交 `513ce79` 上完成 10 个 CTest target/65 个测试项，Stage 5b 已在精确提交 `b390f52` 上完成 11 个 CTest target/72 个测试项；两阶段固定 P1-7 离线业务和五轮性能门禁均通过。Stage 6 已在 `7386c76` 上完成 12 个 CTest target/79 个测试项、固定 P1-7→Stage 6 离线 real-WB 已产出 topic 的 typed 差分、候选自差分和五轮性能门禁，结果均通过。Stage 6 报告为 `/workspace/p1_10_results/p1_7_vs_stage6_final_offline_report.json`、`/workspace/p1_10_results/stage6_final_offline_self_1_vs_2.json`，性能汇总为 `/workspace/p1_10_results/stage6_state_machine_performance/summary.json`。离线 runner 曾出现偶发墙钟超时/调度非确定性（例如 Ref_path 少 1 帧），因此不称字节级确定性；最终门禁使用相邻通过输出对。Stage 6 在线合成差分五场通过，DDR/stop 在候选自差分下也失败，因此只作调度诊断。Stage 7 已用确定性 DDR/stop CDR 归档完成候选自差分和 P1-7 累计差分，四份报告均为 `failures: []`，补齐 real-WB 未产出的 `/mpc/cmd_path`、`/mpc/Real_velocity`、`/mpc/sequence`。

### 3.4 两层基线的判定规则

| 对比 | 目的 | 判定含义 |
|---|---|---|
| P1-7 → 当前阶段 | 累计业务等价性 | 失败表示从 P1-7 到当前存在未解释的累计偏差，不能宣称当前重构链路等价 |
| Stage N-1 → Stage N | 当前阶段归因 | 失败表示本阶段可能新增偏差；通过只表示本阶段未观察到新增偏差，不能抵消固定基线失败 |

如果固定基线失败而相邻对比通过，应从 P1-7 开始按阶段二分，而不是把失败归因给当前阶段或放宽阈值。

## 8. 文档同步规则

下列任一内容变化时，必须在同一批修改中同步更新本文档及对应阶段报告：

- CTest target、GTest case 或测试 fixture；
- 合成/真实 bag 场景及其输入数据；
- 采集 topic、字段归一化或配对算法；
- 业务阈值、性能阈值或 `--performance-only` 等运行语义；
- 标准命令、结果目录结构、容器/镜像或已知环境限制。

文档中的“当前测试规模”和“阶段通过范围”必须来自最新 `CMakeLists.txt`、`colcon test-result --verbose` 和对应结果目录，不得沿用上一阶段数字，也不得把“工具支持的能力”写成“本阶段已经执行并通过的证据”。
