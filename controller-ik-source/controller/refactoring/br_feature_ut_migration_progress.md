# `br_feature_ut` 迁移进度日志

## 1. 使用规则

本文件是 `br_feature_ut` → `0918-merged` 迁移的唯一进度账本。详细设计与阶段要求见
[`br_feature_ut_migration_plan.md`](br_feature_ut_migration_plan.md)。

每次迁移提交或验证运行后，都必须在同一工作回合更新本文件。记录必须包含：

- 日期、执行人和阶段；
- 迁移前后提交；
- 实际改动范围；
- UT/IT 的完整命令、结果和报告路径；
- 输入 archive/bag/URDF/config hash；
- 与 baseline/oracle 的差异；
- 新增风险、遗留问题和回滚点。

状态只允许使用：

- `NOT_STARTED`：尚未修改生产代码；
- `IN_PROGRESS`：已有实现或测试工作，但阶段门禁尚未全部通过；
- `BLOCKED`：存在明确外部依赖或连续无法解决的门禁；
- `DONE`：实现、UT、IT、累计回归和证据全部完成。

禁止使用“基本完成”“代码完成、测试待补”等模糊状态。没有通过 UT 和 IT 的阶段不能标记为 `DONE`。

## 2. 当前基线

| 项目 | 当前值 |
|---|---|
| 最后更新时间 | 2026-09-20 |
| 当前工作分支 | `0918-merged` |
| 当前目标提交 | `da32cde` |
| 共同祖先 | `9dc57af` |
| 非力控 oracle | `de11145` |
| 最终 Force oracle | `1492b8d` |
| 等价 main tree | `1284666` |
| 当前生产代码迁移 | 阶段 7 本地实现/UT/IT 已完成；阶段 8 本地累计验收通过，外部 HIL/板端门禁待执行 |
| 当前工作区既有未跟踪文件 | `test/离线CDR差分测试链路说明.md`，不属于本迁移日志 |

## 3. 总体状态

| 阶段 | 状态 | 实现提交 | UT | IT | 累计回归 | 当前结论 |
|---|---|---|---|---|---|---|
| 0 基线与测试基建 | `DONE` | `5073983` | 15/15 targets | 三套 oracle + 5 新 archive | 8 份 self-diff 通过 | 真实 URDF 延后为阶段 7 强制前置 |
| 1 安全发布与固定顺序 | `DONE` | `5073983` | 16/16 targets | safe publish + strict order 通过 | real-WB 与 `de11145` DDR 通过 | `da32cde` DDR 1 帧 waiver 已归因 |
| 2 WB/VISERVO 速度平滑 | `DONE` | `936243f` | 18/18 targets，115 cases | WB/VISERVO 链路通过 | `de11145` 三场景波形通过 | V0.5 off、V1.0 on，可独立回滚 |
| 3 MODEL X 舵轮 | `DONE` | `d4b272b` | 19/19 targets，122 tests | MODEL/MOTION/MODEL 通过 | `de11145` 全字段零差异 | V0.5 off、V1.0 on，可独立回滚 |
| 4 WB 相对位姿 | `DONE` | `c4e3043` | 20/20 targets，128 tests | repeated-origin/no-odom/disabled 通过 | `de11145` p99 门禁通过 | 默认 off，可独立回滚 |
| 5 VISERVO robustness | `DONE` | `5ee8964` | 专项通过 | VISERVO/NaN/重入通过 | 21/21 targets，135 cases | 文档 checkpoint `0c7747f` |
| 6 机型配置与部署 | `DONE` | `1f71739`, `9486129` | schema/URDF 通过 | 4/4 显式 profile launch 通过 | 22/22 targets，135 cases | 默认值后续以独立提交切换 |
| 7 Force 迁移 | `IN_PROGRESS` | `913d194`..`e8823f3` | Force 专项 22 cases 通过 | VISERVO Force + 5-profile smoke 通过 | 26/26 targets，139 cases | 本地门禁通过；Force typed diff、同构 sanitizer、HIL/板端性能待执行 |
| 8 最终累计验收 | `IN_PROGRESS` | `e439d71` | 全量通过 | 默认 launch 通过 | 26/26 targets，139 cases | 本地收口完成；真实 bag 五轮与三机型板端矩阵待执行 |

## 4. 已完成调研记录

### 2026-09-18：架构与主干增量调研

状态：`DONE`（仅调研工作，不代表阶段 0 完成）

完成内容：

- 确认共同祖先为 `9dc57af`；
- 确认重构目标为 `0918-merged@da32cde`；
- 确认来源为 `br_feature_ut@1492b8d`；
- 验证 `1492b8d` 与 `main@1284666` tree hash 均为
  `dcdf05b73794c6a049c92411bd2774904c50fc6e`；
- 将 30 个非 merge 提交归类为安全发布、速度平滑、MODEL X、输出顺序、相对模式、
  VISERVO 限制、配置和 Force；
- 完成目标架构落点、阶段顺序、UT/IT、性能和回滚方案。

只读检查命令：

```bash
git log --reverse 9dc57af..1492b8d
git diff --stat 9dc57af..1492b8d
git diff --name-status 9dc57af..1492b8d
git diff --quiet 1284666 1492b8d
```

结论：不能直接 cherry-pick；必须按重构架构重新落位，并使用 `de11145`/`1492b8d` 分别作为
非力控/力控行为 oracle。


### 2026-09-18：重构 playbook 与离线 CDR 交接材料复核

状态：`DONE`（流程设计复核）

已完整复核 `mpc-refactoring-playbook.html`、两份 `离线CDR差分测试链路说明.md`，以及
`skills/ros2-refactoring-gates` 的 gate metrics/recovery 规则。两份 CDR 交接文档 SHA-256 均为
`5c3fffbef3d9244c19ca0a5fbc54d4fc3b66ee329c579a00218aa4f59d7e4723`，内容一致。

据此已更新迁移计划：区分固定兼容基线、业务 oracle、相邻归因基线；固定从 GTest 到在线诊断的
门禁顺序；限定离线 seam 只进入临时归档树；要求新测试记录契约、注册、依赖与 fixture hash；
在线全长回放存在自差分波动时只作调度诊断；补充完整发布顺序和 exit marker 规则。

## 5. 阶段详细日志

## 阶段 0：基线与测试基建

状态：`DONE`（Force 数值/HIL 的真实 URDF 门禁保留到阶段 7 入口）

### 已执行

1. 现有重构 build 的失败 target 复跑：

```bash
ctest --test-dir \
  /home/echo/workspace/Hotel_dipan/CODE/REAL_Robot/controller_reconstruction_0909/build/mpc_controller \
  --rerun-failed --output-on-failure
```

结果：首次失败。`test_wb_trajectory_validator` 共 6 个 case，5 通过、1 失败：

```text
WbTrajectoryValidatorTest.ExpandsSinglePointToPredictionHorizon
actual difference = 1.000000082740371e-9
tolerance         = 1e-9
```

分类：既有测试浮点/纳秒量化边界，生产行为尚未发现异常。

2. 时间量化断言已按 ROS `sec/nanosec` 表示改写，仅修改测试，不修改生产逻辑。当前工作树重新编译后：

```text
100% tests passed, 0 tests failed out of 15
```

3. 已建立三个固定源码 workspace，分别拥有独立的 `build/install/log`：

```text
/home/echo/workspace/Hotel_dipan/CODE/REAL_Robot/controller_migration_phase0/baseline_da32cde
/home/echo/workspace/Hotel_dipan/CODE/REAL_Robot/controller_migration_phase0/nonforce_de11145
/home/echo/workspace/Hotel_dipan/CODE/REAL_Robot/controller_migration_phase0/force_1492b8d
```

4. `da32cde` 干净归档从零构建成功，并复现唯一已知的纳秒断言失败；其余 target 通过。这证明测试修正针对固定基线中的既有测试边界，而非隐藏生产回归。

5. `de11145` 从零构建成功；其唯一 CTest target、3 个底层 GTest case 全部通过。

6. `1492b8d` 首次配置稳定失败于缺少 Pinocchio。随后使用不写入系统目录的本地依赖 overlay：

```text
Pinocchio 4.1.0
Coal 3.0.3
EigenPy 3.13.0
URDFDOM 4.0.2 / headers 1.1.3
```

Force oracle 随后从零构建成功；其唯一 CTest target、3 个底层 GTest case 全部通过。

环境为 ROS Jazzy、GCC/G++ 13.3.0、CMake 3.28.3、Release。Pinocchio/Coal deb SHA-256 分别为
`340107301e1b678819e53f5ca2b30acfe70177b6b52ff177f86607f3129af690`、
`9dba1eee2cb16ee231c6e4ac07b8cf032dd504a7715e19423f14f41cafe4400b`；`libosqp.so` 与
`libmorphilog.a` SHA-256 分别为 `948265d9a200b21857d908fb08874cd518540534ebefd223d8f2e235d3c7f268`、
`c50ec33b653e5517a399dd1d91a8abf0757ce3f99866164bd517a775203b7199`。

7. 按交接流程由 `da32cde` 精确 `git archive` 生成临时 offline overlay；生产源码未保留测试 seam。
   Harness SHA-256 为 `808e76b6d7b1de5cf9e9b9d49e9fbd1aeb3f1a7d8c0fecd488107b66811c068c`，
   runner SHA-256 为 `cd357382784c76bdc6f87e04ca83ef2ae03819d3e1ab84c843b2dd9d4ecc4f92`。
   DDR、stop、real-WB 均运行两次并通过 typed 自差分，三份报告均为 `failures: []`；报告已归档到
   [`br_feature_ut_migration_evidence/stage0/`](br_feature_ut_migration_evidence/stage0/README.md)。

8. 新增并冻结 VISERVO、MODEL X static hold、WB relative、gripper NaN、Force 五份确定性输入 archive。
   新增 `test_mpc_deterministic_scenarios`，7 个结构 case 覆盖时间单调、连续反馈、关键事件和 hash
   可重复性。五份 archive 在 `da32cde` runner 上的最终 typed self-diff 均为 `failures: []`。
   动态 MODEL X 初版夹具暴露的两份相位失败报告也保留为诊断证据，未通过放宽门限掩盖。

9. 本机与两个仓库均不存在设备侧 `/device_info/robot_description.urdf`。阶段 0 不伪造部署 URDF：
   非 Force 阶段可继续；阶段 7 开始 Force 数值差分/HIL 前，必须取得 MZ2603 真实 URDF 并固定 hash。

### 阶段 0 待办

- [x] 以测试专用改动修复时间断言，不修改生产逻辑（尚未提交）；
- [x] 重跑当前 14 个 CTest target；
- [x] 建立 `da32cde`、`de11145`、`1492b8d` 三个独立 workspace；
- [x] 补齐 Pinocchio/OSQP/Morphilog 构建环境；
- [x] 记录工具链与构建依赖版本/hash；
- [ ] 固定三机型真实 URDF 并记录 hash（外部设备资产；阶段 7 强制前置条件）；
- [x] 新增 VISERVO、MODEL、relative、gripper NaN、Force 输入 archive；
- [x] 执行 baseline DDR/stop/real-WB 自差分；
- [x] 归档现有 CTest XML、build log、input manifest 和自差分报告；

### 阶段 0 UT

| 用例/target | 命令 | 结果 | 报告 |
|---|---|---|---|
| 当前全量 CTest | `ctest --test-dir build/mpc_controller --output-on-failure` | `PASS: 15/15 targets` | 当前 build CTest XML |
| 时间 sec/nanosec 量化 | `test_wb_trajectory_validator` | `PASS: 6/6 cases` | `build/mpc_controller/test_results/...` |
| 配置 loader smoke | `test_controller_parameter_loader` | `PASS` | `build/mpc_controller/test_results/...` |
| 确定性场景结构 | `test_mpc_deterministic_scenarios` | `PASS: 7/7 cases` | 当前 CTest target |

### 阶段 0 IT

| 场景 | baseline | candidate | 结果 | 报告 |
|---|---|---|---|---|
| `da32cde` DDR 自差分 | `da32cde` run 1 | `da32cde` run 2 | `PASS: 11 topics` | `stage0/da32cde_ddr_self_report.json` |
| `da32cde` stop 自差分 | `da32cde` run 1 | `da32cde` run 2 | `PASS: 10 topics` | `stage0/da32cde_stop_self_report.json` |
| `da32cde` real-WB 自差分 | `da32cde` run 1 | `da32cde` run 2 | `PASS: 10 topics` | `stage0/da32cde_real_wb_self_report.json` |
| VISERVO 自差分 | `da32cde` run 1 | `da32cde` run 2 | `PASS: 8 topics` | `stage0/da32cde_viservo_self_report.json` |
| MODEL X static 自差分 | `da32cde` run 1 | `da32cde` run 2 | `PASS: 10 topics` | `stage0/da32cde_model_x_self_report.json` |
| WB relative 自差分 | `da32cde` run 1 | `da32cde` run 2 | `PASS: 10 topics` | `stage0/da32cde_wb_relative_self_report.json` |
| gripper NaN 自差分 | `da32cde` run 1 | `da32cde` run 2 | `PASS: 10 topics` | `stage0/da32cde_gripper_nan_self_report.json` |
| Force 输入/调度自差分 | `da32cde` run 1 | `da32cde` run 2 | `PASS: 8 topics` | `stage0/da32cde_force_input_self_report.json` |
| 非力控 oracle build/test | `de11145` | — | `PASS: build + 3 GTest` | 独立 workspace `log/` 与 CTest XML |
| Force oracle build/test | `1492b8d` | — | `PASS: build + 3 GTest` | 独立 workspace `log/` 与 CTest XML |

### 阶段 0 退出检查

- [x] UT 全部通过；
- [x] 阶段 0 IT 全部通过；
- [x] 三个 workspace 无交叉 build/install 污染；
- [x] 输入和依赖 hash 已记录（真实 URDF 明确作为阶段 7 外部门禁）；
- [x] 当前已完成门禁报告已归档。

---

## 阶段 1：安全发布与固定输出顺序

状态：`DONE`

### 实现记录

- 提交：`5073983`（阶段 0 基建与阶段 1 的联合可回滚 checkpoint）。
- 改动：新增窄 ROS I/O 边界 `safe_publish.h`；所有生产 publish call site 已迁移，源码审计只剩
  `safe_publish.h` 内部一个真正的 `publisher->publish()`。新增 `kBodyCmdPublishJointOrder`，排序位于
  filter/fill 之后并由 `ControllerCommandPipeline` 执行。
- 热路径：未照搬主干每拍构造 `unordered_map/unordered_set` 的版本；当前使用一次性 canonical rank
  表和 publish-thread-owned scratch，保留首个重复项、未知尾项和缺数组 NaN 语义。
- 回滚点：删除 safe-publish 包装并移除 `sortForPublish()` 调用；未改 topic/QoS/参数 schema。

### UT 记录

| 用例 | 命令 | 结果 | 报告 |
|---|---|---|---|
| safe publish null/异常矩阵/限流/摘要 | `test_safe_publish` | `PASS: 6 cases` | 当前 CTest XML |
| body command canonical sort | `test_controller_command_pipeline` | `PASS: 新增 3 cases` | 当前 CTest XML |
| 当前全量回归 | `ctest --test-dir build/mpc_controller --output-on-failure` | `PASS: 16/16 targets` | 当前 build CTest XML |

### IT 记录

| 场景 | oracle | 结果 | 报告 |
|---|---|---|---|
| ROS context 关闭时发布 | 行为断言 | `PASS: no exception escaped` | `test_safe_publish` |
| DDR typed 业务差分 | `de11145` | `PASS: failures=[]` | `stage1/ddr_de11145_vs_stage1.json` |
| DDR strict-order | `de11145` | `PASS: 1401/1401, 1 unique order` | `stage1/ddr_de11145_vs_stage1_strict_order.json` |
| real-WB 累计兼容 | `da32cde` | `PASS: failures=[]` | `stage1/real_wb_da32cde_vs_stage1.json` |
| VISERVO/MODEL X/gripper NaN | `da32cde` | `PASS` | 阶段 1 独立 workspace reports |
| WB relative | `da32cde` | `PASS: retry cross` | 阶段 1独立 workspace report |
| stop | baseline/candidate self | `DIAGNOSTIC: 两边自身均有 OSQP/轨迹相位差` | 失败报告保留 |
| DDR 兼容基线 | `da32cde` | `WAIVER CANDIDATE: 稳定少 1 个诊断帧；safe-only 通过，业务 oracle 一致` | 归因报告保留 |

### 退出检查

- [x] UT；
- [x] IT；
- [x] 累计回归；
- [x] 证据归档；
- [x] 可回滚提交已确认：`5073983`。

---

## 阶段 2：WB/VISERVO 直通速度平滑

状态：`DONE`

### 实现记录

- 提交：`936243f`
- 改动：提取显式时间的 publish-owned `DirectCmdVelSmoother`，接入 WB 直通和 VISERVO；
  增加参数声明/加载、V0.5/V1.0 分机型配置和 `wb_direct` 确定性输入。
- 回滚点/配置开关：`whole_body_mpc.direct_cmd_vel_smoothing.enabled` 与
  `viservo.direct_cmd_vel_smoothing.enabled`；V0.5 默认 false，V1.0 按 oracle 为 true。

### UT 记录

| 用例 | 命令 | 结果 | 报告 |
|---|---|---|---|
| smoother disabled/首拍/tau/dt/cap/reset | `test_direct_cmd_vel_smoother` | `PASS: 7/7` | CTest XML |
| WB 分支选择 | `test_wb_command_publisher` | `PASS: 11/11（新增 3）` | CTest XML |
| VISERVO clear/timeout/re-entry | `test_viservo_direct_cmd_vel_smoothing` | `PASS: 3/3` | CTest XML |

### IT 记录

| 场景 | oracle | 结果 | 报告 |
|---|---|---|---|
| WB arm-only `rm_ctrl_cmd_vel` 阶跃 | `de11145` | `PASS` | `stage2/wb_direct_waveform.json` |
| WB base MPC 不受影响 | `de11145` | `PASS: ~1e-13` | `stage2/wb_base_qp_waveform.json` |
| VISERVO 阶跃/反向/超时 | `de11145` | `PASS` | `stage2/viservo_waveform.json` |
| cmd_vel/body_cmd 同源 | 物理一致性 | `PASS` | VISERVO integration case 检查首拍零 hub、后续非零 hub |

### 退出检查

- [x] UT；
- [x] IT；
- [x] disabled 兼容；
- [x] oracle 波形差分；
- [x] 热路径无锁、无容器分配、无 Eigen 深拷贝；全量测试时间无异常回退。

---

## 阶段 3：MODEL X 舵轮

状态：`DONE`

### 实现记录

- 提交：`d4b272b`
- 改动：新增 publish-thread-owned `ModelXSteerController`；将旧实现的函数静态历史改为对象成员；
  在 chassis deadzone 后、filter/fill/sort 前覆盖四个 steer，保持 hub 和 `/cmd_vel`；FSM 离开时清历史。
- 回滚点/配置开关：`model_x_steer.enabled`；MZ2501 V0.5=false，V1.0=true。

### UT 记录

| 用例 | 命令 | 结果 | 报告 |
|---|---|---|---|
| X 符号和几何 | `ctest -R test_model_x_steer_controller` | `PASS` | 7 个专项 cases |
| PD/fallback/上限/死区 | 同上 | `PASS` | 反馈/command/desired fallback、首拍与连续拍 D 项、1.2 rad/s 限幅 |
| FSM 退出重入和缺关节补齐 | 同上 | `PASS` | reset、disabled、补齐 8 关节、已有 hub 保持 |

### IT 记录

| 场景 | oracle | 结果 | 报告 |
|---|---|---|---|
| MODEL 进入和 200 Hz 连续输出 | `de11145` | `PASS: 1401 帧，5 ms，数值零差异` | `stage3/model_x_de11145_vs_stage3.json` |
| MODEL 退出恢复 4WIS | `de11145` | `PASS: 3.60s 切换 4WIS，4.20s MODEL 重入` | `tools/check_model_x_output.py` |
| hub 和 cmd_vel 不被覆盖 | 行为断言 | `PASS` | `stage3/README.md` |

### 退出检查

- [x] UT；
- [x] IT；
- [x] 目标/反馈误差报告；
- [x] disabled 兼容；
- [x] 可回滚。

### 2026-09-18：MODEL X 舵轮迁移闭环

- 状态变化：`NOT_STARTED` → `DONE`
- 起始提交：`40e34ee`
- 结束提交：`d4b272b`
- 行为目标：与 `de11145` 的 X 形目标、PD、fallback、退出和重入语义一致。
- 有意差异：旧实现的函数静态状态改成发布线程独占对象；增加按机型开关，不改变 V1.0 启用行为。
- 回滚点：`model_x_steer.enabled=false`；V0.5 disabled diff 与阶段 2 完全一致。

UT：
- 命令：`ctest --test-dir build/mpc_controller -R 'test_model_x_steer_controller|test_controller_command_pipeline' --output-on-failure`
- 结果：PASS；专项组件 7 cases。

IT：
- 输入及 SHA-256：`model_x.mpcbin`，`0a231083aebb1708746608e1ead6df424285b287c9ab92e12880615c02658171`。
- baseline/oracle：`br_feature_ut@de11145`。
- 结果：PASS；typed comparator `failures=[]`，关键数值误差全为 0；行为断言验证 200 Hz、退出 4WIS、重入、hub/cmd_vel 保持。
- 报告：`refactoring/br_feature_ut_migration_evidence/stage3/`。

累计回归：
- `ctest`：19/19 targets PASS。
- `colcon test-result`：122 tests，0 errors，0 failures，0 skipped。

阶段退出判断：满足。

---

## 阶段 4：WB 相对位姿

状态：`DONE`

### 实现记录

- 提交：`c4e3043`
- 改动：新增单锁 `WbRelativeFrame`；callback 记录 origin/更新 relative odom，coordinator 仅给 WB
  选择相对 solve state，validator/ref path/goal 转回 map，publisher 使用相对 yaw 转 base_link。
- origin 时机差异：无；与 `de11145` 一致，在 WB trajectory callback 校验前记录；无 odom 时清除 origin 并 fallback。
- 回滚点/配置开关：`whole_body_mpc.relative_mode.enabled=false`，两套 YAML 默认关闭。

### UT 记录

| 用例 | 命令 | 结果 | 报告 |
|---|---|---|---|
| global/relative 往返 | `ctest -R test_wb_relative_frame` | `PASS` | 4 component cases |
| yaw wrap、path、goal、velocity | relative frame + validator + publisher UT | `PASS` | map path 与 relative-yaw velocity 均覆盖 |
| disabled/no-origin/repeated-origin | component UT + offline scenarios | `PASS` | fallback、origin reset、disabled compatibility |

### IT 记录

| 场景 | oracle | 结果 | 报告 |
|---|---|---|---|
| 非零 origin 轨迹 | `de11145` | `PASS` | `stage4/wb_relative_repeat_origin.json` |
| 重复轨迹 origin 更新 | `de11145` | `PASS: whole_body_path max=1.12e-16` | 同上 |
| 无 odom fallback | `de11145` | `PASS: whole_body_path max=0` | `stage4/wb_relative_no_odom.json` |
| relative=false 累计差分 | Stage 3 | `PASS` | `stage4/wb_relative_disabled.json` |

### 退出检查

- [x] UT；
- [x] IT；
- [x] 坐标误差报告；
- [x] disabled 兼容；
- [x] 可回滚。

### 2026-09-18：WB 相对位姿迁移闭环

- 状态变化：`NOT_STARTED` → `DONE`
- 起始提交：`512201c`
- 结束提交：`c4e3043`
- 行为目标：WB 可选择以轨迹接收时 odom 为局部原点，同时对外 path/goal 保持 map 语义。
- 有意差异：旧实现散落在 MpcController/WbChain 的字段和 mutex 收敛为 `WbRelativeFrame`；业务数值不变。
- 回滚点：`whole_body_mpc.relative_mode.enabled=false`。

UT：
- 命令：`ctest --test-dir build/mpc_controller -R 'test_wb_relative_frame|test_wb_command_publisher|test_wb_trajectory_validator|test_controller_coordinator' --output-on-failure`
- 结果：PASS。

IT：
- repeated-origin 输入：`63913ecfcbaa36fbdb8de0d7788e67eb2ad6b4595ed54016b54ffd696eea50f5`。
- no-odom 输入：`d077002b0dd706c963573d6a56498f1781bbeb7fc497057e11e1adff17a3af38`。
- oracle：`br_feature_ut@de11145`，relative 参数运行时启用。
- 结果：三项门禁 PASS；callback 直接生成的 whole-body path 对 oracle 为零/浮点舍入误差。
- 说明：OSQP 少量帧的 Ref_path 存在 oracle 自身也会出现的一采样点漂移，因此使用固定的 p99 坐标门限，max 保留在报告中。
- 报告：`refactoring/br_feature_ut_migration_evidence/stage4/`。

累计回归：
- `ctest`：20/20 targets PASS。
- `colcon test-result`：128 tests，0 errors，0 failures，0 skipped。

阶段退出判断：满足。

---

## 阶段 5：VISERVO robustness

状态：`DONE`

### 实现记录

- 提交：`5ee8964`
- 改动：提取反馈策略与发布线程独占的 `ViservoBodyCommandLimiter`；迁移 gripper NaN、
  Waist1-only ddq、actual-dt fallback、关节顺序/reset 生命周期和 V1.0 Waist1 参数。
- 回滚点：回滚 `5ee8964`；V0.5 参数未改变。

### UT 记录

| 用例 | 命令 | 结果 | 报告 |
|---|---|---|---|
| gripper/head NaN 与 arm NaN | `test_viservo_body_command_limiter` | `PASS` | feedback policy case |
| Waist1 ddq whitelist | 同上 | `PASS` | 正反向 + 非白名单 |
| dt/reorder/clear/re-entry | 同上 + offline | `PASS` | fallback/reorder/reset cases |
| 位置 fallback 后约束 | 同上 | `PASS` | acceleration bound case |

### IT 记录

| 场景 | oracle | 结果 | 报告 |
|---|---|---|---|
| 连续 IK 阶跃 ddq 检查 | `de11145` | `PASS` | `stage5/viservo_robustness.json` |
| gripper NaN 持续控制 | `de11145` | `PASS: 141/141 arm finite, max error=0` | `stage5/gripper_nan.json` |
| FSM 快速退出重入 | `de11145` | `PASS` | `stage5/viservo_robustness.json` |

### 退出检查

- [x] UT；
- [x] IT；

### 2026-09-19：VISERVO robustness 迁移闭环

- 状态变化：`NOT_STARTED` → `DONE`
- 起始提交：`4b3e668`
- 实现提交：`5ee8964`
- 全量回归：21/21 CTest targets，135 tests，0 failures。
- 离线工作区：`/home/echo/workspace/Hotel_dipan/CODE/REAL_Robot/controller_migration_phase5`。
- 有意结构差异：主干内嵌 Eigen 历史改为独立、按 joint-name 顺序识别重排的组件；跨线程清场
  改为原子 reset request，数值顺序不变。
- oracle 差异：快速重入有一拍进入明确的 `wb_dt` fallback，误差等于一个允许的 fallback
  加速度增量；专用报告保留该值。

阶段退出判断：满足。

---

## 阶段 6：机型配置与部署默认值

状态：`DONE`（launch 默认值已在 Force 本地门禁通过后以独立提交切换）

### 实现记录

- 提交：`1f71739`
- 新增：`MZ2501_V1.2`、`MZ2603_V1.0`；保留 `MZ2501_V1.0` 兼容档。
- 语义：V1.0/V1.2/MZ2603 effort=0.015，MZ2603 板端 joint limits，四档 odom 均为
  `/LIO/global_vehicle`；force 未配置，relative 默认关闭。
- 回滚点：回滚 `1f71739`；默认 launch 的后续变更可单独回滚 `e439d71`。

### UT/静态检查

| 用例 | 结果 | 报告 |
|---|---|---|
| YAML/重复 key/声明/消费 | `PASS` | `stage6/config_validation.json` |
| joint group/limit/sign/topic | `PASS` | 同上 |
| V1.0 兼容策略 | `PASS: semantic equal V1.2` | 同上 |
| MZ2603 URDF force joint set | `PASS: 15/15` | 同上 |

### IT

| profile | launch | odom | 参数 manifest |
|---|---|---|---|
| MZ2501 V0.5 | PASS | `/LIO/global_vehicle` | 239 params |
| MZ2501 V1.0 compatibility | PASS | `/LIO/global_vehicle` | 239 params |
| MZ2501 V1.2 | PASS | `/LIO/global_vehicle` | 239 params |
| MZ2603 V1.0 PD | PASS | `/LIO/global_vehicle` | 239 params |

### 2026-09-19：机型配置迁移闭环

- CTest：22/22 targets，135 tests，0 failures。
- live smoke：4/4 profiles；报告 `stage6/launch_smoke.json`。
- launch 默认切换在阶段 7 本地 Force 门禁通过后由独立提交 `e439d71` 完成，可不移除机型配置而单独回滚。
- URDF 已知差异：profile Head1/2 vs URDF Head01/02；force 不持有 head，未静默忽略，保留在报告。

阶段退出判断：配置与四个显式 profile 启动门禁满足；生产默认值的发布验收计入阶段 8。

---

## 阶段 7：Force 迁移

状态：`IN_PROGRESS`（本地实现、UT、组件 IT 和启动门禁通过；外部发布门禁未完成）

最终 oracle 的 Pinocchio 构建依赖已通过本地 overlay 固定，`1492b8d` 已构建并通过既有测试。
MZ2603 真实 URDF 已固定并完成 15/15 Force joint 校验。本地可以执行的门禁已完成；Force typed CDR、
同构依赖 sanitizer、台架/HIL 和板端性能必须在相应环境继续执行，因此本阶段不能标记为 `DONE`。

### 实现记录

- 7A 独立库与 loader：`913d194`。新增独立 config、trajectory、force dynamics 库及组件 UT；修复
  oracle passthrough 返回旧缓存、夹爪被固定在 seed pose 的缺陷，当前输出由当前 target 生成。
- 7B/7C 集成：`43c6e29`。VISERVO 在旧 PD 校验前接收 raw IK/body state；Force-owned joint 与
  旧 PD 分流；`BodyCmdAux` 只保存当前 tick 加速度；生命周期请求在 work-chain mutex 外执行；
  Forcectrl 位于 filter/fill/sort 后的最终 effort 后处理位置。
- 并发与约束测试：`b279b23`。覆盖 1/2 worker 数值一致、q/dq/ddq 限制、并发 submit/process/
  lifecycle 和干净退出。
- MZ2603 Force 启用：`e8823f3`。MZ2501 三档显式保持 PD/Force off；MZ2603 使用 Force backend
  且 effort on。
- launch 默认值：`e439d71`。默认机型独立切到 MZ2603，保持可单独回滚。
- 一级回滚：MZ2603 设置 `upper_body_control_mode: pd`、`forcectrl_processor.enabled: false`。
- 二级回滚：先回滚 `e439d71`，再按 `e8823f3`、`b279b23`、`43c6e29`、`913d194` 逆序回滚。

### UT 记录

| 类别 | 用例 | 命令 | 结果 | 报告 |
|---|---|---|---|---|
| Config | mode/timeout/worker/group/joint/URDF | `test_force_config` | `PASS: 9 cases` | stage7 CTest XML |
| Trajectory | inactive/passthrough/malformed/re-entry/stale | `test_force_trajectory_processor` | `PASS` | 7 cases 合并覆盖 |
| Solver/limits | q/dq/ddq 约束、worker 等价 | 同上 | `PASS` | receipt-time-aware tolerance |
| Worker | 1/2 worker、并发、析构 | 同上 + TSan targeted | `PASS` | 无 TSan race report |
| Force | disabled、gravity、partial acceleration | `test_forcectrl_processor` | `PASS: 5 cases` | stage7 CTest XML |
| Fail closed | missing/nonfinite state、单臂隔离 | 同上 | `PASS` | 只使受影响 arm NaN |
| Ownership | Force-owned joint 不进旧 PD/回填 | `test_viservo_force_integration` | `PASS` | 端到端组件 IT |

### IT/HIL 记录

| 场景 | oracle/门禁 | 结果 | 报告 |
|---|---|---|---|
| PD disabled 兼容 | MZ2501 profile contract | `PASS: 3 profiles are PD/Force off` | `stage7/profile_smoke.json` |
| Force typed diff | `1492b8d` | `EXTERNAL PENDING: Force capture/runner` | 待归档 |
| VISERVO enter/leave/re-entry | 状态断言 | `PASS: component IT` | `test_force_trajectory_processor` |
| stale target/body | fail-closed | `PASS: component IT` | trajectory/forcectrl tests |
| WB/DDR/IDLE effort 后处理 | ownership | `PASS: isolated processor contract` | `test_forcectrl_processor` |
| ASan/UBSan | 无应用错误 | `PARTIAL` | ROS/Pinocchio 非同构 allocator 边界；见 stage7 sanitizer 报告 |
| TSan/stress | 无数据竞争 | `PASS: targeted` | 并发生命周期 1/1 |
| 四显式 + 默认 launch | profile contract | `PASS: 5/5` | `stage7/profile_smoke.json` |
| trajectory on, effort off 台架 | 安全门禁 | `EXTERNAL PENDING` | 待台架执行 |
| effort on HIL | 安全门禁 | `EXTERNAL PENDING` | 待 HIL 执行 |

### 性能记录

| 指标 | baseline | candidate | 门限 | 结果 |
|---|---:|---:|---:|---|
| 本地主机专项采样 | — | 20 进程共 0.93 s；max RSS 19,432 KiB | 仅回归样本 | `PASS: diagnostic only` |
| CPU | — | — | 回退 ≤ 5% | `EXTERNAL PENDING` |
| RSS | — | — | 回退 ≤ 10% | `EXTERNAL PENDING` |
| publish p95 | — | — | ≤ 目标周期 110% | `EXTERNAL PENDING` |
| deadline miss | — | — | ≤ 0.5% | `EXTERNAL PENDING` |
| Force solve p99/max | — | — | 板端预算待固定 | `EXTERNAL PENDING` |

### 退出检查

- [x] 全部本地 Force UT；
- [ ] 全部 IT/HIL（本地组件 IT 已通过，台架/HIL 待执行）；
- [ ] sanitizer（targeted TSan 通过；外部依赖需同 flags 重建后重跑 ASan/UBSan）；
- [ ] oracle diff；
- [ ] 板端性能；
- [x] MZ2603 配置启用及默认 launch 本地验证；
- [ ] 一级和二级回滚演练。

### 2026-09-20：Force 本地迁移门禁闭环

- 起始提交：`9486129`
- 最后一个生产提交：`e439d71`
- 全量回归：26/26 CTest targets；139 tests，0 errors/failures/skips。
- MZ2603 URDF SHA-256：`bdf74ed74ea132367777cdc83a300ff3e2a66538d780f496ad457107e2ad6d47`。
- 证据：[`stage7/`](br_feature_ut_migration_evidence/stage7/README.md)。
- 有意结构差异：旧巨型类逻辑拆成显式生命周期组件；线程请求不在 work-chain mutex 内执行；
  trajectory joint ownership 与旧 PD 明确互斥；不改变最终 Force 数学职责。
- 未完成原因：HIL、板端性能、Force captured input 和同构 sanitizer 依赖均不在本地源码工作区内。

阶段退出判断：本地门禁满足；完整发布门禁未满足，保持 `IN_PROGRESS`。

---

## 阶段 8：最终累计验收

状态：`IN_PROGRESS`（本地累计验收通过；真实 bag 和板端发布验收待执行）

### UT 记录

| 项目 | 命令 | 结果 | 报告 |
|---|---|---|---|
| 全量 CTest | `ctest --test-dir .../controller_migration_phase7/build/mpc_controller --output-on-failure` | `PASS: 26/26` | `stage7/ctest-full.txt` |
| colcon test-result | `colcon test-result --test-result-base .../controller_migration_phase7/build --verbose` | `PASS: 139/139` | build CTest XML |
| 五 profile 启动 | `tools/smoke_controller_profiles.py` | `PASS: 4 explicit + default` | `stage7/profile_smoke.json` |
| 核心组件覆盖率 | 独立 `ENABLE_COVERAGE=ON` build + `gcov -b -c` | `MEASURED` | `stage8/coverage-summary.md` |

### IT 记录

| 场景 | baseline/oracle | 结果 | 报告 |
|---|---|---|---|
| DDR | `da32cde`/`de11145` | `PASS: staged CDR` | stage0/stage1 |
| WB full/arm/hold | `da32cde`/`de11145` | `PASS: staged CDR/组件回归` | stage0–stage4 |
| WB relative | `de11145` | `PASS` | stage4 |
| VISERVO PD | `de11145` | `PASS` | stage2/stage5 |
| VISERVO Force | `1492b8d` | `EXTERNAL PENDING: typed capture` | 待归档 |
| MODEL | `de11145` | `PASS` | stage3 |
| stop/invalid/IDLE | `da32cde`/`de11145` | `PASS/diagnostic waiver 已归因` | stage0/stage1 |
| 五轮真实 bag 性能 | 固定 baseline | `EXTERNAL PENDING` | 待板端执行 |

### 板端验收记录

| 机型 | 场景 | 结果 | 报告/签字 |
|---|---|---|---|
| MZ2501 V0.5 | DDR/WB/VISERVO PD/stop/hold | `PENDING` | — |
| MZ2501 V1.2 | 平滑/MODEL/relative/gripper | `PENDING` | — |
| MZ2603 V1.0 | 全部 + Force/fail-closed | `PENDING` | — |

### 2026-09-20：本地最终收口

- 默认 launch 已验证选择 MZ2603 Force profile；显式 MZ2501 profile 仍保持 PD/Force off。
- 全量构建、测试、schema、真实 MZ2603 URDF 和 launch smoke 均通过。
- 独立 coverage build 的 26/26 targets 通过；Force config/trajectory/dynamics 行覆盖率分别为
  78.46%/77.36%/64.25%，VISERVO Force 集成 target 对 `viservo_chain.cpp` 的行触达为 40.42%；
  计划未定义数值阈值，原始分支数据见 stage8 coverage 报告。
- 前序阶段的确定性 CDR 证据未被覆盖或替换；Force typed CDR 明确保留为缺口。
- 发布/回滚说明：[`stage8/README.md`](br_feature_ut_migration_evidence/stage8/README.md)。
- 用户自有未跟踪交接文档保持未修改，SHA-256 仍为
  `5c3fffbef3d9244c19ca0a5fbc54d4fc3b66ee329c579a00218aa4f59d7e4723`。

阶段退出判断：本地累计门禁满足；没有板端记录和 Force oracle 差分，不能标记为 `DONE`。

### 最终退出检查

- [ ] 所有阶段均为 `DONE`；
- [ ] UT、IT、性能和板端失败清单为空；
- [ ] 所有有意差异有批准记录；
- [ ] 配置和 launch 默认值完成审计；
- [ ] 回滚手册已验证；
- [ ] 最终发布提交和 tag 已记录。

## 6. 单次更新模板

后续每次执行使用以下模板追加到相应阶段，不能只更新总表：

```markdown
### YYYY-MM-DD：<简短任务名>

- 状态变化：`NOT_STARTED` → `IN_PROGRESS`
- 执行人：
- 起始提交：
- 结束提交：
- 改动文件：
- 行为目标：
- 有意差异：无 / <说明>
- 回滚点：

UT：
- 命令：
- 结果：PASS/FAIL
- cases：
- 报告：

IT：
- 输入及 SHA-256：
- baseline/oracle：
- 命令：
- 结果：PASS/FAIL
- 报告：

性能/资源：
- 环境：
- CPU/RSS/周期/deadline：

遗留问题：
- ...

阶段退出判断：未满足 / 满足
```
