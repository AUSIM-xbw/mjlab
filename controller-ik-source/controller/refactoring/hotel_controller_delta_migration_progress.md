# 酒店 Controller 增量迁移进度日志

## 1. 使用规则

本文件是 `feature/controller_dev_hotel@7944c67` 增量迁移的唯一进度账本。计划见
[`hotel_controller_delta_migration_plan.md`](hotel_controller_delta_migration_plan.md)。

每次实现或验证后必须记录日期、起止提交、文件、行为目标、输入 hash、UT/IT 命令和结果、差分 oracle、
风险、遗留问题及回滚点。状态只允许：

- `NOT_STARTED`：尚未修改生产代码；
- `IN_PROGRESS`：已经开始准备、实现或测试，但阶段门禁未全部通过；
- `BLOCKED`：存在明确外部依赖；
- `DONE`：实现、UT、IT、累计回归和证据全部完成。
- `CLOSED_WITH_WAIVER`：未执行项、风险和恢复条件已记录并经用户接受；不得解释为门禁已通过。

没有通过本阶段 UT、IT 和累计回归时不得标记 `DONE`。

## 2. 当前基线

| 项目 | 当前值 |
|---|---|
| 最后更新时间 | 2026-09-21 |
| 目标分支 | `0918-merged` |
| 目标起点 | `9bf0bf1`，tree `91777cceaadfbc9a1b0fc0c78c18ba1c6189b1ef` |
| 酒店 oracle | `7944c67`，tree `b26900fa3f7c135246cf1926a75511a97d06029b` |
| Force/配置 oracle | `1492b8d`，tree `dcdf05b73794c6a049c92411bd2774904c50fc6e` |
| Controller 共同祖先 | `1dbf5d9` |
| 消息提交 | 远端 `feature/controller_dev/fa24231f@4576d0b` |
| 当前目标 workspace msgs | `br_develop_hotel@f1e3fb7`，新 `NavPolyTraj` 已从零构建并安装 |
| 用户自有未跟踪文件 | `test/离线CDR差分测试链路说明.md`，不修改、不提交 |

## 3. 总体状态

| 阶段 | 状态 | 实现提交 | UT | IT/CDR | 当前结论 |
|---|---|---|---|---|---|
| 0 接口与三仓基线 | `DONE` | `2321700`、`edd23fd` | schema 2/2；fixture parser PASS | legacy 接收 PASS | 三仓提交、消息三层与两份 fixture hash 已固定 |
| 1 Piecewise MINCO | `DONE` | `51c1c97`、`edd23fd` | core UT 5/5 | 0915：42 trajectories/987 pieces PASS | direct-piece、decoder、legacy/piecewise 与全量 recorded oracle 完成 |
| 2 R1/R2 输出 mask | `DONE` | `dd76c8b`、`d9c6de0` | mask UT 6/6；累计 33/33 targets PASS | R1/R2/grace/replacement PASS | recorded、边界和五轮性能门禁全部完成 |
| 3 Canonical steer | `CLOSED_WITH_WAIVER` | `8ad1842`、`dffc605`、`616ddee` | policy UT 6/6；累计 33/33 targets PASS | DDR 0917 fixture PASS | deadzone 独立运行期 IT 经用户接受豁免 |
| 4 累计回归/配置 | `CLOSED_WITH_WAIVER` | `67e6124` | 198/198 tests；sanitizer 定向 8/8 | 4 profiles + default launch PASS | coverage 报告因工具缺失经用户接受豁免 |
| 5 真实 bag/板端发布 | `CLOSED_WITH_WAIVER` | — | 不适用 | 未执行 | 本轮不做；正式上板/发布前恢复门禁 |

## 4. 调研与准备记录

### 2026-09-20：分支谱系和功能差异

- `7944c67` 与 `1492b8d` 的共同祖先为 `1dbf5d9`；两者是并行开发线。
- 酒店侧独有 13 个提交，Force 侧独有 14 个提交。
- `7944c67` 本身只修改三份 odom topic；新增业务来自此前的 piecewise、rotation mask 和 steer 提交。
- 当前重构、`1492b8d` 均不包含这三组功能。
- 酒店配置缺少 Force、使用旧 MZ2603 limits 且默认 MZ2501 V1.0，禁止整体覆盖目标配置。

### 2026-09-20：酒店 oracle 构建和测试

工作区：`/home/echo/workspace/Hotel_dipan/CODE/REAL_Robot/zhz_code_0613`

执行：

```bash
colcon build --packages-select mpc_controller --cmake-args -DBUILD_TESTING=OFF
colcon build --base-paths src/controller/validation_tests/ut \
  src/controller/validation_tests/it \
  --packages-select mpc_controller_ut mpc_controller_it
ctest --test-dir build/mpc_controller_ut --output-on-failure
ctest --test-dir build/mpc_controller_it --output-on-failure
```

结果：

- production `mpc_controller`：build PASS；
- UT：2/2 targets，10/10 cases PASS；
- IT：3/3 targets，4/4 cases PASS；
- 0915 的 42 trajectories/987 pieces 回放 PASS；
- 0917 canonical steer recorded fixture PASS。

说明：整个 `zhz_code_0613/build` 还含无关的历史 `global_planning` 失败，因此只使用隔离的
`mpc_controller_ut`/`mpc_controller_it` 结果作为 Controller oracle 证据。

### 2026-09-20：消息契约核对

远端 `morphi_msgs@4576d0b` 已包含：

```text
use_piecewise_minco
piece_durations
piece_coefficients
has_terminal_rotation
terminal_rotation_start_time
has_start_rotation
start_rotation_end_time
```

远端/酒店消息 SHA-256 为
`9cc52aea15c128434b3e4001b009343bd01b7149c67d851dab61f87197fa8116`。

目标 workspace 已同步为 `br_develop_hotel@f1e3fb7`；源码和 install `.msg` SHA-256 均为
`9cc52aea15c128434b3e4001b009343bd01b7149c67d851dab61f87197fa8116`。generated IDL、C++ struct 和
`ros2 interface show` 均已确认七个字段及顺序。Controller 使用新 type support 重建成功，现有 26/26
CTest targets、157 tests 均通过。仓内 `test_nav_poly_traj_contract` 进一步锁定字段类型、顺序及
legacy 默认值，2/2 cases PASS。两份 fixture 随后以 oracle 原始 hash 导入，阶段 0 已关闭。

### 2026-09-20：Planner producer 基线

- producer 仓库：`/home/echo/workspace/Hotel_dipan/CODE/REAL_Robot/zhz_code_0613/src/ddr_nav`；
- 固定提交：`8ca9449`；
- 契约来源提交：`76ed8b4`（piecewise）、`5d850c7`（R2）、`1f59f2e`（R1）；
- `global_planning_node.hpp` 按 piece/row/column 发布每 piece 12 个 coefficient；
- 工作树中的 `jps_planner.cpp`、`optimizer.cpp` 用户改动不纳入固定 producer 基线，也未被本次修改。

### 2026-09-20：固定输入

| 输入 | SHA-256 | 状态 |
|---|---|---|
| 酒店 0915 piecewise CSV | `415afbed251c86de9b8693e0db169ce67c3751287ba0d531c8e99adc7117a8e3` | 已导入且 hash 一致 |
| 酒店 0917 steer CSV | `01915205084d86c5eb79460ff65b780841f07765d841e946de483369a4280bdc` | 已导入且 hash 一致 |

## 5. 阶段执行记录

## 阶段 0：接口与三仓基线

状态：`DONE`

### 待执行

- [x] 目标 workspace msgs 同步到包含 piecewise 契约的 `br_develop_hotel@f1e3fb7`；
- [x] 从零构建 msgs 并核对 source/generated/install 三层接口；
- [x] 固定 Planner producer 的提交 `8ca9449`，排除其用户自有工作树改动；
- [x] 复制两份 fixture 并复核 hash；
- [x] 新增消息 schema contract 测试；
- [x] 新增 fixture parser/contract 测试；
- [x] 当前 target 使用新 type support 重建并复跑 26-target CTest；
- [x] 建立消息契约和兼容性 evidence；
- [x] 建立完整 stage0 input/Planner manifest。

### 2026-09-20：同步消息后的接口与兼容门禁

- msgs：`br_develop_hotel@f1e3fb7`；
- source/install hash：`9cc52aea15c128434b3e4001b009343bd01b7149c67d851dab61f87197fa8116`；
- `morphi_msgs` build：PASS；
- generated IDL/C++、installed msg、`ros2 interface show`：七字段及顺序 PASS；
- `mpc_controller` 使用新 type support build：PASS；
- CTest：26/26 targets PASS，7.33 s；
- test-result：157 tests，0 errors/failures/skips；
- 证据：[`stage0/msg_contract.md`](hotel_controller_delta_migration_evidence/stage0/msg_contract.md)。

### 2026-09-20：fixture 导入与最终门禁

- 0915 fixture：1073 lines，SHA-256 与 oracle 完全一致；
- 0917 fixture：2 lines，SHA-256 与 oracle 完全一致；
- 0915 parser：42 trajectories、41 piecewise、987 pieces；
- 0917 parser：1 row、13 columns；
- 完整输入 manifest：[`stage0/input_manifest.md`](hotel_controller_delta_migration_evidence/stage0/input_manifest.md)。

阶段退出判断：满足。

### 已知回滚点

本阶段不修改 Controller 生产代码。消息同步必须保留 legacy 字段；若多仓部署不具备新消息版本，停止后续迁移。

---

## 阶段 1：Piecewise MINCO 无损恢复

状态：`DONE`

### 2026-09-20：direct-piece、decoder 与 DdrChain 接线

- `TrajAnal::setPiecewiseTrajectory()` 在完整校验后原子替换轨迹，不重新求解 MINCO；
- decoder 固定 `piece -> row -> column` wire layout，并拒绝空数组、数量不符、非正/非有限
  duration 和非有限 coefficient；失败时输出及上一条有效轨迹保持不变；
- `DdrChain::validateTraj()` 仅负责选择 piecewise/legacy 路径，legacy 默认字段行为不变；
- core UT：5/5 cases PASS；DdrChain component IT：3/3 cases PASS（含 legacy path）；
- package CTest：29/29 targets PASS，6.47 s；test-result：165 tests，0 failure/error/skip；
- 证据：[`stage1/piecewise_core.md`](hotel_controller_delta_migration_evidence/stage1/piecewise_core.md)。

### 2026-09-20：0915 全量 recorded gate

- `test_recorded_0915_piecewise_execution`：PASS；
- 42 trajectories、41 piecewise、987 pieces 全部解析；
- 每 piece 中点 V/A 与 wire polynomial 逐项比较，累计 duration 和 phase order 通过；
- 每个出现的 R1/D1/M/D2/R2 phase 均经过真实 DdrChain activate/solve/reference publish；
- R1/R2 plan linear output 为 0，D1 V/A 为 0，legacy message 同路径通过；
- 累计 CTest：32/32 targets，181 tests，0 failure/error/skip。

阶段退出判断：满足。

### 必须记录

- direct-piece/decoder 提交；
- legacy disabled diff；
- 0915 42 trajectories、987 pieces 的逐段 P/V/A 报告；
- malformed payload 拒绝矩阵；
- CTest target/case 总数和覆盖率。

---

## 阶段 2：R1/R2 输出线速度抑制

状态：`DONE`

### 2026-09-20：metadata、prediction mask 与 post-solve filter

- `DdrRuntimeData` 保存每条已接受轨迹自己的 R1/R2 metadata；disabled marker 的旧字段值被归零；
- marker 必须 finite、非负且不超过 trajectory duration，否则消息被拒绝且 caller output 不变；
- 纯组件按 prediction reference time 重建 mask，mask 下标 0 对应 `output[max(0, delay_num)]`；
- R1 包含 `[0, start_rotation_end_time]`，R2 从 start marker 延续到 plan 生命周期结束；
- filter 位于成功求解循环之后、预测/plan 发布之前，只清线速度行；
- mask UT：6/6 cases PASS；DdrChain 累计 IT：5/5 cases PASS，包含真实 QP solve 和无 marker
  replacement 清除旧语义；
- package CTest：30/30 targets PASS，9.16 s；test-result：173 tests，0 failure/error/skip；
- 证据：[`stage2/rotation_reference_filter.md`](hotel_controller_delta_migration_evidence/stage2/rotation_reference_filter.md)。

### 2026-09-20：确定性 R1/R2、grace 与性能门禁

- `test_ddr_rotation_output_integration` 2/2 cases PASS；
- 固定偏置 odom 下 M `|v|>0.02`，R1/R2 所有采样 `v==0` 且 angular command 保留；
- R2 end boundary 和 duration 后 1 秒 grace 全部保持 `v==0`；
- marker-free replacement 立即恢复 M linear output，不继承旧 mask；
- 五轮相同 R2 场景 wall time：candidate `{0.60,0.60,0.59,0.59,0.59}s`，hotel oracle
  `{0.59,0.64,0.63,0.65,0.65}s`；candidate p95 0.60 s，oracle p95 0.65 s，无回退；
- 累计 CTest：33/33 targets，183 tests，0 failure/error/skip。

阶段退出判断：满足。

### 必须记录

- phase metadata/filter 提交；
- delay alignment、grace period、plan replacement UT；
- R1/R2 `v==0`、M `|v|>0`、angular 保持的 IT 数据；
- 五轮 solve latency 对比；
- legacy/feature-disabled 累计差分。

---

## 阶段 3：纯旋转 canonical steer

状态：`CLOSED_WITH_WAIVER`

### 2026-09-20：共享策略与默认关闭接线

- 新增 publish-thread-owned `PureRotationSteerPolicy`，共享五帧确认、进入沿、canonical target 和
  signed hub velocity 数学；
- DDR 与 goal-deadzone 各持有独立实例，未扩展到 WB/VISERVO；
- 第 1–4 帧仍由 continuity IK 决定，第 5 帧切到
  `{+atan2(L,W), -atan2(L,W), +atan2(L,W), -atan2(L,W)}`；
- 第 5 帧清除旧 π 分支的 D 项，canonical finite-joint error 不做角度 wrap；
- 参数 `pure_rotation_steer_lock_enabled` 代码默认 `false`；四个受支持 profile 在独立提交中显式启用；
- policy UT：6/6 cases PASS；DdrChain 累计 IT：6/6 cases PASS，包含 0917 failure sample 的
  第 1–4/第 5 帧与 hub sign；
- package CTest：31/31 targets PASS，7.12 s；test-result：180 tests，0 failure/error/skip；
- 证据：[`stage3/canonical_pure_rotation.md`](hotel_controller_delta_migration_evidence/stage3/canonical_pure_rotation.md)。

阶段退出判断：未满足；代码默认关闭和 profile 显式启用门禁已完成，仍需 deadzone 最终覆盖 IT、
完整 0917 fixture parser/hash 和配置关闭回滚验证。

### 2026-09-21：deadzone IT 豁免决定

- 参考工程没有可直接迁移的 goal-deadzone 独立运行期测试；新增测试需要拆出 solver 或增加测试 seam；
- DDR 路径的第 1–4/第 5 帧、反向 omega、D 项 entry、disabled 行为已有数值测试；
- goal-deadzone 复用同一 `PureRotationSteerPolicy`，四 profile 和默认 launch 均通过；
- 用户接受不再为本轮迁移调整稳定架构，独立运行期 IT 标记为豁免；
- 此项不得记作 PASS；后续修改 `applyChassisGoalDeadzone()`、publish pipeline 顺序或 canonical
  策略时必须恢复门禁。

### 2026-09-20：profile 显式启用

- MZ2501 V0.5/V1.0/V1.2、MZ2603 V1.0 均设置
  `pure_rotation_steer_lock_enabled: true`；
- C++ 声明默认仍为 `false`，删除 profile 键即可回到关闭行为；
- 未修改默认 launch、机型几何、hub signs 或 steer limits；
- `validate_controller_configs.py`：4/4 profiles PASS，并要求该键显式为 true；
- 定向 CTest：config profile + policy 2/2 targets PASS。

### 必须记录

- 纯策略组件、DDR 接线、deadzone 接线和配置启用的独立提交；
- 1–4/第 5 帧、reset、反向 omega、D 项 entry、disabled UT；
- 0917 recorded fixture 报告；
- `/cmd_vel` 与 `/body_cmd` 同源检查；
- MODEL/WB/VISERVO 无非预期变化；
- 配置关闭和提交回滚演练。

---

## 阶段 4：累计回归与配置验收

状态：`CLOSED_WITH_WAIVER`

### 2026-09-20：完整回归、launch smoke 与 sanitizer

- 正式构建 CTest：33/33 targets PASS，8.37 s；
- test-result：198 tests，0 errors/failures/skips；
- MZ2501 V0.5/V1.0/V1.2、MZ2603 V1.0 及默认 MZ2603 launch：5/5 PASS；
- MZ2603 smoke 所用 Force URDF 补全 profile 要求的 Waist1/2/3 context joints；
- ASan+UBSan instrumented build PASS；五个纯组件 target 严格通过；
- ROS 集成项仅豁免系统 `librcutils.so` 的 `new-delete-type-mismatch` 后 3/3 PASS，无其他报告；
- 当前主机缺少 lcov/genhtml/gcovr，coverage 不以 case 数替代，门禁保持开放；
- 证据：[`stage4/cumulative_acceptance.md`](hotel_controller_delta_migration_evidence/stage4/cumulative_acceptance.md)。

阶段退出判断：未满足；等待 stage 3 deadzone 运行期 IT 与 coverage 工具。

### 2026-09-21：coverage 豁免决定

用户接受当前主机缺少 lcov/genhtml/gcovr，不再为本轮迁移安装工具或重建 coverage。已有
198/198 tests、launch smoke 和 sanitizer 结果保留，但不宣称任何行/分支覆盖率数值。修改本次新增
组件或准备正式发布时，应按 stage 4 evidence 中的命令恢复 coverage 门禁。

### 必须记录

- 全量 CTest/GTest/coverage；
- schema 和 4 个显式 profile + 默认 launch；
- DDR/WB/VISERVO/MODEL/Force 累计矩阵；
- `7944c67`、`1492b8d` 和迁移前 target 三种 oracle 的独立报告；
- sanitizer 和所有 waiver。

---

## 阶段 5：真实 bag、板端与发布验收

状态：`CLOSED_WITH_WAIVER`

外部依赖：真实 0915/0917 bag 路径、MZ2501 V0.5/V1.2 与 MZ2603 板端访问、部署方式、
可接受的测试窗口及发布签字人。本地 fixture 回放不能替代本阶段数据。

### 2026-09-21：本轮关闭决定

- 参考工程保存了 0915 三个 bag（约 128 MiB）以及 0917 steer normal/1–4 bag；
- 0915 三包的 42 条 trajectory/987 pieces 已完整抽取为不可变 fixture 并逐段验证；
- 0917 abnormal sample 已抽取并验证；
- 完整在线 replay 仍需 odom remap、补齐 0915 缺失的 body state/FSM、隔离录制输出和候选输出；
- 板端 CPU/RSS/deadline、物理行为和发布回滚不能从仓库数据推导；
- 用户决定本轮不执行完整在线 replay 和板端发布验收。

本状态只关闭“本次代码迁移”工作。真实设备部署或正式发布时，应把本阶段恢复为
`IN_PROGRESS`，取得设备、部署窗口和发布责任人后完成下列门禁。

### 必须记录

- 0915/0917 真实 bag 五轮交替运行；
- MZ2501 V0.5/V1.2、MZ2603 V1.0 板端矩阵；
- CPU/RSS/solve/publish/deadline；
- legacy、配置关闭、Controller/Planner 分层回滚；
- 发布签字、最终提交和 tag。

## 6. 单次更新模板

```markdown
### YYYY-MM-DD：<任务>

- 状态变化：
- 执行人：
- 起始提交：
- 结束提交：
- 改动范围：
- 行为目标：
- 有意差异：
- 回滚点：

UT：
- 命令：
- targets/cases：
- 结果：
- 报告：

IT/CDR：
- 输入及 SHA-256：
- baseline/oracle：
- 命令：
- 结果：
- 报告：

性能/并发：
- 环境：
- CPU/RSS/p95/deadline/sanitizer：

遗留问题：
- ...

阶段退出判断：未满足 / 满足
```
