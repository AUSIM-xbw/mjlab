# 酒店 Controller 增量功能迁移计划

## 1. 目标与范围

本文规划把 `feature/controller_dev_hotel@7944c67` 相对共同祖先
`1dbf5d9` 的有效 Controller 业务增量迁移到重构分支 `0918-merged`。

迁移只包含以下三组业务能力及其测试资产：

1. 直接恢复 Planner 已求解的分段 MINCO 多项式，不在 Controller 内二次求解；
2. 根据 R1/R2 语义区间屏蔽对应预测输出的线速度，并正确处理 delay、grace period 和 plan replacement；
3. 连续纯旋转五帧后固定 4WIS 舵轮的唯一物理解，旋转方向只由 hub 速度符号表达。

以下内容明确不在本次迁移范围内：

- 用酒店分支配置覆盖当前 MZ2501/MZ2603 配置；
- 回退已经迁移完成的 Force trajectory/Forcectrl；
- 把 launch 默认机型从 MZ2603 改回 MZ2501 V1.0；
- 照搬旧 `MpcController`/`DdrChain` 中重复的 4WIS 实现；
- 将当前测试体系机械拆成酒店分支的独立 ROS 测试包。

实际提交、命令、结果、hash 和未完成门禁统一记录在
[`hotel_controller_delta_migration_progress.md`](hotel_controller_delta_migration_progress.md)。

## 2. 固定基线与外部契约

| 角色 | 提交/资产 | 用途 |
|---|---|---|
| 迁移目标 | `0918-merged@9bf0bf1` | 当前重构与 Force 迁移后的起点 |
| 酒店业务 oracle | `controller@7944c67` | 三组新增行为的实现与数值 oracle |
| Force/配置兼容 oracle | `br_feature_ut@1492b8d` | 防止迁移破坏已完成的 Force 和机型配置 |
| Controller 共同祖先 | `1dbf5d9` | 区分两条并行开发线 |
| 消息契约 | `morphi_msgs@4576d0b` | `NavPolyTraj` piecewise/R1/R2 字段 |
| Planner 关键语义 | `ddr_nav@76ed8b4`, `5d850c7`, `1f59f2e` | piece、R2、R1 的生产端契约 |

固定输入：

| 输入 | SHA-256 | 内容 |
|---|---|---|
| `piecewise_trajectories.csv` | `415afbed251c86de9b8693e0db169ce67c3751287ba0d531c8e99adc7117a8e3` | 42 条轨迹、41 条 piecewise、987 个 piece |
| `bag_steer_2_abnormal_rotation.csv` | `01915205084d86c5eb79460ff65b780841f07765d841e946de483369a4280bdc` | 0917 异常原地旋转样本 |
| 新 `NavPolyTraj.msg` | `9cc52aea15c128434b3e4001b009343bd01b7149c67d851dab61f87197fa8116` | 七个新增字段及固定顺序 |

所有输入复制进入本工程后必须重新记录 hash，禁止手工改写 fixture 后仍沿用上述值。

## 3. 当前架构落点

### 3.1 Piecewise MINCO

消息解码和数值校验必须与 `DdrChain` 生命周期分离：

- `TrajAnal` 负责从已验证的 duration/coefficient matrices 构造轨迹；
- 一个纯解码边界负责检查消息数组数量、正 duration 和 finite coefficient；
- `DdrChain::validateTraj()` 只选择 legacy/piecewise 路径并生成不可变 `DdrRuntimeData`；
- `use_piecewise_minco=false` 必须严格保持当前 legacy `innerpoints/t_pts` 行为。

禁止把 Planner 逻辑引入 Controller，也禁止对 piecewise payload 再调用 MINCO 求解器。

### 3.2 R1/R2 输出 mask

R1/R2 元数据属于一份已接受的 DDR runtime trajectory；mask 和 MPC 中间量属于 solve thread：

- `DdrRuntimeData` 保存 `has_start_rotation/start_rotation_end_time` 和
  `has_terminal_rotation/terminal_rotation_start_time`；
- 每拍从当前 active runtime 和 prediction reference time 重建 mask；
- mask 下标 `k` 只对应 `output[delay_num + k]`；
- 历史 delay buffer 列不允许被当前 trajectory 的 mask 修改；
- R1 仅覆盖 `[0, start_rotation_end_time]`，D1 不属于 R1；
- R2 从 `terminal_rotation_start_time` 延续到当前 plan 生命周期结束，包括 duration 后的 grace period；
- 新 plan 替换旧 plan 时不得继承旧 mask。

过滤位于成功求解之后、`predictMotion()` 和 plan 发布之前，只修改线速度行，不修改角速度和优化器本身。

### 3.3 纯旋转 canonical steer

把计数、进入沿和 canonical target 计算提取成可测试的窄组件。状态只能由对应 publish thread 持有。

酒店 oracle 实际影响两个路径：

1. DDR chain 自身的 4WIS 输出；
2. goal-deadzone 对 `/body_cmd` 的最终重算覆盖。

当前重构中分别落在 `DdrChain` 与 Controller command post-processing。两处可以持有独立策略实例，
但必须复用同一个纯策略组件，不能复制两套数学逻辑。不得未经行为证据把变化扩展到 WB/VISERVO。

契约：

- pure rotation：deadband 后 `vx=0 && vy=0 && omega!=0`；
- 连续第 1–4 帧保持现有 continuity IK；
- 第 5 帧起固定目标为
  `{+atan2(L,W), -atan2(L,W), +atan2(L,W), -atan2(L,W)}`；
- 非纯旋转帧清零确认计数；
- 第 5 帧清除旧 π 分支的 D 项影响；
- steer 是有限行程关节，canonical 分支误差不做跨 ±π wrap；
- 正反向切换保持 steer target，只翻转 hub velocity；
- 增加显式配置开关，代码引入时默认关闭，启用单独提交。

## 4. 通用门禁规则

每个阶段必须依次执行：

1. 新增/受影响组件 GTest；
2. 包级全量 CTest，并报告 target 数和底层 case 数；
3. 当前阶段的合成 IT；
4. 固定 fixture 的业务 oracle 差分；
5. feature-disabled/legacy 兼容差分；
6. 适用时执行 ASan/UBSan、TSan 或性能门禁；
7. 更新进度日志和阶段证据目录后再提交。

阶段证据写入：

```text
refactoring/hotel_controller_delta_migration_evidence/stage<N>/
```

至少记录命令、提交、工具链、输入 hash、测试数量、原始报告、判定和下一条准确命令。测试源存在但未
注册到 CTest 不计入门禁。全长在线回放若受 DDS/Executor 调度影响，只能作为诊断，不能覆盖固定输入的
业务差分结论。

## 5. 分阶段实施计划

## 阶段 0：接口与三仓基线

### 实现步骤

1. 将目标 workspace 的 msgs 明确同步到包含 `4576d0b` 的提交；不以另一个 workspace 的 install 产物代替。
2. 从零构建 `morphi_msgs`，检查 source、generated IDL、install msg/IDL 的七个字段和顺序。
3. 固定 Planner producer 提交或部署版本，确认它实际发布 piece durations、12 coefficients/piece、R1/R2 marker。
4. 为 `7944c67`、`1492b8d` 和当前 target 保留隔离 build/install/log。
5. 复制两份固定 fixture 到本工程测试资产目录并复核 hash。

### UT

- 新增 schema/contract 测试：字段存在、顺序、数组类型与 coefficient layout；
- fixture parser：42 trajectories、41 piecewise、987 pieces；
- malformed fixture 和空数据拒绝。

### IT

- 使用新消息同时构建 Planner publisher 和当前 Controller；
- `ros2 interface show morphi_msgs/msg/NavPolyTraj` 与固定契约一致；
- legacy publisher 留空新字段时可被当前 Controller 正常接收。

### 退出条件

- source/build/install 三层消息一致；
- 三套 Controller 基线可解释；
- 输入和依赖 hash 已归档；
- 旧消息环境不再进入后续构建路径。

## 阶段 1：Piecewise MINCO 无损恢复

### 实现步骤

1. 先添加 `TrajAnal` direct-piece characterization UT。
2. 实现已验证 piece 的直接构造接口，不改变 legacy `setTraj()`。
3. 提取消息 decoder，返回明确错误类别，不在失败时污染上一条 trajectory。
4. 在 `DdrChain::validateTraj()` 选择 piecewise/legacy 路径。
5. 保持 pending/running、起始时间、sequence publication 和 goal 捕获的现有所有权。

### UT

- 两段多项式 P/V/A 与原系数逐采样一致；
- R1/D1/M/D2/R2 piece 顺序与累计 duration；
- hold piece 的 V/A 为零；
- 空 duration、数量不符、非正 duration、NaN/Inf coefficient 全部拒绝；
- 拒绝后旧 active/pending trajectory 不变；
- legacy path 与阶段 0 target 数值一致。

### IT

- 回放 0915 的 42 条消息；逐 piece 比较 P/V/A、总时长和 phase order；
- `DdrChain` 实际 activate/solve/publish reference，验证不会跳过 R1+D1；
- 与 `7944c67` 对固定 fixture 做 typed/数值差分；
- legacy DDR archive 与迁移前 target 做累计差分。

### 回滚点

- 独立回滚 direct-piece/decoder 提交；legacy 路径始终保留。

## 阶段 2：R1/R2 输出线速度抑制

### 实现步骤

1. 扩展 `DdrRuntimeData`，校验 marker finite、非负且不超过 trajectory duration。
2. 新增纯 `RotationReferenceMask`/filter 组件并先写 UT。
3. 在 `getRefPoints()` 生成只覆盖新 prediction columns 的 mask。
4. 在成功 solve 后应用 mask，保持 angular output、delay history 和 solver 原样。
5. 明确 duration 后一秒 grace period 以及 plan replacement/reset 行为。

### UT

- R1、D1、M、D2、R2 边界包含关系；
- `delay_num=0/1/>horizon`；
- mask 短于/长于 output；
- 只清 linear row；
- R2 end/grace 不泄漏线速度；
- 新 plan 无 marker 时旧 mask 清除；
- invalid marker 拒绝且不替换 active plan。

### IT

- 固定偏置 odom 下，R1/R2 `v==0` 且 `|omega|>0`；
- M 阶段保持可观测线速度；
- duration 后 fixed/lagging odom 不重新引入平移；
- plan replacement 立即恢复新 plan 语义；
- 0915 全量 fixture 对 `7944c67` 差分。

### 性能/并发

- mask scratch 由 solve thread 独占并复用容量；
- 禁止在 publish thread 引入锁；
- 五轮固定输入 solve latency 与上一阶段比较，p95 回退不得超过 5%。

### 回滚点

- 独立回滚 runtime metadata/filter 提交，不影响 piecewise 解码。

## 阶段 3：纯旋转 canonical steer 策略

### 实现步骤

1. 新增纯策略组件，显式输入 geometry、filtered velocity、feedback/history 和 frame count。
2. 在 DDR publish-owned state 接入，默认配置关闭。
3. 在 goal-deadzone post-processing 使用另一独立实例接入，避免双重更新同一历史。
4. 第五帧 entry 清 D 项；canonical error 使用有限关节差值；hub sign 复用当前 profile 安装方向。
5. 单独提交机型配置启用；不采用酒店分支的旧 joint limits/default launch。

### UT

- 1–4 帧保持现有 continuity 解，第 5 帧进入 canonical；
- 任意平移/静止帧重置计数；
- 正负 omega target 相同、hub 速度符号相反；
- 第 5 帧无 derivative kick；
- 缺反馈 fallback、steer limit、hub direction signs；
- disabled 时逐字段等价于阶段 2。

### IT

- 0917 recorded fixture 重放；
- DDR chain 输出和 goal-deadzone 最终覆盖均验证；
- `/cmd_vel` 与 `/body_cmd` hub/steer 同源；
- 静止、普通曲线行驶、MODEL X、WB/VISERVO 不发生非预期变化；
- 反向旋转过程中 steer 不换 π 分支。

### 回滚点

- 一级：配置关闭 canonical steer lock；
- 二级：回滚两处接线和纯组件提交。

## 阶段 4：跨功能累计回归与配置验收

### UT

- 全量 Controller CTest；
- config schema/声明/消费；
- 新消息 schema；
- coverage build，归档新增组件行/分支覆盖率，不用 case 数冒充覆盖率。

### IT

- DDR legacy、piecewise、stop、invalid、plan replacement；
- WB full/arm/hold/relative；
- VISERVO PD 与 Force；
- MODEL X；
- MZ2501 V0.5/V1.0 compatibility/V1.2 和 MZ2603 显式 launch；
- 默认 MZ2603 launch；
- Force effort on/off 均确认 DDR 新逻辑不改变上肢 ownership。

### 差分矩阵

| 场景 | oracle |
|---|---|
| legacy/feature-disabled | 阶段 0 target / `1492b8d` |
| piecewise/R1/R2/canonical steer | `7944c67` |
| Force/MZ2603 | 当前迁移前 `9bf0bf1` / `1492b8d` |

### 退出条件

- 所有本地 UT/IT/CDR 通过；
- 有意差异有逐字段报告；
- feature 开关和提交可独立回滚；
- 用户自有未跟踪交接文档未修改。

## 阶段 5：真实 bag、板端与发布验收

### 真实数据

- 0915 三包完整 piecewise 回放；
- 0917 abnormal rotation 回放；
- 五轮 baseline/candidate 交替运行；
- 记录缺失 topic，不把未覆盖写成零差异。

### 板端矩阵

| 机型 | 必测内容 |
|---|---|
| MZ2501 V0.5 | legacy DDR、piecewise、R1/R2、stop、canonical on/off |
| MZ2501 V1.2 | 同上 + MODEL X、relative、gripper robustness |
| MZ2603 V1.0 | 同上 + VISERVO Force、effort 后处理、fail-closed |

### 性能门禁

- CPU 回退不超过 5%；
- RSS 回退不超过 10%；
- DDR solve/publish p95 不超过目标周期 110%；
- deadline miss 不超过 0.5%；
- 不新增热点逐拍大对象分配或跨线程锁竞争。

### 发布与回滚演练

1. 关闭 canonical steer lock，验证旧 4WIS 行为恢复；
2. legacy `NavPolyTraj` 仍可运行；
3. 回滚 Controller 但保留扩展消息，验证 DDS 接口兼容策略；
4. 回滚 Planner 发布 piecewise 后，Controller 自动走 legacy；
5. 重跑全量 CTest、launch smoke 和最小板端安全场景。

阶段只有在真实 bag、板端、性能和回滚记录齐全后才能标记 `DONE`。

## 6. 2026-09-21 本轮收口决定

用户接受以下门禁在本轮不执行，并要求停止继续投入：

- goal-deadzone 最终覆盖路径的独立运行期 IT；
- lcov/gcovr 行与分支覆盖率报告；
- 完整在线 bag replay、板端性能、物理行为和发布回滚验收。

这些项目在进度日志中使用 `CLOSED_WITH_WAIVER`，不使用 `DONE`，也不视为已经通过。阶段 0–2
保持 `DONE`；阶段 3–5 的实现、已有验证、未验证风险和恢复条件以进度日志为准。真实上板或正式发布
不属于这次收口范围，届时必须重新打开阶段 5。

## 7. 建议提交序列

```text
test(msg): freeze piecewise trajectory interface contract
test(ddr): import deterministic hotel trajectory fixtures
feat(ddr): restore validated piecewise minco trajectories
test(ddr): verify piecewise execution against hotel oracle
feat(ddr): suppress linear output for rotation references
test(ddr): cover delay grace and plan replacement semantics
feat(chassis): add configurable canonical pure-rotation steer policy
test(chassis): replay recorded abnormal rotation fixture
config(chassis): enable validated pure-rotation steer policy
docs: close hotel delta migration stage gates
```

每个提交只能包含一个职责及必要测试；消息、代码引入、配置启用不得合成一个不可回滚提交。
