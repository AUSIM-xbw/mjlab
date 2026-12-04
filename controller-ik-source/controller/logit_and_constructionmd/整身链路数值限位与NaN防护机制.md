# 整身链路数值限位与 NaN 防护机制

调研范围：整身链路的全流程，主要在 `src/wb_chain.cpp`，接收回调入口在 `src/mpc.cpp`。
行号以梳理时版本为准。

---

## 1. 启动时：限位配置 NaN 检查（`src/mpc.cpp`，loadWbParams 内）

节点初始化时读取 yaml，对每个关节：

```
if !isfinite(q_min/q_max/dq_max/ddq_max)
    → wb_limits_ready = false + ERROR
    → 整身链路全局禁用（后续 buildWholeBodyActiveJointList 直接 return false）
```

任意关节的任意限位参数为 NaN/Inf/缺失，整身链路整体不可用。

---

## 2. 接收轨迹时（`WbChain::validateTraj`，`wb_chain.cpp:1280`）

入口：`mpc.cpp:329` `WholeBodyTrajCallback` → `wb_chain_->validateTraj()`。

### 2.0 单点轨迹扩展（`wb_chain.cpp:1280` 开头）

进入校验前先判断：若 `msg->points.size() == 1`，把这唯一的点复制成 `wb_T`（= `wb_predict_steps`）份，副本继承 positions/velocities/accelerations，仅 `time_from_start` 按 `wb_dt` 递增。目的是让后续基于索引、按 `wb_dt` 间隔采样的 `getWholeBodyRefPoints` 有完整预测时域可读。扩展后的全部点都会经过下面的 NaN / 限位校验。

### 2.1 NaN 关节丢弃（canonical 重排阶段，`wb_chain.cpp:1386`）

在限位校验**之前**的 canonical 重排里：某关节只要**任意一个点**的 `position` 或 `velocity` 为 NaN/Inf，**整个关节**（在所有点上）被从轨迹剔除，打 WARN `dropped due to NaN in pos/vel`。

- 粒度是**关节级**，不是单元素：单点一个 NaN 会清掉该关节整条序列。
- 判定只看 `positions` / `velocities`，**不检查 `accelerations`**。仅 acceleration 含 NaN 的关节不会被丢弃，会带着 NaN 进入下面的 clamp 循环——而加速度 clamp 判据 `fabs(NaN) > ddq_max` 为 false，NaN 既不被丢弃也不被 clamp，**静默流入 `WbRuntimeData`**（已知防护空白，见末节）。
- 被丢弃的关节不进 `body_joint_names` → 不进 QP/优化 → 该轨迹期间不发该关节控制。若丢的是 base 关节之一，触发"base 不完整 → 剥离全部 base → 底盘不参与"的归一化。

### 2.2 限位校验：全部 clamp 后接收（`wb_chain.cpp:1443` 起的逐点逐关节循环）

逐点逐关节检查（`base_x/y/yaw_joint` 在限位检查前直接 continue，不做数值校验）。**当前策略：位置 / 速度 / 加速度三类超限统一 clamp-and-accept，不再因数值超限拒绝整条轨迹**（不再区分 Waist 与其他关节）：

| 检查项                          | 所有 body 关节（含 Waist）                         |
| ------------------------------- | -------------------------------------------------- |
| 关节不在 `body_joint_limit_map` | ERROR + return false（拒绝整条轨迹）               |
| `q` 超 `[q_min, q_max]`         | `clamp(q, q_min, q_max)` 写回，记录 clamp 事件     |
| `\|dq\| > dq_max`               | `clamp(dq, -dq_max, dq_max)` 写回，记录 clamp 事件 |
| `\|ddq\| > ddq_max`             | `clamp(ddq, -ddq_max, ddq_max)` 写回，记录 clamp 事件 |

`dq` / `ddq` 取自轨迹消息每个点的 `velocities` / `accelerations` 字段（规划器给的参考速度/加速度，非测量值），可选：

- 校验阶段：`velocities` / `accelerations` 为空时跳过对应的 dq/ddq clamp
- 归一化补全：接收后若为空，补成与关节数等长的全零数组，保证后续使用不越界

### 2.3 统一汇总日志（校验循环结束后，`wb_chain.cpp:1494`）

clamp 事件不再逐元素打 WARN，而是收集进 `clamp_events`，循环结束后按 (类型, 关节) 聚合。position / velocity / acceleration 三类各自有 clamp 时打一条 WARN，含：该类元素总数、涉及关节数、每关节的次数 / 最差原始值 / 限位区间。无 clamp 的类型不打印。

### 2.4 仍然拒绝整条轨迹的情况（与数值无关的结构性错误）

- `joint_names` / `points` 为空
- 某 point 的 positions/velocities/accelerations 与 `joint_num` **size 不匹配**
- 关节不在 `body_joint_limit_map`（ERROR + return false）
- DDR 链路激活时（状态互斥拒绝，前缀 `[WB callback reject]`）

### 2.5 校验通过后的数据分流

产出 `WbRuntimeData`：

- **`traj` + `joint_name_to_index`**：保留全量关节（含底盘），供采样时查底盘参考位置
- **`body_joint_names`**：过滤掉底盘三个关节，只含上肢关节，供关节优化/QP 约束/限位防护使用

---

## 3. 每 tick 构建活跃关节列表（`WbChain::buildWholeBodyActiveJointList`，`wb_chain.cpp:330`）

遍历范围是 `wb_runtime.body_joint_names`（接收时从轨迹关节里过滤掉底盘后存的）。

检查对象为 body_state 反馈值（来自 `WbInput::body_state_pos_map`）：

| 检查项                                    | Head 关节      | 其他关节       |
| ----------------------------------------- | -------------- | -------------- |
| `wb_limits_ready == false`                | —              | return false   |
| 关节不在 `body_joint_limit_map`           | —              | return false   |
| 反馈缺失（不在 `body_state_pos_map`）     | drop（continue）| return false  |
| 反馈值 `!isfinite`（NaN/Inf）             | drop（continue）| return false  |

Head 关节缺失/NaN 是唯一被容忍的情况，移除后继续求解。

---

## 4. OSQP 解算前：x0 初始化越界检查（`WbChain::solveWholeBodyMpc`，`wb_chain.cpp:667`）

| 检查项                              | Waist1/Waist2               | 其他关节                         |
| ----------------------------------- | --------------------------- | -------------------------------- |
| `q_meas` 超 `[q_min, q_max]`        | clamp 到边界 + WARN_THROTTLE | 标记 oob + ERROR_THROTTLE，return false |
| 关节不在 `body_joint_limit_map`     | —                           | return false                     |
| 反馈缺失且轨迹索引越界              | —                           | return false                     |

Waist 越界仅 clamp（计数 `body_state_clamp_cnt`）；其他关节越界置 `body_state_oob_other_joint=true`，遍历结束后该 tick 不求解。

---

## 5. QP 约束构建（`wb_chain.cpp:667+`）

- `q_min` / `q_max` 直接作为状态约束的 `lb` / `ub` 注入 OSQP
- `dq_max * wb_dt` 作为 delta-u 约束的 `dmax`
- 关节不在 `body_joint_limit_map` → **return false**

---

## 6. OSQP 解算结果（`wb_chain.cpp:667+`）

- `solveProblem() != NoError` → **return false**
- `sol.size() < nvar` → **return false**
- ⚠️ **无 NaN 检查**：`sol` 向量直接读取赋值，OSQP 返回 NoError 但含 NaN 时不拦截，会流入下一阶段

---

## 7. 发布前：buildBodyCmdFromPoint（`wb_chain.cpp:397`）

由发布线程通过 `applyLimitAndFill`（`wb_chain.cpp:1099`）调用。

**q_meas 获取三级回退**（不会缺失）：
`FeedbackSnapshot::body_state_pos`（本拍快照）→ `last_body_cmd_pos_`（发布线程独占历史）→ 回退 `q_ref`

| 检查项                            | Waist1/Waist2                  | 其他关节        |
| --------------------------------- | ------------------------------ | --------------- |
| 关节不在 `body_joint_limit_map`   | —                              | return false    |
| 速度饱和                          | clamp(vel, -dq_max, dq_max)    | 同左            |
| 第一次 future 超限                | 去掉反馈项，只用 `dq_ref` 重算 | 同左            |
| 第二次 future 仍超限              | 向内移动则放行，否则 vel=0+WARN | vel=0 + WARN    |

`future = q_meas + vel * wb_dt`，超出 `[q_min, q_max]` 即越限。

`moving_towards_limit` 判断条件：
```
(q_meas 已在限位外) && (future 比 q_meas 更靠近限位内侧) && (dist_after < dist_before)
```
即"已越界但正在往回走"，Waist 关节允许继续运动。

`last_body_cmd_pos_` 在 `buildBodyCmdFromPoint` 内懒初始化（发布线程独占，无需加锁）。

---

## 防护空白

1. **接收阶段 acceleration 的 NaN 不拦截**：NaN 关节丢弃（第 2.1 节）只检查 `positions` / `velocities`，不查 `accelerations`。仅 acceleration 含 NaN 的关节不会被丢弃，进入 clamp 循环后 `fabs(NaN) > ddq_max` 为 false → 既不丢弃也不 clamp，NaN 静默流入 `WbRuntimeData`。

2. **OSQP 解算后无 NaN 检查**：第 6 步没有对 `sol` 做 `isfinite` 检查。若 OSQP 返回 NoError 但解含 NaN，会流入 `buildBodyCmdFromPoint`，最终被速度饱和 clamp 处理（NaN 经 clamp 后行为未定义）或触发 future 位置检查的 vel=0 兜底。

---

## 各阶段防护强度一览

```
启动配置校验（NaN → 禁用整身链路）
    ↓
validateTraj（NaN 关节丢弃 / 位置·速度·加速度全 clamp 接收）  [主线程]
    ↓
buildWholeBodyActiveJointList（NaN/缺失 → Head drop / 其他 return false）  [解算线程]
    ↓
x0 初始化（Waist clamp / 其他越界 return false）       [解算线程]
    ↓
QP 约束（q_min/q_max/dq_max 注入约束）                [解算线程]
    ↓
OSQP 解算（失败/维度异常 return false；⚠️ 无 NaN 检查）[解算线程]
    ↓
buildBodyCmdFromPoint（速度饱和 + 双重 future 检查）   [发布线程，最后防线]
```

---

## 底盘到位死区强制冻结（发布线程，DDR / WB 共用）

到位后底盘若仍跟随 MPC 末段的微小速度指令，会在终点附近抖动。为此在发布前最后一道加了「到位死区」：当底盘已进入轨迹终点邻域时，强制冻结 8 个底盘电机。

**触发条件（位置 + 航向同时满足）**：
- 平面距离 `hypot(odom.x - goal.x, odom.y - goal.y) < chassis_goal_deadzone_radius_xy`（默认 0.02 m）
- 航向差 `|normalizeAngle(goal.yaw - odom.yaw)| < chassis_goal_deadzone_yaw_deg`（默认 5°）

**冻结动作**：对 `kSteerJointNames` + `kHubJointNames` 共 8 个底盘电机：
- `position` = `body_state` 反馈值（反馈缺失时保持 body_cmd 当前值，避免跳变，不强写 0）
- `velocity` = 0
- body_cmd 中已存在则覆盖，不存在则追加

**终点（goal）来源与生命周期**：
- goal = 轨迹终点的 base x/y/yaw，是整条轨迹的固定属性，在 `ingestPending` 阶段算一次。
  - DDR：`pending_.traj.traj.getPstate(duration)` 的 (x, y, yaw)。
  - WB：末点 `points.back()` 的 `base_x/base_y/base_yaw_joint` 分量；arm-only 轨迹无 base 关节 → 不设 goal。
- goal 存放在 `PendingData` 内（`goal_x/y/yaw` + `has_goal`），随 `set`（清旧）/`setGoal`/`reset`/`running_ = pending_` 自动维护生命周期，与轨迹有效周期一致。
- solve 线程在 `tick`（DDR）/`runWholeBodyMpcSolve` 与 `writeStandstillPlan`（WB）建 plan 时，把 `running_`/`wb_exec` 的 goal 拷进 `DdrControlPlan`/`WbControlPlan`（已有的 `plan_mutex_` 跨线程通道）；hold plan 不带 goal。
- 发布线程经 `getActiveGoal()` 在 `plan_mutex_` 下读 `current_plan_` 的 goal。

**调度位置**：`MpcController::applyChassisGoalDeadzone`（`src/mpc.cpp`），在 `publishLoop` 的 `if (!body_cmd.name.empty())` 内、`augmentWithGripperCtrl` 之后、`body_cmd_pub_->publish` 之前调用，是底盘指令发布前的最后一道。无 goal / 无 odom / 无 body_state 反馈时整体跳过；IDLE 状态本就无 active goal，由 `idleChassisHold` 负责冻结，死区在此自然不介入。


## 按启动 URDF 过滤实际发布关节

`src/mpc_chain_parameter_loading.cpp:336` 在启动时读取 `urdf_path`，以控制器支持的
固定关节名单和实际 URDF joint 的交集构造发布名单；兼容 Head01/Head02 旧名称。
模型中的 fixed 夹爪关节仍是执行器通道，URDF 独有的被动显示关节不会加入控制输出。
该加载不依赖 comm_proxy 限位开关，URDF 无法读取时启动失败，不回退到全关节输出。

普通输出在 `src/mpc.cpp:441`、软停/硬停输出在 `src/mpc.cpp:304` 于最终发布前过滤。
过滤同时保留 name/position/velocity/effort 的对应关系及原有顺序，不补零、不修复 NaN；
模型内关节的反馈故障和硬停三字段 NaN 语义保持。空名单输出空数组，不恢复全关节。
名单仅在启动时生成，更换部署 URDF 后需重启 controller。
