# VISERVO 视觉伺服链路架构（更新版）

第三条链路 `VIservo_chain`（视觉伺服）的设计、数据流与实现说明。
对应代码 `src/viservo_chain.cpp`、`include/viservo_chain.h`、`src/mpc.cpp`。

与前两条链路（`DdrChain` / `WbChain`）并列，由 `MpcController` 统一调度，按 `WorkChainState` 状态机切换。

---

## 一、链路定位与总体思路

VISERVO 接收**上游已求解的关节角轨迹**（`trajectory_msgs/JointTrajectory`）+ 底盘速度指令（`geometry_msgs/Twist`），上肢走发布线程 PD 跟踪、底盘走 v/w 直接逆解。

| 维度 | WB（整身 MPC） | VISERVO（视觉伺服） |
|------|----------------|---------------------|
| 输入 | 关节空间轨迹 `JointTrajectory`（长轨迹序列） | 关节轨迹 `JointTrajectory`（单点，强时效）+ 底盘 `Twist` |
| 上肢求解 | OSQP 联合优化 | **无求解**（直接转发上游关节角）|
| 底盘 | MPC 优化 v/w | **直接使用** `cmd_vel` |
| 耦合 | 底盘 + 上肢联合优化 | 完全解耦（底盘、上肢独立） |
| 时效性 | 预测时域 T 步 | 来一帧即覆盖（无时间门控） |
| 发布线程 | OSQP plan 插值 | PD（position 经 clamp） |

**核心特点**：
- **无求解**：tick 只做数据转发 + 兜底（无 IK、无 MPC）。
- **三级优先级**：ik 指令 > last_body_cmd_point_ > body_state（连续性保护）。
- **ik 不过期**：收到一次 ik 后，直到退出链路前一直使用最后一帧（与底盘超时机制不同）。
- **强时效性**：来一帧即覆 pending → running，无时间门控。
- **容错性**：NaN 关节丢弃、超限 clamp、无有效数据时发 standstill。

---

## 二、状态机集成

### 2.1 新增状态

`WorkChainState` 增加 `VISERVO_ACTIVE = 3`（`mpc_common.h`）。`UpperHoldState` 不变。

### 2.2 FsmState 门控（accept set）

VISERVO 只在特定 FsmState 下工作。判定是**静态、编译期固定、无锁安全**的：

```cpp
// viservo_chain.cpp
static const std::array<uint8_t, 1> kAcceptStates = {
    morphi_msgs::msg::FsmState::STATE_SERVO_ALIGN,   // 视觉伺服 / 遥操作对准态
};
```

将来扩展只改这里重新编译。

### 2.3 进入与退出

| 时机 | 触发 | 动作 | on_transition_ |
|------|------|------|----------------|
| 进入 | `activateIfReady` 见 IDLE 且收到 fresh 数据 | `IDLE → VISERVO_ACTIVE` + `HOLD_OFF` | **不调** |
| 退出 | `tick` 检测 FsmState 离开 accept set | `→ IDLE` + `HOLD_ON` + 清场 | **调用（唯一调用点）** |

**关键约定**：
- `on_transition_()`（= `clearPlansOnTransition`）**只在 tick 退出边沿调用一次**，进入时绝不调用。
- 退出后置 `HOLD_ON`，与 WB 一致——退出后上肢由 WB 的 hold 通路锚定保持。
- publishLoop 的 viservo 分支也调 `stripChassisAndRecordBodyPoint` 记录 body point，供 hold 锚点使用。

---

## 三、三线程数据流与三级优先级

### 3.1 pending/running 队形（对称 WB/DDR）

VISERVO 的数据流与 WB/DDR 对称：MpcController 持 shared_ptr 收件箱，VIservo_chain 内持 `pending`/`running` 两级数据槽。

**数据槽（解算线程独占）**：
```cpp
// viservo_chain.h
ViservoSlot<geometry_msgs::msg::Twist>              cmd_vel_pending_;
ViservoSlot<geometry_msgs::msg::Twist>              cmd_vel_running_;
ViservoSlot<trajectory_msgs::msg::JointTrajectory>  ik_joint_position_viservo_pending_;
ViservoSlot<trajectory_msgs::msg::JointTrajectory>  ik_joint_position_viservo_running_;

// ViservoSlot<T> 模板（mpc_common.h，复用 WB 结构）
template<typename T>
struct ViservoSlot {
    bool valid = false;
    double update_sec = 0.0;  // 最后更新时刻（用于底盘超时判定）
    T data;
    void set(const T& d, double t) { data = d; update_sec = t; valid = true; }
    void reset() { valid = false; data = T(); }
};
```

**收件箱（MpcController 持有，跨线程 mutex 保护）**：
```cpp
// mpc.h
std::shared_ptr<geometry_msgs::msg::Twist> cmd_vel_viservo_inbox_;
std::mutex cmd_vel_viservo_inbox_mutex_;

std::shared_ptr<trajectory_msgs::msg::JointTrajectory> ik_joint_trajectory_cmd_inbox_;
std::mutex ik_joint_trajectory_cmd_inbox_mutex_;
```

### 3.2 last_body_cmd_point_ 与全局 inbox

**新增机制**（与 WB 完全对称）：

```cpp
// viservo_chain.h（解算线程独占）
sensor_msgs::msg::JointState last_body_cmd_point_;  // 上次发布的 body point（剥离底盘后）
bool has_last_body_cmd_point_ = false;              // 是否有历史数据

// mpc.h（跨线程共享，mutex 保护）
std::shared_ptr<sensor_msgs::msg::JointState> last_pub_body_point_inbox_;  // 全局 inbox
std::mutex last_pub_body_point_mutex_;
```

**数据流**：
```
发布线程（publishLoop）
  ├─ body_cmd = readControlInto(...)  // 实际发布的 body_cmd
  └─ stripChassisAndRecordBodyPoint(body_cmd)
     → 剥离底盘 8 电机（steer + hub）
     → 写入 last_pub_body_point_inbox_（mutex 保护）

解算线程（solveLoop）
  ├─ pub_point = last_pub_body_point_inbox_（读取 inbox，mutex 保护）
  ├─ wb_chain_->setLastBodyCmdPoint(*pub_point)
  └─ viservo_chain_->setLastBodyCmdPoint(*pub_point)  // VISERVO 也使用
     → last_body_cmd_point_ = *pub_point
     → has_last_body_cmd_point_ = true

tick（解算线程）
  └─ 优先级 2：buildRefPointFromLastCmd(plan.ref_point)
     → 使用 last_body_cmd_point_（上次发布值）
```

**关键特性**：
- **跨链路持久化**：inbox 在 MpcController 中，不受 `clearPlan` 影响。
- **瞬间恢复**：退出 VISERVO 再进入时，solveLoop 第一帧从 inbox 恢复 `last_body_cmd_point_`（延迟 1 帧 ~10ms）。
- **连续性保护**：ik 停止、body_state 异常、退出后重新进入都能保持最后姿态。

### 3.3 解算线程（activateIfReady + tick）

**activateIfReady（无参）**——门控 + 进入边沿置态 + pending→running 提升：
```
 ├─ FsmState 门控：不在 accept set → return（不激活）
 ├─ 锁 state_machine_mutex_：
 │    若当前态 ∉ {IDLE, VISERVO_ACTIVE} → return（别的链路在跑）
 │    若 IDLE → 切 VISERVO_ACTIVE + HOLD_OFF（不调 on_transition_）
 └─ pending → running 提升（无 now>=start 时间门控；来一帧即提升）：
      cmd_vel_pending_.valid → cmd_vel_running_ = pending; pending.reset()
      ik_joint_position_viservo_pending_.valid 且 points 非空
                               → ik_joint_position_viservo_running_ = pending; pending.reset()
```

激活成功后 MpcController 清 DDR/WB 的 pending/holding（对称性防过时轨迹误激活）。

**tick（核心转发逻辑）**：
```
1. FsmState 检查：离开 accept set
   → 锁 state_machine_mutex_ → on_transition_() → IDLE + HOLD_ON → return

2. 底盘：cmd_vel_running_.valid 时，
     if now - cmd_vel_running_.update_sec > chassis_cmd_timeout_sec(默认 0.3s) 
        → cmd_vel=0, chassis_timed_out=true
     else → cmd_vel=cmd_vel_running_.data
   未激活过 → cmd_vel=0。plan.has_chassis 永远 true。
   （超时 = running 没被新数据更新；仅底盘有超时）

3. 上肢：三级优先级（ik > last_body_cmd_point_ > body_state）
   
   【优先级 1：ik 指令】
   if (ik_joint_position_viservo_running_.valid && !points.empty()) {
       → 逐关节校验 body_state（非 Head 关节缺失/NaN → abort_upper = true）
       → 若 abort_upper 或过滤后为空 → 降级到优先级 2/3
       → 否则使用 ik 指令：
          plan.ref_point.name = jt.joint_names
          plan.ref_point.position = jt.points[0].positions   // 已在校验阶段 clamp
          plan.ref_point.velocity = jt.points[0].velocities  // 已对齐或补 0
   }
   
   【优先级 2：last_body_cmd_point_】（连续性保护）
   else if (has_last_body_cmd_point_ && !last_body_cmd_point_.name.empty()) {
       → buildRefPointFromLastCmd(plan.ref_point)
       → 使用上次发布线程的 body_cmd（经 stripChassisAndRecordBodyPoint 记录到 inbox）
       → 作用场景：
          - ik 停止后保持最后姿态
          - body_state 异常时兜底（abort_upper）
          - 退出后重新进入（inbox 保留，瞬间恢复）
   }
   
   【优先级 3：body_state】（冷启动兜底）
   else {
       → writeStandstillRefPoint(in, plan.ref_point)
       → 候选关节（Waist2/3 + 双臂 14）中有 body_state 反馈的，用当前测量值
       → 只在首次进入且 inbox 为空时出现（通常只有 1 帧 ~10ms）
   }
   
   plan.has_upper 永远 true。

4. 锁 plan_mutex_ 写 current_plan_。
```

**关键机制**：
- **ik 不过期**：`ik_joint_position_viservo_running_` 不会自动清空，只在 `activateIfReady` 提升时覆盖，或 `clearPlan` 时清空。收到一次 ik 后，**直到退出链路前一直使用最后一帧**。
- **last_body_cmd_point_ 持久化**：通过 `last_pub_body_point_inbox_`（MpcController 全局 inbox）跨链路保留，退出 VISERVO 再进入时瞬间恢复（1 帧 ~10ms）。
- **三级优先级分布**：
  - 正常运行：99.9% ik（持续有效）
  - 异常/退出：0.1% last_cmd（连续性保护）
  - 冷启动：~0% standstill（首帧兜底，极短暂）

### 3.4 发布线程（readControlInto）

```
 ├─ 锁 plan_mutex_ 读 current_plan_（无 plan 则跳过本拍）
 ├─ has_upper → buildBodyCmdFromPoint（PD + 三层限位，viservo 自己的副本）
 │    └─ PD 控制：dq_cmd = dq_ref + kp*(q_ref - q_meas) + kd*(e_now - e_last)
 │       三层防护：① clamp 到 [q_min, q_max]  ② velocity 限幅  ③ NaN 填 q_meas
 └─ has_chassis → fillBodyCmdChassisFromVW（底盘逆解，viservo 自己的副本）
      └─ 四轮独立转向逆解 + 舵轮 PD 伺服（复用 controller_stage2 参数）
```

**三层限位防护**（与 WB 一致）：
1. **位置限位**：`std::clamp(q_cmd, q_min, q_max)`
2. **速度限幅**：`std::clamp(dq_cmd, -dq_max, dq_max)`
3. **NaN 兜底**：`std::isfinite` 检查，NaN 时用 `q_meas`

### 3.5 清场逻辑（clearPlan）

```cpp
// viservo_chain.cpp
void VIservo_chain::clearPlan() {
    // 1. 清控制 plan
    {
        std::lock_guard<std::mutex> lk(plan_mutex_);
        current_plan_.reset();
    }
    
    // 2. 清数据槽（pending + running 两路）
    cmd_vel_running_.reset();
    ik_joint_position_viservo_running_.reset();
    resetPending();  // 清 pending
    
    // 3. 清上次 body point（解算线程独占）
    last_body_cmd_point_ = sensor_msgs::msg::JointState();
    has_last_body_cmd_point_ = false;
    
    // 注：MpcController 的 inbox 不清——退出后保留，重新进入时瞬间恢复
}
```

**inbox 不清空的意义**：
- **跨会话保留**：VISERVO 内部清空，但 inbox 在 MpcController 中，不受影响。
- **瞬间恢复**：重新进入时，solveLoop 第一帧从 inbox 恢复 `last_body_cmd_point_`。
- **连续性**：即使短暂切走再切回，也能保持最后姿态（不会跳回 body_state）。

---

## 四、启动初始化与 upper hold

### 4.1 初始状态

```cpp
// mpc.h
WorkChainState work_chain_state_ = WorkChainState::IDLE;
UpperHoldState upper_hold_state_ = UpperHoldState::HOLD_ON;  // 启动即 HOLD_ON
```

### 4.2 inbox 初始化（publishLoop）

**位置**：publishLoop 中，IDLE 分支之后、Upper hold 之前

```cpp
// mpc.cpp publishLoop
} else { // IDLE
    ddr_chain_->idleChassisHold(body_cmd, cmd_vel, fb);
    publish_cmd_vel = true;
}

// ---- 初始化 inbox：从 body_state 构造（启动时使用）----
{
    std::lock_guard<std::mutex> lk(last_pub_body_point_mutex_);
    if (!last_pub_body_point_inbox_ && fb.has_body_state) {
        // inbox 为空且有 body_state，初始化
        initializeUpperHoldFromBodyState(fb.body_state_pos);
    }
}

// Upper hold（HOLD_ON && hasLastBodyCmdPoint）
if (hold_state == HOLD_ON && wb_chain_->hasLastBodyCmdPoint()) {
    // 添加上肢到 body_cmd
}
```

**initializeUpperHoldFromBodyState 实现**：
```cpp
// mpc.cpp
void MpcController::initializeUpperHoldFromBodyState(
    const std::unordered_map<std::string, double>& body_state_pos_map)
{
    // 直接使用 kRequiredBodyJoints（包含所有上肢：腰、双臂、夹爪、头部）
    // 注意：调用者必须已持有 last_pub_body_point_mutex_ 锁
    auto snap = std::make_shared<sensor_msgs::msg::JointState>();
    snap->header.stamp = now();

    for (const auto& jn : kRequiredBodyJoints) {
        auto it = body_state_pos_map.find(jn);
        if (it != body_state_pos_map.end() && std::isfinite(it->second)) {
            snap->name.push_back(jn);
            snap->position.push_back(it->second);
            snap->velocity.push_back(0.0);
        }
    }

    // 最少 1 个关节
    if (snap->name.size() >= 1) {
        last_pub_body_point_inbox_ = snap;
        RCLCPP_INFO_ONCE(get_logger(),
            "[mpc] Initialized upper hold from body_state (%zu joints)", snap->name.size());
    }
}
```

### 4.3 启动时行为

#### 场景 1：有 body_state

```
t=0.02s: publishLoop 第一帧
         ├─ IDLE: idleChassisHold → body_cmd = 底盘 8
         ├─ if (!inbox && has_body_state) → true ✓
         │  → initializeUpperHoldFromBodyState
         │  → inbox = [Waist1, Waist2, ..., Head2]（21 个关节）
         └─ if (HOLD_ON && hasLastBodyCmdPoint()) → false
            （solveLoop 还未从 inbox 恢复）
         → 发布：底盘 8（无上肢）

t=0.02s: solveLoop 第一帧
         ├─ pub_point = inbox ✓
         ├─ setLastBodyCmdPoint → has_last_body_cmd_point_ = true
         └─ if (HOLD_ON && hasLastBodyCmdPoint()) → true ✓
            → holdTick ✓

t=0.04s: publishLoop 第二帧
         ├─ if (!inbox && has_body_state) → false（inbox 已有）
         └─ if (HOLD_ON && hasLastBodyCmdPoint()) → true ✓
            → readHoldControlInto → 添加上肢 ✓
         → 发布：底盘 8 + 上肢 21 ✓
```

**结果**：第一帧只发布底盘，第二帧起发布底盘 + 上肢（保持 body_state 初始姿态）。

#### 场景 2：无 body_state

```
持续：
  → if (!inbox && has_body_state) → false（无 body_state）
  → if (HOLD_ON && hasLastBodyCmdPoint()) → false（inbox 未初始化）
  → 发布：底盘 8（position=0.0, velocity=0.0）

一旦 body_state 到达：
  → 立即初始化 inbox
  → 下一帧发布上肢
```

**结果**：等待 body_state，一旦到达立即初始化（延迟 2 帧 ~40ms）。

### 4.4 依赖链

```
body_state 
  ↓ (卡住)
last_pub_body_point_inbox_ 
  ↓ (卡住)
wb_chain_->hasLastBodyCmdPoint() 
  ↓ (卡住)
wb hold 的解算（holdTick）和发布（readHoldControlInto）
```

**双重门控**：
```cpp
if (HOLD_ON && hasLastBodyCmdPoint())
```

- `HOLD_ON`：用户意图（想要保持）
- `hasLastBodyCmdPoint()`：有能力保持（有历史数据）

**安全兜底**：即使 `HOLD_ON`，没有 body_state 也不会初始化 inbox，避免错误控制。

---

## 五、关键设计决策

### 5.1 为什么 ik 不过期？

#### ✅ 合理性
- **姿态保持**：机械臂应该保持最后指令的姿态，不能突然归零。
- **连续性**：即使上游偶尔丢帧，机械臂也保持稳定。
- **对称性**：与 WB 链路的轨迹行为一致（轨迹结束后保持终点）。

#### 🆚 底盘超时的原因
- **安全性**：底盘失控会移动，必须超时停止。
- **速度指令**：`cmd_vel` 是速度，持续生效会持续移动。
- **位置指令**：ik 是位置，持续生效只是保持不动。

### 5.2 三级优先级的作用

| 优先级 | 来源 | 使用场景 | 出现频率 |
|-------|------|---------|---------|
| 1. ik 指令 | `ik_joint_position_viservo_running_` | 正常运行 | 99.9% |
| 2. last_body_cmd_point_ | 发布线程上次值（inbox） | ik 停止、body_state 异常、退出后重新进入 | 0.1% |
| 3. body_state | 当前测量值 | 首次进入 inbox 为空 | ~0%（1帧） |

**连续性保护**：
- 优先级 2 提供历史兜底，防止姿态跳变。
- 优先级 3 只在冷启动时短暂出现（~10ms），立即被优先级 2 替代。

### 5.3 inbox 不清空的意义

**跨会话持久化**：
- VISERVO 退出时 `clearPlan` 清空内部副本（`last_body_cmd_point_`）。
- 但 inbox（`last_pub_body_point_inbox_`）在 MpcController 中，不受影响。
- 重新进入时，solveLoop 第一帧从 inbox 恢复，延迟仅 1 帧（~10ms）。

**好处**：
- 短暂切走再切回，保持最后姿态（不会跳回 body_state）。
- 提供连续性，避免姿态跳变。

---

## 六、总结

### 6.1 核心特点

1. **无求解**：tick 只做数据转发 + 兜底（无 IK、无 MPC）。
2. **三级优先级**：ik > last_cmd > body_state（连续性保护）。
3. **ik 不过期**：收到一次后直到退出前一直有效。
4. **inbox 持久化**：跨链路保留，瞬间恢复（1 帧 ~10ms）。
5. **启动 HOLD_ON**：自动从 body_state 初始化 inbox。

### 6.2 与 WB 的对称性

| 项目 | WB | VISERVO |
|------|----|---------| 
| last_body_cmd_point_ | ✅ | ✅ |
| setLastBodyCmdPoint | ✅ | ✅ |
| inbox 机制 | ✅ | ✅（共用） |
| clearPlan 清空 | ✅ | ✅ |
| inbox 不清空 | ✅ | ✅ |
| 瞬间恢复 | ✅ | ✅ |

### 6.3 数据流总览

```
上游 ik_joint_trajectory_cmd
  ↓ (主线程回调)
MpcController::ik_joint_trajectory_cmd_inbox_
  ↓ (solveLoop 消费)
ik_joint_position_viservo_pending_
  ↓ (activateIfReady 提升)
ik_joint_position_viservo_running_
  ↓ (tick 使用，不过期)
plan.ref_point
  ↓ (publishLoop)
body_cmd
  ↓ (stripChassisAndRecordBodyPoint)
last_pub_body_point_inbox_（全局，持久化）
  ↓ (solveLoop 读取)
last_body_cmd_point_（链路内副本）
  ↓ (优先级 2 使用)
plan.ref_point（兜底）
```

---

**文档版本**：2026-06-26（基于三级优先级 + inbox 持久化实现）

## Hotel VLA EEF 接入

- 独立订阅 `/model/ik_joint_trajectory_cmd`，仅在 MODEL 状态接收。
- 来源门控位于 `ControllerInbox` 的 FSM mutex；首条有效 joint/WB 或 IK 为当前 epoch 选定唯一来源。进入/退出 MODEL 清旧控制 inbox，`solveLoop` 清 plan，发布前校验 epoch，拒绝旧会话输出。
- `ControllerCoordinator` 在 MODEL 只转交选中的 model IK，普通 auto/manual 目标及底盘速度不借入 MODEL。joint/WB、auto/manual 的原 FSM gate 保留。
- 沿用 hotel 的 `WorkChainStateMachine`、VISERVO 发布线程 reset 请求和配置的 PD/force 后端；MODEL 原始 IK 同样交给 trajectory processor，发布时排除它拥有的关节，避免双控。
- 模型侧以 NaN 表达无腰部目标；controller 不额外强制最终三腰 NaN，历史补齐与后处理仍由原有运控策略负责。
- `validation_tests/manual/model_ik_routing_ros_test.py` 为合成消息联调，仅可运行于 `--network none` 的隔离 ROS 图；不替代真机闭环验证。
