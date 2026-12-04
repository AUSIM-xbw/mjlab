# P1-7 重构实施计划：提取 4WIS 运动学

## 当前状态分析

经过代码审查，发现 `fillBodyCmdChassisFromVW` 函数包含了多个职责：
1. **纯运动学逆解**：从底盘速度 (vx, vy, ω) 计算各轮期望速度和舵轮角度
2. **角度连续化**：选择最接近历史值的舵轮角度候选
3. **PD 控制**：计算舵轮速度控制量
4. **状态管理**：维护历史状态、构造 JointState

## 重构策略

**第一步：提取纯运动学核心**

创建 `FourWISKinematics` 类，只负责纯运动学计算：

```cpp
// include/four_wis_kinematics.h

struct FourWISParams {
    double chassis_length;      // 轴距 (m)
    double chassis_width;       // 轮距 (m)
    double wheel_radius;        // 轮半径 (m)
    std::array<std::pair<double, double>, 4> steer_limits;  // 每个轮的舵轮角度限位 [min, max]
    std::array<int, 4> hub_velocity_direction_signs;  // 轮毂速度方向符号
};

struct ChassisVelocity {
    double vx;      // 前向速度 (m/s)
    double vy;      // 侧向速度 (m/s)
    double omega;   // 角速度 (rad/s)
};

struct WheelCommand {
    double steer_angle_rad;      // 舵轮目标角度 (rad)
    double hub_velocity_rad_s;   // 轮毂角速度 (rad/s)
    bool flipped;                // 是否反转
};

struct FourWISResult {
    std::array<WheelCommand, 4> wheels;  // LF, RF, RR, LR
    bool is_static;                       // 是否静止状态
};

class FourWISKinematics {
public:
    explicit FourWISKinematics(const FourWISParams& params);

    // 纯运动学逆解（无历史，可能跳变）
    FourWISResult solveInverseKinematics(const ChassisVelocity& cmd) const;

    // 带角度连续化的逆解（考虑历史值，选择最接近的候选）
    FourWISResult solveWithContinuity(
        const ChassisVelocity& cmd,
        const std::array<double, 4>& prev_steer_angles) const;

private:
    FourWISParams params_;
    
    // 轮子位置（相对底盘中心）
    std::array<std::array<double, 2>, 4> wheel_positions_;
    
    // 计算单个轮子的期望速度
    std::array<double, 2> computeWheelVelocity(
        const ChassisVelocity& cmd, size_t wheel_idx) const;
    
    // 选择最佳舵轮角度候选（考虑限位和历史）
    WheelCommand selectBestCandidate(
        double desired_steer,
        double desired_hub_vel,
        double prev_steer,
        size_t wheel_idx) const;
};
```

## 实施步骤

### Step 1: 创建测试基线（1-2小时）

**1.1 创建测试文件结构**
```bash
mkdir -p D:\projects\mpc_project\controller\test\unit
```

**1.2 编写单元测试**

创建 `test/unit/test_four_wis_kinematics.cpp`，测试用例：

1. **纯前进运动**：vx=1.0, vy=0, ω=0
   - 预期：所有舵轮角度=0，所有轮毂速度相同
   
2. **原地旋转**：vx=0, vy=0, ω=1.0
   - 预期：舵轮角度形成对角模式，轮毂速度符号交替
   
3. **纯横移**：vx=0, vy=1.0, ω=0
   - 预期：所有舵轮角度=±π/2
   
4. **组合运动**：vx=0.5, vy=0.5, ω=0.5
   - 验证几何关系正确
   
5. **角度连续化**：
   - 给定 prev_steer=[0.1, 0.1, 0.1, 0.1]
   - 目标角度=3.0 rad (接近 π)
   - 验证选择 3.0 而非 -0.14 (3.0 - π)
   
6. **限位约束**：
   - 期望角度超出限位时，验证 clamp 到边界

**1.3 从现有代码提取测试数据**

在提取前，先在现有代码中插入日志，记录一次完整运行的输入输出：
- 输入：cmd_vel (vx, vy, ω)
- 输出：4个舵轮角度、4个轮毂速度
- 历史：prev_steer_angles

这些数据作为回归测试的 golden reference。

### Step 2: 实现 FourWISKinematics 类（2-3小时）

**2.1 创建头文件**
```bash
# 创建文件
D:\projects\mpc_project\controller\include\four_wis_kinematics.h
```

**2.2 创建实现文件**
```bash
D:\projects\mpc_project\controller\src\four_wis_kinematics.cpp
```

**2.3 实现核心算法**

从 `ddr_chain.cpp:670-780` 提取核心逻辑，重点：
- 轮子位置计算（行 670-677）
- 单轮速度计算（行 686-688）
- 舵轮角度计算（行 713）
- 候选角度选择（行 715-748）
- 轮子反转逻辑（行 732-734）

**2.4 编译测试**
```bash
# 更新 CMakeLists.txt 添加新文件
# 编译
colcon build --packages-select mpc_controller

# 运行单元测试
colcon test --packages-select mpc_controller
```

### Step 3: 替换第一处调用点（DDR链路）（1小时）

**3.1 修改 ddr_chain.h**
添加成员：
```cpp
private:
    FourWISKinematics kinematics_;  // 运动学求解器
```

**3.2 修改 ddr_chain.cpp 构造函数**
初始化 kinematics_：
```cpp
DdrChain::DdrChain(...) 
    : ...
    , kinematics_(buildKinematicsParams(p_))  // 从 p_ 构造参数
{
    ...
}
```

**3.3 重写 fillBodyCmdChassisFromVW**

保留：PD控制、JointState构造、状态管理
替换：纯运动学计算部分

```cpp
void DdrChain::fillBodyCmdChassisFromVW(...) {
    // ... (前置代码：ensure_joint_exists, deadband 等)
    
    // 调用运动学求解器
    ChassisVelocity cmd{filtered_vx, filtered_vy, chassis_omega};
    FourWISResult result = kinematics_.solveWithContinuity(cmd, last_steer_position_rad_);
    
    if (result.is_static) {
        // 静止状态的PD控制（保留原逻辑）
        ...
        return;
    }
    
    // 遍历4个轮子，应用运动学结果 + PD控制
    for (size_t i = 0; i < 4; ++i) {
        const auto& wheel = result.wheels[i];
        
        // PD控制计算舵轮速度（保留原逻辑）
        double steer_vel = computeSteerVelocityPD(
            wheel.steer_angle_rad,
            last_steer_position_rad_[i],
            ...
        );
        
        // 填充到 body_cmd
        body_cmd.position[steer_it->second] = wheel.steer_angle_rad;
        body_cmd.velocity[steer_it->second] = steer_vel;
        body_cmd.position[hub_it->second] = 0.0;
        body_cmd.velocity[hub_it->second] = wheel.hub_velocity_rad_s;
        
        last_steer_position_rad_[i] = wheel.steer_angle_rad;
    }
    ...
}
```

**3.4 在编译机Docker中测试**

上传修改后的代码，重新编译，在Docker中运行节点验证。

### Step 4: 依次替换其他3处调用点（各1小时）

按顺序：
1. `wb_chain.cpp` - WB链路
2. `viservo_chain.cpp` - VISERVO链路  
3. `mpc.cpp` - MpcController中的副本

每次替换后：
1. 编译通过
2. 单元测试通过
3. 在Docker中运行节点验证

### Step 5: 清理与文档（30分钟）

**5.1 删除注释掉的旧代码**

**5.2 更新文档**
- 更新 `CLAUDE.md` 添加新文件说明
- 更新 `MPC_BUILD_AND_RUN.md` 提及重构
- 在 `logit_and_constructionmd/` 创建 `FourWISKinematics设计.md`

**5.3 提交**
```bash
git add include/four_wis_kinematics.h src/four_wis_kinematics.cpp test/unit/test_four_wis_kinematics.cpp
git commit -m "refactor(P1-7): extract FourWISKinematics class

- Extract 4WIS inverse kinematics from 4 duplicated implementations
- Create unit tests for kinematics algorithm
- Replace all 4 call sites with new class
- Reduce codebase by ~750 lines of duplication

Refs: mpc_controller_refactoring_claude.md P1-7"
```

## 预期效果

**代码减少：**
- ddr_chain.cpp: -180行
- wb_chain.cpp: -180行
- viservo_chain.cpp: -180行
- mpc.cpp: -180行
- 新增: four_wis_kinematics.h/cpp +200行
- **净减少：~520行**

**可测试性提升：**
- 运动学算法可独立测试，无需启动ROS节点
- 测试覆盖率从0% → 100%（针对运动学部分）

**可维护性提升：**
- 4WIS算法统一在一处，任何改进只需修改一次
- 接口明确，职责清晰

## 风险与缓解

**风险1：提取后行为不一致**
- 缓解：单元测试 + Docker运行验证
- 回滚：保留旧代码注释，验证通过后再删除

**风险2：性能下降**
- 缓解：函数标记 `inline`，编译器会内联小函数
- 验证：在200Hz发布循环中测量耗时

**风险3：编译机环境问题**
- 缓解：已有可用的Docker容器，编译环境稳定
- 备选：本地Windows交叉编译（但更复杂）

## 时间估算

| 步骤 | 预计耗时 | 备注 |
|------|---------|------|
| Step 1: 测试基线 | 1-2小时 | 编写6个单元测试用例 |
| Step 2: 实现类 | 2-3小时 | 核心算法提取 |
| Step 3: 替换DDR | 1小时 | 第一个调用点 |
| Step 4: 替换其他3处 | 3小时 | 每处约1小时 |
| Step 5: 清理文档 | 0.5小时 | |
| **总计** | **7.5-9.5小时** | 约1-1.5个工作日 |

## 下一步

准备开始执行 Step 1：创建测试基线。

需要确认：
1. 是否需要我现在就开始创建测试文件？
2. 还是先在现有代码中插入日志收集测试数据？
