# MZ2603 V1.1 蒸馏接口使用说明

教师模式运行解析 IK 和共享轨迹 MPC，对外提供目标求解结果和实际采用的关节加速度。
Policy 模式接收外部加速度，通过 C++ 指令积分和前馈力矩计算生成整机指令。

| `distillation.mode` | 输入 | 输出 |
| --- | --- | --- |
| `off`（默认） | 现有控制输入 | 原有 `/body_cmd` |
| `teacher` | 双手 `/target_pose`、`/body_state` | `/teacher/ik_result`、`/teacher/acceleration` |
| `policy` | `/policy/acceleration`、`/body_state` | `/body_cmd` |

教师 MPC 和 Policy 在 `TELEOP` 或 `TELEOP_MANUAL` 下接收动作参考。`/fsm_state` 的类型是
`morphi_msgs/msg/FsmState`，对应的 `state_code` 分别是 2 和 98。启动参数选择 `mpc` 的运行模式。

## 构建和启动

在含这两个源码包及现有 ROS 依赖的 colcon 工作区执行。控制器沿用部署所需的 `morphi_msgs`、`mpc_base`、`traj_opt`、Pinocchio、OSQP 和 morphilog。Python 的 ROS 环境随工作区一起加载。

这版 controller 的 morphilog 需要提供 `init_for_node_with_cleanup_affinity()`，节点启动时读取原部署的日志配置。本机 OSQP 如果启用了中断支持，可在本地 ROS 参数中用 `shared_trajectory.parallelism=1` 调试。V1.1 默认的四路并行需要带 profiling 且关闭中断支持的 OSQP。

```bash
colcon build --packages-select analytic_ik_service mpc_controller --cmake-args -DCMAKE_BUILD_TYPE=Release
source install/setup.bash
```

本地仿真用 MZ2603 V1.1 的完整 URDF 路径覆盖板端默认路径。两个模式分别启动，切换时先结束当前 controller。

```bash
ros2 launch mpc_controller mpc_real.launch.py robot_version:=MZ2603_V1.1 \
  urdf_path:="$MZ2603_URDF" distillation_mode:=teacher

ros2 launch mpc_controller mpc_real.launch.py robot_version:=MZ2603_V1.1 \
  urdf_path:="$MZ2603_URDF" distillation_mode:=policy
```

教师模式还要以 `distillation.mode=teacher` 启动 IK。把 `IK_CONFIG_DIR` 设为包含
`analytic_ik_service_node.yaml` 的 MZ2603 V1.1 配置目录。

```bash
ros2 run analytic_ik_service analytic_ik_service_node --cfg-dir "$IK_CONFIG_DIR" \
  --ros-args -p distillation.mode:=teacher
```

教师 IK 在首帧有效目标到来时使用新鲜的 `/body_state` 初始化。反馈不足时会为该目标
返回带时间戳的失败结果。仿真使用 ROS 仿真时钟时，两节点和目标发布端使用同一个时钟。

## 教师模块

1. 控制状态进入 `TELEOP`，持续发送带时间戳的 `/body_state`
   （`sensor_msgs/msg/JointState`）。关节名、位置和速度按结构关节侧定义，
   旋转关节使用 rad 和 rad/s。
2. 向 `/target_pose`（`geometry_msgs/msg/PoseArray`）发送 `[left, right, waist]`
   三个槽位。两个手部目标均须有效，分别对应 `Larm09_link` 和 `Rarm09_link`。
   腰部按 V1.1 的 `operator_passive` 配置处理。
3. 订阅 `/teacher/ik_result`（`analytic_ik_service/msg/TeacherIkResult`，`RELIABLE`）。
   `header.stamp` 是原始目标时间戳。`success` 表示双手求解成功且参考已发布。
   `left_success` 和 `right_success` 是逐侧结果，失败时 `reason` 给出原因。
   成功消息的 `trajectory_stamp` 对应交给 MPC 的参考点。目标格式错误、单手缺失、
   反馈不足和求解失败均可返回带原始时间戳的失败结果。
4. 用 `BEST_EFFORT` 订阅 `/teacher/acceleration`（`mpc_controller/msg/TeacherAcceleration`）。
   MPC 受理首个双手参考后，在每个新控制拍完成计算时发布结果。`header.stamp` 和
   `decision_stamp` 都是 MPC 决策时间。`/body_cmd` 由执行链生成。

```bash
ros2 topic echo /teacher/ik_result --once
ros2 topic echo /teacher/acceleration --qos-reliability best_effort --once
```

- 教师 IK 通过内部话题 `/teacher/ik_joint_trajectory_cmd` 把成功参考送入 MPC。
  IK 按现有 FIFO 消费目标。采集端按原始时间戳匹配结果，跳过失败目标，并给等待设超时。
- `joint_names`、`acceleration` 和 `status` 逐项对应，包含双臂 14 轴和腰部 3 轴。
  `TRACKING` 和 `BRAKING` 分别携带实际采用的跟踪与制动加速度，单位 rad/s²。
  `HOLD` 表示保持，`REUSED` 表示复用端点。无法生成有效加速度的轴标记为 `INVALID`
  并填 NaN，用作 17 轴训练动作时应跳过这种帧。
- 用 `epoch/sequence` 辨别控制拍和漏帧。`reference_time_ns` 是 MPC 的参考时间，
  在 `trajectory_stamp` 所在的时间线上。`feedback_stamp` 表示关节反馈时间。
  `position_start`、`velocity_start`、`integration_start_ns` 和 `integration_period_ns`
  用于核对实际推进。`TRACKING` 和 `BRAKING` 的实际推进段带正步长。

V1.1 的 IK 输入节奏为 50 Hz，MPC 周期为 5 ms。播放延迟为 85 ms，预测时域为 60 ms，
Express IK 的轨迹时间戳相对目标时间戳带 20 ms 偏移。一个 IK 目标可关联多个 MPC 控制拍，
缓冲中的旧参考也可能在新的 IK 失败后继续推进。配对时使用参考时间和已成功的目标。
 [V1.1 配置](../config/MZ2603_V1.1/controller.yaml#L308)

## Policy 模块

向 `/policy/acceleration` 发布单点 `trajectory_msgs/msg/JointTrajectory`。填写 `header.stamp`、`joint_names` 和 `points[0].accelerations`。每条消息包含全部 17 个目标关节各一次，按关节名对齐，值为有限的 rad/s²。时间戳使用与 controller 一致的 ROS 时钟且逐条递增。

Python 调用方可以在现有 ROS 节点中组装消息。下面的 `joint_names` 和 `acceleration` 来自调用方，`publisher` 是该话题的 publisher。

```python
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

msg = JointTrajectory()
msg.header.stamp = node.get_clock().now().to_msg()
msg.joint_names = list(joint_names)
point = JointTrajectoryPoint()
point.accelerations = [float(value) for value in acceleration]
msg.points = [point]
publisher.publish(msg)
```

收到有效输入后，C++ 用上一拍的规划端点和实际步长进行积分，按原配置约束速度和加速度，构造同拍参考交给原有力控计算力矩。继续发送新鲜的 `/body_state`。加速度输入超时后从当前规划状态制动并保持。反馈缺失会使该输入失效，恢复后由新鲜反馈和新指令重新起步。头部和夹爪仍由原有链路处理。

完整 `/body_cmd` 类型是 `sensor_msgs/msg/JointState`，包含关节名、位置、速度和力控后的 effort。

### V1.1 前馈参考

Policy 执行侧使用 `target_feedforward`。双臂与腰部的前馈由同拍 17 轴目标 `q/v/a`
一次算出，气弹簧也按目标腰部角度补偿。每轴都须显式提供有限加速度，静止时提供
`a=0`。输入加速度缺失或无效时拒绝该输入，积分状态保持在上次推进的位置。
不完整的前馈参考由力控返回拒绝，发布层跳过这帧运动指令。

完整目标帧可以直接交给力控模块计算。节点运行时，IK 和积分初始化仍需反馈，
`/body_cmd` 发布前继续执行反馈故障掩码。

## C++ 按轨迹调用

下游 CMake 使用 `find_package(mpc_controller REQUIRED)`，链接
`mpc_controller::acceleration_command`。构造时传入 V1.1 的
`profiles.teleop.trajectory` 和 `target_feedforward` 力控配置。
每个实例保存一条轨迹的规划状态。

```cpp
#include "force_control/acceleration_command.hpp"

force_control::AccelerationCommand command(profiles.teleop.trajectory, force_config);
sensor_msgs::msg::JointState initial_state;
initial_state.name = joint_names;
initial_state.position = q0;
command.reset(initial_state);

for (const auto& sample : trajectory_samples) {
  auto body_cmd = command.step({joint_names, sample.acceleration}, sample.dt_ns);
  apply_command(body_cmd);
}
```

- 每条 20 秒轨迹开头调用一次 `reset(initial_state)`。提供全部 17 轴的命名初始位置，
  单位 rad。可以传入完整的 `JointState`，执行器读取所需关节的 `name` 和
  `position`，将初始规划速度置零。
- 每步调用 `step(a, dt_ns)`。`a` 按关节名提供全部 17 轴有限加速度，单位 rad/s²。
  `dt_ns` 是正的步长，单位 ns，5 ms 写成 `5'000'000`。回放教师的实际推进拍时可传
  正值 `integration_period_ns`。执行器从内部端点推进，按原限幅计算实际施加的
  `a`，再用所得目标 `q/v/a` 计算前馈力矩。
- 返回的 `JointState` 包含 17 轴 `name`、`position`、`velocity` 和 `effort`。
  如需发送 ROS 消息，时间戳由调用方填写。ROS 节点的整机发布链负责反馈有效性
  和停机处理。 [C++ 接口](../include/force_control/acceleration_command.hpp#L9)
- 轨迹由调用方显式开始。首次 `reset()` 前调用 `step()` 会抛出 `std::logic_error`。
  缺失加速度、非法步长或前馈失败会抛出 `std::invalid_argument`，内部状态保留在
  上一次成功推进的端点。
