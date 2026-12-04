# MZ2603 IK+MPC 蒸馏

任务设计见 [IK+MPC蒸馏方案.md](IK+MPC蒸馏方案.md)。仓库通用开发约定见 [AGENTS.md](AGENTS.md)。

## 项目目标

在 mjlab 的 MZ2603 V1.1 上训练上半身任务空间跟踪策略。以当前真机 IK+MPC 遥操链路为教师，第一阶段通过模仿学习达到教师的闭环末端跟踪能力。

```text
target pose + 关节状态历史 + 上一拍加速度
  → policy → 双臂和腰部关节角加速度 [rad/s²]
  → 现有指令积分与力控 → /body_cmd [位置、速度、前馈力矩]
```

- 目标输入包含双手末端位姿。方案同时规划了头部目标输入，实际来源和映射以遥操接口核对结果为准。状态输入包括双臂与腰部的 `q`、`dq`、状态历史和上一拍输出的 `ddq_prev`。方案以 3 帧状态历史为起点，训练和部署共用特征顺序、时间对齐和归一化参数。
- 学习量是双臂 14 轴与腰部 3 轴的关节角加速度，按关节名与教师信号对齐。网络输出按每轴加速度尺度反归一化。教师和学生共用现有指令积分和力控，包括积分初值、实际控制周期、限幅、失效回退和发布逻辑。

## 现有工程基线

- MZ2603 资产在 `src/mjlab/asset_zoo/robots/mz2603/`。后续仿真任务复用 `get_mz2603_robot_cfg()` 和 `get_mz2603_sim_cfg()`，将观测、加速度动作、数据采样和评测放在任务层。指令积分和力控输出的 `position/velocity/effort` 目标交给现有执行器，由 MuJoCo 推进带并联腰部、气弹簧、限位和碰撞的物理模型。 [仿真接入](docs/mz2603.md) · [碰撞定义](docs/mz2603_collision.md)
- 模型有 21 个自由度。`POLICY_JOINT_NAMES` 定义腰部、左臂、右臂的 17 个策略关节，另外还有两个头部关节与两个内部腰部电机关节。观测、标签、动作和下发指令要按关节名映射，接入 Action Term 时校验 `target_names`。仿真默认物理子步为 1 ms，策略步长按已核实的控制周期配置。 [关节与仿真配置](src/mjlab/asset_zoo/robots/mz2603/mz2603_constants.py)
- 现有回放脚本从 ROS bag 读取 `/body_cmd`、`/body_state` 和 `/target_pose`，可以做指令开环回放和末端 FK 对照。历史 `41waist_effort` 报告对应当时的模型配置。新的教师与学生闭环评测使用同一版物理配置。 [回放脚本](scripts/replay_mz2603_bag.py) · [历史回放报告](reports/41waist_effort/REPORT.md)

## 本地遥操链路勘察

- 本机 ROS 工作区在 `/home/admins/ros2_ws/src`。`controller` 的 `MZ2603_V1.0` 配置包含双臂和腰部的加速度 MPC 组，`AccelerationMpc::applyAcceleration()` 提供由给定加速度生成下一拍规划状态的入口。`mpc.cpp` 将内部加速度随 `BodyCmdAux` 送入力控，再发布 `sensor_msgs/msg/JointState` 类型的 `/body_cmd`。以实际运行的 IK、controller 版本、配置和控制模式确认教师与接入点。 [本地控制器配置](/home/admins/ros2_ws/src/controller/config/MZ2603_V1.0/controller.yaml) · [加速度积分](/home/admins/ros2_ws/src/controller/src/force_control/acceleration_mpc.cpp) · [发布链路](/home/admins/ros2_ws/src/controller/src/mpc.cpp)
- 本地 `kinematics` 的 `/target_pose` 文档约定前两项为双手，启用主动腰部 IK 时第三项为 `waist03`。`mq02_kinematics` 也把第三项用于胸部或腰部。采集前按实际运行的入口确认目标顺序、头部来源、参考坐标系、末端 TCP 和时间戳。 [本地 IK 接口](/home/admins/ros2_ws/src/kinematics/docs/runtime_interfaces.md) · [旧版 IK 接收端](/home/admins/ros2_ws/src/mq02_kinematics/src/ros_wrapper.cpp)
- `/body_cmd` 的字段为关节名、位置、速度和 effort。蒸馏标签取自控制器内部，并明确求解器输出、实际积分用加速度和力控修正后加速度各自对应的时刻。监督信号选取与策略注入点同语义的值，用同一拍的积分起点、限幅状态和最终指令核对。现有 `policy_training_trace_dir` 是 MZ2501 V1.2 双臂策略的 JSONL 记录，可参考其时间戳与有效性字段。方案提议用 `diagnostic_msgs/msg/DiagnosticArray` 在 `/body_cmd_debug` 同拍输出 MZ2603 的 `q/v/a/effort`。 [现有控制器遥测](/home/admins/ros2_ws/src/controller/README.md)

## 数据与训练顺序

本地教师数据由一个采集模块生产，负责轨迹回放、仿真闭环、信号记录和对齐落盘。
采集在进程内调用包含传统 IK、MPC、积分和前馈力控的 `.so`。50 Hz 目标和初态进入
200 Hz 仿真闭环，`t+80 ms` 的 `a`、`body_state`、`body_cmd` 配对 `t` 的目标，
同时留存原始决策和 MPC 参考时刻。见 [MZ2603 数据生产说明](docs/mz2603_distillation.md)。

1. **对齐控制拍。** 采集同拍目标、实测 `q/dq`、上一拍实际采用的加速度、教师加速度和最终 `q_cmd/dq_cmd/effort`。关联源时间戳、控制时刻、实际发布状态及保护或回退标志。分别核实目标采样、控制发布和仿真子步的周期，以及 MPC 缓冲后的参考时间。用于在线推理的特征在该决策时刻可获得。
2. **生成目标与教师标签。** 按起始构型和动作覆盖筛选关节航点，分别采样速度和加速度档进行平滑定时，再用 FK 转为遥操目标。合成关节加速度用于构造目标，BC 标签由教师在对应目标、状态与控制时刻生成。按独立质检通过的数据核对空间和动态覆盖，并按轨迹划分训练和验证数据。 [生成与质检说明](docs/mz2603_distillation.md)
3. **先做 BC。** 以 PyTorch MLP 为起点，使用三个 256 维 ELU 隐藏层和线性输出，按照确认的关节位置、速度、加速度尺度归一化。对归一化加速度使用 Huber loss，初版关节等权，可与 MSE 对照。根据闭环误差判断需要补充的目标历史或可部署的控制上下文。
4. **再做 DAgger。** 让学生在仿真闭环运行，把学生到达的反馈状态、实际指令历史及对齐的目标交给教师标注，保留教师求解需要的缓存和时序语义。稳定后加入初始状态扰动、反馈噪声及动力学参数扰动。是否引入 RL 由后续的闭环与真机结果决定。

## 验收方式

- 先验证加速度接入点。用同一段已记录的教师加速度通过共用的积分与力控，核对同拍 `q_cmd/dq_cmd/effort`、限幅和回退是否复现教师输出。
- 教师与学生分别运行闭环，使用同一批独立遥操轨迹、相同初始条件及下游控制配置。对照双手 TCP 位置和姿态误差、尾部误差、跟踪延迟，并记录关节限位、碰撞、回退和推理耗时。头部跟踪指标按确认后的控制范围加入。
- 依据教师基线确定可接受误差，先在 mjlab 对比，再按方案与真机 IK+MPC 节点作同任务对照。以闭环跟踪结果判定是否达到当前方法的能力，离线加速度误差用于定位差距。
