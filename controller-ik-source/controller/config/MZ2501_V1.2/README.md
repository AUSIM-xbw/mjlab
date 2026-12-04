# MZ2501_V1.2 controller 配置

本型号启动时加载本目录的 `controller.yaml`。

- `force_mode: true`、`batch_trajectory.enabled: true` 启用共享绝对时间轴。TELEOP 使用 `/ik_joint_trajectory_cmd` 的 `header.stamp`；MODEL 使用 `/mpc_trajectory` 的绝对时间目标点。
- TELEOP 和 MODEL 共享关节轨迹默认每 20 ms（50 Hz）串行求解并发布。IK 名义周期和预测间隔为 20 ms，两种配置的预测时域均为 60 ms。含旧 WB/底盘执行关节的混合批量轨迹要求 20 ms 控制周期。
- TELEOP `playback_delay_sec: 0.095`、`connect_time_theshold: 0.02`；MODEL 为 `-0.04`、`0.019`；目标接收超时均为 90 ms。
- Waist1 使用三次曲线 + 加速度 MPC，组级 `trajectory_mpc.common.groups.waist1.playback_delay_sec: 0.065` 独立配置；速度/加速度上限为 0.05 m/s、0.10 m/s²。该组覆盖 profile 延迟；MODEL 下仍为 65 ms，双臂继承 -40 ms，MODEL 夹爪由组级配置覆盖为零延迟。
- Waist2/3 保持 `linear_position`、组级零延迟；不经过 MPC，发布速度及内部加速度为 0，末点保持。
- MPC 权重：位置 3000、速度 20、绝对加速度 0.003、加速度变化 0.06；双臂 MPC 速度/加速度上限为 6 / 60，停车距离约束关闭。
- 计算力矩层 `kp=0`、`kd=0`、`max_command_acceleration=60`。这两个增益不是电机驱动的 MIT 增益。
- VISERVO 底盘平滑同步为 `tau_sec=0.25`、`max_accel_x/y=0.25`、`max_domega=0.20`。

保留 MZ2501_V1.2 的双臂惯性标定、URDF 路径、整身关节限位、底盘几何和 `mapping_only` 夹爪映射参数。特别是右 J4 角度范围仍为 `[-2.181,0.101]`，不能替换成 MZ2603 的正向范围。`whole_body_mpc.joint_limits` 的旧整身速度/加速度配置与 `viservo.force_control.joints` 的新共享 MPC 约束属于不同配置块。

需配套支持共享时间轴的 controller 二进制；旧二进制不会因复制 YAML 自动获得新逻辑。机器上的 `/robot/config/robot_description.urdf` 应为 MZ2501_V1.2 自身模型。启动日志应包含：

```text
[shared trajectory] profile=TELEOP playback delay 0.095 s horizon 0.060 s control period 0.020 s
[shared trajectory] profile=MODEL playback delay -0.040 s horizon 0.060 s control period 0.020 s
[shared trajectory] joint execution parallelism=1
```

部署配置后使用原生启动命令：

```bash
mq-node restart --proc mpc_controller --params-file /robot/config/robot/mpc_controller.yaml
```

`MZ2501_V1.0/controller.yaml` 已同步为相同运行参数；两份配置仅保留对应机型的注释差异。此前 V1.2 配置曾经真机验证；本次负延迟配置尚未真机验证。

共享时间轴启用时，左右夹爪独立线性插值、按控制周期取位置，不经过 MPC；不使用速度作为拼接条件，断流保持最后指令位置。`gripper_profile: mapping_only` 同时适用于共享时间轴与旧输入链路：发布前将 `[0,1]` 开度映射到 `gripper_command.position_mapping` 范围，velocity 为 `max_velocity * clamp(映射后位置 - 实测位置, -1, 1)`，effort 固定为 0。夹爪不再读取反馈力矩判断接触，也没有接触锁存或接触后的位置误差限制。`gripper_command.velocity/effort` 及 `left/right` 覆盖仅用于 `legacy` 模式。
