# MODEL 底盘速度接入（2026-11-03）

- [x] 接入独立 `/model/cmd_vel` Twist，保持原 SERVO_ALIGN 入口。
- [x] FSM epoch 隔离、steady 接收超时、非法值停止、controller_stop_request 清零。
- [x] 复用 4WIS、速度限幅和方向补偿，仅替换八个底盘电机，上肢来源不变。
- [x] 独立底盘拥有权抑制 WB 终点死区与 MODEL X 舵角覆盖；超时保持零速至退出状态。
- [x] 原生 controller 构建；新增 10 个 C++ 用例和 6 个隔离 ROS 场景通过。原有两项失败已用先前基线二进制重现，详见验证文档。
配套上传范围：e2e_node SMR 1081、joint_control 71fdc99 和本仓；目标 main，不执行最终合并。SMR 编号及上传状态以服务端记录为准。

验证过程和范围记录在 `logit_and_constructionmd/MODEL底盘速度接入.md`。

- [x] 修复 SMR 1086 静态检查 F841，同版本 Ruff 检查和六项隔离 ROS 场景通过；联合 SMR 上传状态以服务端记录为准。
