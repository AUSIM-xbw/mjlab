# 双臂速度指令自动标零

本功能接入共享执行器 `SharedTrajectory`，沿用当前 `controller.yaml` 中的
`force_mode: true`、`batch_trajectory.enabled: true` 和已有计算力矩配置。
不新增话题、FSM 状态或第二个 MPC 窗口，也不修改真机参数。

## 输入与输出

仅对 `Larm1_Joint`～`Larm7_Joint`、`Rarm1_Joint`～`Rarm7_Joint` 生效。

| position | velocity | 处理 |
| --- | --- | --- |
| 有限值 | 任意（位置链路不消费该值） | 原三次曲线 + MPC |
| NaN | 有限值（包括 0、负值） | 自动标零，绕过插值和 MPC |
| NaN | 缺失或 NaN | 不控制该关节 |
| Inf | 任意 | 拒收非法位置 |
| NaN | Inf | 拒收非法标零速度 |

腰部、夹爪不进入标零分支，NaN 仍表示不控制。未知关节仍按白名单忽略。
速度数组可为空；非空时必须与 `joint_names` 等长。
同一批次的同一个关节须保持同一控制模式，不能在位置点、标零点、禁用点之间混用；
切换模式需发新消息。不同关节可在同一消息中分别做位置控制和标零。

每个控制周期，标零关节输出：

```text
q_target = 最新有效 body_state.position
v_target = 当前绝对时间对应的输入速度
a_target = 0
body_cmd.position = q_target
body_cmd.velocity = v_target
body_cmd.effort = 原力控模块计算出的力矩
```

不将速度积分成位置，不沿用上次标零位置，也不转发输入 `effort`。
标零参考加速度为 0，但力控原有的反馈项仍生效：

```text
a_corrected = 0 + kp * (q_target - q_actual) + kd * (v_target - v_actual)
tau = M(q_target) * a_corrected + C(q_target, v_target) + g(q_target)
```

`kp/kd`、修正加速度上限、力矩上限沿用原配置。标零绕过 MPC，因此 MPC 的速度、
加速度约束不会改写输入速度。同一条动力学链中未控制关节使用有效反馈补足计算状态，
不会凭空补零；所需反馈缺失时仍按原力控规则禁用相关输出。

## FSM 与时间

| FSM | 默认输入话题 | 点的绝对时间 |
| --- | --- | --- |
| TELEOP / TELEOP_MANUAL | `/ik_joint_trajectory_cmd` | `header.stamp`，单点 |
| MODEL / MOTION | `/mpc_trajectory` | 每点 `time_from_start`（已约定为绝对时间） |
| SERVO_ALIGN / TRACK_EXEC | `/auto/ik_joint_trajectory_cmd` | `header.stamp`，单点 |

话题名仍由现有参数决定，不额外添加 `/ik_joint_trajectory` 别名。
标零速度按 **当前 ROS 绝对时间**、在控制 tick 上切换，不减去 `playback_delay_sec`。
同一 tick 选择时间不晚于当前的最新点，两个点之间保持速度，不做插值。
切换发生在时间戳到达后的第一个控制 tick；例如 20 ms 发布周期下存在至多一个周期的离散化等待。
普通位置关节继续使用带播放延迟的共享曲线。

新标零消息替换该关节的速度计划；尚未到新计划首点时速度为 0。
标零单点不需要等待第二个点，也不需要填满预测窗口。已过期的单点不能重新驱动关节。

超时复用 `viservo.force_control.target_timeout_sec`（加载到各活动关节组）：

- IK / Auto IK：接收后超过该时长，或当前绝对时间超过末点时间加该时长，速度归零。
- 批量轨迹：已接收的未来点持续有效；超过末点时间加该时长才归零，不因执行长批次时没有新包而提前停车。
- 归零时仍输出最新反馈位置、参考加速度 0，并正常计算前馈力矩。
- 显式停止、切换输入来源会清空旧速度计划，从下一控制周期输出 0；不恢复旧会话速度。
- 反馈无效或过期时输出无效状态并清空计划；反馈恢复后不自动恢复旧速度，需新指令。
- NaN/缺省关节仍按原规则解除该消息的控制权。

## 本地验证

```bash
source /opt/ros/humble/setup.bash
cmake -S validation_tests/force_preview -B /tmp/controller-auto-zero \
  -DFORCE_BUILD_ROS_TESTS=ON -DFORCE_BUILD_TORQUE_TESTS=ON
cmake --build /tmp/controller-auto-zero \
  --target force_preview_tests force_preview_ros_tests force_preview_torque_tests -j2
ctest --test-dir /tmp/controller-auto-zero --output-on-failure
```

`test_shared_calibration.cpp` 验证三路输入、时间切换、反馈跟随、断流归零、
混合模式、FSM/停止/反馈失效及非法数据。
`test_calibration_force_integration.cpp` 将真实共享执行器的 q/v/a 帧送入真实力控模块，
用独立 Pinocchio RNEA 校验 14 关节及部分关节混合控制的输出力矩。
WB 回调入口另有 `SharedCalibrationOnlyPacketReachesExternalExecutor` 回归用例，
由仓库完整 ROS 测试目标执行。
