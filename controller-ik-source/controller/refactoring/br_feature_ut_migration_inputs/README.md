# 确定性迁移输入夹具

这些 `MPCINP01` archive 由
`tools/create_mpc_deterministic_scenarios.py` 直接序列化 ROS 消息生成，不依赖 DDS、
rosbag 播放时序或生产代码。每份 manifest 固定 archive、参数文件及其 SHA-256。

| 场景 | 目的 | Archive SHA-256 |
|---|---|---|
| `viservo` | 手动 IK/cmd_vel、NaN 关节过滤、超时、FSM 离开与重入 | `ab6c9aba49a402de13ecbb2e818297049d88e1d0749d821bb3a90531da4c84d1` |
| `model_x` | 静态 WB 下 MODEL X、MOTION 4WIS、MODEL 重入 | `0a231083aebb1708746608e1ead6df424285b287c9ab92e12880615c02658171` |
| `wb_relative` | 两次非零 origin 下的 WB 相对坐标与 origin 更新 | `63913ecfcbaa36fbdb8de0d7788e67eb2ad6b4595ed54016b54ffd696eea50f5` |
| `wb_relative_no_odom` | 轨迹先于首帧 odom 的 relative fallback | `d077002b0dd706c963573d6a56498f1781bbeb7fc497057e11e1adff17a3af38` |
| `wb_direct` | 无 base QP 维度时的 `rm_ctrl_cmd_vel` 直通速度平滑 | 由生成器 manifest 固定 |
| `gripper_nan` | 双夹爪反馈为 NaN 时的 WB 轨迹与安全降级 | `6c285232170fd997aeef9b15e23a3c7afffc261962ce7a39539d852fd470f97b` |
| `force` | 自动 IK/cmd_vel、FSM 离开与重入，为 Force 后处理提供输入 | `c6413bed1f9fde32285195f919bb8a0a6044dda117e99c7077d6ff9a64fc31ce` |

非 Force 场景绑定当前 `config/MZ2501_V1.0/controller.yaml`。Force 场景绑定
`br_feature_ut@1492b8d` 的 `config/MZ2603_V1.0/controller.yaml`；其 manifest 记录了
源路径和参数 hash。Force 的机械臂动力学验证还需要设备侧
`/device_info/robot_description.urdf`，该真实资产不在两个 Git 仓库中，因此不以测试模型
替代，也不把 archive 结构测试误报为 Force 行为验证。

结构测试由 CTest target `test_mpc_deterministic_scenarios` 执行，覆盖：

- 9 个场景（含既有 DDR/stop）的时间单调性与反馈覆盖；
- 相同输入生成相同 archive hash；
- 各场景关键 topic、事件、NaN 与非零坐标条件。

重新生成示例：

```bash
python3 tools/create_mpc_deterministic_scenarios.py \
  --output-dir refactoring/br_feature_ut_migration_inputs \
  --scenario viservo \
  --params-file config/MZ2501_V1.0/controller.yaml
```
