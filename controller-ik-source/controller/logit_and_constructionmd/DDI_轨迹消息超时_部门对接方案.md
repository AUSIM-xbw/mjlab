# controller → DDI：DDR 轨迹消息超时事件对接方案

## 1. 分工与判定口径

controller（本仓）负责在 `mpc_node` 的 `TrajCallback()` **入口**检测 `/planner/traj_poly`：

`age_ms = (controller 收到消息时的 ROS 时钟 - NavPolyTraj.header.stamp) / 1e6`。

严格 `age_ms > 300` 才触发，`300.000 ms` 不触发。该值含上游生成后等待、通信和接收回调排队等耗时，**不是纯网络传输时延**；不使用 `traj_start_time` 代替 `header.stamp`。

controller 通过 ROS2 事件发布异常；**DDI 部门**负责事件映射、录制策略、生产环境部署、上传及端到端验收。controller 不依赖 DDI 节点在线，检测只是告警，**不改变轨迹接受、MPC 求解或安全停车机制**。

## 2. 已实现的 controller 接口

| 字段 | 值 |
|---|---|
| Publisher 节点 | `/mpc_node` |
| ROS2 Topic | `/ddi_manager/snapshot_trigger` |
| 消息类型 | `morphi_msgs/msg/DdiSnapshotTriggerMsg` |
| QoS | reliable / volatile / keep_last(10)（默认 `rclcpp::QoS(10)`） |
| `trigger_id` | `20003`（controller_traj_stale，定位导航模块序号 3） |
| `description` | `node=mpc_node topic=/planner/traj_poly age_ms=... threshold_ms=300 header_stamp_ns=... received_ros_ns=...` |
| `trigger_timestamp_ms` | `0`（由 DDI 接收时刻作为快照中心，避免跨时钟域问题） |
| 事件节流 | 同一 controller 进程每 120 秒至多发布一次超时告警；重启清零 |
| 异常时间戳 | 零值或未来时间戳只打节流 WARN，不发布此事件 |

controller 运行参数（已配置在 `MZ2501_V0.5`、`MZ2501_V1.0`、`MZ2501_V1.2`、`MZ2603_V1.0` 的 `controller.yaml`；只在启动时读取）：

```yaml
ddi_traj_stale.enabled: true
ddi_traj_stale.threshold_ms: 300
ddi_traj_stale.report_interval_sec: 120
```

发布是单向 fire-and-forget，不保证被 DDI 接收。上线时请先启动 DDI，确认订阅者已建立，然后再进行复现。

## 3. DDI 部门需要改的内容

以下基于当前 `/home/xqw/shuncode_ws/ddi_manager/config/robot/`，由 DDI 部门在其正式交付仓和机器人镜像中实施，不由 controller 修改 DDI 仓库。

**A. 注册触发 ID**：`ddi_trigger_map.yaml` 增加：

```yaml
20003: navigation_traj_stale
```

当前 DDI 对未知 `trigger_id` **直接忽略**，因此这是必做项。

**B. 新增采集策略**：`ddi_strategy.yaml` 增加类似：

```yaml
navigation_traj_stale:
  topics:
    - /planner/traj_poly
    - /LIO/global_vehicle
    - /cmd_vel
    - /mpc/Ref_path
    - /tf
    - /tf_static
    - name: /ddr/local_pointcloud_dense
      hz: 5
    - name: /SDFmap/gridmap
      hz: 2
```

以上 Topic 名来自 `/home/xqw/real_nav` 的当前规划/仿真接口；**正式真机部署前**须通过 `ros2 topic list -t` 确认实际存在，尤其是 `/ddr/local_pointcloud_dense`，并补充真实机器的传感器原始点云（如需定位纸箱漏检）。若要更精确地诊断控制命令，也可增加控制器的 `cmd_vel_stamped` 实际解析话题。

**C. QoS 必须匹配**：`ddi_common_config.yaml` 的 `qos_profiles` 至少为 `/SDFmap/gridmap` 和 `/ddr/local_pointcloud_dense` 配 `best_effort`（它们在 real_nav 仿真链中为 sensor-data QoS）；`/tf_static` 使用 `transient_local`，其余 QoS 以真机 `ros2 topic info -v` 实查为准。DDI 默认是 `reliable/volatile`，直接套用可能导致点云订阅不匹配。

**D. 部署及存储**：DDI 生产配置 `config_dir:=/robot/config/robot`，保持 `pre_window_sec=10`、`post_window_sec=10`；`save_path` 与 `upload_manager` 的 `modules.ddi_upload.snapshot_root` 必须一致（当前均为 `/mnt/capture/event_snapshot`）。确认 `/master/recorder/status` 为 `IDLE` 且无错误，否则 DDI 会拒绝触发。上传失败在 DDI 下次启动时恢复，**当前没有上传后自动删除本地数据**；请检查磁盘占用。

**E. 采集负荷**：DDI 当前配置内存缓存最大 512 MiB、最多 200000 消息，策略间共用订阅缓存；增补点云后需测量实际丢样、CPU/内存、磁盘和 DDS 负载。`trigger_cooldown_sec=120` 是**按策略**冷却，需与 controller 的 120 秒节流协调；两者不是传输确认机制。

## 4. 消息 ABI 构建门禁

`DdiSnapshotTriggerMsg.trigger_id` 必须是 `int32`。controller 在生产源码中对生成类型
做了 `static_assert`；如果编译环境误用了旧的 `string trigger_id` 生成头，构建必须
立即失败，不得通过隐式字符赋值生成布局错误的二进制。

`test_ddi_snapshot_trigger_serialization` 会将 `trigger_id=20003`、description 和时间戳做一次
CDR 序列化/反序列化往返。交付前必须在与板端相同的 ROS 2 发行版和
`morphi_msgs` install 上执行该测试；测试通过后，controller 可执行文件与板端
typesupport 库必须作为同一交付集部署。不得复用旧 `build/` 或 `install/` 内的生成头。

## 5. 联合验收步骤

1. DDI 部门部署更新后，在实车确认 `ros2 topic info -v /ddi_manager/snapshot_trigger` 中 publisher（`mpc_node`）和 subscriber（`ddi_manager`）匹配；确认 DDI 的 `20003` 映射已生效。
2. 正常轨迹 `age_ms <= 300` 时不能触发；制造一条完整 `NavPolyTraj` 且 `header.stamp` 比 MPC 回调接收时刻早 **301 ms 或更多** 的消息，应看到 `controller_traj_stale`，其 `description` 中记录准确的 `age_ms`，`trigger_timestamp_ms=0`。
3. 继续发送过时轨迹，120 秒内 controller 不应重复触发；检查 DDI 在 `/mnt/capture/event_snapshot/<device_id>/` 生成 20 秒窗口快照，`record_context.json` 含 trigger，MCAP 至少包含实际存在的轨迹、定位和命令 Topic，且 `snapshot_summary.json` 记录上传状态。
4. 在 `real_nav` 仿真可用 `trajectory_fault_proxy.py` 延迟第 2、3、4 条轨迹（不改 `header.stamp`）复现实验；**必须先让仿真使用这次新编译的 controller**，否则它使用原 `control_ws` 里的旧可执行程序，不能验证本改动。

不建议在真实运动中的机器人上直接注入过期轨迹进行验收；应在离地、无动力或隔离安全环境完成。

## 6. 已知边界

- 只检测**实际收到的轨迹**。完全断流没有回调，因此需要独立的超时 watchdog 才能检测断流；本需求尚未实现。
- 超过 300 ms 不会丢弃消息或制动，属于诊断证据，不是安全控制链路。
- `age_ms` 基于 ROS 时钟，发布者和 controller 必须使用一致的时间基准；跨设备时钟误差和仿真 `/clock` 不一致会影响诊断。
- DDI 没有触发回执，publisher 发送成功不代表已生成快照。若 DDI 离线或触发 ID 未配置，该次事件可能丢失。
