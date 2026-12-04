# Stage 2 WB/VISERVO 直通速度平滑证据

## 判定

| 门禁 | Oracle | 结果 | 证据 |
|---|---|---|---|
| 全量 CTest | 当前工作树 | PASS，18/18 targets，115 cases | build CTest XML |
| smoother 数学与生命周期 | 纯函数 | PASS，7 cases | `test_direct_cmd_vel_smoother` |
| WB 分支隔离/disabled/reset | 组件集成 | PASS，3 个新增 case | `test_wb_command_publisher` |
| VISERVO clear/timeout/re-entry/同源 | 链路集成 | PASS，3 cases | `test_viservo_direct_cmd_vel_smoothing` |
| WB `rm_ctrl_cmd_vel` 波形 | `de11145` | PASS | `wb_direct_waveform.json` |
| WB base-QP 不受 smoother 影响 | `de11145` | PASS，数值误差约 `1e-13` | `wb_base_qp_waveform.json` |
| VISERVO 阶跃/反向/超时波形 | `de11145` | PASS | `viservo_waveform.json` |

## 实现边界

- `DirectCmdVelSmoother` 是 publish-thread-owned、无 ROS 依赖的状态组件；调用者显式传入
  `now_sec`。
- 顺序固定为一阶低通、逐轴加速度限幅、调用侧 deadband、同一速度同时用于 4WIS 与
  `/cmd_vel`。
- WB 仅在无 base QP 维度且存在 `rm_ctrl_cmd_vel` 时使用；正常 base-QP 分支保持原样。
- solve/coordinator 线程不直接修改 publish-owned 历史；清场只置原子 reset request，发布线程消费。
- V0.5 配置默认关闭；V1.0 按 `de11145` 的已部署参数启用。两个链路均可通过各自 `enabled`
  开关独立回滚。

## Oracle 对齐说明

离线 runner 的 solve/publish 固定调度下，重构版 WB 首个有效 plan 比主干晚两个 5 ms publish
frame；波形比较因此显式记录 `candidate_lag_frames=2`，而不是静默移动数据。对齐后各轴 p99
误差均小于 `1e-4`，最大误差不超过一个受限增量（`0.001251`）。VISERVO 不做相位平移；
p99 小于 `0.001`、最大误差小于一个 5 ms rate-limit 增量 `0.0025`。完整数值与门限在 JSON
报告中。

通用 typed comparator 同时报告了夹爪默认 effort 的 `0.985` 差异；它属于后续配置迁移，未被
本阶段速度波形工具隐藏为“通过”。本阶段比较器只读取 `/cmd_vel` 三个受迁移影响的轴。

原始 runner、输出和日志位于：

```text
/home/echo/workspace/Hotel_dipan/CODE/REAL_Robot/controller_migration_phase2
```

candidate 与 oracle 使用相同 harness SHA-256：
`f307e9a95c67e61b9501d138602ca9bdbd1b92c18965c4cfd75b0ddfd5891a4f`。
