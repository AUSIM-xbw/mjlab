# Stage 5 VISERVO robustness 证据

## 判定

| 门禁 | Oracle | 结果 | 证据 |
|---|---|---|---|
| 全量 CTest | 当前工作树 | PASS，21/21 targets，135 cases | CTest XML |
| 反馈策略、ddq、dt、reorder/reset | 纯组件 | PASS，7 cases | `test_viservo_body_command_limiter` |
| Waist1 阶跃、夹爪 NaN、快速重入 | `de11145` | PASS，1401 帧 | `viservo_robustness.json` |
| WB 夹爪 NaN 隔离 | `de11145` | PASS，141 active frames，arm max error=0 | `gripper_nan.json` |
| 原 VISERVO 速度累计回归 | `de11145` | PASS | `viservo_cmd_vel.json` |

## 实现边界

- `JointFeedbackPolicy` 保持主干最终语义：缺失反馈只允许丢 Head；非有限反馈允许丢 Head 和
  gripper；arm/waist 仍严格失败。
- `ViservoBodyCommandLimiter` 是 publish-thread-owned 组件，顺序固定为
  `PD → dq → Waist1-only ddq → future-position fallback`。
- 关节名或顺序变化会清历史；`clearPlan()` 只置原子 reset request，发布线程消费，避免跨线程
  改发布历史。
- V1.0 的 Waist1 参数与 `de11145` 对齐为 `dq_max=0.1, ddq_max=0.5`；V0.5 不变。

## dt fallback 说明

固定 runner 以 5 ms 发布，但 `/clock` 由 ROS executor 投递；快速重入后 candidate 有一拍读到
非正 dt，按设计回退 `wb_dt=0.0333 s`。该拍最大速度增量为 `0.5 × 0.0333 = 0.01665 rad/s`，
专用门禁显式允许且报告这一个 fallback 增量。稳态段数值与 oracle 一致，重入后没有继承退出前
的正速度，首拍为 0，随后到达 -0.1 rad/s。

通用 typed comparator 的 p99 门禁也通过 robustness 场景；其 `body_cmd.velocity` 最大单点误差
为 0.1，但 p99 为 0。该 max 来自退出/重入生命周期的单点历史差异，因此以更严格、面向行为的
专用检查作为阶段退出依据。

原始 runner、输出和日志位于：

```text
/home/echo/workspace/Hotel_dipan/CODE/REAL_Robot/controller_migration_phase5
```

输入 SHA-256：`0a114daa13a276b816fd56bbbb34ee82b6c749ffd59bb72f890c26a93c755274`。
固定 harness SHA-256：`f307e9a95c67e61b9501d138602ca9bdbd1b92c18965c4cfd75b0ddfd5891a4f`。
