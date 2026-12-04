# P1-10 Stage 7：回归与门禁收口

**状态**：已完成 Stage 1-6 的最终回归收口。

Stage 7 不修改控制算法或生产节点业务代码，补齐离线测试基础设施：runner 支持 `/planner/traj_poly` 与 `/controller_stop_request`，并新增确定性 DDR/stop CDR 归档生成器。

## 固定输入

生成器：`tools/create_mpc_deterministic_scenarios.py`。

| 场景 | 归档 | 记录数 | SHA-256 |
|---|---|---:|---|
| DDR | `/workspace/p1_10_inputs/deterministic/ddr.mpcbin` | 1,804 | `60596da7ea51c5648b91ffe9e8e64f3fe42e28a8027c39ab854d86530c77d812` |
| stop | `/workspace/p1_10_inputs/deterministic/stop.mpcbin` | 1,805 | `09e09d50d15a377cdcef067323bbe8a364c6a36ff4a97030ed1c4cdbbc084b3f` |

归档包含固定 100 Hz body state/odom/FSM，DDR 在 1.0 s 注入 `NavPolyTraj`，stop 在 3.0 s 注入 `Int8(1)`，不依赖 DDS 或 rosbag 回放时序。

## 隔离构建

- P1-7 runner：`/workspace/p1_10_stage7_p1_7_offline/build/mpc_controller/mpc_offline_runner`，SHA-256 `9e7f798ed228b95715d4c60689bedd72ad9f1710d47cd3b1862b977bba1d3961`；
- Stage 6 runner：`/workspace/p1_10_stage7_stage6_offline/build/mpc_controller/mpc_offline_runner`，SHA-256 `07538e15376958dd680b47ef7bef061b5d67b33c6d87656f3b083908e14f1964`；
- 两侧 harness SHA-256：`808e76b6d7b1de5cf9e9b9d49e9fbd1aeb3f1a7d8c0fecd488107b66811c068c`。

stop 离线运行固定 `whole_body_mpc.wb_max_iter=1`、`whole_body_mpc.wb_max_mpc_time=100.0`，避免真实墙钟影响虚拟 solve tick；该参数只用于门禁。

## 业务门禁

完整证据目录：`/workspace/p1_10_results/stage7_deterministic_offline`。

| 对比 | 报告 | 结果 |
|---|---|---|
| Stage 6 DDR 自差分 | `stage6_ddr_self.json` | `failures: []` |
| P1-7 → Stage 6 DDR | `p1_7_vs_stage6_ddr.json` | `failures: []` |
| Stage 6 stop 自差分 | `stage6_stop_self.json` | `failures: []` |
| P1-7 → Stage 6 stop | `p1_7_vs_stage6_stop.json` | `failures: []` |

JointState 比较器已按 joint name 归一化 position/velocity/effort，避免数组顺序造成假差异。该门禁覆盖 real-WB bag 未产出的 `/mpc/cmd_path`、`/mpc/Real_velocity`、`/mpc/sequence`。

## 最终结论

Stage 6 的 79 项 CTest、固定 P1-7 real-WB typed 差分、五轮在线性能门禁均通过；Stage 7 新增 DDR/stop 确定性离线业务门禁全部通过。在线 ROS 合成 DDR/stop 差分继续仅作调度诊断，不替代 `.mpcbin` typed 业务门禁。

## 特性分支发布

- 本地/远端分支：`refactoring_20260809_p1_10_large_class`；
- Stage 7 收口提交：`23c6f58`；
- 远端地址：<https://code.morphic.cn/alg/algorithms/controller/-/tree/refactoring_20260809_p1_10_large_class>；
- 2026-08-13 已推送到 `origin`，只发布特性分支，未创建合并请求、未执行合并。
