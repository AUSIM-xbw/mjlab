# P1-10 离线确定性差分设计

## 1. 目标

完整真实 bag 的在线双节点回放受 DDS、Executor、三个 wall-clock 线程和 OS 调度影响，同一二进制全长自差分也不能稳定通过。本方案把“业务结果等价性”和“ROS 运行/性能”拆开验证：

- 离线确定性差分负责固定输入下的控制核心全输出；
- 在线 rosbag、CTest 和五轮性能门禁继续负责 ROS 接口、QoS、线程存活、周期与资源占用。

P1-7 `dae668d` 始终是累计业务基线；相邻阶段对比只用于归因。

## 2. 业务源码隔离

不得把离线虚拟时间、输出捕获器或测试模式长期写入生产 `MpcController`。离线构建采用临时 overlay：

1. 用 `git archive <commit>` 生成只包含已提交源码的临时树；
2. 用 `tools/prepare_mpc_offline_overlay.py` 在临时树生成 seam；确定性 DDR/stop 输入由 `tools/create_mpc_deterministic_scenarios.py` 生成；
3. seam 只允许关闭构造函数自动起线程、暴露 callback 注入和 `solve/publish/odom` 单步入口；
4. runner、归档读取、虚拟时间、输出采集和比较全部位于 `test/offline/` 或 `tools/`；
5. 生产 `mpc` target、工作分支业务文件和部署产物不包含测试 seam。

overlay 必须记录源 commit、harness SHA-256、编译命令和 runner SHA-256。除机械提取循环体外，seam 不得修改算法表达式、调用顺序、锁边界或参数。

## 3. 输入归档

`tools/mpc_offline_input_archive.py` 从 rosbag2 读取原始 CDR，不做浮点或消息字段转换。输出：

- `real_wb.mpcbin`：版本化二进制；
- `real_wb.mpcbin.manifest.json`：来源 bag、topic/type 表、记录数、首时间戳、参数文件 SHA-256 和归档 SHA-256。

文件头为 magic `MPCINP01`、格式版本、原始首时间戳和 topic 数。每条记录保存相对时间戳、topic id、payload 长度和原始 CDR payload。相同归档供 P1-7 与所有 P1-10 阶段复用。

当前归档已从编译机 Docker 复制到本地
`refactoring/P1-10_LargeClass/offline_inputs/`，不再依赖
`/workspace/p1_10_inputs/` 这一唯一远程副本。目录中的 `README.md` 保存文件大小、
SHA-256、生成命令、运行链路和校验命令；修改或重新生成归档时必须同步更新
manifest 和哈希。`real_wb.mpcbin` 约 22 MB，若推送到共享远端，优先使用 Git LFS
或制品库；本地副本至少应保留并纳入备份策略。

真实 WB bag 当前关键输入包括 `/mpc_trajectory`、`/body_state`、`/LIO/odom_vehicle`；runner 还要注入固定 `STATE_MOTION`，与现有在线测试一致。归档器同时支持夹爪、VISERVO、FSM、停止和急停输入，缺失 topic 记录到 manifest，不伪造 bag 中不存在的消息。

## 4. 虚拟调度

runner 单进程、单线程执行，时间单位为纳秒：

1. 按归档顺序注入当前时间点全部输入；
2. 每 10 ms 调用一次 solve step；
3. 每 5 ms 调用一次 publish step；
4. 每 10 ms 调用一次 wheel odom step，固定 `dt=0.01 s`；
5. 同一时间点固定顺序为 input → solve → publish → odom；
6. 所有 `rclcpp::Clock` 读取使用 runner 推进的 ROS time，不读取 wall clock。

OSQP 仍由原 `WbChain`/solver 调用；不得在 runner 中复写 MPC、4WIS、PD、状态机或发布后处理算法。

## 5. 全输出集合

离线结果至少包含：

- `/body_cmd`、`/cmd_vel`、`/cmd_vel_stamped`；
- `/wheel_odom`、`/wheel_velocity`、`/wheel_odom_path`；
- `/mpc/Ref_path`、`/mpc/whole_body_base_path`、`/mpc/cmd_path`；
- `/mpc/Ref_velocity`、`/mpc/Real_velocity`、`/mpc_finish_sign`；
- `/mpc/sequence`（真实场景产生时）。

输出采用带 topic/type 表的 CDR 归档。比较器先检查输出 topic、类型、虚拟时间 offset、帧数、数组长度与顺序、关节名、`frame_id`、状态信号等非数值语义；仅将消息内 `header.stamp` 归一化，因虚拟时间 offset 已单独严格检查。其后逐字段统计浮点绝对误差。`NaN` 只允许与 `NaN` 匹配。

## 6. 门禁

1. 同 commit、同归档连续运行两次必须通过同一 typed comparator：输出 topic、类型、虚拟时间 offset、帧数与所有非数值语义严格一致；浮点字段满足既定 p95/p99 门限。输出文件 SHA-256 仅作溯源，不作为 byte-for-byte 硬门禁：OSQP 的极小浮点差异会改变 CDR 字节而不改变业务语义。
2. P1-7 与候选执行相同 typed comparator；`/body_cmd.position[*]` 门限为 p95 <= `0.001`、p99 <= `0.005` rad，`velocity[*]` 为 p95 <= `0.02`、p99 <= `0.15`，其余当前采集字段 p99 <= `1e-9`。
3. 任一被本场景实际产出的关键 topic 缺失、帧数/虚拟时间 offset/非数值语义不一致或数值误差超限均失败。未产出的已注册 topic 必须在报告中列为未覆盖，不能声称相等。
4. 相邻阶段通过不能抵消 P1-7 固定基线失败。
5. 离线通过不能替代生产 Release 构建、全量 CTest、在线合成场景和性能门禁。

## 7. 实施顺序

1. 生成并校验可复用输入归档；
2. 完成 overlay seam patch 和 runner；
3. 先跑 Stage 4→Stage 4 两次，验证 typed 语义和数值门禁可重复；
4. 构建 P1-7 runner，执行 P1-7→Stage 4 全输出差分；
5. 若累计失败，再按 Stage 1、Stage 2、Stage 3 二分；
6. 将结果写入 `P1-10_test_and_performance_report.md`，门禁通过后才进入 Stage 5。

## 8. Stage 4 已执行证据

### 8.1 环境与输入

- 固定累计基线：P1-7 `dae668d`；候选：Stage 4 `44d93aa`；容器 `9e8356f9265b`，镜像 `rk3588_compile:V1.6`。
- 输入：`/workspace/p1_10_inputs/real_wb.mpcbin`，SHA-256 `7287cde6a304f47af2bab67d5d3b43be23260482cac0c6f4ec3052ceea212db1`；manifest SHA-256 `5879c1af247a37363712ddb1888b33ad72f6a01ec79631c374f80346d6a2d73f`。
- 本地镜像：`refactoring/P1-10_LargeClass/offline_inputs/real_wb.mpcbin` 及同名 manifest；本地文件已按上述哈希校验通过。
- manifest 记录 13,876 条 CDR 原始记录，来源 `/workspace/p1_10_inputs/0807_wb_f_xxx4`，5 个实际输入为 `/mpc_trajectory`、`/body_state`、`/LIO/odom_vehicle`、`/auto/ik_joint_trajectory_cmd`、`/auto/cmd_vel_viservo`；参数文件为 `/workspace/ws/install/mpc_controller/share/mpc_controller/config/MZ2501_V1.0/controller.yaml`，SHA-256 `98d237dc10a49db47532d325077ceba7a32ce2a28468081beccc57452d1efd96`。
- real-WB bag 缺失并如实记录的可选输入：`/fsm_state`、`/mpc_gripper_ctrl`、`/manual_ik_cmd`、`/auto/ik_joint_trajectory/cmd`、`/manual_cmd_vel`、`/model/cmd_vel_viservo`、`/planner/emergency_stop`、`/controller_stop_request`。runner 固定注入 `STATE_MOTION`。确定性 DDR/stop 归档显式包含 `/planner/traj_poly` 或 `/controller_stop_request`，runner 将其分派到对应 callback。
- 生产 `src/mpc.cpp`、`include/mpc.h`、`src/wheel_odom.cpp`、`include/wheel_odom.h` 未保留离线 seam；seam 仅存在于 `git archive` 产生的临时 overlay。
- 两个 overlay 使用同一 harness：`mpc_offline_archive.hpp` SHA-256 `87d77c76c1c03c99c247d35a28e7d730b7af822de74ff883fab84831ec883b9a`，`mpc_offline_runner.cpp` SHA-256 `5d767fb7d4641e1c3adb2002934eb572e3c423d2dab90a017e149146b092509a`；按生成器文件名排序后的组合 `harness_sha256` 为 `9d9f7d345a33e2dd1677b65665202772b6b8dc826a33842b56003b63c9e928dc`。

### 8.2 可复现命令与产物

在容器内先分别 `source /workspace/p1_10_stage4_offline/install/setup.bash` 或 `source /workspace/p1_10_p1_7_offline/install/setup.bash`，再执行：

```bash
# Stage 4 自差分，两次均使用同一 Stage 4 overlay runner。
/workspace/p1_10_stage4_offline/build/mpc_controller/mpc_offline_runner \
  /workspace/p1_10_inputs/real_wb.mpcbin \
  /workspace/p1_10_results/stage4_offline_self_1.mpcout \
  --ros-args --params-file /workspace/ws/install/mpc_controller/share/mpc_controller/config/MZ2501_V1.0/controller.yaml \
  -p use_sim_time:=true

/workspace/p1_10_stage4_offline/build/mpc_controller/mpc_offline_runner \
  /workspace/p1_10_inputs/real_wb.mpcbin \
  /workspace/p1_10_results/stage4_offline_self_2.mpcout \
  --ros-args --params-file /workspace/ws/install/mpc_controller/share/mpc_controller/config/MZ2501_V1.0/controller.yaml \
  -p use_sim_time:=true

# 固定 P1-7 基线输出。
/workspace/p1_10_p1_7_offline/build/mpc_controller/mpc_offline_runner \
  /workspace/p1_10_inputs/real_wb.mpcbin \
  /workspace/p1_10_results/p1_7_offline_baseline.mpcout \
  --ros-args --params-file /workspace/ws/install/mpc_controller/share/mpc_controller/config/MZ2501_V1.0/controller.yaml \
  -p use_sim_time:=true

python3 /workspace/ws/src/controller/tools/compare_mpc_offline_outputs.py \
  /workspace/p1_10_results/stage4_offline_self_1.mpcout \
  /workspace/p1_10_results/stage4_offline_self_2.mpcout \
  --report /workspace/p1_10_results/stage4_offline_self_report_full.json

python3 /workspace/ws/src/controller/tools/compare_mpc_offline_outputs.py \
  /workspace/p1_10_results/p1_7_offline_baseline.mpcout \
  /workspace/p1_10_results/stage4_offline_self_1.mpcout \
  --report /workspace/p1_10_results/p1_7_vs_stage4_offline_report.json
```

用于本次取证的 runner SHA-256：Stage 4 `/workspace/p1_10_stage4_offline/build/mpc_controller/mpc_offline_runner` 为 `dc9c2948a5bed9ff7b887cc132af5855a40fcfb61de0f91ac9920221a4dedd79`；P1-7 `/workspace/p1_10_p1_7_offline/build/mpc_controller/mpc_offline_runner` 为 `5dc04a0efeb718a2aaf5e43d341a339d77c53860b3e3eb75ae775381a57071d7`。

输出 SHA-256（仅溯源）分别是 self-1 `35e20730db0327d48a06bb03744525e776becbe0142b0c29f357afb93510f2ba`、self-2 `c0a79edb7b919bc97b388fc4620fa00e15c536ba093619428891b362f9131211`、P1-7 `5298408d29ef0c9d8e2a5c733b5a89f5c21338c508fae03ca781670cdfc94841`。两次 self 输出字节哈希不同，原因是 OSQP 浮点微差；两份 typed 报告均为 `failures: []`。报告 SHA-256：self `b565a2f6f2264f2381314d29efab1452432f93fb33fce6a1e28ffc39dcb096ab`，P1-7→Stage 4 `f17ce33af84876197c26a412498626a75b41ef8f9b9253df1a8ceb8496e5e792`。

### 8.3 判定

- Stage 4 自差分通过：10 个实际输出 topic 的帧数、虚拟时间与非数值语义一致；`/body_cmd.position[*]` p95/p99 为 `1.1262113452925604e-7` / `7.697082541557876e-6` rad，`velocity[*]` 为 `3.785519466267817e-6` / `1.1322907265172606e-4`，均低于门限。
- 固定 P1-7→Stage 4 离线业务门禁通过：报告 `failures: []`；`/body_cmd.position[*]` p95/p99 为 `1.1172717773177965e-7` / `7.745947325471514e-6` rad，`velocity[*]` 为 `3.697943503244705e-6` / `1.1352708886558371e-4`，均低于门限。
- 逐 topic 帧数（两侧一致）：`/body_cmd`、`/cmd_vel`、`/cmd_vel_stamped` 各 24,093；`/mpc/Ref_path` 12,014；`/mpc/Ref_velocity` 1；`/mpc/whole_body_base_path` 1,610；`/mpc_finish_sign` 1,333；`/wheel_odom`、`/wheel_velocity` 各 12,044；`/wheel_odom_path` 21。除受控 `/body_cmd` OSQP 浮点差异外，已产出字段为零差异。
- 本 real-WB bag 未产出 `/mpc/cmd_path`、`/mpc/Real_velocity`、`/mpc/sequence`；Stage 7 已用固定 DDR/stop `.mpcbin` 补齐这些输出 P1-7→Stage 6 typed 差分，四份报告均为 `failures: []`。在线合成差分仍只作调度诊断。

**Stage 4 判定**：固定基线离线业务门禁通过；在线五轮性能门禁通过。在线全长双节点/同时回放差分仅保留为 DDS、executor、wall-clock 线程与 OS 调度相位问题的诊断证据，不再作为 real-WB 业务等价硬门禁。
