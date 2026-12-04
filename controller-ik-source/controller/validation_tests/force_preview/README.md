# 四点连续参考与加速度 MPC

新增的 q/v/a 时间对齐、逐关节 kp/kd、逆动力学 effort 输出及验证结果见
[计算力矩控制说明](FORCE_CONTROL.md)。

共享时间轴的双臂 `position=NaN, velocity=有限值` 自动标零链路见
[自动标零说明](AUTO_ZERO_CALIBRATION.md)。

本实现用于 `force_mode` 下的 VISERVO IK 链路。时序插值与 MPC 分开编译，不依赖 ROS：

| 文件 | 职责 |
| --- | --- |
| `include/force_control/discrete_trajectory.h`、`src/force_control/discrete_trajectory.cpp` | 四点窗口、冻结首段、三次 Hermite 插值、任意时间采样 |
| `include/force_control/acceleration_mpc.h`、`src/force_control/acceleration_mpc.cpp` | 二阶积分模型、加速度 QP、预测网格、受限减速 |
| `src/force_control/trajectory_processor.cpp` | ROS 消息到上述模块的数据适配、采样时钟、生命周期和分组回退 |
| `src/mpc.cpp`、`src/viservo_chain.cpp` | 原节点订阅/发布、链路选择与唯一 `/body_cmd` 输出 |

## 腰部指令线性插值与独立播放延迟

MZ2501_V1.2 的 `controller.yaml` 使用以下组级配置：

```yaml
# trajectory_mpc.common.groups 下；依赖共享绝对时间轴
waist1: {type: acceleration_limited, joints: [Waist1_Joint], playback_delay_sec: 0.065}
waist2: {type: linear_position, joints: [Waist2_Joint], playback_delay_sec: 0.0}
waist3: {type: linear_position, joints: [Waist3_Joint], playback_delay_sec: 0.0}
```

`playback_delay_sec` 适用于共享时间轴的 `linear_position` 和 `acceleration_limited`，
组级显式值范围 0～30 秒，省略或填 -1 继承当前 profile 的 `playback_delay_sec`。
profile 级支持 [-30,30] 秒（其中 -1 是实际负一秒，不是继承标记），不再限制延迟与预测/接续时长的大小关系。
腰1复用三次曲线与加速度MPC，输出一致的q/v/a；其65ms延迟独立于双臂的 TELEOP 95ms / MODEL -80ms。
MPC 关节沿共享执行游标加上“共享延迟减组级延迟”的偏移，输入连接、预测、冻结和完成判定均使用该关节时间。
MZ2603_V1.0的腰部仍为三次曲线+MPC，默认继承其共享延迟。
配置由原有单文件 `controller.yaml` 加载；需要重启节点生效。
旧的非共享 `TrajectoryProcessor` 不支持线性位置模式及组级延迟，会明确报错。

以下线性插值语义适用于腰2/3等 `linear_position` 关节。
腰部每个关节独立处理，`linear_position_trajectory.hpp/.cpp` 管理指令插值，
`shared_trajectory.cpp` 负责输入路由、反馈有效性检查和控制周期采样。IK/AutoIK
使用 `header.stamp`，Batch 使用各点 `time_from_start` 中的绝对时间。
每个发布周期，以 ROS 当前时间 T 减去该组延迟 D 作为执行起点，输出采样时刻为
`T-D+control_period_sec`。例如控制周期 20 ms、手臂共享延迟 65 ms 时，
腰部采样 T+20 ms，手臂输出对应其播放时间轴约 T-45 ms，名义上相差 65 ms。
两类关节的指令仍在同一发布周期下发。

- 初次没有指令时，从有效腰部反馈初始化并锁定保持；已有指令后，插值起点使用最后发布的指令，反馈偏差不重置轨迹。
- 存在未来点时，从已经发布的边界位置线性连接到新批次的首个未来点，替换未执行尾段；已承诺区间不变，不使用手臂的 `connect_time_theshold`。
- 一批只有已到时点时，取最新点在下次发布生效，不等待第二个点，不改写上游时间戳、不回放旧点。
- 单点或整批末点执行后保持最后指令，不因目标断流触发 MPC 制动或重缓冲。零延迟的实时单点输入通常表现为“最新目标保持”，没有未来点时不虚构插值前瞻。
- FSM 切换取消腰部旧来源的未执行尾段，保持已发指令，等待新来源；显式 stop 同样保持当前指令。非控制 FSM、NaN 不控制语义及反馈失效处理继续有效，腰部反馈失效仍可导致消息拒收。
- `/body_cmd.position` 为采样结果，腰部 `velocity/effort` 与内部加速度均为 0。手臂动力学仍采用实测腰部位置和速度。
- 此通路不执行 MPC，YAML 中腰部 MPC 速度/加速度/停车限制不生效；这些参数仅在切回 `acceleration_limited` 时使用。

回归用例在 `validation_tests/manual/unit/test_shared_linear_position.cpp`，覆盖到时单点、
未来批次、重叠替换、已发布帧不变、无新消息保持、反馈扰动、组级延迟、FSM/stop、
NaN 和时钟跳变；`test_force_config.cpp` 验证配置加载及参数合法性。

## 新限制对比：6 rad/s、20 rad/s²

离线演示的默认限制为 `max_velocity=6`、`max_acceleration=20`，也支持在命令行分别指定。最初这一轮只修改对比测试；后续接入计算力矩控制时，四套型号 YAML 的双臂 MPC 限制也已统一为 6/20，见 [力控实现说明](FORCE_CONTROL.md)。

保持 IK 输入、初始状态、MPC 权重、`dt1=25 ms`、`dt2=10 ms` 完全相同，绘图程序逐元素验证两组的时间网格及参考 q/v 一致：

| 正弦叠加阶跃测试 | 原限制 1.6 / 8 | 新限制 6 / 20 |
| --- | ---: | ---: |
| 位置跟踪 RMSE / rad | 0.19469 | 0.10238 |
| 最大绝对位置误差 / rad | 0.46738 | 0.27521 |
| 实际峰值速度 / rad/s | 1.6000 | 2.3374 |
| 实际峰值加速度 / rad/s² | 8.0000 | 20.0000 |

RMSE 降低 **47.4%**，新 q_opt 与原 q_opt 的最大差为 **0.25487 rad**。新速度上限未触及，加速度仍在部分区间达到上限；误差还受有限前瞻和代价权重影响，不能把全部误差归因于限幅。392 次 MPC 全部求解成功，零减速回退，157 次窗口更新的冻结系数差仍为 0。

平滑正弦输入未触发原限制，修改前后的 q_opt 完全相同，RMSE 均为 0.00893 rad。

- [新旧限制全程对比图](artifacts/limits_6_20/limits_comparison.png)：深色参考、灰色原 q_opt、橙色新 q_opt。
- [新限制的交互窗口图](artifacts/limits_6_20/preview.html)及[窗口静态图](artifacts/limits_6_20/window_updates.png)。
- [平滑输入对比](artifacts/limits_6_20/smooth/limits_comparison.png)。
- 原始测试指标与对比数值分别保存在新目录的 `metrics.json`、`comparison.json`。

在下文完成构建与原限制数据生成后，可复现新结果：

```bash
/tmp/force-preview/force_preview_demo /tmp/force-preview-new 25 10 step_and_sine 6 20
python3 tools/plot_force_preview.py /tmp/force-preview-new \
  --baseline /tmp/force-preview-data \
  --output validation_tests/force_preview/artifacts/limits_6_20

/tmp/force-preview/force_preview_demo /tmp/force-preview-new-smooth 25 10 smooth 6 20
python3 tools/plot_force_preview.py /tmp/force-preview-new-smooth \
  --baseline /tmp/force-preview-smooth \
  --output validation_tests/force_preview/artifacts/limits_6_20/smooth
```

## 连续曲线与冻结规则

活动参考最多有 `q[n]…q[n+3]` 四个节点。每个区间采用一条三次 Hermite 多项式，以两端的 `q,v` 唯一确定；它是插值，不是最小二乘拟合，经过全部 IK 节点。参考只保证 C1（位置、速度连续），不保证 C2，也不施加速度、加速度或 jerk 限幅。

启动时，第一个节点速度取前向差分；内部节点采用中心差分；最新节点采用后向差分。运行后，首段完整系数冻结，下一段的起始速度直接继承冻结段末端速度。未来节点速度随新的前瞻点重算。

```text
旧窗口：       q[n-1] ---- q[n] ---- q[n+1] ---- q[n+2]
新窗口：                    q[n] ---- q[n+1] ---- q[n+2] ---- q[n+3]
                             原系数保留       重建             延伸
```

新点到达不直接推进播放时间。播放游标跨过节点时，先把旧版本中包含游标的区间提升为冻结首段，再补入新点、重建后续两段。一次控制步跨过多个 IK 节点时也遵循此顺序。提前到达的输入存入最多 16 条的待处理队列；它只缓冲未来消息，不参与四点之外的拟合。队列满时重建参考周期并减速，不静默丢点或无限积压。

`n→n+1` 的系数按位保持，因此整个区间的 `q,v` 均保持；但冻结段末端与重建段起点之间允许加速度不连续。这对应最新的“只要求 q、v 连续”需求。

## 两个周期如何对齐

所有内部时间以整数纳秒表示，插值多项式使用相对区间起点的秒数。YAML 配置路径为：

```yaml
viservo:
  force_control:
    timing:
      dt1_sec: 0.025
      dt2_sec: 0.010
      sample_time_mode: header_stamp
      stamp_tolerance_sec: 0.002
```

MZ2603_V1.0 当前配置为 `dt1=0.010 s, dt2=0.020 s`，其他型号以各自 YAML 为准。上面是非整数周期比测试的示例；修改后需要重启节点。`dt2` 决定 force VISERVO 的发布/求解周期，既有 WB 链路保留其 20 ms 模型周期。

时间有三个不同含义：

1. **IK 采样时间**：输入 `JointTrajectory.header.stamp` 表示第一个位置点的采样时刻。以第一条有效输入为原点，映射到 `k*dt1`，允许配置的时间戳误差。接收抖动不改变节点间隔。每条消息只消费 `points.front().positions`，不读取输入速度、加速度或 `time_from_start`。
2. **参考播放时间 τ**：收到四个点以后从 0 开始，正常控制步每次增加 `dt2`。这需要约 `3*dt1` 的启动前瞻缓存，另有最多一个控制周期的调度等待。冻结段的位置来自 τ，而不是收到第几条消息。
3. **单调墙钟**：用于发布节拍、消息超时和反馈新鲜度。重复/过早调用 `process()` 不额外积分；严重超期时重新从新鲜反馈建立状态，不追补一串控制命令。

重复、乱序消息被忽略；缺失采样或超出时间戳容差会关闭当前参考周期，减速并重新收集四点。兼容模式 `arrival_index` 会按接受次序分配 `k*dt1`，适用于无时间戳的旧上游，但无法发现传输丢帧，应明确配置后使用。

MPC 从当前 τ 到最新已知节点 `t[n+3]` 采样：

```text
评价网格 = 当前参考时刻 ∪ 后续IK节点 ∪ 控制更新边界 ∪ 参考终点
```

`dt1=10ms, dt2=20ms` 使用 `0,10,20,30ms` 四个状态、三个评价区间；前两个区间用QP等式共享加速度。`dt1=25ms, dt2=10ms` 则使用 `0,10,20,25,30,40,50,60,70,75ms`。非整数周期比会插入控制边界，不能让一个恒加速度子区间跨过更新时刻。`max_horizon_steps` 现在限制评价区间数量，包含这些额外节点。

实际只执行第一个完整 `dt2` 区间；若已知参考连这个区间都覆盖不了，则受限减速，不外推未来点。配置允许 `dt2≤3*dt1`，但很慢的控制频率可能频繁遇到这种覆盖不足，不能仅靠容量上限避免。队列耗尽后的恢复重新建立时间原点，不重放过期轨迹。

## MPC 模型和输出

每个关节独立求解，状态为 `(q,v)`，控制为区间常量 `a`：

```text
q[k+1] = q[k] + h[k]*v[k] + 0.5*h[k]^2*a[k]
v[k+1] = v[k] + h[k]*a[k]
```

代价包含位置/速度误差、加速度幅值和相邻加速度差。硬约束仅为配置的 `|v|≤v_max`、`|a|≤a_max`。加速度差是软惩罚，没有硬 jerk 约束；分段常量加速度也不提供连续时间的有限 jerk 保证。QP 消去状态后仅优化 N 个加速度变量，复用同维度 OSQP 工作区并热启动。

每次使用上一步的规划终点作为起点。MPC 的 `next` 是完整 `dt2` 后的状态，细网格时不再等于 `prediction[1]`。ROS 适配器发布该预测终点 q/v，以及覆盖当前控制区间的恒定加速度；例如发布 q20/v20 与 a0=a1，不取 a2。这是未来终点目标，不是当前实测状态。反馈仍用于启动/恢复和健康判断，不在正常每步直接覆盖规划状态。一个组内任意关节求解失败时全组统一减速，制动同样发布终点；反馈无效时输出该组 NaN。

插值会通过所有 IK 点，但受限 MPC **不保证** `q_opt` 经过所有点；速度、加速度不足以跟随参考时，偏差是优化结果。没有额外的关节位置硬约束、参考单调性约束或末端强制零速条件。

## 查看测试结果

- [全部窗口更新的交互图](artifacts/preview.html)：拖动滑块或播放，可切换 q/v，查看 157 次更新。
- [六个窗口的静态图](artifacts/window_updates.png)。
- [带阶跃参考与 q_opt 的全程叠加](artifacts/mpc_overlay.png)。
- [平滑输入的全程叠加](artifacts/smooth/mpc_overlay.png)和[交互图](artifacts/smooth/preview.html)。

绿色是冻结段，灰色虚线是上一版本重叠区间；两者重合。蓝色是重建段，紫色为新延伸段。新延伸段此前尚未进入参考，因此没有对应的旧曲线。橙色表示后续滚动执行的仿真 q_opt，红色虚线表示该次 MPC 对当前窗口的预测；二者不能混为一次求解结果。

所有数据来自本仓库 C++ 插值和 OSQP 求解，Python 只绘图。这是确定性输入、理想积分模型的离线测试，不是真机轨迹，也没有模拟动力学、通信延迟和扰动。

本次 `dt1=25 ms, dt2=10 ms`、`v_max=1.6 rad/s, a_max=8 rad/s²`：

| 场景 | 窗口更新 | MPC 步数 | 减速回退 | 跟踪 RMSE | 最大 \|v\| | 最大 \|a\| |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 正弦叠加阶跃 | 157 | 392 | 0 | 0.19469 rad | 1.6000 | 8.0000 |
| 平滑正弦 | 157 | 392 | 0 | 0.00893 rad | 0.2748 | 2.7236 |

每次窗口更新检查冻结段多项式系数，最大差值为 **0**。另测 `dt1=dt2=20 ms`，197 次更新和 197 次求解均通过。`metrics.json` 中的耗时只计 `osqp_solve`，不含矩阵构建、初始化、ROS 或多个关节的串行总耗时，不能作为真机实时性结论。演示程序将单次求解预算放宽到 50 ms；生产 YAML 默认 2.5 ms，需要在目标设备上测量。

## 复现

在 controller 仓库根目录运行。依赖：C++17、Eigen3、OSQP 1.x C API、GTest；绘图需要 Python3 的 numpy/matplotlib，中文字体建议 Noto Sans CJK。

```bash
cmake -S validation_tests/force_preview -B /tmp/force-preview -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/force-preview -j4
ctest --test-dir /tmp/force-preview --output-on-failure

/tmp/force-preview/force_preview_demo /tmp/force-preview-data 25 10 step_and_sine 1.6 8
python3 tools/plot_force_preview.py /tmp/force-preview-data \
  --output validation_tests/force_preview/artifacts

/tmp/force-preview/force_preview_demo /tmp/force-preview-smooth 25 10 smooth 1.6 8
python3 tools/plot_force_preview.py /tmp/force-preview-smooth \
  --output validation_tests/force_preview/artifacts/smooth

/tmp/force-preview/force_preview_demo /tmp/force-preview-equal 20 20 step_and_sine 1.6 8
```

原始 CSV 保存在指定的 `/tmp` 输出目录；仓库保存生成图、完整交互数据和指标。可单独编译真实 ROS 适配层测试，不需要整套 controller 依赖：

```bash
source /opt/ros/humble/setup.bash
cmake -S validation_tests/force_preview -B /tmp/force-preview-ros \
  -DFORCE_BUILD_ROS_TESTS=ON -DCMAKE_BUILD_TYPE=Release \
  -DPython3_EXECUTABLE=/usr/bin/python3 -DPYTHON_EXECUTABLE=/usr/bin/python3
cmake --build /tmp/force-preview-ros -j4
ctest --test-dir /tmp/force-preview-ros --output-on-failure
```

核心测试涵盖节点插值、C1、早/晚注入、跨多个节点时冻结、输入拒绝、有界队列、非整数时间网格、单步解析最优解、变化窗口下的预测限幅与减速。ROS 测试涵盖生命周期、反馈失效、目标缺失、真实时间戳、采样缺口、控制超期、非整数周期比的积分一致性及四套实际 YAML 加载。根 CMake 的 `BUILD_TESTING` 同时注册核心测试。

## 本次完整构建记录

2026-10-20，ROS 2 Humble 本地环境：

- 完整 `mpc` 可执行文件编译、链接成功。
- 根 CMake 回归 6 组、38 个 GTest 用例全部通过：`test_force_preview`（9）、`test_force_config`（11）、`test_force_trajectory_processor`（10）、`test_forcectrl_processor`（5）、`test_viservo_force_integration`（2）、`model_ik_viservo_test`（1）。
- 独立核心/ROS 构建同样通过；两套 HTML 的全部 157 个窗口在 q/v 模式下通过绘制逻辑检查，PNG 已人工查看。
- 未运行完整仓库所有测试，也未部署或连接机器人。

本机已安装的 `morphi_msgs`、`mpc_base` 旧版本缺少 controller 主分支所需接口，因此从本地源码隔离构建到 `/tmp`，未修改依赖源码或替换系统安装。完整构建使用：

| 依赖 | 源码 commit |
| --- | --- |
| `morphi_msgs` | `086364fe17f1e65e739f95914f16691fe32da201` |
| `mpc_base` | `d1f034ed01e8e68273379ae2a628e42982804f05` |
| `traj_opt` | `20b6270c62fa065c25b7e38b38d5842f0b52a4db` |

完整构建通过 CMake 的 `morphi_msgs_DIR`、`mpc_base_DIR`、`traj_opt_DIR` 指向上述隔离安装，其余依赖来自现有 ROS 工作空间。相应回归命令为：

```bash
ctest --test-dir <controller-build-dir> \
  -R '^(test_force_preview|test_force_config|test_force_trajectory_processor|test_forcectrl_processor|test_viservo_force_integration|model_ik_viservo_test)$' \
  --output-on-failure
```


## 2026-10-21 J4 停车距离回归

逐关节 `stopping_distance_enabled` 默认 false，MZ2603 仅启用左右 J4。
只约束首拍终点的可停车性，不叠加后续预测位置硬边界。
核心测试覆盖镜像、离散周期末停车、首拍可停车但后续未执行预测点可越界、
短窗口位置可行但无法停车的拒绝、记录中的高速接近状态、非法边界及随机输入。
ROS 测试覆盖目标反向/断流时积分一致、镜像、物理限幅和逐关节配置隔离。

TargetEnvelope 只使用已接收的有效目标，运动时保留旧的前方边界。
失败时仍整组制动；q、v 由同一个加速度积分，不能裁剪输出来隐藏超调。
已不可停车的输入必须报告 boundary_infeasible，不宣称恢复了可行性。

本地四组消融结果位于
`controller 分析/diagnostics/j4_no_overshoot/constraint_ablation/`。
两个包以相同的 3000/20/0.03/0.03 权重和 9/90 限幅重放，
“只停车”左3881/右2401个有效跟踪帧均未失败；5次重复一致。
new_mpc1 原记录权重不同，因此使用同权重离线基线，而非直接以原录制command作基线。
回放未模拟电机闭环，不能把结果当作真实反馈无超调的保证。

窗口内位置、速度误差均采用相同的逐点权重，包括末端；不按时间步长缩放跟踪误差。0ms 是固定初态，其误差属于常数项。绝对加速度惩罚仍按区间时长积分，加速度变化惩罚只在实际控制变化处生效。
