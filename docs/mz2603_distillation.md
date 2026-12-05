# MZ2603 V1.1：控制链对齐与数据生产

本文维护已验收的底层控制与数据生产契约。统一 Policy 的 Observation、网络、Loss、
训练课程、独立评价以及待完成的 DAgger 联调见 [策略主干方案](mz2603_policy_plan.md)。
现有 Native、ROS 对照及仿真验收结果见文末报告。

## 固定控制契约

| 项目 | 配置 |
| --- | --- |
| 机型 / IK | MZ2603 V1.1 / Express |
| 控制空间 | 16 轴：Waist1 yaw、Waist2 pitch、左臂 1–7、右臂 1–7 |
| Waist3 roll | IK 禁用，仿真锁零，完整动力学模型中 q/v/a 补零 |
| Target Pose | 原始 50 Hz 源时间戳，左手、右手、可选腰部 |
| IK 轨迹时间戳 | 源时间戳透传，0 ms 偏移 |
| 播放延迟 / MPC 时域 | 80 ms / 60 ms |
| 控制 / 物理步长 | 5 ms / 1 ms（200 Hz / 1000 Hz） |
| 力控 | 原 TargetFeedforward，含标定惯量、腰部气弹簧补偿及力矩限制 |

实际 Target Pose 和控制决策使用共同时间域。对第 n 拍决策时刻 t，
参考起点是 t−80 ms，正常预瞄终点是 t−20 ms。原 SharedTrajectory
负责曲线冻结、连续拼接、缩短时域、保持及制动，不重新拟合五帧窗口。
原始目标事件保留源时间和可用时间；只允许读取已经到达的事件。
删除旧的固定 80 ms 标签重配对逻辑，不用尚未收到的目标预测人的动作。

## 执行路径

```text
真实 Target Pose 事件 / 初始 body_state
  -> TargetPoseBuffer (按可用时间释放，保留源时间戳)
  -> Streaming Teacher (持续 Express IK 历史 + SharedTrajectory)
  -> 16 轴候选 a_T + 起点 q/v/previous_a + 参考诊断
  -> Action Selection (当前执行 a_T；以后可传入 Student a)
  -> Acceleration Executor (原 applyAcceleration + TargetFeedforward)
  -> execution receipt (q/v/effort/applied_a/endpoint/sequence)
  -> 提交实际状态给 Teacher，mjlab 使用该 body_cmd 推进 5 个物理步
  -> 记录原始状态、动作、参考与实际反馈
```

Teacher 保留原 Streaming 实现。它先得到原控制器的候选执行结果用于
监督与差分验证，随后由实际执行回执替换指令状态；下一拍必须在同步后再提交
新的 IK 参考。IK 历史、参考曲线、Warm-start 不因回执而重置。
保持、制动和重复使用的非正常跟踪分支继续由原控制器决定，不能任意覆盖。
Executor 从本拍精确起点和每轴积分时间计算回执。独立调用
`integrate(a, q, v, start_ns, sequence=...)` 时，调用端保存返回的 q/v 和
终点时间供下一拍使用，默认每拍 5 ms。C++ 按原积分关系验证时间、约束和序号。
Python 要求在下一拍前提交回执。每个 Teacher 实例的序号跨 Reset 单调递增。

两个共享库均为 ABI 2，旧二进制不能复用。流式库中的候选前馈力矩只用于
原路径数值对照；实际下发只有独立 Executor 一条路径。原仿真资产、执行器、
气弹簧、腰部并联机构不做改动。

## 构建

需要 Eigen3、OSQP 1.x、morphilog、yaml-cpp、Pinocchio 和兼容 urdfdom。
使用现有本机依赖路径（按实际安装目录调整）：

```bash
build=artifacts/mz2603_distillation/native
logger="$PWD/artifacts/mz2603_distillation/deps/morphilog"
cmake -S controller-ik-source/offline -B "$build" \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF -DMZ2603_BUILD_DISTILLATION=ON \
  -DCMAKE_PREFIX_PATH="$logger;/opt/openrobots;/home/admins/miniconda3"
cmake --build "$build" --target mz2603_distillation_native mz2603_acceleration_executor --parallel 4
```

## 真实数据入口

支持 ROS2 bag 目录、完整的单文件 ROS2 MCAP 和连续 Episode NPZ。一个目录通过
`metadata.yaml` 索引的多个文件共同构成一条 Episode。两种 ROS 入口都需要
`/target_pose` 和用于初始化的 `/body_state`。启动时先于第一条反馈到达的目标
记录为 `skipped_initial_targets`，从随后第一个目标开始采集。Bag 记录时间作为可用时间代理。
两种时钟必须属于同一时间域；时钟不一致、初态缺失或过旧需要在数据准备阶段处理，
而不是补造未来目标。

NPZ 字段：

| 字段 | 含义 |
| --- | --- |
| target_stamp_ns / target_available_ns | [N] int64，原始源时间 / 可用时间 |
| poses | [N,2或3,7]，xyz + xyzw，第三项是腰部（不是 head） |
| frame_names | left_hand、right_hand、可选 waist |
| frame_id | base_link |
| joint_names / q0 / v0 | 名称对齐的初始关节状态，至少含16个控制轴 |
| initial_stamp_ns | 初始反馈时间，首个目标可用时间之前100 ms以内 |

控制时钟以第一帧可用时间为0，原始绝对时间通过 origin_ns 恢复。
调用 `NativeController(..., origin_ns=episode.origin_ns)` 后，Express IK
在计算腰部历史差分时使用完整的源时钟，输出记录仍使用相对整数纳秒。
输入原始记录，不先把目标曲线重采样成200 Hz，不把轨迹窗口的节点重新打时间戳。
每条连续 Episode 从合法初始化点开始；存储分片不触发 reset。
同一控制拍到达多条消息时，按原到达顺序逐条求解并记录，使用这一拍共有的实测反馈。
ROS 节点可在目标到达时立即解算，5 ms 网格回放最多将输入延后到下一个控制拍。
重发和迟到消息保留原始时间，参考轨迹接纳仍由 SharedTrajectory 决定。
未控制的 head 不作为任务目标；无第三组腰部目标时保持 NaN 缺省语义。
原始初态的 roll 值保存在元数据中，仿真和教师使用锁零值。团队的物理 Reset
投影仍按现有约束执行，`meta.json` 记录实际初始化和录制初态的差值。

先用少量真实 Episode 测试，再扩展到20小时：

```bash
uv run --with 'rosbags==0.11.11' python scripts/mz2603_collect.py \
  /path/to/recordings --out artifacts/mz2603_distillation/collection_v2 \
  --device cuda:0
uv run python scripts/mz2603_data_quality.py \
  artifacts/mz2603_distillation/collection_v2 \
  --out artifacts/mz2603_distillation/collection_v2/quality.json
```

采集默认逐 Episode 运行。可用 `--num-envs` 批量执行独立物理环境，每条
Episode 使用独立的 Teacher、Executor、参考缓存与 Reset。每条记录写入
`targets.npz`、`ik_events.npz`、
`trace_*.npz` 和 `meta.json`。默认每 4096 个控制拍写一片，可用
`--shard-ticks` 指定存储分片大小。
元数据记录源码 commit、配置、URDF、场景和两个实际加载 .so 的 SHA-256。
正式生成前应确认 .so 确实由锁定 commit 重建。

## Trace v2

每行对应一个真实200 Hz控制决策，不做时间重配对：

- decision_ns、sequence、target_event_id（本拍最后一条目标）、preview_begin/end。
- 每次 IK 在 `ik_events.npz` 中占一行，保存原始目标索引、处理拍和原始时间、
  关节解、左右臂型角、残差、解状态及是否接入参考缓存。
- MPC：参考起点、实际网格及每轴有效节点数、参考 q/v、候选加速度、状态。
- 执行：积分前 q/v/previous_a、起止时间、步长、选择的 a、实际 applied_a、
  原控制器候选 body_cmd、实际 Executor body_cmd。
- 物理：执行前后 body_state 与 FK、自碰撞穿透记录。
- label_valid：正常 tracking 的监督掩码。启动保持、制动、reuse 仍保存但不
  当作普通 tracking 动作训练标签。仅记录真正参与求解的 MPC 网格。失败
  Episode 标记为 failed。

质检校验因果性、时间网格、执行状态回执、原控制器候选/实际执行一致性、
关节限制、臂型跳变、残差、制动、饱和、卡顿、速度分级的末端误差及碰撞。
输出 valid / valid_difficult / invalid 分类以及可用 Episode manifest，
不重复复制数据。拟合时延仅用于评估，绝不调整训练输入和标签。

全部字段为 NaN 的手部目标表示该手缺失。原始事件照常记录，IK 拒绝该目标时
质检保留连续 Episode，跟踪评估只使用对应手的有效帧。后续读数据时按 Pose
构造有效性掩码并随输入传入，在送入网络前为缺失项填充有限值。腰部只读取有效
四元数，平移字段允许缺省。监督损失使用
逐轴 `label_valid`，IK 监督使用 `result` 和 `admitted`，MPC 网格监督使用
`reference_count`。时序窗口可以跨同一 Episode 的文件分片。

## 验收门槛

```bash
uv run pytest tests/test_mz2603_distillation.py -q
```

1. 构建后检查实际运行的 ABI、16轴顺序、80/60/20/5 ms 时序与0 ms偏移。
2. 原流式控制器与分离执行路径使用相同反馈输入比较 IK、参考网格、a、q/v/effort。
3. 连续多拍注入有界外部 a，验证下一拍从实际 applied_a、积分状态和原终点
   时间重新求解。覆盖多关节、加速度和速度限幅、保持、制动和 Reset。
4. 原 ROS 最新 V1.1 节点与离线 Teacher 做同目标、同反馈、同时钟的差分回放。
   该项须使用真实记录，不能用锁腰的旧五帧报告替代。
5. mjlab 闭环比较 16 轴 body_cmd、body_state、左右手 FK、腰部运动及实际时延，
   不改变团队现有仿真参数来掩盖差异。
6. 小规模真实数据采集与质检通过后再生成全部20小时训练数据。

底层已通过训练准入验证。策略阶段复用本链路，按策略主干方案实施及验收，
不为追求ROS回放逐拍零误差再次重构核心控制器。

复现实测方法、统计与已知限制见 [Pipeline 验收报告](../reports/mz2603_pipeline_alignment/REPORT.md)。
试产规模、监督标签有效性和训练准入结论见 [训练准入验证](../reports/mz2603_pipeline_alignment/SCALE_VALIDATION.md)。
