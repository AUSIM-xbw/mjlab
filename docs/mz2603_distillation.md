# MZ2603 V1.1：控制链对齐与数据生产

本阶段只维护蒸馏基础设施，不包含神经网络、BC、DAgger 训练器或 RL。
正式数据生产前，必须完成 native、原 ROS 控制器、仿真三个层级的对齐验收。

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
Executor 无独立累积状态，直接使用本拍精确起点与每轴积分时间。
C++ 回执检查原积分关系、时间、约束和序号；Python 包装禁止漏交或重复提交。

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

支持 ROS2 bag 目录（metadata.yaml，含 /target_pose 和首帧前的 /body_state）
及连续 Episode NPZ。Bag 的记录时间作为可用时间代理，不能冒充板端精确接收时间。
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
输入原始记录，不先把目标曲线重采样成200 Hz，不把轨迹窗口的节点重新打时间戳。
每条连续 Episode 从合法初始化点开始；存储分片不触发 reset。
同一控制拍到达多条消息时取最新一条，原始事件全部记录，质检标记 coalesced arrivals。
未控制的 head 不作为任务目标；无第三组腰部目标时保持 NaN 缺省语义。
原始初态的 roll 值保存在元数据中；仿真和教师都使用约定的锁零值。

先用少量真实 Episode 测试，再扩展到20小时：

```bash
uv run --with 'rosbags==0.11.11' python scripts/mz2603_collect.py \
  /path/to/recordings --out artifacts/mz2603_distillation/collection_v2 \
  --device cuda:0
uv run python scripts/mz2603_data_quality.py \
  artifacts/mz2603_distillation/collection_v2 \
  --out artifacts/mz2603_distillation/collection_v2/quality.json
```

采集工具当前逐 Episode 运行，保持独立 Teacher 上下文；不在本阶段追求
批量 IK 性能。数据按默认4096个控制拍分片，写入 `targets.npz`、
`trace_*.npz`、`meta.json`。可调整 `--shard-ticks`，不改变控制行为。
元数据记录源码 commit、配置、URDF、场景和两个实际加载 .so 的 SHA-256。
正式生成前应确认 .so 确实由锁定 commit 重建。

## Trace v2

每行对应一个真实200 Hz控制决策，不做时间重配对：

- decision_ns、sequence、target_event_id、preview_begin/end（指向原始目标表）。
- IK：源时间戳、关节解、左右臂型角、残差、解状态及是否接入参考缓存。
- MPC：参考起点、实际网格及每轴有效节点数、参考 q/v、候选加速度、状态。
- 执行：积分前 q/v/previous_a、起止时间、步长、选择的 a、实际 applied_a、
  原控制器候选 body_cmd、实际 Executor body_cmd。
- 物理：执行前后 body_state 与 FK、自碰撞穿透记录。
- label_valid：正常 tracking 的监督掩码。启动保持、制动、reuse 仍保存但不
  当作普通 tracking 动作训练标签。失败 Episode 标记为 failed。

质检校验因果性、时间网格、执行状态回执、原控制器候选/实际执行一致性、
关节限制、臂型跳变、残差、制动、饱和、卡顿、速度分级的末端误差及碰撞。
输出 valid / valid_difficult / invalid 分类以及可用 Episode manifest，
不重复复制数据。拟合时延仅用于评估，绝不调整训练输入和标签。

## 验收门槛

```bash
uv run pytest tests/test_mz2603_distillation.py -q
```

1. 构建后检查实际运行的 ABI、16轴顺序、80/60/20/5 ms 时序与0 ms偏移。
2. 原流式控制器与分离执行路径使用相同反馈输入比较 IK、参考网格、a、q/v/effort。
3. 人工改变一拍外部 a，验证下一拍从实际 applied_a 和积分状态重新求解，
   而不是使用 Teacher 未执行的候选状态。覆盖限幅、保持、制动和 reset。
4. 原 ROS 最新 V1.1 节点与离线 Teacher 做同目标、同反馈、同时钟的差分回放。
   该项须使用真实记录，不能用锁腰的旧五帧报告替代。
5. mjlab 闭环比较 16 轴 body_cmd、body_state、左右手 FK、腰部运动及实际时延，
   不改变团队现有仿真参数来掩盖差异。
6. 小规模真实数据采集与质检通过后再生成全部20小时训练数据。

本阶段无网络和训练器；下一阶段才讨论可微积分训练、时序 Policy 和 DAgger。
