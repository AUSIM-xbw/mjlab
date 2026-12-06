# MZ2603 V1.1：控制链对齐与数据生产

本文维护已验收的底层控制与数据生产契约。统一 Policy 的 Observation、网络、Loss、
训练课程、独立评价和 DAgger 设计见 [策略主干方案](mz2603_policy_plan.md)。
现有 Native、ROS 对照及仿真验收结果见文末报告。

## 固定控制契约

| 项目 | 配置 |
| --- | --- |
| 机型 / IK | MZ2603 V1.1 / Express |
| 控制空间 | 16 轴：Waist1 yaw、Waist2 pitch、左臂 1–7、右臂 1–7 |
| Waist3 roll | IK 禁用，仿真锁零，完整动力学模型中 q/v/a 补零 |
| Waist2 pitch | IK 采样范围 [0.025, 0.5] rad，与仿真 0.025 rad 硬下限一致 |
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

### Pitch 下限对齐（2026-12-05）

并联腰部仿真对命令和实际状态的 pitch 下限均为 0.025 rad，原 IK
允许 [0, 0.5] rad。正式 Stage 1 数据生产改用 V1.1 IK 的
`waist_shoulder.pitch.lower_bound: 0.025`，同步 general/auto 的
初始和回零姿态及腰部启发式 pitch 目标。采样上限 0.5 rad、
相对采样范围、其他关节、MPC Cost、URDF、Executor 与仿真资产不变。
这是 IK 候选空间约束，不是求解后的关节 clip；0.025 不等于已证明的几何奇异点。

此前验收、试产 Trace 和模型均属于旧 IK 配置。正式训练/验证/Test 标签及
DAgger 教师使用新配置，按 `ik_config` provenance 区分版本，不直接复用
旧标签；原始 Target Pose 和冻结的 session 划分可复用。旧模型如用于
Warm Start 必须以新配置重新评估。先用真实短轨迹验证有限且已发布的
Waist2 IK 解不低于 0.025 rad（允许浮点误差），并检查 MPC 参考及
实际指令是否仍有边界过冲。IK 下限本身不保证后续插值和积分满足位置下限；
不在本次修改中增加 Executor 位置裁剪。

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
`metadata.yaml` 索引的多个文件共同构成一条 Episode。ROS 入口从第一条
`/target_pose` 开始，bag 记录时间表示可用时间。首个目标到达前 100 ms 内有可信
`/body_state` 时使用实测初态，否则从机器人模型的 `home` 姿态和零速度开始。
`meta.initial_state_source` 记录 `measured` 或 `simulation_home`。
两种时钟须属于同一时间域，后到的实测反馈不能用于此前的决策。

NPZ 字段：

| 字段 | 含义 |
| --- | --- |
| target_stamp_ns / target_available_ns | [N] int64，原始源时间 / 可用时间 |
| poses | [N,2或3,7]，xyz + xyzw，第三项是腰部（不是 head） |
| frame_names | left_hand、right_hand、可选 waist |
| frame_id | base_link |
| joint_names / q0 / v0 | 可选实测初态，提供时按名称对齐 16 个控制轴 |
| initial_stamp_ns | 提供实测初态时使用的源时间，单位 ns |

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

真实物流的 `PoseArray` 在 `base_link` 中按左手、右手、腰部排列，缺手的七个值均为
NaN。生产、独立 Student 和 DAgger 共用 `fk_anchor_hold_v1`。某只手首次缺失时，
从当拍决策前的实际仿真反馈取得该侧 `arm09_link` 的位置和姿态，保持到该手恢复。
如果 FK 暂不可用，已有锚点优先，其次使用该手上一个有效目标。双手都无效时沿用
原有保持和超时语义。消息断流时无需调用补齐器。DAgger 和独立 Student 回放原始事件，
在各自访问的状态上建立锚点。

`targets.npz` 的 `poses` 保留原始三槽，`effective_poses` 保存实际控制目标，
`raw_valid` 保存两手的原始有效性。`completion_source` 的 0、1、2、3 分别代表
缺失、原始输入、固定 FK 和上一有效目标。源时间和到达时间仍分别存于 `stamp_ns`
和 `available_ns`。网络按有效控制目标构造掩码，使有效的保持目标参与归一化和推理。
腰部只读取有效四元数，平移字段允许缺省。监督损失使用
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

## DAgger 旁路标注与混合训练

每拍独立 Student 先用真实目标、mjlab 反馈和自己的积分状态产生动作，Native
Executor 给出限幅后的执行回执。另一路 Teacher 在同一个访问状态计算候选。
mjlab 成功执行五个物理步之后，Teacher 通过新增的
`mz2603_commit_student_execution` 导入实际回执。下一拍，Teacher 的初始
q/v、上一拍 applied_a 及端点时间都与上拍执行回执逐项核对。每条录制重新初始化。
首次使用时按上文编译 `mz2603_distillation_native`，默认 BC 提交接口和 ABI 版本保留。

```bash
uv run python scripts/mz2603_dagger.py collect \
  --manifest "$split_manifest" --checkpoint "$stage1_checkpoint" --out "$round1" \
  --curriculum D1 --student-seconds 240 --num-envs 16 --seed 260312050
uv run python scripts/mz2603_data_quality.py "$round1" --out "$round1/quality.json"
uv run python scripts/mz2603_dagger.py stats \
  --quality "$round1/quality.json" --out "$round1/student_distribution.json"
uv run python scripts/mz2603_dagger.py fit \
  --manifest "$split_manifest" --quality "$round1/quality.json" \
  --resume "$stage1_checkpoint" --out "$fit1" --dagger-fraction 0.5 --stage integration
```

D1、D2、D3 分别让 Student 连续接管 0.5–2、2–5、5–20 秒。D4 从录制首拍接管，计划结束点为录制末拍；采集时若确认严重积分脱离，就保留有效前缀。默认 `--curriculum full` 保留原有完整回放入口。局部窗口按真实轨迹总时长分四段，轮流在各段抽取能容纳该窗口的接管点。
用 `--curriculum-mix D1 D2 D3` 可按窗口数循环分配课程；重复课程名即可提高其占比。每个窗口从原始起点重放，接管前由 Teacher 驱动
仿真，同时推进 Student 的两个 GRU、参考缓存和固定手目标。交接时使用刚刚
获得的反馈与已执行回执。若需复查某个时刻，用 `--takeover-seconds` 固定接管时间。
`--num-envs` 控制每个进程同时运行的独立世界数。`--workers` 指定采集进程数。
采样端先将父录制、接管拍和结束拍写入 `windows.jsonl`，再分给独立进程。
后续采集可用 `--exclude-windows` 传入既有计划，避免复用同一父录制的同一接管起点。

`collection.json` 分开记录已执行的 Student 拍数、Teacher 预热拍数和墙钟时间。
`--student-seconds` 对应物理执行预算。最终训练预算以 `stats` 汇总质检接纳的
Student 拍数为准。每条 `meta.json` 的 `student_start_tick` 为接管首拍，
`student_stop_tick` 为计划结束下标（开区间）。发生物理终止时，完整写入并提交
的接管前缀以 `partial` 保存，末拍异常原因保存在 `error`。质检逐拍通过后，
该前缀可进入训练。Teacher 预热只为循环状态提供上下文。

采集入口仅读取 Train 父轨迹保存的原始目标、时钟和初始状态。用
`--episode <Train轨迹目录名>` 选择一条，或用 `--max-episodes N` 限定条数。
工程验证可用 `--prefix-seconds` 选真实目标前缀，默认采完整条。接管后，
Student 独立选动作并控制仿真。各字段对应的物理量见下表。

| 字段 | 含义 |
| --- | --- |
| `acceleration`、`teacher_body_cmd`、`status` | 访问状态上的 Teacher 候选及逐轴求解模式，Tracking 轴用于动作监督 |
| `student_acceleration` | 网络原始输出 |
| `student_mode`、`selected_acceleration` | 独立调度器选择的模式和送给执行器的动作 |
| `execution_actor`、`applied_acceleration`、`body_cmd` | 实际执行者（预热为 teacher，接管为 student）、执行器限幅后的动作和物理执行命令 |
| `body_state`、`body_state_next` | 物理步进前、后的反馈 |

质检根据 `meta.data_source=dagger` 分别校验 Teacher 候选积分、Student 选中动作、
执行器限幅、物理反馈连续性以及下一拍的 Teacher 初态。跟踪误差、学生命令位置超界
或接触等访问状态会标记为 difficult。回执损坏、限幅或时钟错误仍会使轨迹无效。
常规 BC 采集仍核对 Teacher 候选和实际执行逐项一致。

后续轮次将各轮质量清单一起传给 `--quality` 并从上一轮模型继续。默认一半优化
更新用 BC，另一半用 DAgger，每个来源独立保留连续序列的 GRU 状态，两种来源的
实际有效拍数写入训练日志。默认逐拍监督；通过 `--stage integration` 加入多步
积分训练时，积分监督只取 BC，DAgger 保留逐拍标签。
增加新一轮数据或调整配比时使用新的输出目录。同一轮中断后，传入该轮
`latest.pt` 和原输出目录可恢复优化器、两个来源的时序状态及数据游标。

### 多轮续训与严重积分脱离

在一个已执行的 5 ms 控制拍末，将实际回执中的名义位置、速度与同一拍末的
物理位置对齐。对某个关节，名义位置越过相应边界超过 0.15 rad、指令与反馈沿
同一方向相差超过 0.15 rad，且实测位置已到边界内侧 0.03 rad 以内或更远，
若名义速度仍连续十拍向外，则保留含确认拍在内的完整前缀，结束该采集窗口。
`meta.json` 的 `detachment` 记录关节、决策与反馈时间、名义 q/v、实测 q 和实际
接管拍数。后续另起真实窗口并重新预热。手臂使用仿真关节范围；锁定 Roll 时，
腰部 Pitch 指令可行区间为 [0.025, 0.55] rad，物理状态的 Pitch 上界为软边界。
正式 E3 全程执行，离线按相同规则统计脱离拍数。参数及单位见
[采集配置](../configs/mz2603_dagger.yaml)。

多轮训练时，把全部已接纳的历轮质检清单传入 `--quality`，把当前轮的
清单传入 `--latest-quality`。下面示例给 BC、历史 DAgger、最新 DAgger 分配
约 65%、12.25%、22.75% 的优化更新。每个来源的实际监督拍数、有效轴标签、
唯一窗口和重复比例可在 `training_exposure.json` 核对。预热行只推进两个
GRU 和参考缓存。DAgger 批次可将不同录制的接管点放在同一列，各行沿用其
自己的初始化与原始时钟。BC 的 200 ms 积分监督使用 40 个控制拍，权重 0.15。

```bash
uv run python scripts/mz2603_dagger.py fit \
  --manifest "$split_manifest" --resume "$incumbent_checkpoint" \
  --quality "${historical_quality[@]}" --latest-quality "${latest_quality[@]}" \
  --stage integration --config configs/mz2603_stage2.yaml --out "$round_fit" \
  --dagger-fraction 0.35 --latest-fraction 0.65 --dagger-batch-size 64 \
  --max-updates "$absolute_end_update"
```

`historical_quality` 和 `latest_quality` 是 Bash 路径数组。`--max-updates` 包含
起始权重已有的累计更新数。下一轮从 Validation 选定的权重出发，并沿用其
归一化。若需单独重启本轮学习率曲线，设 `training.restart_schedule: true`、
`training.restart_optimizer: false`，保留 AdamW 的一阶和二阶矩；同轮中断时
从同一目录的检查点继续。训练日志同时记录当次实际使用的 `lr_used` 和下一次的
`lr`。
