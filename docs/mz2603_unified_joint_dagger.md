# MZ2603 Unified Policy 联合 DAgger 消融

> 历史复现资料。下文的模型、命令、Test 流程与阈值仅对应当轮实验。当前约定见 [AGENTS.md](../AGENTS.md)。

研究从全量 BC 分支的 `5321e0796e526a42110f41254546a99f33512bc4` 开始。J0 是
C1 Response 第三轮的 3,942,628 参数模型。所有实验独立载入其冻结权重和全量 Train
归一化。预检可以执行采集、前向和反向。正式优化使用单独的手动入口。

## 数据和时钟

`mz2603_freeze_unified_dagger.py` 按设备和原始采集 ID 盘点会话，对旧语料和新数据
核对内容指纹。新 Validation 和 Test 在生成监督前冻结。旧固定 31 个 Validation 与
冻结 Test 沿用。新数据按原始时钟重采样至 5 ms 网格，保留原始 Target Pose、
源时间、到达时间与有效性。5 ms 目标是离线合成数据。

`mz2603_prepare_unified_dagger.py` 用固定种子按录制日期、设备、时长及已有 BC 覆盖
抽取 Train。批量仿真中的每个世界独立保持 Student、原生执行器和影子 Teacher 的状态。
Student 决定并执行动作。物理步进后的 Student 实际 q/v/a 回执推进影子 Teacher
的名义状态。由 Teacher 计算的反事实标签随实际波形保存。

`mz2603_build_joint_dagger_data.py` 核对每拍执行序号、反馈、上一拍回执、源事件、
参考网格和标签掩码。IK 与臂型角监督经过 Student 历史连续性和关节限制检查。参考构型
明显分离的拍也排除下游标签。物理越限、严重积分脱离或超过 1 mm 自碰撞的拍保留原始
记录和事件统计。BC 使用之前冻结且逐文件核验的 975 个合格 Train 包。
Recovery 仍使用独立采集契约，本轮所有配对组共用纯 Student 执行的 DAgger 数据。

同时间戳任务标签在真实仿真反馈时刻插值原始有效目标。计算双手位置欧氏距离和旋转角
距离，分别用 30 mm 和 5° 归一化。对该拍可用的手等权平均，再将加权系数截断至
1–3。这个系数只加权有效 DAgger 加速度的 Huber 监督，目标和反馈均离开计算图。
缺少同时间戳原始目标的拍在其他监督有效时仍然可用，动作权重为 1。完整连续波形
保留误差前后的样本，供后续时间信用分配研究使用。

## 配对消融

| 组别 | 训练监督 |
| --- | --- |
| D0 | 冻结 J0 |
| B1 | BC 基础联合监督 |
| D1 | 75% BC、25% DAgger 的基础联合监督 |
| D2 | D1 加连续合法 IK 标签的增量监督 |
| D3 | D1 加四节点 Reference q/v 一致性监督 |
| D4 | D1 加原生 Control q/v 扰动响应监督 |
| D5 | D1 的 DAgger 动作监督按同时间戳末端误差加权 |

基础权重依次为 Action 1.0、IK 0.3、Elbow 0.1、Elbow Unit 0.01、IK FK
位置和旋转各 0.1、Reference q 0.5、v 0.3、Validity 0.05。BC 与 DAgger 的
每种有效标签分别归一化。D2 在实测无更新反向中将初始 Kinematic 梯度标定到基础
联合梯度的 0.15，D3 一致性权重为 0.05。D4 在固定 BC 参考条件下将两类
扰动梯度各标定到 Action 对 Control 梯度的 0.05。平滑性、约束及冷启动一致性
沿用冻结 Response 缓存的有效性。按需对 Student 真实访问状态做 q/v 诊断可用
`mz2603_probe_joint_dagger_state.py`，输出单独保存。上一拍实际加速度响应是诊断量。

Kinematic、Reference 和 Control 的 AdamW 学习率依次为 `3e-6`、`9e-6`、`3e-6`，
梯度裁剪阈值为 1.0。历史按完整轨迹顺序推进，64 拍窗口之间保留数值历史，
Kinematic 梯度每 4 拍截断。冻结窗口和监督掩码使 D1–D5 的基础样本顺序完全相同。
B1 复用同一批 BC 样本，通过额外 BC 决策补齐 DAgger 的曝光预算。按实际有监督的
决策严格核对 75/25 比例。空窗口只推进历史。D6 和 D7 的配置保持待定，等独立
Validation 确认单项收益后才决定组合与梯度约束。

## 手动训练与恢复

本机准备完成后，统一命令从冻结的 `/data/mz2603_unified_joint_dagger_20261210/recipe.json` 读取。
在此实验工作树运行下列命令。训练模式加载经过校验的正式配方，预检模式只反向计算梯度。

```bash
bash scripts/mz2603_joint_dagger.sh list
bash scripts/mz2603_joint_dagger.sh dry-run --group D1
bash scripts/mz2603_joint_dagger.sh status
bash scripts/mz2603_joint_dagger.sh run --group D1
bash scripts/mz2603_joint_dagger.sh run-all
bash scripts/mz2603_joint_dagger.sh resume --group D1
```

每组使用独立的运行目录。逐更新记录基础来源、实际采样窗口、损失、模块梯度、参数
改变量、吞吐和显存。周期性 Checkpoint 包含 AdamW、冻结归一化、已执行采样游标和
因果历史。恢复先核对权重、配方和已提交日志，保存中断留下的日志尾部后从上次提交位置
继续。`DONE.json` 同时绑定最终权重与结果清单。整体入口按 B1、D1、D2、D3、D4、D5
顺序执行并跳过已完成组。

正式物理评价在用户通知训练完成后开始。主指标使用原始时钟同时间戳的左右手 FK
误差。固定 50 ms 误差与拟合时延用于分解响应及精度。旧固定 Validation 完成配对后，
有明确收益的候选再进入冻结的新业务 Validation。最终推送使用本独立实验分支。
