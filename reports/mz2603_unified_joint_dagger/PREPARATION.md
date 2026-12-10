# MZ2603 Unified Policy 联合 DAgger 训练交接

配方已冻结，正式训练由用户手动启动。实验分支为 `experiment/unified-joint-dagger-20261210`，训练代码提交为
`21de3a658a85f8ac669c16bb723c0c7673c2e2fe`，工程起点为 `5321e0796e526a42110f41254546a99f33512bc4`。

## 输入与数据隔离

- J0 为 `/data/mz2603_unified_full_bc_20261209/phase1/c1-response/checkpoint_0035832.pt`。SHA-256 为
  `ac533b61a78d4dae848109f6f6366d38d60418e1f8c315d8709615067d5f83ce`。所有实验使用同一套冻结归一化，各自新建 AdamW。
- 新增真机数据位于 `/home/admins/data/TEST_20261210_30h_six_topics`。盘点
  3,237 个 MCAP、3,207 个原始会话、
  30.259 小时原始到达时钟跨度。Target Pose
  汇总频率为 46.27 Hz，物理回放使用
  5 ms 离线合成目标。
- 旧固定 31 个 Validation 输入均按 SHA-256 核对。新增 31 个 Validation 中
  29 个可用。102005 与 102497 的源时间与到达时间
  无法映射到原约定时钟，保留分组和失败记录。旧、新各 31 个 Test 保持封存。
- BC 保留 975 条合格 Train 的全部冻结来源，完整遍历核对了
  12,229,657 个有效动作监督拍和
  33.90 GiB 的实际训练数组。

## DAgger 采集与质检

使用 J0 独立执行 66 条轨迹，共
0.712 小时 200 Hz 物理访问。保留
65 条可优化轨迹和 0.567 小时有效
监督，其中 407,175 拍具有加速度标签。排除轨迹 ID 为 102167。
分组只使用旧 Train 和新增 Train。普通 BC、纯 Student DAgger 和 Recovery 有独立语义。

| 监督或访问状态 | 实际数量 |
| --- | ---: |
| 至少一项有效监督的 5 ms 拍 | 408,452 |
| 加速度轴标签 | 6,514,800 |
| IK 关节角轴标签 | 1,404,758 |
| Reference 有效节点轴项 | 26,001,040 |
| Student 拒绝 IK 且仍有有效监督的拍 | 39,988 |
| 制动或保持且仍有有效监督的拍 | 41,261 |

每条数据逐拍对齐实际执行的 q/v/a、教师时钟和原始目标事件。短步长 IK 连续性用于
IK 标签，下游标签独立核对同状态名义构型和臂角分支。空 Reference-only 拍保留为历史
上下文。所有原始决策、目标、State、Cmd、回执、反事实标签、模式及事件都随波形留存。

## 首轮配对与预算

B1 与 D1–D5 从同一 J0 独立启动。D1–D5 每组冻结 5,813,760 个 BC 监督决策
和 1,937,920 个 DAgger 监督决策，实际曝光严格为 75/25。每组覆盖
573 条不同 BC 轨迹和全部
65 条可用 DAgger 轨迹。B1 使用共同的 BC
样本和额外 BC 复习，总监督决策为 7,751,680。无更新采样核验已逐窗
复算样本身份、掩码、轨迹边界和所有优化次数。

D2 的 Temporal 系数为 0.720316。D3 的 Reference Consistency
系数为 0.05。D4 的 q/v Response 系数为 195.374 和
329.051，对应每类初始 Control 梯度目标比例 0.05。响应库有
62,336 个拟合向量和 256 个留出向量。
D5 的任务权重从同原始时钟位置和姿态误差得到，初始范围为 1–3，梯度来自有效动作
Huber 监督。冻结 D0 使用 J0，优化次数为 0。数据覆盖统计按设备、录制日期、关节速度和教师加速度分箱留存。

| 正式组 | 更新次数 | 预计同步前反向与审计时间 | 加入实测中位数据加载 | 无更新显存峰值 |
| --- | ---: | ---: | ---: | ---: |
| B1 | 4,687 | 0.96 h | 1.01 h | 0.50 GiB |
| D1 | 4,687 | 0.98 h | 1.03 h | 0.52 GiB |
| D2 | 4,687 | 0.98 h | 1.03 h | 0.54 GiB |
| D3 | 4,687 | 1.00 h | 1.05 h | 0.55 GiB |
| D4 | 4,687 | 1.00 h | 1.05 h | 0.57 GiB |
| D5 | 4,687 | 0.98 h | 1.03 h | 0.52 GiB |

六组合计约 5.89 小时计算，加入实测中位数据加载约 6.20 小时。
预算依据 RTX 4090 48 GB 的实际无更新测速，对所有组使用相同更新次数。
显存数字是测试进程的 PyTorch 分配峰值。正式 AdamW 更新、日志、保存和同卡负载变化
会影响总用时。以实际测试 Checkpoint 文件大小估算，六组按
256 步保存一次时，Checkpoint 约占 5.11 GiB，
另有逐更新日志与采样索引。准备完成时数据盘可用约 3286 GiB。

## 训练前核验

- 六组均完成真实样本的有限前向、反向、梯度裁剪和分模块梯度检查。响应项只到达
  Control。D5 在有效动作轴上按预期改变梯度，掩码外梯度为零。
- 随机初始化的测试模型在更新 1 后恢复至更新 4。参数、AdamW 状态和因果历史与
  连续运行逐位一致，未提交的日志尾部独立保留。
- 使用冻结原生库、执行器及 `libmz2603_measured_arm_angles.so`。Student 访问状态上的 q/v
  原生扰动测试保留了 32/64 个有效向量，
  这组探针单独归档。
- 27 个目标测试通过。改动文件的 Ruff 与对应类型检查通过。全仓 `make check`
  保留基线已有的 lint 问题，匹配环境的全仓类型诊断数量与 BC 起点一致。
- J0 文件 SHA-256 已在准备前后核对，正式运行目录尚未创建。

## 启动与读取

```bash
cd /home/admins/mjlab_mz2603/artifacts/worktrees/mjlab_unified_joint_dagger_20261210
bash scripts/mz2603_joint_dagger.sh dry-run --group D1
bash scripts/mz2603_joint_dagger.sh run --group D1
bash scripts/mz2603_joint_dagger.sh run-all
bash scripts/mz2603_joint_dagger.sh resume --group D1
bash scripts/mz2603_joint_dagger.sh status
```

正式配方为 `/data/mz2603_unified_joint_dagger_20261210/recipe.json`。日志、采样索引和权重保存在
`/data/mz2603_unified_joint_dagger_20261210/runs` 的分组目录。固定 Validation 和新增 Validation 分别留有
经过哈希核对的真实输入路径。训练后的完整 E3、结果归档和远程交付依照用户通知启动。

[训练与冻结方法](../../docs/mz2603_unified_joint_dagger.md) · [本地准备证据清单](PREPARATION_EVIDENCE.json)
