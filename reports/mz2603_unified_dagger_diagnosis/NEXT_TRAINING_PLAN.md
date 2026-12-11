# 下一轮最小配对实验

本轮保持所有原权重和控制路线冻结。先用已提交的逐拍分叉复核干预效果，并继续以纯
Student E3 作为选型。联合 BC 的跟踪收益可以独立研究。筛选结果、稳定性门槛和
候选状态由 [B1 选型记录](B1_SELECTION.json) 给出。

## 优先处理的两条链路

先在隔离仿真中验证小幅且持续的名义越限与持续 IK 拒绝。可从连续 10 拍超过 1 mrad、
后段没有向内收敛的名义状态开始，配合 8 次有新目标的连续拒绝或 250 ms 仍收到有效
目标的保持。断流和正常静止应独立记录。交还前同时要求名义位置回到合法范围、实际
Teacher 在跟踪、Student IK 能通过原准入。交还后继续量化复发。先用原 Student、
只终止、Teacher 接管和交还的同状态对照验证触发器，再考虑正式运行时升级。

训练侧优先让 Teacher 中间标签与被监督的运动学分支兼容。保持 q/v/a 与执行回执对齐，
同时记录 Teacher 和 Student 的 IK 历史及时间语义。中间标签不兼容时，应验证重新
标注、拒绝监督和保留匹配动作三种处理各自的影响。发生裁剪时以分来源、分模块
梯度和实际有效标签数解释结果。执行器停在限位外时需要实际状态恢复，
增加同类 DAgger 重复访问无法单独纠正这类保持状态。

## 由用户决定是否执行

先做一对 256 次更新的诊断实验，使用同一个 J0、相同冻结训练窗口、掩码及 75/25
损失权重，AdamW 和梯度裁剪与 D1 一致。A 用原训练器重建 IK 历史，B 用采集保存
的完整观测直接前向。两边保留原始 Teacher 标签。这个配对度量输入历史与递推图
共同变化的效果，结果需要用同一批独立 E3 与同状态梯度复核。

使用 [复现说明](REPRODUCE.md) 中的环境和 `diagnose` 函数。以下两条准备命令
打印新的预期运行路径、冻结权重与采样 SHA-256，并返回。已核对准备输出。

```bash
pair=/data/mz2603_manual_history_pair
diagnose scripts/mz2603_dagger_diagnosis_manual_pair.py \
  --prior "$prior" --out "$pair/A-causal" --history causal
diagnose scripts/mz2603_dagger_diagnosis_manual_pair.py \
  --prior "$prior" --out "$pair/B-recorded" --history recorded
```

以下命令仅供用户决定启动时使用。

```bash
diagnose scripts/mz2603_dagger_diagnosis_manual_pair.py \
  --prior "$prior" --out "$pair/A-causal" --history causal --start-training
diagnose scripts/mz2603_dagger_diagnosis_manual_pair.py \
  --prior "$prior" --out "$pair/B-recorded" --history recorded --start-training
```

两边均在第 256 次更新保存权重并退出。优先评价 8 条冻结诊断 Validation。
主要终点为原始目标时间戳位置 MAE 与配对轨迹差。并行记录准入、名义越限、
持续保持和动作梯度。若固定观测的收益清楚，再用同量监督比较历史兼容过滤与随机
等量过滤，并固定第一轮的观测方式。训练回合频率、模块权重和运行时恢复应分别冻结，
每次只改变一个对照条件。新增或旧 Test 都留作独立测评。
