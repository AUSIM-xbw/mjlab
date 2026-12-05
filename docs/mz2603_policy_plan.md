# MZ2603 统一运动控制 Policy：主干方案与实施边界

基准：`87d88421f35dfd3c337a7931562f780e3068e8d7`。
已验收基础设施见 [控制链](mz2603_distillation.md) 和
[规模化验收](../reports/mz2603_pipeline_alignment/SCALE_VALIDATION.md)。
本文件是策略阶段的实施契约，不是训练结果报告。

## 固定契约

- 真实物流分拣自然分布；约21小时原始50 Hz Target Pose只定义参考任务，
  由当前Teacher在mjlab生成200 Hz监督。不预先构造极限任务。
- MZ2603 V1.1、operator_passive、Waist1/2 + 双臂14轴、Roll锁零。
- 80 ms playback，Teacher MPC 60 ms，Student Preview 80 ms（17个5 ms Query）。
  原始事件按到达顺序进入Policy，不在外部插值，不访问未来，不补造参考。
- 单一端到端Policy，200 Hz输出16轴加速度。Native Executor积分、限幅和前馈；
  每个控制拍执行五个1 ms物理步。当前阶段无RL、Critic或Dynamics模型。
- 保留原IK、MPC、机器人资产、仿真及ABI 2，真实板端配置由用户确认。

## B01 Observation / B02 Network

| 项目 | 规格 |
|---|---|
| 双手Pose | 20：左右xyz+Rotation6D+各自有效Mask；base_link |
| 目标事件 | 39：20 + 实际q16 + 源间隔/接收间隔/到达延迟 |
| 200 Hz控制 | 102：qcmd/vcmd/previous_applied_a各16，实际q/v各16，双手FK18，时间4 |
| 时间4 | 本拍计划周期、最新源目标年龄、到达年龄、反馈年龄 |
| 节点Token | 170：Pose20、Latent128、预测IK16、臂型sin/cos4、相对参考时间/到达延迟 |
| 低频模块 | 39→128→256，GRU256；实际初始q→128→256 |
| 低频Head | z128、IK16、elbow4；按目标事件更新并缓存当时的预测 |
| Preview | token 170→256→128；2层self attention、2层cross attention、4 heads、FFN256 |
| Query | 17×128，时间、上一拍Control Hidden、当前积分状态；相对时间bias |
| Reference Head | 前13×16 q/v/validity；65–80 ms仅Latent |
| Fusion | 17×128 + 13×48 = 2800→512→256 |
| 高频模块 | 102+128+256=486→256，GRU256 |
| Action | 102+128+256+256=742→512→256→128→16，Linear物理加速度 |

保留事件的两个源时钟和两个GRU的状态。正常缓存选参考起点前两个源时间
前驱及之后已到达节点，保持到达顺序。严格依据已到达前缀，
不使用原 `TargetPoseBuffer.preview_slice` 中的全Episode有序性属性。
缺手填充有限值并保留Mask。300 ms目标接收间隔触发低频记忆重新初始化。
80 ms是名义预瞄范围，不等待缓存凑满。空缓存也能有限推理。

Teacher中间量仅用于监督。训练和部署下游均使用自身预测。模型参数、归一化
和配置存入同一Checkpoint。实时Hidden及缓存属于各环境运行状态，不是永久数据。
归一化统计仅训练集，Action逐轴max(P95(abs(a)),1)，q/v逐轴尺度；
时间采用20 ms单位，极长时间特征截至±1 s（原始时钟不变）。

## B03 Loss

归一化Huber(delta=1)用于Action、IK q、参考q/v；臂型sin/cos用MSE；
参考有效性用BCEWithLogits。逐轴Mask先于NaN运算。每个真实IK事件只监督一次。
参考标签按整数时间戳匹配前13个Query而不是数组下标；不存在的节点不回归。
初始权重：Action1、IK0.3、Elbow0.1、ref_q0.5、ref_v0.3、validity0.05。

多步积分分支从合法Teacher状态起步，输入自身q/v/applied_a，反馈仍用记录值；
目标为原Teacher的多步q/v，初始误差尺度0.02 rad、0.2 rad/s。
可微积分只用于训练，跟随当前YAML的逐轴a/v约束，正常Tracking等价Native；
不跨Hold/Reset/非5 ms积分。普通BC分支仍用原状态监督原Action。
不得在偏离状态继续用原轨迹Action当正确标签。
初始H=4，依次12/20/40，可选100；rollout权重0.1逐渐增至0.3。
不加任务奖励、额外平滑、力矩或可微物理Loss。

## B04 训练课程及数据

按完整录制Session/任务分Train约17h、Validation约2h、Test约2h；
同源分片不得跨集。使用质量清单的valid及valid_difficult，
不以控制性能差为理由拒绝有效标签。用户继续积累自然物流数据即可；
实际失败分布决定后续补采。

C0约1–2h Sanity，C1逐步6/12/17h多任务BC，C2可微自积分课程，
继承Checkpoint；C3 DAgger约4–8h初始累计模拟预算，先15–30min、
30–60min、1h、1–2h，再根据表现推进。C4只针对真实失败分布采样。
DAgger使用Train的已有目标，产生新访问状态，不消耗新的真实轨迹配额。
初始AdamW 3e-4，warmup+cosine，TBPTT128–256拍，batch16–32，clip1，
这些是实验参数。连续Episode按段更新，detach两个GRU及节点缓存，不在文件
分片Reset。跨段的隐状态是截断梯度近似；新epoch从初态重新生成，
不长期存储旧网络Latent。

DAgger保留BC及历轮数据，初始50/50来源采样，后期30/70。
优先纯Student；必要时短片段20%→10%→0%专家执行，记录实际执行者。
Teacher用Student真实访问状态重新求Action，实际applied_a反馈下一拍。
Teacher候选命令不等于实际命令是正常的，质检不得以此拒绝DAgger。
多步积分Loss仍来自BC分支，不用Student的未来轨迹冒充Teacher。
不必等待BC闭环完美才开始DAgger。

## B05 评价

独立Checkpoint入口：
- E1 Teacher-forced：网络记忆自主更新，外部积分/反馈来自Teacher，
  统计逐轴Action、IK、elbow及参考q/v/有效性、方向及相邻动作变化。
- E2 Self-integrated：Native执行自己的动作，物理反馈仍来自记录，
  统计100/200/500 ms、1/5/10 s及整段的积分轨迹误差。
- E3 Teacher-free mjlab：相同目标、初态、物理模型，分别独立控制，
  比较body_cmd/body_state、末端、时延、饱和、碰撞、完成率。
- E4 Test：只在独立物流Test集合上执行，真实任务成功率需后续真机验证。

在原始源时钟、固定80 ms和诊断拟合时延三个时间轴分别报告末端误差。
评价脚本将post-step反馈时间记为decision+5 ms，因此Teacher基线同时重算，
不将历史报告的拟合值直接当验收线。拟合只评价，不改训练标签。
模型选择优先独立闭环完成率、末端跟踪和时延，再考虑关节一致性、
自积分、Action和辅助预测。非阻塞性能问题记录，不增加硬门槛。

## 当前提交实施范围

| 模块 | 实现 |
|---|---|
| observations.py / policy.py | 单一双频GRU+Preview Attention、显式因果缓存 |
| sequence_dataset.py | 直接读取Trace v2、跨片时序、组划分、训练集统计 |
| losses.py / differentiable_executor.py | 多任务监督及自积分Loss |
| training.py / scripts/mz2603_train.py | BC和积分蒸馏、日志、epoch checkpoint/resume |
| rollout.py | 初版独立Student + Native Executor；原始目标启动/超时/短缺调度 |
| evaluation.py / scripts/mz2603_evaluate.py | E1、E2、E3、E4初版独立评估 |
| configs/mz2603_distillation.yaml | 初始模型、训练、Loss、积分课程设置 |
| tests/test_mz2603_policy.py | CPU合成schema测试及训练回归 |

上述为源码实现。实际环境中尚需执行测试、格式检查、Native数值对比、
真实数据Sanity训练及闭环评价。不能将本文视为已训练的模型。

## 使用（本地验证后）

已有采集/质检入口不变。组映射JSON以采集目录名为key、真实录制session为value；
由本地数据来源确认，不从文件名猜测。示例：
```bash
uv run python scripts/mz2603_train.py split \
  --collection "$collection" --quality "$collection/quality.json" \
  --groups "$recording_groups" --out "$split_manifest"
uv run pytest tests/test_mz2603_policy.py -q
uv run python scripts/mz2603_train.py fit \
  --manifest "$split_manifest" --out "$run" --stage bc --device cuda:0
uv run python scripts/mz2603_evaluate.py --manifest "$split_manifest" \
  --checkpoint "$run/latest.pt" --level E1 --out "$run/evaluation/e1.json"
uv run python scripts/mz2603_evaluate.py --manifest "$split_manifest" \
  --checkpoint "$run/latest.pt" --level E3 --max-episodes 3 \
  --out "$run/evaluation/e3.json"
```
在独立运行目录进行积分课程，使用 `--stage integration --resume <checkpoint>`；
配置中修改H和权重，必要时设置training.restart_optimizer=true。
Checkpoint在epoch结束精确恢复；max-updates提前停止后重启该epoch，
不声称支持中间recurrent lane的精确恢复。max-updates是累计更新上限。
普通训练日志JSONL，独立评估JSON。P95全局指标为确定性子采样估计，
每Episode末端P95精确计算。第一版E2/E3逐Episode执行，后续按实测需要优化。

## Codex本地接续任务

1. 运行新测试、原验收回归，修复实际发现的代码问题，检查PyTorch、Ruff、ty。
   用真实Trace v2验证字段、跨片、事件重复/缺失、长期记忆、归一化及Loss；
   不把合成fixture当机器人实测。
2. 逐轴及随机合法状态比较DifferentiableExecutor与实际Native integrate，
   包括a/v饱和；比较离线及在线同一输入/hidden。
3. 使用已验收约1h数据划分真实session，执行BC-Sanity及积分课程，
   报告真实Loss、训练吞吐、显存、E1/E2和少量E3；评估模型200 Hz推理耗时。
   本提交以连续TBPTT正确性优先，逐拍CPU metadata及GPU调用开销待优化。
4. 验证独立Student调度与Native启动/断流行为。当前raw schedule只根据
   双手有效事件、时钟和自身积分状态决定执行；它是初版，不声称复制
   所有Teacher非Tracking分支。修正真实发现的问题，保证无Teacher运行。
5. **纯Student DAgger采集器尚未实现**。现有
   `ControllerPipeline.step(select_action)` 和 `NativeAccelerationExecutor.execute`
   在非Tracking分支由Teacher控制；`SharedTrajectory::commitExecutedAcceleration`
   还要求非Tracking回执等于Teacher原候选。这不能用于宣称完全独立的DAgger。
   在本地对照Native/C++后实现最小的离线旁路标注和实际状态提交接口，
   处理独立Student与Teacher模式不一致、Hold/Brake/Reuse及Reset，
   保留原ROS执行语义。逐拍测试实际状态同步及Teacher信息隔离后再实现
   mz2603_dagger.py、执行者标记、来源混采及DAgger质检语义。
   旧BC质检仍校验候选/执行一致，不能直接用来筛DAgger。
6. 根据真实BC实验完善评估统计、诊断图、数据课程和后续DAgger；
   初版E3/E4为评价入口，不代表已完成物理闭环验收。
   新报告放reports/mz2603_policy_distillation/，包含实测、配置、
   checkpoint、代码版本及剩余边界，禁止推送原始物流记录和完整训练数据。

不需要在所有小问题处理完成后才训练；修正因果、标签、积分、状态隔离等
真正的正确性问题即可启动。网络容量和Loss权重按学习曲线调整。
