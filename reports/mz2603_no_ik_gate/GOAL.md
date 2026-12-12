# Goal：MZ2603 取消中间IK硬准入与端到端联合训练验证

## 1. 核心研究目标

重新审视当前Unified Policy的核心设计。

我们的目标是训练一个端到端运动控制器：

\[
T_{\mathrm{target}}
\xrightarrow{\mathrm{Policy}}
a
\xrightarrow{\mathrm{Executor+MIT}}
q_{\mathrm{state}}
\]

最终目标是：

\[
FK(q_{\mathrm{state}})\approx T_{\mathrm{target}}
\]

Kinematic、Reference、Control是Policy内部具有明确物理意义的三个学习模块。

其中IK、臂型角及Reference q/v均属于中间表示，同时提供辅助监督，帮助整个Policy学习正确的运动控制规律。

**Kinematic输出不是直接发送给机器人的关节控制指令，因此不应要求中间IK预测必须通过传统解析IK的硬准入检查，才能允许整个Policy正常运行。**

当前硬准入机制可能存在以下问题：

1. 将连续的小幅IK预测误差放大为全身制动和长期保持。
2. 阻断错误IK候选接收下游Action Loss的直接梯度。
3. 阻止Kinematic历史正常递推，使网络难以从错误状态中恢复。
4. 使训练过程中稍微退化的中间预测直接导致整个物理闭环失败。
5. 使我们无法充分判断联合训练后的模型是否真正提高了正常控制能力。

本轮核心任务：

**取消仿真训练与研究评价中的中间IK硬准入，恢复完整的端到端前向及反向传播路径，并通过一轮短程联合DAgger训练验证该方案。**

本轮所有工作由你自主完成，包括修改、数据生产、正式训练、独立物理评估、模型选择和远程提交。

无需等待用户启动训练。

---

## 2. 工程起点

Repository：

`AUSIM-xbw/mjlab`

最新实验分支：

`experiment/unified-dagger-iterative-20261211`

最终提交：

`ed427576bc0b503375b1275f806a1d4babb3db59`

从该提交建立独立研究分支，例如：

`experiment/unified-end-to-end-no-ik-gate-20261212`

开始前确认最新仓库状态。

必须阅读：

- `reports/mz2603_iterative_dagger/FINAL_REPORT.md`
- `reports/mz2603_iterative_dagger/ROUND_HISTORY.json`
- `reports/mz2603_iterative_dagger/GRADIENT_SUMMARY.json`
- `reports/mz2603_corrected_d6/FINAL_REPORT.md`
- `reports/mz2603_corrected_d6/TRAINING_RECIPE.json`
- `reports/mz2603_unified_dagger_diagnosis/FINAL_DIAGNOSIS.md`

重点检查：

- `unified/model.py`
- `unified/runtime.py`
- `unified/ik_constraints.py`
- `unified/observation.py`
- `unified/student_history.py`
- `unified/joint.py`
- `unified/corrected_training.py`
- `unified/corrected_capture.py`
- 当前DAgger采集、训练及E3评价入口。
- Native Executor及实际执行回执。

优先复用当前已经验证的工程模块。

## 3. 冻结父模型

本轮正式训练从当前最佳模型D6 Step 128开始。

| 项目 | 配置 |
|---|---|
| 父模型 | D6 Step 128 |
| 权重 | `step-000128.pt` |
| SHA-256 | `6b5885e1435ca28bc31c8275b1716c807b26a710dccc5a2ff286f9a6eb9903e7` |
| Observation | 482维 |
| 参数量 | 3,942,628 |
| 网络结构 | Kinematic + Reference + Control |
| 控制频率 | 200 Hz |
| 控制周期 | 5 ms |
| 物理步长 | 1 ms |
| 输出 | 16维绝对加速度 |

Teacher、机器人模型、归一化、MIT参数、关节物理约束及Native Executor保持冻结。

不覆盖现有任何权重及历史实验。

---

# Phase A：取消中间IK硬准入

## 4. 新建端到端研究执行模式

将当前R2执行机制保留为历史基准。

新建独立研究模式：

`R3-NoIKGate`

R3与R2的主要区别仅为：

**不再根据Kinematic中间输出的关节位置合法性、构型连续性、臂型角合法性及中间构型碰撞检查，决定是否阻断整个Policy。**

这些中间预测异常仍然必须计算并记录，但在R3中不作为控制执行拒绝条件。

禁止直接覆盖原有R2安全运行模式。

R3仅用于本轮仿真研究，不作为未经验证的真机部署配置。

## 5. 完整恢复端到端前向路径

当前Kinematic输出：

\[
q_k^{IK},\phi_k=f_K(x_k)
\]

在R3模式中，只要输入目标及反馈有效、网络输出有限，就应直接将原始预测传入Reference和Control：

\[
R_k=f_R(x_k,q_k^{IK},\phi_k)
\]

\[
a_k=f_C(x_k,q_k^{IK},\phi_k,R_k)
\]

具体要求：

| 中间预测情况 | R3处理 |
|---|---|
| IK完全合法 | 正常传递 |
| IK轻微越限 | 原始值继续传递 |
| IK明显越限 | 原始值继续传递 |
| IK构型不连续 | 原始值继续传递 |
| 中间IK构型存在碰撞 | 记录异常，继续传递 |
| 臂型角预测偏差 | 保留原始预测，继续传递 |
| 非有限输出 | 异常保护，记录失败 |

不再因为上述有限的中间预测异常，将当前IK替换为上一帧合法IK。

不进行0.5 mrad位置投影，也不通过扩大投影阈值来近似取消准入。

**必须让Reference和Control真正使用未经位置投影的原始Kinematic输出。**

## 6. 修改Kinematic历史递推

当前历史只在IK准入成功时更新。

R3中，对于每个具有有效目标及反馈的控制事件，应使用当前有限的原始IK预测正常推进历史：

\[
h_k=\operatorname{Update}(h_{k-1},q_k^{IK},\phi_k)
\]

即使当前预测越限，也应允许该预测成为下一帧的历史输入。

同步修改：

- IK关节角历史。
- 臂型角历史。
- 腰部IK速度。
- IK时间间隔。
- 历史有效位。
- 初始化状态。
- 与Reference相关的历史语义。

不得出现Reference使用原始IK，但下一帧历史仍然保存上一帧合法IK的情况。

检查所有历史更新函数是否存在隐藏的位置约束、连续性检查、clamp或基于旧准入结果的状态阻断。

正常的目标缺失、断流、反馈超时、初始化及非有限数值处理继续保留。

原有因IK拒绝导致的accepted timeout不应在R3中继续错误触发。

## 7. 保留最终物理执行约束

本轮取消的是Policy内部中间量的硬准入，而不是最终物理执行器约束。

仍然保留R2已经验证的：

- 加速度限幅。
- 速度限幅。
- 名义积分位置可行性。
- 离散制动约束。
- 名义状态异常恢复。
- Native Executor真实执行回执。
- Pinocchio前馈使用实际执行加速度。
- 物理仿真碰撞与异常监测。

必须明确区分：

\[
q_{\mathrm{IK}} \ne q_{\mathrm{cmd}}
\]

允许内部IK预测越限，不代表允许实际body_cmd突破物理关节约束。

当前已经解决的名义积分发散问题不能重新引入。

---

# Phase B：恢复完整训练梯度

## 8. 修改训练计算图

R3模式必须贯穿整个训练计算图，而不是只修改物理评价入口。

BC连续递推及DAgger固定Observation前向均使用R3语义。

取消基于IK位置、连续性等硬准入结果的：

- `torch.where`历史替换。
- Reference输入阻断。
- Control输入阻断。
- Action梯度路径阻断。
- Kinematic历史更新阻断。

对于有效目标事件：

\[
a=f_C(f_R(f_K(x)),x)
\]

即使Kinematic当前输出越限，Action Loss也应具有通向当前Kinematic原始预测的直接梯度路径。

不要使用Straight-Through Estimator伪造梯度。

本轮直接移除造成梯度阻断的中间准入逻辑。

## 9. 梯度验证

使用相同的Observation、模型权重和有效Teacher Action标签，比较R2与R3。

重点选择：

- 正常IK预测。
- 轻微越限预测。
- 明显越限预测。
- 连续性失败预测。
- 上一轮实际被拒绝的访问状态。

分别计算：

\[
\frac{\partial\mathcal L_{\mathrm{Action}}}
{\partial q_{\mathrm{raw}}^{IK}}
\]

\[
\frac{\partial\mathcal L_{\mathrm{Reference}}}
{\partial q_{\mathrm{raw}}^{IK}}
\]

\[
\frac{\partial\mathcal L_{\mathrm{IK}}}
{\partial\theta_K}
\]

以及三个模块实际梯度范数。

验证原来因硬准入而为零的当前候选下游梯度，在R3下确实恢复了有效传播路径。

注意：

- 梯度路径恢复不意味着每个样本的梯度必然非零。
- 预测误差增大不保证参数梯度同比例增大。
- Huber Loss、网络Jacobian和梯度裁剪仍然影响梯度大小。
- 实际MuJoCo物理闭环尚不具备端到端可微梯度，不得宣称已经实现物理FK误差反向传播。

本轮主要验证的是完整神经网络计算图的联合优化能力。

---

# Phase C：已有权重的零训练验证

## 10. 使用已有Checkpoint对照

在正式训练之前，优先使用现有权重执行R2与R3的独立物理闭环对照。

| 模型 | R2原机制 | R3无IK准入 |
|---|---|---|
| J0 | 已有或复核 | 测试 |
| D6 Step 128 | 已有或复核 | 测试 |
| D6 Step 256 | 已有或复核 | 测试 |
| DAGR-01 Step 128 | 已有或复核 | 测试 |
| DAGR-02 Step 128 | 已有或复核 | 测试 |
| DAGR-03 Step 128 | 已有或复核 | 测试 |

必要时补充DAGR-01 Step 64等具有明显长期拒绝的历史Checkpoint。

这些均为零参数更新实验，不属于新增训练组。

## 11. 重点验证历史失败轨迹

优先使用原8条冻结诊断Validation，同时保留0726哨兵。

重点观察：

- 0162。
- 0595。
- 0726。
- 0788。
- 1028。
- 0467。

这些轨迹曾因IK边界预测、构型异常或持续拒绝产生明显闭环退化。

必须回答：

1. 取消硬准入后，原先的长期停止跟踪是否消失？
2. 原先退化的模型是否实际上具有更好的连续控制能力？
3. 非法IK进入历史后是否逐渐恢复，还是持续发散？
4. Reference是否能够适应存在偏差的IK中间表示？
5. Control输出是否仍具有正常物理意义？
6. 实际body_state FK跟踪是否改善？
7. R2最终积分约束是否仍然有效？

如果R3出现退化，需要区分：

- 现有模型不适应新的内部输入分布。
- 原始IK历史确实持续发散。
- Reference或Control无法处理非法IK。
- 工程实现仍有隐藏准入或状态不一致。

不能仅凭旧权重不适应R3，就认定R3训练方案无效。

除非出现非有限数值、物理执行不可控等严重工程问题，否则继续完成后续唯一一轮短程训练。

## 12. 建立影子准入统计

R3虽然不执行原有IK准入，但必须保留一套仅用于诊断的Shadow Gate。

每拍记录：

- 原始IK。
- 原始IK位置越限。
- 连续性异常。
- 臂型角异常。
- 中间构型碰撞。
- 按原R2规则本应通过、投影或拒绝的结果。
- 实际R3控制输出。
- 实际执行回执。

Shadow Gate不得影响：

- Kinematic历史更新。
- Reference输入。
- Control输入。
- 实际加速度选择。
- Teacher接管触发。
- 训练梯度。

这样可以直接观察：

**随着训练进行，原始非法IK预测是否逐渐减少，而不是通过硬拒绝隐藏这些预测。**

---

# Phase D：重新采集R3访问状态

## 13. 使用D6 Step 128在R3下采集

正式训练继续冻结D6 Step 128作为父模型，避免将父模型变化引入本轮研究变量。

使用该模型在R3执行机制下重新采集真实Student访问状态。

建议有效新数据规模为10～20分钟。

优先复用之前DAGR-02的Train录制来源进行匹配采集，再根据实际情况补充其他合法Train轨迹。

不得使用Validation或Test生产监督。

原有旧DAgger数据可以保留，但本轮主要监督应来自R3下的真实访问状态。

## 14. Teacher监督

继续使用原生Teacher在Student实际访问状态上求解。

严格保持：

\[
q_{\mathrm{state}},v_{\mathrm{state}},
q_{\mathrm{cmd}},v_{\mathrm{cmd}},a_{\mathrm{prev}}
\]

及控制时钟和执行回执一致。

仍然需要检查Teacher中间标签的历史兼容性。

**取消Student硬准入，不等于Teacher标签自动变得兼容。**

允许有限的非法Student IK进入网络，但不能因此无条件恢复此前被屏蔽的不兼容Reference标签。

本轮继续沿用D6的监督原则：

| 监督项 | 处理 |
|---|---|
| Action | 同状态、可执行、经过纠偏检查 |
| IK | 使用可靠且具有构型兼容性的Teacher标签 |
| Elbow | 保留有效构型监督 |
| FK | 保留已有有效运动学监督 |
| Reference | BC保留，DAgger继续屏蔽不兼容标签 |
| Validity | BC保留，DAgger继续屏蔽不兼容标签 |
| IK Limit | 对有效目标的原始候选继续监督 |

特别检查原有Teacher IK兼容性判定是否将Student有限的非法历史直接视为不可监督。

对于此类状态，应尽可能获得真正具有纠偏价值的合法Teacher标签，但不得简单取消全部兼容性检查。

记录原始非法IK状态中，各类有效监督的覆盖比例。

## 15. 不再因中间IK非法提前停止采集

本轮R3采集必须允许Student在预测存在偏差时继续控制机器人。

不允许：

- 因原始IK越限直接终止录制。
- 因Shadow Gate拒绝直接触发Teacher接管。
- 因中间IK碰撞预测直接切换至Teacher。
- 因为历史中出现有限非法值就丢弃整条录制。

只有真实物理执行发生明确异常、非有限数值或其他不可恢复故障时，才使用终止或必要的恢复机制。

如果某条录制最终失败，应保留失败之前具有有效Teacher监督的Student访问状态。

不要无条件丢弃整条录制的有效前缀。

Teacher实际执行数据仍然独立保存，不混入纯Student访问监督。

---

# Phase E：唯一一轮短程联合训练

## 16. 训练组

本轮唯一正式训练组：

`D7-NoIKGate-Joint`

从冻结D6 Step 128开始。

Kinematic、Reference、Control全部解冻，进行联合训练。

不修改：

- 网络结构。
- 参数量。
- 482维输入。
- 16维加速度输出。
- 归一化统计。
- Teacher控制规律。
- R2最终执行器约束。

本轮不引入残差式IK、额外网络模块或RL。

## 17. Loss保持不变

原则上完全沿用成功的D6配方：

| Loss | 权重 |
|---|---:|
| Action | 1.0 |
| IK Position | 0.3 |
| Elbow | 0.1 |
| Elbow Unit | 0.01 |
| IK FK Position | 0.1 |
| IK FK Rotation | 0.1 |
| Reference q | 0.5 |
| Reference v | 0.3 |
| Reference Validity | 0.05 |
| IK Limit | 0.1601411949 |

IK Limit归一化尺度仍为0.030 rad。

虽然取消中间IK硬准入，但IK Limit Loss继续保留。

我们希望网络通过学习逐步减少非法预测，而不是完全不关心中间表示的物理意义。

本轮暂时不新增：

- IK Temporal Loss。
- Continuity Loss。
- Target FK新监督。
- Reference Consistency。
- Control Response优化项。
- Jacobian稳定性Loss。
- 其他复杂辅助目标。

如果仅通过恢复完整前向和梯度路径就能改善性能，则没有必要立即引入更多变量。

## 18. 训练配置

| 参数 | 设置 |
|---|---:|
| BC比例 | 95% |
| DAgger比例 | 5% |
| Kinematic学习率 | 3e-6 |
| Reference学习率 | 9e-6 |
| Control学习率 | 3e-6 |
| 优化器 | AdamW |
| Weight Decay | 1e-4 |
| 全局梯度裁剪 | 1.0 |
| DAgger分模块梯度上限 | 0.5倍BC梯度 |
| BC BPTT | 64拍 |
| Kinematic梯度截断 | 4拍 |
| DAgger Observation | 固定原始采集状态 |
| 正式训练预算 | 128次更新 |
| Checkpoint保存间隔 | 16或32次更新 |

为了尽可能隔离本轮核心修改，BC部分优先使用DAGR-02相同的冻结窗口。

这里固定BC窗口仅用于本轮短程对照，并不代表长期多轮训练应该反复使用相同的33条BC录制。

DAgger使用R3新采集的真实访问状态。

必须检查三个模块均实际更新，且所有梯度路径符合预期。

## 19. 自主执行

直接启动本轮正式训练，不等待用户确认。

建议评价：

- Step 32。
- Step 64。
- Step 96。
- Step 128。

允许在训练过程中进行快速物理评价。

如果出现明确的数值发散、实际物理异常或者严重控制退化，可以提前停止。

不自动扩展至多组Loss消融，也不开展整晚多轮训练。

本轮只验证取消硬准入这一核心思路。

---

# Phase F：训练后独立闭环评价

## 20. 区分三种收益

必须比较：

| 模型 | 运行机制 | 作用 |
|---|---|---|
| D6 Step 128 | R2 | 原始最佳基线 |
| D6 Step 128 | R3 | 取消准入本身的收益 |
| D7各Checkpoint | R3 | 取消准入后的额外训练收益 |
| D7最佳候选 | R2 | 旧准入兼容性的诊断 |

核心比较为：

\[
\Delta_{\mathrm{runtime}}
=
E(D6,R3)-E(D6,R2)
\]

\[
\Delta_{\mathrm{training}}
=
E(D7,R3)-E(D6,R3)
\]

不能将取消准入带来的改善全部归功于训练。

R2对D7的评价只是辅助诊断，不能要求R3研究模型必须在旧准入机制下获得更好的结果才承认端到端学习有效。

## 21. 评价范围

首先执行原8条冻结诊断Validation及0726哨兵。

对最有价值的D7 Checkpoint执行完整31条固定Validation及新增29条业务Validation。

完整比较：

- D6 R2。
- D6 R3。
- D7最佳R3候选。
- Teacher参考性能。

旧、新Test继续封存。

所有正式E3均为Student独立物理闭环，不允许Teacher接管。

## 22. 主评价指标

最终评价目标保持不变：

\[
\boxed{
E_{\mathrm{primary}}
=
\operatorname{MAE}
\left(
FK(q_{\mathrm{state}}(t)),
T_{\mathrm{target}}(t)
\right)
}
\]

使用原始Target Pose时间戳，不做时延补偿。

左右手分别计算，再等权汇总。

同时报告：

| 指标 | 要求 |
|---|---|
| 同时间戳位置MAE | 主指标 |
| 同时间戳姿态MAE | 左右手分别统计 |
| 端到端时延 | 左右手 |
| 对齐后位置及姿态MAE | 独立报告 |
| 原始IK预测误差 | 单独统计 |
| 原始IK越限比例及幅度 | 必须报告 |
| Shadow Gate拒绝率 | 仅诊断 |
| 最长连续非法IK | 必须报告 |
| IK非法期间实际末端误差 | 必须报告 |
| 名义积分越限 | 必须报告 |
| 实际物理越限 | 必须报告 |
| 自碰撞拍数及最大穿透 | 必须报告 |
| 执行器限幅频率及修正量 | 必须报告 |
| 独立闭环完成率 | 必须报告 |

不能因为R3取消硬准入，就将IK准入率直接记为100%并宣称稳定性提升。

原始IK合法率必须与实际控制跟踪率分别统计。

原始IK预测非法不再作为R3模型的绝对淘汰条件。

但实际物理安全、名义积分稳定性、真实跟踪精度仍然是必须满足的条件。

也不能通过大量执行器饱和来换取表面上的连续控制。

## 23. 分析学习过程中非法IK是否减少

这是本轮非常重要的研究问题。

对于D6 R3及D7各Checkpoint，统计：

\[
P(q_{\mathrm{raw}}^{IK}\notin[q_{\min},q_{\max}])
\]

以及各关节越限幅度、持续时间和纠正过程。

重点分析：

1. 原始IK越限比例是否随着训练下降？
2. 原本长期拒绝的状态，现在是否能够自主恢复？
3. Action Loss是否真正对错误Kinematic产生纠正梯度？
4. IK Limit Loss是否能够逐渐减少非法预测？
5. Reference和Control是否能够适应中间IK偏差？
6. 即使中间IK存在误差，最终实际控制是否仍能保持准确？

最终判断必须以实际末端跟踪为主，而不是要求每个中间变量都完全复现Teacher。

---

# Phase G：结论与远程交付

## 24. 最终需要回答的问题

1. 原来的IK硬准入是否确实限制了端到端Policy的控制能力？
2. 取消准入后，昨晚退化的历史模型能否恢复部分性能？
3. 无硬准入的Kinematic历史递推是否可控？
4. 原先被阻断的Action梯度是否恢复？
5. 短程联合训练是否能够进一步改善闭环精度？
6. 非法IK预测是否呈现逐步减少的趋势？
7. 是否存在中间IK并不完全准确，但实际控制效果更好的情况？
8. R2最终执行约束是否足以维持当前仿真工况中的物理可行性？
9. 是否值得以R3作为后续端到端训练主线？

必须区分已经通过实验验证的结论和仍需后续研究的推测。

特别注意，本轮重新采集了R3访问数据，因此训练收益反映的是新执行语义、梯度路径和对应数据共同作用的结果，不宣称已经完全分离各因素的独立贡献。

## 25. 工程交付

至少提交：

- `FINAL_REPORT.md`
- `RUNTIME_COMPARISON.json`
- `GRADIENT_PATH_AUDIT.json`
- `RAW_IK_STABILITY.json`
- `DAGGER_CAPTURE_AUDIT.json`
- `TRAINING_AUDIT.json`
- `CHECKPOINT_SWEEP.json`
- `FINAL_SELECTION.json`
- `ARTIFACT_MANIFEST.json`
- `REPRODUCE.md`

保存实际：

- 修改后的代码。
- 新旧运行配置。
- 各Checkpoint权重及SHA-256。
- 逐更新训练日志。
- 原始物理波形。
- Shadow Gate诊断。
- 梯度验证证据。
- 完整模型选型结果。

对最佳研究候选导出静态Batch-1 ONNX，并明确R3下网络前向及宿主状态更新契约。

不进行RKNN适配、量化或未经验证的真机部署。

## 26. 自主完成任务

现在直接开始执行。

完整完成：

```text
取消中间IK硬准入
        ↓
恢复原始IK历史递推
        ↓
恢复完整联合梯度
        ↓
已有权重零训练评价
        ↓
重新采集R3访问状态
        ↓
唯一一轮短程联合训练
        ↓
独立物理闭环评价
        ↓
选择最佳研究模型
        ↓
归档并推送远程
```

不需要用户手动启动训练。

如果本轮没有取得改善，也必须完成原因分析并保留D6原始最佳权重。

不自动合并main。

完成后提供实际实验分支、最终Commit、模型选择、完整评价结果以及下一步建议。

**本轮最核心的原则是：IK、臂型角和Reference是帮助端到端Policy学习的中间表示，而不是阻止Policy学习和执行的硬性前置条件。**