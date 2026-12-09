# MZ2603 Unified Policy 200 Hz 本地 Pilot

实验从 `a825d01d08403792045b890fadeece628799fb38` 开始。Teacher 使用 `55af492238ad869ba2a7c7b573818cea8287bcab` 的 IK、MPC、执行器和物理资产。网络固定为 482 维输入、3,942,628 个参数和 16 维绝对加速度输出。

## 工程验收

- 完整仓库的 10 项网络契约测试通过。在 RTX 4090 上核对了 6 个输出张量的形状及 CPU/CUDA 数值。随机输入的加速度最大绝对差为 5.01e−6 rad/s²。
- 对 256 组 16 轴命令复测了 5 ms 可微积分，包括 2,163 个发生裁剪的轴更新。可微执行器与 Native Executor 的速度和加速度一致，位置最大差为 2.78e−17 rad。各拍回执时间完全一致，前馈力矩均有限。
- 先用已留存的 Teacher 验收波形验证 C1 参数化。2,165,696 个声明参考节点均可按原始整数时间对齐。完整节点组经 FP32 编码解码后的最大 q/v 偏差为 2.39e−7 rad 和 3.82e−6 rad/s。此测试只用于验证表示与时序，未进入训练或模型选择。
- 同一状态、参考和上一拍加速度下，新 Teacher 的冷启动单轴诊断求解与录制的 Batch QP 结果相比，各条轨迹的绝对误差 P95 均小于 0.00084 rad/s²，峰值为 0.0117 rad/s²。响应训练还需针对每个采样点检查基准动作和正负扰动。
- ONNX 固定 Batch-1 图和 RK3588 RKNN 构建已用随机权重通过主机数值测试。部署速度和最终选中模型仍需独立验证。[导出验收](mz2603_unified_export_validation.md)

## 数据与训练进度

冻结划分沿用已归档的 341 条 Train、31 条 Validation 和 31 条 Test 源录制。Pilot 的 5 条 Train 由新版 Teacher 在仿真独立执行，产生 25,983 个有效动作监督时刻。对应的 Kinematic、Reference 和 Control 监督路径已用真实标签完成 GPU 梯度检查。Pilot 评估采用固定的 3 条 Validation。Test 不参与 Pilot 的优化或选模。

本地记录从 `artifacts/mz2603_unified_200hz/` 开始。可在 `preflight/training_contract.json` 核对上面的数值，在 `pilot/packs/manifest.json` 核对源文件、实际执行回执和监督覆盖率。模型只有在独立物理闭环达到目标后才能作为交付候选。

## Kinematic 自主历史对照

5 条 Train 轨迹提供 26,413 个有 IK 监督的时刻。首轮训练每轮遍历全部有效样本，共 16 轮、832 次更新。3 条完整 Validation 轨迹提供 32,960 个可评估目标事件。历史对照始终使用录制的真实反馈。Teacher-forced 路径读取冻结的 Teacher IK 历史，Student 路径从实测构型初始化，后续只接纳自身预测。

首轮使用 Teacher 历史时，Validation 关节 RMSE 为 0.06036 rad。Student 自主候选的 RMSE 为 0.28724 rad，候选准入率为 9.34%。教师真实标签相对其上一有效 IK 变化的 P95 为 0.01808 rad，32,960 个事件全部满足当前门限。首轮 Student 在 Teacher 历史下已有 7,534 次连续性越界。转入自主历史后，有 17,633 次仅连续性越界、6,399 次仅位置越界、5,848 次两者同时越界。Pitch 是最常触发位置越界的轴。

从同一首轮权重继续训练两组，每组 156 次更新。两组共享样本顺序及 IK、elbow、FK 标签。混合组在每轮训练前重放完整 Train 轨迹，再用自身实际产生的历史替换每批约一半输入。两组使用相同门限、网络、物理反馈和目标，不回写 Teacher 历史到 Student 重放状态。

| 组别 | Teacher-forced IK RMSE (rad) | Student 候选 IK RMSE (rad) | Student 准入 | Student 已接纳或保持的 IK 左手 FK RMSE (mm) | 右手 FK RMSE (mm) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 首轮 | 0.06036 | 0.28724 | 3,080 / 32,960 | 115.64 | 98.46 |
| 继续使用 Teacher 历史 | 0.05965 | 0.29589 | 3,069 / 32,960 | 112.52 | 96.59 |
| 混合 Student 历史 | 0.06534 | 0.10283 | 14,473 / 32,960 | 60.38 | 51.70 |

这组 FK 衡量 IK 输出与 Teacher 的末端差异。按同一物理世界独立执行才能得到端到端跟踪误差。混合训练降低了自主历史带来的误差，仍有 56.1% 的目标事件被拒绝，当前权重用于阶段试验。原始历史波形、准入归因和训练证据分别保存在 `pilot/training/kinematic-history/`、`pilot/training/kinematic-history/admission_audit.json` 和 `pilot/training/kinematic-history-ablation/`。

从混合组末轮权重做同样的 156 次更新，对照组沿用已有损失，试验组增加相邻帧 IK 增量损失。增量监督只使用同一录制中相邻 5 ms 拍都有效的关节标签。归一化尺度为有效速度上限乘 5 ms。首个有效批次的梯度范数为 5.2661 和 9.1335，按相对比例 0.15 定标，得到增量损失权重 0.08649。两组的中心样本、混合比例及优化步数一致。当前端到端跟踪还需 E3 验证。

| 延续组别 | 准入率 | 自主候选 IK RMSE (rad) | 接纳或保持 IK 左手 FK RMSE (mm) | 右手 FK RMSE (mm) |
| --- | ---: | ---: | ---: | ---: |
| 混合训练 | 64.0%（21,086 / 32,960） | 0.09268 | 55.63 | 46.47 |
| 混合训练加相邻帧增量监督 | 88.1%（29,036 / 32,960） | 0.08871 | 48.14 | 48.94 |

增量组提升了准入率和左手 FK，右手 FK 较同预算对照多 2.47 mm。继续使用增量组权重做 Reference 隔离 Pilot，正式选模以物理闭环 E3 为准。证据在 `pilot/training/kinematic-history-continuation/` 和 `pilot/training/kinematic-temporal-continuation/`。

独立复测记录了矩阵计算精度。训练器使用 PyTorch 的 `high`，按此配置重放，29,036 次准入和 0.08871 rad RMSE 可复现。运行诊断默认 `highest`，同一 Checkpoint 得到 29,206 次准入和 0.08908 rad。含原始候选和门限归因的波形存于 `pilot/training/kinematic-temporal-final-history*/`。

首轮保存的 pack 第 0 拍名义速度使用了实测速度。执行器这一拍真实名义速度为零。复查发现只影响每条轨迹的首拍输入，首拍没有有效动作标签。对照试验使用 `pilot/packs_exact_start/`，保留了原始 pack，修正前后标签、掩码和归一化参数逐项一致。[数据验收](mz2603_unified_data_validation.md)

以下命令重跑等预算对照，输出到新目录。其前置产物来自数据验收、运行时编译与首轮预训练。

```bash
base=artifacts/mz2603_unified_200hz
uv run python scripts/mz2603_retrain_unified_kinematic.py \
  --train "$base"/pilot/packs_exact_start/train/*.npz \
  --validation "$base"/pilot/packs_exact_start/validation/*.npz \
  --checkpoint "$base"/pilot/training/kinematic/checkpoint_0000832.pt \
  --arm-angle-library "$base"/arm-angle-build/libmz2603_measured_arm_angles.so \
  --out "$base"/pilot/training/kinematic-history-ablation-repeat
```

重跑第二组对照时，使用 `pilot/training/kinematic-history-ablation/student_mix/checkpoint_0000156.pt` 作为初始权重，给同一命令传入 `--variant student_mix --variant student_mix_temporal`，并指定新的输出目录。

## 后续阶段的工程验证

- Reference 两个隔离输入路径分别验证了一次使用实际标签的更新。两组使用相同的 64 行 Train 时刻和 3,408 个有效参考节点，只有 Reference 权重变化。这组结果用于确认样本和梯度接入。
- Control Response 在 CPU 和 RTX 4090 上分别比较了同预算的 4 次更新。两组均从优化中排除同一条 Train 轨迹，使用其真实 MPC 导数做留出评分。[响应验证](mz2603_unified_response_validation.md)
- Joint 反向传播用两条 Train 的前三个连续 64 拍区块核对了监督掩码与三模块梯度。已确认同一段连续运行与分块延续产生一致的历史和积分回执，未据此或 E1 选择最终模型。
- E2 在同一录制的物理反馈上独立推进 Student 名义积分，可与后续 E3 区分积分和物理跟踪误差。两条真实录制前缀通过时钟、状态和原生回执核对。E3 工具已用随机权重完成仿真烟测。[运行与诊断](mz2603_unified_runtime.md)

## Reference 和 Control 隔离 Pilot

Reference 每组训练 12 轮、660 次更新。两组将同一 Kinematic Checkpoint 冻结，使用相同监督标签和样本索引。以下均以 Validation 的 Student 历史为输入。

| Reference 训练输入 | 参考位置 RMSE (rad) | 参考速度 RMSE (rad/s) | C1 残差差值 RMSE (rad/s) |
| --- | ---: | ---: | ---: |
| Teacher 历史 | 0.10185 | 0.72904 | 0.09873 |
| Student 历史 | 0.09249 | 0.78683 | 0.10441 |

两组 Control 冻结同一 Reference 和 Kinematic，使用 Teacher 参考与实际名义回执。每组执行同样的 492 次更新，优化器访问 20,600 个不同动作时刻、合计 247,200 次。保留一条 Train 轨迹的 512 个扰动向量做响应评估，该轨迹的动作和扰动都排除在优化之外。响应组优化了 2,042 个不同扰动向量。

| Control 训练监督 | Validation 动作 RMSE (rad/s²) | 留出 q 对角纠偏导数 RMSE (s⁻²) | 留出 v 对角纠偏导数 RMSE (s⁻¹) |
| --- | ---: | ---: | ---: |
| 动作 | 1.164 | 14.727 | 8.861 |
| 动作和真实 MPC 响应 | 1.446 | 1.563 | 0.452 |

训练日志、Checkpoint、展开配置及实际索引在 `pilot/training/reference-paired/` 和 `pilot/training/control-paired-{baseline,response}/`。两种 Control 方案与两种 Reference 历史继续保留为独立物理闭环候选。

在 Validation 0365 前 1,600 拍的物理诊断中，两组 Control 读取同拍 Teacher 提供的 IK 和参考。实际执行的上一拍回执逐位进入 Teacher 的名义积分和 Δa 基准。动作组的左右手对齐位置误差为 14.10 / 6.06 mm，响应组为 21.47 / 8.73 mm。两组都完成 1,600 拍且未发生严重积分脱离。响应导数的提升未在这段受控诊断中转化为跟踪提升。[Control 物理诊断](mz2603_unified_control_oracle.md)

## 联合反传的初步诊断

首个完整 64 拍联合反传在第一次优化更新前触发了 FP32 梯度范数溢出。固定权重、数据和前向状态后，在同一批实际录制的 3 个位置扫描反传长度。64 拍 Kinematic 的逐元素梯度有限，FP64 范数为 7.29e19 至 7.34e24。Reference 和 Control 范数约为 3 至 5。Kinematic 自递推会把腰部历史速度的相邻位置差除以 5 ms，短时的候选偏差可沿递推通路放大。

4 拍 Kinematic 截断的范数为 4.28 至 30.10。联合训练保持 64 拍优化区块，数值历史在每个 4 拍反传边界继续传递，经过边界时只截断 Kinematic 梯度。命令积分的计算图保留完整区块，支持 4、10、20、40 拍积分监督。验证了截断前后的前向预测和回执一致。原始扫描在 `pilot/training/joint_bc_bptt_conditioning.json`。[多步损失验收](mz2603_unified_rollout_validation.md)

两组使用默认学习率的 Joint BC 各完成了 128 次更新。动作组与响应组在 Validation 的自主 IK 准入分别为 4,255 / 32,960 和 4,299 / 32,960，记录名义回执条件下的候选关节 RMSE 分别为 0.2475 和 0.2744 rad。4 拍截断解决了数值溢出，默认学习率仍显著破坏了预训练 Kinematic 的递推能力。继续用相同初值和预算单独调整 Kinematic 学习率，并保留两个预训练组作为独立物理诊断的对照。

在相同动作组初值和 128 次更新下，Kinematic 学习率取 `3e-5` 时，准入提高至 15,491 / 32,960，候选关节 RMSE 降至 0.1104 rad；取 `3e-6` 时，准入为 29,760 / 32,960（90.3%），候选关节 RMSE 为 0.0902 rad。Reference 和 Control 都使用 `3e-4`。使用 `3e-6` 的权重进入多步优化 Pilot，端到端结果由独立 E3 比较。

## 预训练模型的独立名义积分

E2 固定三条 Validation 的实测反馈，并由 Student 自己预测 IK、参考和加速度。Student 的名义状态逐拍用实际执行器推进。两个预训练模型都走完 33,943 拍。

| Control 监督 | 名义位置越限 >1 mrad 的拍数 | 最大名义越限 (rad) | 各轨迹命令位置相对录制反馈 RMSE (rad) |
| --- | ---: | ---: | --- |
| 动作 | 30,093 | 2.6163 | 1.051 / 0.901 / 0.901 |
| 动作和真实 MPC 响应 | 3,239 | 0.3444 | 0.195 / 0.230 / 0.275 |

动作组在 0365 的首次越限发生在第 445 ms，左臂第 5 轴名义位置为 −2.889 rad，录制实测为 −0.987 rad。此前 200 ms 的同轴首参考节点平均偏差为 −0.142 rad，原始加速度平均偏差为 −8.69 rad/s²。响应组在这条录制的全部 9,256 拍均未名义越限。预训练组的 E2 波形和分析分别位于 `pilot/training/e2-pretrained-*-teacher_reference/` 和 `pilot/training/e2-pretrained_onset_attribution.json`。

## 预训练响应组的独立物理闭环

E3 独立推进 Student 仿真世界，使用当前实测状态、Student 自身历史和实际执行回执。Teacher 在单独的仿真运行中生成基线。响应预训练模型完成三条 Validation 的 33,943 拍，物理越限与严重积分脱离均为 0，名义越限超过 1 mrad 的拍数为 250。

| Validation | Student 左 / 右对齐均值 (mm) | Teacher 左 / 右对齐均值 (mm) | Student 左 / 右拟合时延 (ms) |
| --- | ---: | ---: | ---: |
| 0365 | 106.78 / 133.54 | 6.22 / 5.26 | 114 / 108 |
| 0467 | 181.44 / 150.87 | 6.32 / 6.33 | 150 / 150 |
| 1029 | 216.46 / 186.65 | 11.00 / 8.41 | 150 / 150 |

150 ms 是搜索上界，四个手侧在边界获得最低误差，其准确时延无法从这一范围内确定。三条完整原始波形和分手误差保存在 `pilot/training/e3-pretrained-response-teacher_reference/`。这组完成率和关节健康指标可用于诊断，末端跟踪精度距离 Teacher 基线较大。

动作组的配对 E3 同样完成 33,943 拍。下表的误差以相同评分窗口中的有效源目标数加权，保留时延拟合在上界的手侧。独立 Teacher 的位置为 8.00 / 6.80 mm，姿态为 0.95 / 0.81°。

| E3 预训练组 | 左 / 右对齐位置均值 (mm) | 左 / 右对齐姿态均值 (°) | 名义越限拍数 >1 mrad | 严重脱离轴拍数 | 自碰撞拍数 >1 mm |
| --- | ---: | ---: | ---: | ---: | ---: |
| 动作 | 140.59 / 136.91 | 20.05 / 16.30 | 1,190 | 2 | 117 |
| 动作和真实 MPC 响应 | 173.89 / 159.19 | 26.33 / 19.87 | 250 | 0 | 33 |

响应组的名义越限、脱离和自碰撞均减少，末端误差增加。配对报告和资产校验结果位于 `pilot/training/e3-e2-pretrained-response-comparison.{json,md}`。

## 多步积分 Pilot

从 Kinematic 学习率为 `3e-6` 的 Joint BC 权重开始，对 5 条 Train 做了 128 次真实优化更新。连续区块从开始位置接受 4、10、20 和 40 拍的积分监督，其有效窗口数分别为 391、362、336 和 279。命令 FK 使用 25,983 个真实 Teacher 回执，按源时钟对齐使用 44,748 个有效手侧目标。梯度定标得到积分、命令 FK、对齐 FK 的系数 0.04366、0.09908、0.04095。

同名义回执 E1 中，Kinematic 准入为 30,060 / 32,960（91.2%），关节 RMSE 为 0.0886 rad；动作 RMSE 为 9.624 rad/s²，Joint BC 的对应值为 8.147 rad/s²。保留两个权重的独立 E2 与 E3 对照，最终选模使用独立物理闭环。训练日志、展开配置、权重和实际窗口索引位于 `pilot/training/joint-rollout-pilot-baseline_lr001/`。

完整 E2 显示积分明显退化。Joint BC 对三条录制的命令位置误差为 2.90 / 2.85 / 2.83 rad RMSE，多步积分组为 120.79 / 132.63 / 149.80 rad。两组最大名义位置越限分别为 10.93 和 409.00 rad。E2 使用录制的实测反馈，这些值来自离线名义命令。原始回执保存在 `pilot/training/e2-joint-*/`，作为检查 Control 反馈方向和长期积分稳定性的证据。

Joint BC 的独立 E3 走完三条轨迹，跟踪模式占 4,224 / 33,943 拍，保持模式占 28,006 拍。独立真实反馈下仅 3,940 / 32,960 个目标事件通过 Student IK 检查，低于使用录制反馈时的 29,760 / 32,960。物理越限、名义越限和严重脱离均为 0；左右手按拟合时延对齐的位置误差在 230–417 mm。由此优先检查 Student 自己产生的实测构型与历史进入模型后，如何触发 IK 拒绝和保持模式。原始 E3 波形位于 `pilot/training/e3-joint-bc-baseline_lr001/`。

用 E3 原始预测、实际反馈和接纳历史逐拍复算，三组已有准入记录全部可复现。Joint BC 有 23,246 个事件只触发位置越界，5,316 个只触发连续性，458 个同时触发。右臂第 6 轴是最多位置超限的轴。0467 在 5.685 s 开始持续保持 31.36 s。归因在 `pilot/training/e3_ik_gate_attribution.json`。

多步模型同样完成三条 E3，跟踪模式为 9,940 / 33,943 拍，名义越限 29,993 拍。物理越限和严重脱离均为 0。左右手对齐位置均值在 225–375 mm。原始结果位于 `pilot/training/e3-joint-rollout-baseline_lr001/`。

用 256 个相同 Teacher 状态、参考和 IK 计算同轴反馈响应。审计只比较一个条件变化下的动作导数，固定其余输入。1197 对 Control 预训练属于留出 Train，对后续 Joint 或 Rollout 属于可见 Train；因此该审计用于定位响应变化。

| 同状态模型 | ∂a/∂q (s⁻²) | ∂a/∂v (s⁻¹) | ∂a/∂上一拍实际 a |
| --- | ---: | ---: | ---: |
| Teacher | −24.53 | −7.14 | 0.820 |
| 预训练动作组 | −33.90 | 1.16 | 0.437 |
| 预训练响应组 | −24.01 | −6.86 | 0.524 |
| Joint BC | −16.14 | 4.60 | 0.340 |
| 多步积分 | −0.66 | −0.09 | 0.017 |

Joint BC 的速度反馈在 256 个同轴样本中的 240 个与 Teacher 方向相反。多步组的三项增益都衰减，同状态加速度 RMS 从 Teacher 的 12.30 rad/s² 降至 2.33 rad/s²。复核 200 拍实际 Student 启动波形时，Teacher 与多步组的上一拍实际加速度增益分别为 0.820 和 0.018。审计记录在 `pilot/training/control_conditioning_held1197.json` 和 `pilot/training/control_conditioning_student_visited_smoke329.json`。

把同拍 Teacher IK 和参考直接提供给联合模型的 Control，0365 前 800 拍的实际同状态加速度 RMSE 仍为 67.29 rad/s²（Joint BC）和 44.04 rad/s²（多步）。两组均完成 792 拍 Control 跟踪，并把实际执行回执逐拍回传 Teacher。该诊断单独记录于 `pilot/training/oracle-joint-*/`，用于确定上游 IK 和参考改善后的 Control 反馈仍需修复。

## 数据覆盖对照

新增的 15 条独立 Train 轨迹全部完成物理重放并通过质检，提供 163,615 拍中的 162,299 个有效动作标签。完整 Validation 的 31 条 Teacher 已独立跑完，左、右手中位时延 47 和 48 ms，对齐后加权平均位置误差 7.66 和 6.72 mm。[数据覆盖与复现](mz2603_unified_data_validation.md)

5 条原始 Train 与 20 条扩展 Train 各做同样的 150 次 Kinematic 更新。两组使用同一初始权重、同一个来自原始 5 条 Train 的归一化参数、相同的采样预算与增量监督梯度比例。扩展组的准入从 89.1% 提高至 94.8%，候选关节 RMSE 从 0.07792 降到 0.06291 rad，左右手的接受或保持 IK 的 FK RMSE 从 43.97 / 40.08 mm 降到 33.86 / 29.57 mm。有效采样索引和逐更日志保存在 `pilot/training/kinematic-width-{narrow,wide}/`。

按相同 660 次预算扩大 Reference 训练范围后，Student 历史训练组在 Student 历史 Validation 上的参考 q/v RMSE 为 0.0401 rad / 0.5424 rad/s。扩大 Control 训练范围后，动作组和响应组使用 492 次更新，动作 RMSE 分别为 0.930 和 1.296 rad/s²。此轮用扩展 Train 的 1150 做响应留出，固定原始 5 条 Train 算出的归一化。两种模型各自的指标、优化器曝光和索引在 `pilot/training/reference-paired-wide/` 与 `pilot/training/control-wide-{baseline,response}/`。

20 条 Train 的两个预训练模型均完成三条独立 E3。动作组跟踪模式 31,624 拍，按拟合时延对齐的位置误差为 54–104 mm，时延 77–109 ms，严重脱离为 0。响应组跟踪模式 31,663 拍，对齐位置误差为 57–90 mm，时延 68–94 ms，记录了 10 个严重脱离轴拍。原始结果在 `pilot/training/e3-pretrained-wide-{baseline,response}/`。复用同一 Teacher 和同一评分窗口后，可以将数据扩大前后的结果逐条比较。

共同样本加权后，动作组左右手位置为 69.05 / 86.04 mm，姿态为 10.98 / 9.99°，拟合时延中位数为 89 / 91 ms。响应组位置为 72.61 / 79.34 mm，姿态为 11.81 / 9.25°，时延中位数为 79 / 82 ms。六个手侧轨迹的时延拟合均有内部最小值。可在 `pilot/training/e3-pretrained-wide-comparison.{json,md}` 核对每手、每条录制以及固定 50 ms 的指标。

已启动冻结的 341 条 Train 的 Teacher 重放，输出到 `formal_train_v1/`。采集固定 5 ms 物理决策步长，每批并行 16 个环境，录完后按已核对的原生回执打包。源输入采用 `formal_inputs/train/` 下的冻结选择。当前达到的 Pilot 指标支持继续数据生产，最终 Student 仍需独立验收。

## 保留 Control 响应的联合验证

联合入口可在相同优化窗口上读入真实 MPC 响应。两组用相同采样序列和留出轨迹，比例为 0 的组记录同批响应损失，正比例组增加 Control 响应梯度。监督输入的 IK、参考和实测状态保持冻结，梯度只进入 Control。RTX 4090 用实际录制验证了 BC 和 40 拍 Rollout 的双组向前及反向传播，优化器更新为 0。核对了参数逐位一致、名义窗口和扰动索引哈希一致，证据在 `pilot/training/joint-response-retention-gradient-audit/`。

从相同预训练 Response 权重出发，在相同的 128 个训练窗口比较两档 Control 学习率。默认学习率使名义速度增益从 −6.86 变成 +0.37 s⁻¹，256 个同轴样本中有 127 个与 Teacher 方向相反。Control 学习率取 0.01 倍时，速度增益为 −6.70 s⁻¹，符号相反样本数为 0。同状态加速度 RMSE 分别为 8.26 和 2.34 rad/s²。证据在 `pilot/training/control_conditioning_rate_only_held1197.json`，这组模型仍由独立 E2、E3 诊断。

两档 Control 学习率的完整 E2 对照中，名义越限拍数从 33,358 降至 6,326，最大越限从 7.67 降至 0.67 rad。命令位置相对录制反馈的关节 RMSE 从 1.92–2.31 降至 0.40–0.52 rad。另一个等预算对照保留了真实 Control Response 监督，同轴 q/v 导数 RMSE 从 12.75 / 7.23 降到 2.88 / 2.48。对应回执和逐更证据位于 `pilot/training/e2-joint-bc-response-control-lr-*/` 与 `pilot/training/joint-response-retain-*/`。

从带响应监督的 Joint BC 权重启动下一次多步 Pilot，保留响应损失并降低 Control 学习率。128 次更新后的三条完整 E2 合计 464 拍名义越限，最大名义越限 0.1513 rad；与录制反馈的关节位置 RMSE 为 0.273–0.398 rad。初次多步组的最大越限为 409.00 rad。由于这次同时使用了不同初始权重、响应损失和 Control 学习率，报表记录整个配置的行为。原始模式和回执在 `pilot/training/e2-joint-rollout-response-retained-low_lr/`，同一权重的独立 E3 已启动。

### 同状态 Reference 输入诊断

用 Validation 0365、0467、1029 各自前 800 个决策做同状态替换。保留实测反馈、历史 IK、上拍实际执行回执、时序和 Control 参数。原始 Student 加速度重放的最大绝对差为 3.82×10⁻⁵ rad/s²。随后在同一拍只替换 Control 的当前 Reference q/v 及其有效位，再检查额外替换当前 IK 和肘角输入的影响。每条轨迹均在双方有效跟踪的共同轴样本上计算相对同状态 Teacher 的原始加速度 RMSE。

| 权重 | Student 原始输入（rad/s²） | 替换 Reference（rad/s²） | 替换 Reference 和 IK 输入（rad/s²） |
| --- | --- | --- | --- |
| 20 条 Train 的宽域响应预训练 | 4.67 / 7.56 / 10.39 | 2.95 / 5.29 / 5.05 | 2.95 / 5.29 / 5.18 |
| 保留响应的低学习率多步组 | 10.96 / 9.40 / 13.23 | 8.71 / 7.31 / 9.14 | 8.70 / 7.33 / 8.99 |

两组的三条录制都在替换 Reference 后降低了加速度误差，进一步替换当前 IK 输入的影响较小。替换所得动作只用于逐拍归因，状态始终由录制的实际回执推进。此结果量化了同状态下 Reference 输入对 Control 误差的贡献，闭环末端改善仍需独立 E3 验证。共同轴样本量及权重哈希见 `pilot/training/e3-frozen-same-visited-control-probe.json`。

在仓库根目录复跑这项诊断。`TEACHER_NATIVE` 指向该批 Teacher 录制所用的 `libmz2603_distillation_native.so`。需要复核低学习率多步组时，将 `RUN` 换成 `e3-joint-rollout-response-retained-low_lr` 对应目录，并使用新的输出位置。脚本校验冻结 Validation 成员、输入波形和权重哈希，仅以 E3 录下的实际回执推进内部状态。

```bash
BASE=artifacts/mz2603_unified_200hz
RUN="$BASE/pilot/training/e3-pretrained-wide-response"
uv run --with rosbags python scripts/mz2603_audit_unified_control_inputs.py \
  --run "$RUN" --checkpoint "$(jq -r .checkpoint "$RUN/metrics.json")" \
  --inputs "$BASE"/pilot/inputs/validation/*.npz \
  --frozen "$BASE/frozen_sources.json" \
  --frozen-sha256 21e9827e2c8ac0ba2a2c0aef0b4c391b776e0c237a460f39fbcb33f66ce1047f \
  --selection "$BASE/pilot/selection.json" \
  --teacher-run "$BASE/pilot/teacher/validation" --teacher-native "$TEACHER_NATIVE" \
  --arm-angles "$BASE/arm-angle-build/libmz2603_measured_arm_angles.so" \
  --ticks 800 --out "$RUN/control-input-audit.json"
```

## 同状态 DAgger 和恢复采集

首轮纯 DAgger 在 Train 36、1129 的 25,785 拍 Student 独立执行中，生成 25,541 拍有效 Teacher 同状态动作，计 408,656 轴加速度监督。实测状态、Student 原始观测、实际动作及 Teacher 标签分开存档，原生积分只提交实际执行回执。两组各做 128 次、每次 256 行的监督更新。混合组用 8,192 行真实反事实样本替换相同位置的复习行，其中 7,024 行来自不同决策时刻。优化器、实际索引、哈希审计和权重位于 `pilot/training/dagger-round1-paired/`。对应独立 E3 使用原来的三条 Validation。[DAgger 监督说明](mz2603_unified_dagger_optimization.md)

Train 329 的独立恢复采集完成 3,811 拍和同数的实际回执提交。Teacher 实际接管了 1,126 拍，完成 26 次接管和 25 次交还，末尾仍处在最后一次恢复。保存了 17,167 个实际执行的恢复加速度轴样本，和纯 DAgger 的反事实标签分别归档。[恢复采集说明](mz2603_unified_recovery_collection.md)

## 闭环误差分层与后续对照

保留响应的多步积分组做完三条 E3，33,943 拍中有 19,269 拍跟踪，三条轨迹的物理越限、名义越限以及严重脱离均为 0。左右手按拟合对齐的位置误差跨轨迹为 167–400 mm。E2 中收住名义积分的方案，在独立 E3 下仍未恢复末端精度。

用 20 条 Train 的响应组原始波形，在固定 50 ms 的共同样本上比较各层。左右手第一个 Reference 节点到执行器位置指令的平均末端距离为 60.83 / 64.65 mm，执行器位置指令到实测的平均末端距离为 5.29 / 4.53 mm。在 Student 实际跟踪的约 94% 样本中，左右手整体误差仍为 68.49 / 74.34 mm。对同一批 Validation 波形的独立 Teacher 参照诊断重放了实测反馈和实际执行回执，三条轨迹上 Student 原始加速度相对同状态 Teacher 的误差为 4.67 / 7.56 / 10.39 rad/s²。该 Validation 诊断仅作归因，训练数据另由冻结 Train 采集。

基于此结果，第二轮使用同一宽域预训练权重，分别在中低速 Train 713 和快速、大范围 Train 512 上采集 Student 访问状态。比较组均冻结 Kinematic 和 Reference、只更新 Control。混合组只接受 Student 实际进入跟踪模式且 Teacher 标签有效的单拍动作。恢复对照采用 Train 329 实际执行的 Teacher 跟踪动作，与独立 DAgger 对照分开归档。

第一轮 DAgger 的两组独立 E3 均完成三条录制。配对混合组的跟踪拍数从 3,264 增到 12,534，右手对齐位置均值从 200.80 降到 142.81 mm，左手从 197.37 升到 220.86 mm。六侧时延拟合落在 150 ms 搜索上界，时延未能可靠辨识。混合组有 606 拍名义越限和 56 拍超过 1 mm 的自碰撞，对照组分别为 0 和 6 拍。两组均无物理越限及严重积分脱离。这组对照支持保留追踪状态覆盖的证据，当前选用宽域预训练权重作为后续诊断起点。[第一轮采集和优化](mz2603_unified_dagger_optimization.md)
