## 训练和证据覆盖

- 共 59 次有实际更新的运行。44 次正式训练合计 10,944 轮、717,225,984 次仿真控制转移。13 次短试跑合计 115 轮。两次运行各完成 39 轮后中断，随后从 H50 重新训练。保留中断前数据。合计 11,137 轮、729,874,432 次物理转移和 89,096 次优化器更新。短试跑的用途是确认奖励、采样和参数更新有效。它们和中断记录未当作完整实验。
- 按 [采样重建](exposure.csv) 有 56,267 次单环境或成对起点记录。3,160 / 3,812 个 Train 来源实际被采到，2,934 个覆盖到末尾。按原时间去掉成对重复、同一录制上跨实验重复的前缀和插入的训练包，合计覆盖 24,293,685 / 30,432,510 拍，即 33.741 / 42.267 小时。详见 [去重统计](exposure_union.json)。这不代表 33.741 小时互相独立的任务。
- 重新读取并计算 3,942 个外部文件的 SHA-256，含 3,812 份 Train 输入、60 份 Validation 输入、60 份 A0 波形、两种 H50 权重格式和 8 个资产。共 5,696,720,750 字节。各次训练和评测的共同资产身份一致，Train 和两组 Validation 源哈希交集为零。原始 ROS 包未在此核查中重读。输入证据以冻结后的包为准。见 [外部核验](inputs_final.json)。
- 核对 [631 个训练检查点](weights.csv) 的优化器、对应日志步数和文件哈希。625 个在已完成运行中，另 6 个属于中断记录。另核对 318 个折回普通 MLP 的权重文件。具体覆盖看 [权重核验](weight_audit.json)。早期中断没有最终运行回执，未补写。
- 21 个主评测批次包含 218 个不同 PPO 检查点。另有 4 批 PT 重放和 ONNX 验证，包括 5 次候选 PT 重放和 6 个静态模型。交互页的 229 个条目包括这些重放。每批都有 H50 独立闭环，合计 254 组 × 60 条 = 15,240 份原始物理波形、150,230,332 个有效控制拍。Teacher 复用冻结的 A0。额外长轨迹、急停、初态、原始稀疏输入和手册复现另计。详见 [评测核验](verification.json)。
- x86_64 工作站的训练与评测相关模块通过 Ruff 格式及静态检查、ty 类型检查。[49 项相关测试](qa.txt)通过，有一条 TorchScript 弃用警告。覆盖遥操、PPO、实测运动、纯 MLP 和名义脱离检查。没有运行与该研究无关的全库测试。没有连接实机或测试 ARM 端推理。

### 文件索引

| 问题 | 建议从这里查看 |
|---|---|
| 策略和原始记录逐条比较 | [交互页](review.html)、[完整指标](benchmark.csv)、[左右手逐条结果](recordings.csv)、[配对区间](paired.csv) |
| 究竟做了哪些训练、哪些中断 | [运行表](training.csv)、[时间记录](experiments.md)、[采样审计](exposure.json)、[受控对照](effects-complete.csv) |
| 如何判断运动平稳与省力 | [重点三组](comfort-refs.csv)、[最后两组](comfort-last.csv)、[保持段](endpoint-refs-summary.csv)、[急停逐条比较](stops.html)、[急停汇总](stops-summary.csv)、[运动分解](arm-isolation-summary.csv) |
| 困难片段有哪些 | [J02 批次大误差区间](durations-joint.csv)、[长录制逐条结果](extra-endurance-final.csv)、[长录制目标覆盖](timing-final.csv)、[超长断流](timing-duration.csv) |
| 模型换格式后能否直接用 | [格式差异](format-prevalence-all.csv)、[研究模型索引](exports.csv)、[初态检查](yaw-summary.csv)、[零扰动对照](zero-summary.csv) |
| 用同一套代码能否复现 | [可执行脚本](replay.sh)、[复现回执](replay_receipt.json)、[复现差值](replay-joint-summary.csv)、[逐文件核验脚本](verify.py) |

