# R3 静态 ONNX 宿主契约

适用范围为 MZ2603 V1.1 仿真，200 Hz，腰 Roll 固定为零。单帧图只完成策略前向。宿主负责历史、物理约束和执行回执。未量化，未做 RKNN 转换和真机验证。

## 图和运行设置

使用清单中 `onnx/<模型名>/policy.onnx`、同目录 `host_profile.json` 和 `verification.json`。每个文件夹分别绑定权重哈希、模型哈希、原生执行器哈希和运行参数。初始化前按清单验证。必须选择 `R3-NoIKGate`、`simulation_only=true`、`stopping_constraints=true`。不要交给旧版二阶段 R2 投影宿主。

```python
import onnxruntime as ort

options = ort.SessionOptions()
options.intra_op_num_threads = 1
options.add_session_config_entry("session.disable_prepacking", "1")
session = ort.InferenceSession(
    str(model_path), sess_options=options, providers=["CPUExecutionProvider"]
)
def infer(observation):
    return session.run(None, {"observation": observation})
```

`observation` 为静态 FP32 [1,482]，物理单位，归一化已在图内。只调用一次，按以下顺序返回。

| 输出 | 维度 | 单位及用途 |
| --- | --- | --- |
| acceleration | [1,16] | 绝对加速度 rad/s²，交给宿主选择和执行 |
| ik_position | [1,16] | 原始 IK 候选 rad，用于有效事件的历史 |
| elbow | [1,4] | 左、右臂型角各一对 sin 与 cos |
| reference_position | [1,4,16] | 四个参考节点的 q，rad |
| reference_velocity | [1,4,16] | 四个参考节点的 v，rad/s |
| reference_logits | [1,4,16] | 节点有效性 logits，Control 在图内使用 sigmoid |

16 轴顺序为 Waist1、Waist2、左臂 1–7、右臂 1–7。输入切片见 [observation.py](../../src/mjlab/tasks/mz2603_distillation/unified/observation.py) 的 `SLICES`，历史按从旧到新排列。使用 [StaticStudentRunner](../../src/mjlab/tasks/mz2603_distillation/unified/static_runtime.py) 和 [导出校验实例](../../scripts/mz2603_r3_export.py) 的 `host_test`。不要手填 482 维向量。

## 每拍操作

1. 新录制新建宿主及受限原生执行器。用首个有效反馈初始化测量、IK 和臂型角历史，初始化名义 q，名义 v 与上一拍 a 清零。以当前 5 ms 决策时钟从 `ArrivalQueue` 取已到达数据，保留原始目标时间戳和可用时间。继续使用目标补全、时序与反馈有效性检查。
2. 按最新 8 个目标槽、4 拍实测关节历史、实测 FK、上一执行回执和 7 个 IK 历史槽构造输入。图中每个有效目标事件将原始 IK 和臂型角直接送到 Reference 与 Control。没有目标事件时沿用前值，保留无效位。
3. 检查六项输出均为有限值。每个有效事件将未经裁剪的 IK 及臂型角写入历史，同时滚动有效位、腰部速度、相邻事件时间差和初始化位。真实断流仍可触发重新初始化。目标缺失或跳变、反馈过期、非有限预测等保护在宿主执行。超出中间预测范围、角度异常、连续性或胶囊碰撞的影子结果只记录。
4. 宿主在跟踪、制动与保持之间选择本拍请求。使用原生 `NativeAccelerationExecutor` 的有效物理限位、离散停车约束和 0.030 rad 恢复范围。关节命令和前馈使用实际执行加速度，内部名义位置、速度及上一拍动作从同一张回执回填。物理仿真按 1 ms 子步推进 5 次，再读取实测反馈。
5. IK 训练范围与硬件模型关节范围并非完全相同。`out_of_bounds_events_advanced` 根据训练限位与物理限位交集计数，`past_physical_stop_events_advanced` 只按物理限位看原始候选，两者均不表示指令或实测越界。

## 复核条件

静态图使用 ONNX opset 17，逐条 Batch-1 对齐 PyTorch CPU FP32 和 ONNX Runtime CPU。原有逐输出最大绝对差门槛为 a ≤ 1e−4，Reference v 和 logits ≤ 2e−5，其余 ≤ 1e−5。另报告更严格的逐元素条件 `1e-5 + 1e-4 × |参考值|` 违例数。两种判据分别记录。

D6 的 541 行冻结 Train 输入在默认 CPU 预打包内核下，logits 最大差为 2.480e−5，超过原上限。仅关闭图优化未改变结果。关闭权重预打包后变为 1.526e−5，加速度最大差从 8.893e−5 降到 4.673e−5。模型图字节相同，未改阈值。该运行选项在 D7 评测前固定。保留首次校验、默认方案输出及修订后的完整向量。初次诊断只按物理限位数越限，后续拆开了两套界限，D6 的复核轨迹和数值向量逐字节一致。

`host_trace.npz` 使用冻结 Train 实测反馈和独立推进的 ONNX 宿主，检验原始 IK 递推与实际回执回填。它不参与模型评分。正式 E3 使用 GPU 上的 PyTorch 权重和各自独立的物理仿真。Batch-1 的单拍数值一致性不能保证长期递推轨迹逐点相同。

## 两份交付图的实测

两份图使用同一套运行设置。表中差值为逐元素绝对差的最大值。最后一列是加速度在附加严格判据下的违例元素数，另五个输出均为零。

| 图 | Batch-1 输入 | 加速度差 rad/s² | Reference v 差 rad/s | logits 差 | 逐输出门槛 | 加速度附加违例 |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| [D6 128](onnx/D6-000128-verification.json) | 541 | 4.6730e−5 | 6.8545e−6 | 1.5259e−5 | 通过 | 10 / 8656 |
| [D7 128](onnx/D7-000128-verification.json) | 536 | 4.1962e−5 | 9.5367e−6 | 1.3351e−5 | 通过 | 11 / 8576 |

各自的 2,048 拍宿主复核均包含 1,987 个目标事件。D6 和 D7 分别在 692 与 569 个原始 IK 超界事件上实际推进了历史。两次都没有超出物理关节界限的原始候选。这里的次数只描述所取 Train 片段。导出后请一并使用 [D6 宿主参数](onnx/D6-000128-host_profile.json) 或 [D7 宿主参数](onnx/D7-000128-host_profile.json)。
