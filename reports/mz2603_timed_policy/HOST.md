# MZ2603 遥操策略接口

上游只发布带源时间戳的 `target_pose`。宿主标记实际到达时间，按 200 Hz 读取当前反馈，每拍调用同一个 FP32 ONNX，再把本拍加速度送入既有 R3 执行器。宿主负责跨拍记忆。应用无须运行 IK 或 MPC，无须生成未来位姿。

## 调用边界

- 单条流使用一个 `TimedRunner`。每次重置从同一拍真实反馈取得 16 轴初始位置及臂型角，初始名义速度和上一拍加速度为零。不同 episode 之间清空缓存。
- 周期固定 5,000,000 ns。输入时间均在同一单调时钟下，允许把首次收包时刻记为零。源时间可以早于零。只交给宿主已经收到的事件，按到达顺序传入，一个事件只提交一次。
- 每个 `ArrivedTarget(index, stamp_ns, available_ns, pose)` 包含唯一索引、原始源时间、到达时间和 `[3,7]` 的基座系位姿。每行是米制 xyz 和 xyzw 四元数。本轮跟踪前两行左手、右手。用现有缺手编码 NaN 表示未观测的一侧。第三行保留原接口格式。合法的单手包使用宿主补全并保留左右原始有效位。
- 若这一拍没有新包，传 `[]`。如果上游实际发送了新时间戳、位姿相同的包，按新包提交。不要给历史包伪造时间戳。预览所用的时间来自原始目标，宿主保留最近 25 ms 内最多 6 个已到达的原包。事件合并仍遵守原接收顺序。每拍只将最后一个可用目标推进一次内部关节历史。**没有对原始位姿做额外插值或未来外推。**
- `feedback` 是仿真现有的 59 个值，顺序为 19 轴 q、19 轴 v、三组 FK 七元组。公开轴顺序由 `PUBLIC_JOINT_NAMES` 定义。策略内部只取前两组手部 FK 和 16 轴反馈。调用者若有实际测量时间应传 `feedback_stamp_ns`。
- 16 轴按 `Waist1_Joint`、`Waist2_Joint`、`Larm1..7`、`Rarm1..7` 排列。腰部 roll 在现有仿真环境约束为零，无该轴的策略动作。
- 目标突变、超时、缺双手、畸形包和反馈过期沿用原宿主保护。跟踪条件是宿主 mode 为 tracking 且对应轴 ready 大于 0.5。无有效下一参考点时请求制动或静止保持。保护动作仍经过原生执行器。拒绝非有限输出和非连续的决策时钟。异常应由宿主显式处理，不能继续使用上次的裸加速度。

## 单策略调用

以下示例中的 `release` 是本轮归档中的 `release/` 目录。先在仓库环境里加载与资产同版本的本机库。动态依赖包括 Pinocchio、urdfdom 和 yaml-cpp。本次在 Linux x86_64 验证。

```python
from pathlib import Path
import torch
from mjlab.tasks.mz2603_distillation.unified.runtime import ArrivedTarget
from mjlab.tasks.mz2603_distillation.unified.timed.deploy import open_policy

torch.set_num_threads(1)
release = Path("/home/admins/mjlab_mz2603/artifacts/mz2603_timed_policy_20261212/release")
with open_policy(release, initial_feedback) as controller:
  for now_ns, feedback, feedback_ns, packets in source:
    events = [ArrivedTarget(i, stamp, arrival, pose)
              for i, stamp, arrival, pose in packets]
    step = controller.step(now_ns, feedback, events, feedback_stamp_ns=feedback_ns)
    apply_simulation_command(step.receipt)
```

这里 `source`、`initial_feedback` 和 `apply_simulation_command` 属于外部仿真程序。可执行完整例子见 [独立闭环脚本](../../scripts/mz2603_timed_rollout.py) 与 [宿主对照](../../scripts/mz2603_timed_host_check.py)。在 mjlab 内使用 `queue_receipts` 传入回执，再让环境用对应的 `receipt.acceleration` 推进一次。已经产生回执的动作不能再积分第二次。

- `step.raw.acceleration` 是网络返回的本拍 16 轴候选 a，单位 rad/s²。第一个有效预览建立前不要绕开宿主直接执行它。
- `step.selected_acceleration` 经过宿主就绪与故障逻辑。执行器根据速度、加速度、有效行程和离散停车距离处理边界。
- `receipt.acceleration` 是实际执行的 `a_applied`。回执中 `position`、`velocity`、`effort` 构成下一控制边界的 `body_cmd`。命令时间为决策时刻加 5 ms。
- 下拍输入同时含最新实测状态和宿主刚保存的实际命令回执。名义积分不按实测 q/v 每拍重置。外部如果覆盖命令或丢失执行，应先停止该段并重新建立一致状态。只有确定对应执行器的命令确实送入仿真后，才可开始下一拍。
- `controller.reset(feedback)` 用于新一条轨迹。长时间中断时原宿主会重建观测及关节历史，恢复过程仍保留执行器的真实命令连续性。

## 单图内部接口

`observation` 为 FP32 [1,803]。时间先用 int64 相减，再用 5 ms 为单位编码。以下为 Python 左闭右开切片。

| 切片 | 来源 |
| --- | --- |
| 0–160 | 8 个控制槽，每槽双手位姿编码 18 维和两手有效位。姿态用旋转矩阵前两列 |
| 160–306 | 4 帧实测 q、4 帧实测 v 和当前双手 FK |
| 306–354 | 上一次执行器回执 q、v、a_applied |
| 354–482 | 7 个关节历史槽、接受位、臂型角、腰速、时间间隔及初始化标志 |
| 482–506 | 8 个事件槽的年龄、传输延迟、合并数量 |
| 506–638 | 最多 6 个原始包的位姿、有效位、年龄和传输延迟 |
| 638–803 | 策略上次计算且尚未消费的 5 个关节参考点，每点 q、v 和有效位 |

图输出仅 `acceleration[1,16]` 用于控制。辅助量 `ik[1,16]`、`elbow[1,4]`、`q_ref/v_ref/probability[1,4,16]`、`next_reference[1,165]`、`ready[1,16]` 用于宿主更新与诊断。不同候选会裁掉未使用的内部分支，接口保持一致。

源时钟上 25 ms 缓存与 15 ms 预测是不同概念。控制头使用 t−25、t−20、t−15、t−10 ms 的关节参考节点。事件到达时以已发出的连续边界拼接关节空间三次 Hermite 曲线，空拍消费旧计划。图内有已知连杆几何的可微分校正层。推理没有原生 IK 求解或 MPC 查询。重置时的臂型角只来自实测姿态。

应用入口针对仿真。CPU 单线程耗时分布不构成板端实时性认证。手臂接触、极端构型和异常恢复仍须专项验证。
