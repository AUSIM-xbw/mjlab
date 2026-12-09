# MZ2603 多步名义积分与末端损失验证

多步积分在每个 BPTT 块的首拍开始计数，在第 4、10、20、40 拍结束时分别比较 Student 与 Teacher 回执的 `q/v`。Teacher 标签来自新版本仿真中实际执行的命令。每个前缀都要通过全 16 轴跟踪、5 ms 时间步、上一拍 `q/v/a` 回执衔接和数据来源检查。某个前缀遇到缺拍、无效跟踪或回执断开时，该长度跳过监督。DAgger 反事实标签不进入这条轨迹损失。

`command_fk` 对比同拍 Student 命令和 Teacher 已执行命令的双手 FK。`delay_aware` 对比 Student 命令 FK 和原始 `base_link` Target Pose。两项均对命令积分求梯度。第 `t` 拍决策生成的积分回执对应 `t+5 ms`，冻结 Teacher 在 `t−25 ms` 开始参考积分，参考终点为 `t−20 ms`。因此从回执时钟减 25 ms 后，可与原始目标配对。配对数据采用与训练决策一致的绝对整数纳秒时钟。原始目标时刻落在两拍之间时，只在两端均已到达且该手均有效、间隔不超过 40 ms 时做位置线性插值和姿态短弧插值。

每个 BPTT 块对每个长度最多使用一个前缀。审计中的 18,182 个潜在 40 拍起点允许窗口重叠，实际训练覆盖需以 trainer 逐块输出的 `rollout_labels` 为准。名义 FK 曲线反映积分命令的几何变化。物理闭环的末端轨迹仍取决于执行器、仿真动力学和实际反馈，不能用名义曲线或固定 25 ms 对齐结果估计实际时延。此处工程验收未执行优化器更新或 E3 评测。

## 结果

使用修正启动名义速度后的 5 条 Pilot Train 数据，共确认 25,983 拍真实命令回执。本次对齐后左手有 22,351 个有效标签，右手有 22,397 个有效标签。用完整固定架构在 RTX 4090 选取下列连续 40 拍做前向和反传，每条都覆盖四个长度。

| Train 录制 | 命令 FK 回执 | 对齐手标签 | Kinematic 梯度范数 | Reference 梯度范数 | Control 梯度范数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0329 | 40 | 66 | 0.002414 | 0.025450 | 0.353277 |
| 0334 | 40 | 66 | 0.001478 | 0.014693 | 0.233966 |

两段使用随机初始化，仅验证梯度和时间戳。验证时修正了原有 FK 损失中旋转范数的维度参数。修正后两段的命令 FK 姿态损失为 0.13658 和 0.25531，延时对齐姿态损失为 0.18759 和 0.30812。这些是按姿态尺度归一化后的损失。完整数值、数据清单哈希、各项验证损失和实际有标签的拍数保存在 `artifacts/mz2603_unified_200hz/pilot/rollout_objective_audit_verified.json`。

## 复现

使用已安装项目依赖和新版 Teacher 臂型角库的工作区。16 项测试覆盖回执链接、绝对时钟、丢帧和晚到目标、缺手屏蔽、反事实数据拒绝、梯度及原有网络契约。

```sh
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run python -m pytest \
  tests/test_mz2603_unified_rollout_objectives.py tests/test_mz2603_unified_joint.py \
  tests/test_mz2603_unified_policy.py -q
```

以下命令在已采集的 Pilot 上复算表中两条录制，不更新模型。

```sh
PYTHONPATH="$PWD/scripts${PYTHONPATH:+:$PYTHONPATH}" uv run --with rosbags python - <<'PY'
import json
from pathlib import Path

import numpy as np
import torch
from mz2603_teacher_acceptance import CONFIG
from mz2603_train_unified_joint import prepare_group

from mjlab.tasks.mz2603_distillation.differentiable_executor import DifferentiableExecutor
from mjlab.tasks.mz2603_distillation.stage3_losses import HandKinematics
from mjlab.tasks.mz2603_distillation.unified.arm_angle import MeasuredArmAngles
from mjlab.tasks.mz2603_distillation.unified.dataset import STAT_KEYS, load_episode
from mjlab.tasks.mz2603_distillation.unified.joint import NominalState, joint_chunk
from mjlab.tasks.mz2603_distillation.unified.model import UnifiedPolicy
from mjlab.tasks.mz2603_distillation.unified.observation import DT, SLICES, TICKS_NS
from mjlab.tasks.mz2603_distillation.unified.rollout_objectives import (
    COMMAND_DELAY_NS, TeacherRolloutLabels, rollout_objectives,
)

root = Path('artifacts/mz2603_unified_200hz')
packs = root / 'pilot/packs_exact_start'
labels = TeacherRolloutLabels(packs / 'manifest.json')
normal = json.loads((packs / 'normalization.json').read_text())
executor = DifferentiableExecutor(CONFIG / 'controller.yaml').to('cuda:0')
fk = HandKinematics().to('cuda:0')
library = root / 'arm-angle-build/libmz2603_measured_arm_angles.so'
with MeasuredArmAngles(library, CONFIG / 'analytic_ik_service_node.yaml') as angle:
    for name in ('0329', '0334'):
        ep = load_episode(next((packs / 'train').glob(f'{name}_*.npz')))
        batch, history = prepare_group([ep], angle, 'cuda:0', rollout_labels=labels)
        torch.testing.assert_close(
            batch['delay_target_source_ns'], batch['now_ns'] + TICKS_NS - COMMAND_DELAY_NS,
            rtol=0, atol=0,
        )
        torch.manual_seed(26031208)
        policy = UnifiedPolicy(**{key: normal[key] for key in STAT_KEYS}).to('cuda:0')
        nominal = NominalState(*(batch['observation'][:, 0, SLICES[key]] for key in
                                ('command_q', 'command_v', 'previous_a')))
        link = batch['teacher_receipt_link'][0].cpu().numpy()
        genuine = batch['genuinely_executed_teacher'][0].cpu().numpy()
        starts = np.lib.stride_tricks.sliding_window_view(genuine, 40).all(1)
        starts &= np.lib.stride_tricks.sliding_window_view(link[1:], 39).all(1)
        start = int(np.flatnonzero(starts)[0])
        with torch.no_grad():
            setup = {key: value[:, :start] for key, value in batch.items()} | {'dt': DT}
            _, history, nominal, *_ = joint_chunk(
                policy, setup, history, executor=executor, nominal=nominal,
            )
        window = {key: value[:, start:start+40] for key, value in batch.items()} | {'dt': DT}
        *_, receipts = joint_chunk(policy, window, history, executor=executor, nominal=nominal)
        terms, exposure = rollout_objectives(policy, fk, receipts, window)
        sum(terms.values()).backward()
        gradients = {
            key: float(torch.stack([p.grad.square().sum() for p in getattr(policy, key).parameters()
                                    if p.grad is not None]).sum().sqrt())
            for key in ('kinematic', 'reference', 'control')
        }
        print(name, exposure, gradients)
PY
```

正式预训练与物理闭环门槛通过后，可给 `scripts/mz2603_train_unified_joint.py` 传 `--rollout-pack-manifest artifacts/mz2603_unified_200hz/pilot/packs_exact_start/manifest.json --bptt 64`，由 trainer 记录分项梯度配比和实际窗口覆盖。命令 FK 及延时对齐配比由 `--command-fk-gradient-ratio` 和 `--delay-aware-gradient-ratio` 分别控制。
