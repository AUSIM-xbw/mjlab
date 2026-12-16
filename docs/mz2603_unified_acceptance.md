# Unified Policy 的 Validation 选型与最终 Test

> 历史复现资料。下文的模型、命令、Test 流程与阈值仅对应当轮实验。当前约定见 [AGENTS.md](../AGENTS.md)。

使用冻结的 341 条 Train、31 条 Validation 和 31 条 Test 来源。选择模型时只读
Validation 的物理 E3 结果。模型的安全、跟踪、时延和完成率按技术方案判断。
下面的工具核对证据并冻结选型，性能判断写入 `--reason`。

工程实验的完成条件是各阶段留有可复现的训练、数据曝光和评测证据，并完成选型、
最终 Test 和导出验证。训练采用 [正式实验预定预算](mz2603_unified_formal_study.md)，
实测退化或未达标作为实验结论保留。若候选未通过物理验收，仍可锁定为实验权重做最终
对照，在报告中标明差距和适用范围。是否达到上线要求由独立物理 E3 的完成率、时延、
误差、限位和自碰撞证据决定。

## 冻结 Validation 选型

在仓库根目录运行。`VALIDATION_E3` 要覆盖全部冻结 Validation，且明确记录每条
轨迹的完成或失败。`CHECKPOINT` 指向该次实际 E3 使用的权重。

```bash
base=artifacts/mz2603_unified_200hz
frozen_sha=$(sha256sum "$base/frozen_sources.json" | cut -d' ' -f1)
state="$base/formal_acceptance"
uv run --with rosbags python scripts/mz2603_unified_acceptance.py \
  --state "$state" freeze \
  --frozen "$base/frozen_sources.json" --frozen-sha256 "$frozen_sha" \
  --validation-selection "$base/formal_inputs/validation/selection.json" \
  --test-selection "$base/formal_inputs/test/selection.json" \
  --validation-run "$VALIDATION_E3" \
  --teacher-validation "$base/formal_validation/teacher/validation" \
  --checkpoint "$CHECKPOINT" --reason "$VALIDATION_DECISION"
```

选型文件记录模型、两套输入清单、Teacher 和 Student 原始 Validation 波形、
评测脚本及相关运行代码和资产的 SHA-256。工具核对 Teacher 版本、独立 E3 模式、
共同初态和物理时钟。冻结时只读取 Test 清单，开始评测前再核对实际 Test 输入字节。
固定评分覆盖保留早停或失败证据。模型是否通过工程验收仍按技术方案判断，冻结记录
所选模型和依据。

新 E3 报告还记录实际推理后端和仿真设备。若选型基于 ONNX Runtime 评测，工具同时
绑定权重、图、验证记录和运行库版本。Test 沿用选型时的后端和仿真设备，并在开始前
核对这些证据。

## 一次最终 Test

冻结后，用同一个新版 Teacher 对冻结的 31 条 Test 输入生成独立基线。然后运行
以下命令。`UNIFIED_NATIVE` 使用生产 Validation Teacher 基线的同一份原生库目录。

```bash
set -euo pipefail
[[ -s "$state/selection.json" && ! -e "$state/test_attempt.json" ]]
test_replay="$base/formal_test_teacher"
uv run --with rosbags python scripts/mz2603_collect_unified_policy.py collect \
  --frozen "$base/frozen_sources.json" --split test \
  --prepared "$base/formal_inputs/test" --native "$UNIFIED_NATIVE" \
  --device cuda:0 --batch-size 31 --teacher-workers 4 --out "$test_replay"
TEACHER_TEST="$test_replay/teacher/test"
uv run --with rosbags python scripts/mz2603_unified_acceptance.py \
  --state "$state" test --teacher-test "$TEACHER_TEST"
```

Test 从冻结记录读取模型和输入，检查输出位置及当前脱离阈值，并核对 Validation
原始证据、评分代码、资产和 Test Teacher 基线。两个分组使用同一套 Teacher 原生库
及回放资产哈希。预检通过后原子发布 `test_attempt.json`。同一选型目录内只能成功
发布一次。
Student E3 写入 `test_e3/`，随后生成 `test_comparison.json`、
`test_comparison.md` 和 `test_result.json`。运行失败或中断时保留已启动记录与
现有日志和波形，以便复核该次尝试。最终 Test 指标只用于报告。

用同一份锁定权重和原 Validation 的代表观测完成 [ONNX/RKNN 导出核验](mz2603_unified_export_validation.md#commands)。
最终报告同时保留训练阶段的权重与预算、Validation 选型依据、Teacher 与 Student 的逐手
时延和误差、物理异常及归因、一次 Test 记录、导出数值和离散门限的一致性结果。
RKNN 板上执行耗时单独记录，主机模拟器验证的范围是转换和输出数值。
