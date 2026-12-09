# Unified Policy 的 Validation 选型与最终 Test

使用冻结的 341 条 Train、31 条 Validation 和 31 条 Test 来源。选择模型时只读
Validation 的物理 E3 结果。模型的安全、跟踪、时延和完成率按技术方案判断。
下面的工具核对证据并冻结选型，性能判断写入 `--reason`。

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
共同初态和物理时钟。固定评分覆盖保留早停或失败证据。模型是否通过工程验收
仍按技术方案判断，冻结只记录所选模型和依据。

新 E3 报告还记录实际推理后端和仿真设备。若选型基于 ONNX Runtime 评测，工具同时
绑定权重、图、验证记录和运行库版本。Test 沿用选型时的后端和仿真设备，并在开始前
核对这些证据。

## 一次最终 Test

冻结后，用同一个新版 Teacher 对冻结的 31 条 Test 输入生成独立基线。然后运行
以下命令，`TEACHER_TEST` 指向该次 Teacher 重放的 Test 结果目录。

```bash
uv run --with rosbags python scripts/mz2603_unified_acceptance.py \
  --state "$state" test --teacher-test "$TEACHER_TEST"
```

Test 从冻结记录读取模型和输入，核对 Validation 原始证据、资产、脚本和 Test
Teacher 基线，再原子发布 `test_attempt.json`。同一选型目录内只能成功发布一次。
Student E3 写入 `test_e3/`，随后生成 `test_comparison.json`、
`test_comparison.md` 和 `test_result.json`。运行失败或中断时保留已启动记录与
现有日志和波形，以便复核该次尝试。最终 Test 指标只用于报告。
