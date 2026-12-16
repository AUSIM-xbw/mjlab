# 复核与复现

实验分支 `experiment/unified-end-to-end-no-ik-gate-20261212`，基线 `45046613fdd4530e6f35560ab5ce5747cc702a0a`。所有命令从本分支的仓库根目录执行。本机使用现有 uv 环境、RTX 4090 和本地 x86_64 动态库，未替换系统 Python 或重装依赖。uv 按项目请求提示 Python 3.13，本次实际为已有 Python 3.12 环境。

## 只复核已有结果

```bash
set -euo pipefail
export UV_PROJECT_ENVIRONMENT=/home/admins/mjlab_mz2603/.venv
export UV_NO_SYNC=1 UV_OFFLINE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
cuda=/home/admins/mjlab_mz2603/artifacts/mz2603_distillation/cuda-local
ort=/home/admins/.cache/uv/archive-v0/Jetk3V5Rc1UTLCx0
export PYTHONPATH="$PWD/src:$PWD/scripts:$cuda:$ort"
study() { uv run --no-sync --offline --with rosbags python -u "$@"; }
cpuStudy() { PYTHONPATH="$PWD/src:$PWD/scripts:$ort" uv run --no-sync --offline --with rosbags python -u "$@"; }
archive=/home/admins/mjlab_mz2603/artifacts/mz2603_timed_policy_20261212
jq '.selected,.candidates' "$archive/selection.json"
jq '.name,.cases,.p50_p95_p99_max_ms,.over_5ms' "$archive/release/replay.json"
(cd "$archive/release" && jq -r 'to_entries[] | [.value, .key] | join("  ")' SHA256.json | sha256sum --check -)
```

`ort` 是此机已安装的 ONNX Runtime 路径，换机可在 Python 环境安装对应包。CPU 导出与 CUDA 模型计算使用两个已存在的 PyTorch 环境。实际版本记录在各自的 `contract.json` 与 `protocol.json`。仿真宿主的库还依赖已安装的 yaml-cpp、Pinocchio 3.9 和 urdfdom。运行过程中无需启动 ROS 节点。

- `protocol.json` 固定时钟、训练父权重、评测清单及阈值。Phase 0 的 `inputs.json` 记录具体输入、原始 Teacher 和 D6 波形及哈希。
- `cache/{fixed,new}/manifest.json` 是真实参与训练的 178 个源。旧组清单里有 975 条训练记录，本次按种子打乱后取前 144 条。新增业务从三轮历史采集的 Train 源中取时长不超过 41 s 的 34 条，重新运行 Teacher。
- `training/*` 保存配置、逐更新损失与梯度、权重步长、中间和末次优化器状态、实际采样索引。共享响应头还保存拟合系数和监督轴数量。`training_audit.json` 给出哈希检查、采样回算与父子权重变化。
- `rollouts/<run>/<group>/<model>/<id>/waveform.npz` 保存 5 ms 决策时钟、收到的目标索引和时间、实际观测、关节先验和参考、原始及选中加速度、回执、命令、接触深度、推进前后真实状态。每拍的反馈对应 `body_state[i]`，执行后为 `body_state[i+1]`。
- `scores/<run>/<group>/<model>/` 内的 `recordings.csv` 与每条录制的 `<id>.npz` 可用于独立比较。NPZ 键为 left、right，各列是源时间 ns、位置 mm、姿态度。报告另存拟合延迟的诊断值，选型只读 `source_clock`。
- `contact_endpoints.json` 使用原模型在标记拍末重建最深的重叠对。每控制拍有五个物理子步，正式计数来自 GPU 传感器原始历史。拍末重建仅用于定位。
- `exports/<model>` 是完整 60 条记录上的抽样一致性检查。`exports/<model>-new` 是先在业务集导出、用于另两条实跑的图。两图按字节核对。`release/` 为选定模型及校验资产。
- 保留不成功的尝试。首次共享头 GPU 捕获时因前向临时构造 CPU 常量而退出，未产生完整波形。改用设备内生成的时间向量后以 `axis1` 名称重跑。早期检查输出留在 logs，正式结果以完整审计 JSON 和独立打分为准。

## 在空目录中复现

下面的命令会重新采集训练示范和训练。独立查验归档无需执行这些命令。使用独立的新目录，避免覆盖本轮波形。

```bash
z="$(mktemp -d /data/mz2603_timed_repro.XXXXXXXX)"
phase=/data/mz2603_phase0_20261212
old=/data/mz2603_unified_full_bc_20261209
visits=/data/mz2603_unified_dagger_iterative_20261211
native=$(dirname "$(jq -r .native.path "$phase/inputs.json")")
angles=$(jq -r .angles.path "$phase/inputs.json")
study scripts/mz2603_timed_prepare.py "$z" freeze --phase "$phase" --bc "$old" --visits "$visits"
cp configs/mz2603_timed_selection.json "$z/selection_rule.json"
study scripts/mz2603_collect_unified_policy.py collect --frozen "$z/stimuli/new-train.json" --split train --prepared "$z/stimuli" --out "$z/demos" --native "$native" --batch-size 48 --teacher-workers 8
study scripts/mz2603_collect_unified_policy.py pack --selection "$z/demos/selection.json" --teacher-dir "$z/demos/teacher" --native "$native" --arm-angle "$angles" --out "$z/packs" --split train --pack-workers 5
study scripts/mz2603_timed_prepare.py "$z" cache --bc "$old"
study scripts/mz2603_timed_integral_check.py "$z"
six=(101492 100875 100906 100934 102372 100661)
study scripts/mz2603_timed_rollout.py "$z" new zero spline geometric --ids "${six[@]}"
study scripts/mz2603_timed_score.py "$z" new zero spline geometric
study scripts/mz2603_timed_train.py "$z" configs/mz2603_timed_pretrain.json
study scripts/mz2603_timed_rollout.py "$z" new pretrain R1-time R3-hybrid K1-increment --ids "${six[@]}"
study scripts/mz2603_timed_score.py "$z" new pretrain R1-time R3-hybrid K1-increment
study scripts/mz2603_timed_train.py "$z" configs/mz2603_timed_sequence.json
study scripts/mz2603_timed_response.py "$z"
study scripts/mz2603_timed_assemble.py "$z" stable
study scripts/mz2603_timed_rollout.py "$z" new screen shared stable H16 --ids "${six[@]}"
study scripts/mz2603_timed_score.py "$z" new screen shared stable H16
study scripts/mz2603_timed_capture_inputs.py "$z"
study scripts/mz2603_timed_rollout.py "$z" train capture stable
study scripts/mz2603_timed_train.py "$z" configs/mz2603_timed_dagger.json
study scripts/mz2603_timed_motion.py "$z"
study scripts/mz2603_timed_audit.py "$z" training
for pair in axis1/shared visit/V8 motion/C32; do
  run="${pair%/*}"
  tag="${pair#*/}"
  for group in new fixed; do
    study scripts/mz2603_timed_rollout.py "$z" "$group" "$run" "$tag"
    study scripts/mz2603_timed_score.py "$z" "$group" "$run" "$tag"
    study scripts/mz2603_timed_contacts.py "$z" "$group" "$run" "$tag"
  done
  cpuStudy scripts/mz2603_timed_export.py "$z" "$run" "$tag" --cohorts new --output "$tag-new"
  cpuStudy scripts/mz2603_timed_export.py "$z" "$run" "$tag"
  cmp "$z/exports/$tag-new/policy.onnx" "$z/exports/$tag/policy.onnx"
  study scripts/mz2603_timed_rollout.py "$z" new "onnx-$tag" "$tag" --ids 101492 100906 --static "$z/exports/$tag-new"
  study scripts/mz2603_timed_score.py "$z" new "onnx-$tag" "$tag"
  study scripts/mz2603_timed_host_check.py "$z" "$tag" "$tag-new"
done
study scripts/mz2603_timed_audit.py "$z" selection
study scripts/mz2603_timed_release.py "$z"
```

训练索引可按种子重算。GPU 批宽、算子实现或硬件改变可造成逐拍数值差异，并随闭环状态积累。需要严格重放时使用归档权重、原始事件、同一资产指纹和相同批宽。

## 归档与回归

本机在 `artifacts/mz2603_distillation/native/` 临时链接已核验的 Teacher 与执行器用于旧 ABI 对照。设置 `MZ2603_CORRECTED_NATIVE_TEST` 为 `inputs.json` 中的执行器路径，再用 uv 执行 `pytest -q -rs tests/test_mz2603*.py`。只对本次新增模块、脚本、测试执行了 Ruff 和 ty 检查。既有动态库和资产未重新编译。

所有任务写入结束后，可在复现目录执行 `study scripts/mz2603_timed_manifest.py "$z" --final` 生成 SHA-256 索引。归档中 `reference/{fixed,new}` 包含本次验证的完整输入 NPZ 及 Phase 0 逐点对照误差。原始 MCAP 与旧版完整实验仍在各自原位置。索引覆盖本轮本地文件，不把那些外部目录的文件计为本轮副本。

