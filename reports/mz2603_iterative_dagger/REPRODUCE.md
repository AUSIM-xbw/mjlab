# 复核 MZ2603 多轮短程 DAgger

运行分支为 `experiment/unified-dagger-iterative-20261211`。冻结权重和
控制环境指纹、完整目标会话和原始轨迹时间轴见协议。训练及评估在相互独立的
GPU 仿真世界运行。Test 保持封存。 [冻结协议](FROZEN_STUDY.json)

## 读取原始证据

按清单中的 `storage.download_url` 下载附件。每个 `.tar.zst` 可解包到新目录。
`storage.archive_member` 是原件的包内相对路径，继承资产的 `release_tag` 指向
该资产的发布版本。先核对整个附件和所用文件的 SHA-256。

```bash
mkdir review
sha256sum /path/to/attachment.tar.zst
tar --zstd -xf /path/to/attachment.tar.zst -C review
sha256sum review/data/mz2603_unified_dagger_iterative_20261211/DAGR-*/run/step-*.pt
```

独立 E3 的 `waveform.npz` 包含原始目标时间戳、可用时间、Target Pose、模拟
实测 `body_state`、`body_cmd`、请求和实际执行加速度、IK 投影、Reference、
跟踪模式和碰撞。各轮采集的 `student.npz` 与 `teacher.npz` 记录同状态
监督、实际控制归属及接管，`ik_events.npz` 保留对应事件。实际采样从逐更新
日志回读后，与冻结计划、监督掩码和 optimizer checkpoint 核对。

## 重放独立闭环

以下命令使用实验机的原路径布局。归档内 `data/`、`home/admins/mjlab_mz2603/artifacts/`
对应原始根目录。复现环境需要还原路径或按清单调整配置中的输入路径，并核对
同一 SHA-256。Linux x86-64 原生库链接 YAML-CPP、Pinocchio、URDFDOM、OSQP
和团队日志库。使用兼容 CUDA 的 PyTorch、MuJoCo Warp 和该分支源码。
[实际运行版本](RUNTIME_VERSIONS.json)

```bash
run=/data/mz2603_unified_dagger_iterative_20261211
prior=/data/mz2603_unified_joint_dagger_20261210
d6=/data/mz2603_unified_dagger_corrected_20261211
native=/home/admins/mjlab_mz2603/artifacts/worktrees/mjlab_teacher_20261208/artifacts/mz2603_teacher_20261208/native
export UV_PROJECT_ENVIRONMENT=/home/admins/mjlab_mz2603/.venv
export PYTHONPATH="$PWD/src:$PWD/scripts:/home/admins/mjlab_mz2603/artifacts/mz2603_distillation/cuda-local"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
study() { uv run --offline --no-sync --with rosbags python -u "$@"; }

study scripts/mz2603_collect_unified_policy.py collect \
  --frozen "$run/NEW_VALIDATION_SOURCES.json" --prepared "$prior/validation-inputs" \
  --split validation --native "$native" --out "$run/replay-teacher" \
  --batch-size 12 --teacher-workers 8

study scripts/mz2603_corrected_e3.py --prior "$prior" --cohort new \
  --teacher-run "$run/replay-teacher/teacher/validation" \
  --profiles configs/mz2603_unified_contact_screen.yaml --mechanism R2-0.5mrad \
  --executor "$d6/native/libmz2603_acceleration_executor.so" \
  --additional-weights "$run/ANCHOR_WEIGHTS.json" --models J0-000000 D6-000128 \
  --out "$run/replay-new-validation"
```

各 E3 阶段的 `protocol.json` 记录当时的具体输入、权重、原生库和参考评分。
实际命令和进程结果位于各轮 `logs/` 与 `through-*/logs/`。完整运行需要原始
Train 录制和冻结 BC 缓存。原始实机 MCAP 由数据持有方保管。

## 短程训练和恢复

查看每轮的 `ROUND_PLAN.json`、`prepared/recipe.json` 和权重指针
`run/latest.json`。准备完成后，以下示例从该轮冻结父模型的状态启动一次
独立复现，使用新的输出目录。选同一输出目录再执行 `--resume` 时，会核对
权重、optimizer 状态、历史和已写入的日志前缀。

```bash
study scripts/mz2603_train_corrected_d6.py train-round \
  --recipe "$run/DAGR-01/prepared/recipe.json" \
  --out "$run/replay-dagr-01" --through 64
study scripts/mz2603_audit_iterative_round.py \
  --prepared "$run/DAGR-01/prepared" --run "$run/replay-dagr-01" \
  --updates 64 --out "$run/replay-dagr-01-audit"
study scripts/mz2603_audit_iterative_boundary.py \
  --prepared "$run/DAGR-01/prepared" --evidence "$run/replay-dagr-01-audit" \
  --out "$run/replay-dagr-01-audit/BOUNDARY_AUDIT.json"
```

使用原冻结配方及采样文件可以复核训练。一轮经过独立闭环门槛后才可以晋升。

## 复核闭环误差变化

用同一条目标轨迹上的相同原始时间戳，从两版的独立物理波形取出 FK 及当时
的追踪模式。四类误差贡献按各自样本数加权，合计可复算双手同时间戳 MAE
的变化。

~~~bash
study scripts/mz2603_diagnose_iterative_modes.py \
  --baseline "$d6/post-training/e3-fixed/D6-000128" \
  --candidate "$run/DAGR-01/through-000128/e3-diagnostic/DAGR-01-000128" \
  --episode-ids 162 467 673 595 1069 788 1028 934 \
  --out "$run/replay-dagr-01-audit/STEP128_PAIRED_MODES.json"
~~~

## 复验 ONNX

正式 E3 使用当时的 PyTorch Checkpoint，导出阶段另外验证 ONNX 和宿主判定。
[数值证据](ONNX_VERIFICATION.json) · [最终选型](BEST_MODEL_SELECTION.json)

在可导入 CPU PyTorch、ONNX 和 ONNX Runtime 的环境中执行。以下命令使用
已核对的选型权重和对应冻结数据，并生成新目录中的验证报告。

~~~bash
selection=reports/mz2603_iterative_dagger/BEST_MODEL_SELECTION.json
prepared=$(jq -r .winner_prepared "$selection")
PYTHONPATH="$PWD/src:$PWD/scripts" python scripts/mz2603_export_corrected_d6.py \
  --selection "$selection" --prepared "$prepared" \
  --profiles configs/mz2603_unified_contact_screen.yaml \
  --out "$run/replay-onnx"
~~~
