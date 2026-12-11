# MZ2603 闭环约束修复与 D6 复现

实验起点为诊断提交 `11f9bf0950e48892d5d6cfddd529603864adda69`。使用 16 个
控制轴、1 ms 物理步长和 5 ms 控制周期。以下步骤在 Linux x86-64 和已完成
mjlab 安装的环境使用 `uv run`。冻结的 Teacher、执行器旧版、夹角库和 31 条
Validation 输入通过前一轮实验的原始清单识别。原始实机录制由数据持有方提供。
复现采集和验证时使用新的 `run` 目录。启动本轮 D6 时使用报告中已冻结的
`/data/mz2603_unified_dagger_corrected_20261211/prepared/recipe.json`。

## 构建执行器

```bash
prior=/data/mz2603_unified_joint_dagger_20261210
diagnosis=/data/mz2603_unified_dagger_diagnosis_20261211
run=/data/mz2603_unified_dagger_corrected_20261211
old_native=/home/admins/mjlab_mz2603/artifacts/worktrees/mjlab_teacher_20261208/artifacts/mz2603_teacher_20261208/native
mzdeps=/home/admins/mjlab_mz2603/artifacts/mz2603_distillation
export UV_PROJECT_ENVIRONMENT=/home/admins/mjlab_mz2603/.venv
export PYTHONPATH="$PWD/src:$PWD/scripts:$mzdeps/cuda-local"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
study() { uv run --offline --no-sync --with rosbags python -u "$@"; }

cmake -S controller-ik-source/offline -B "$run/native" \
  -DCMAKE_BUILD_TYPE=Release -DMZ2603_BUILD_DISTILLATION=ON \
  "-DCMAKE_PREFIX_PATH=$mzdeps/deps/morphilog;/opt/openrobots;/home/admins/miniconda3"
cmake --build "$run/native" --target mz2603_acceleration_executor -j 4
executor="$run/native/libmz2603_acceleration_executor.so"

study scripts/mz2603_verify_corrected_execution.py \
  --original "$old_native/libmz2603_acceleration_executor.so" \
  --executor "$executor" --out "$run/native-verification"
study scripts/mz2603_dagger_diagnosis_physics.py branch \
  --prior "$prior" --out "$run/native-physical-forks" --model D1-004687 \
  --ids 162 --parent-waveforms --corrected-executor "$executor"
```

R0 使用原版共享库。新版保持 ABI 2 的旧入口，增加
`mz2603_executor_create_constrained_16`、`mz2603_executor_preview_16` 和
`mz2603_executor_step_report_16`。R2 从 `DetachmentRule` 读取仿真关节范围
及零 Roll 腰部可行域。独立执行和反事实预演均调用相同的 5 ms 加速度约束。
执行路径用约束后的实际加速度完成原生积分，再以回执 q/v/a 计算 Pinocchio 前馈。
预演返回 q/v/a、终点时间和约束标志。

`nominal_constraint_flags` 逐轴记录 0 原请求、1 加速度受限、2 有界恢复。越限
或无法在原区间内制动时，执行器检查向内加速度及 30 mrad 恢复包络。超出
恢复包络会显式返回错误。旧版严重脱离仍用于监测。持续小幅越限与有效目标下重复
拒绝或保持也可触发采集期的监护。

R1 和 R2 的投影先检查候选有限性和越限幅度，然后检查投影后的旧连续性、
臂型角、双手 FK 改变量和 12 对自碰撞胶囊。接纳后，同一构型供 Reference、
Control、IK 历史和下一拍观测使用。波形分别保留 `predicted_ik`、`projected_ik`、
`used_ik`、`projection_decision`。原版和新版本通过配置文件明确选择。

## 独立物理 Validation

```bash
for mechanism in R0 R1-1mrad R1-3mrad R1-5mrad R2-1mrad R2-3mrad; do
  study scripts/mz2603_corrected_e3.py --prior "$prior" --executor "$executor" \
    --out "$run/screen/$mechanism" --mechanism "$mechanism" \
    --models J0-000000 B1-000512
done
study scripts/mz2603_select_corrected_d6.py screen \
  --screen "$run/screen" --out "$run/MECHANISM_SELECTION.json"
mechanism=$(study -c 'import json,sys; print(json.load(open(sys.argv[1]))["mechanism"])' \
  "$run/MECHANISM_SELECTION.json")
for profile in R0 "${mechanism/R2/R1}" "$mechanism"; do
  study scripts/mz2603_corrected_e3.py --prior "$prior" --executor "$executor" \
    --out "$run/historical/$profile" --mechanism "$profile" \
    --models B1-004687 D1-000512 D1-004687
done
study scripts/mz2603_corrected_e3.py --prior "$prior" --executor "$executor" \
  --out "$run/fixed/$mechanism" --mechanism "$mechanism" --cohort fixed \
  --models J0-000000 B1-000512
study scripts/mz2603_select_corrected_d6.py freeze \
  --fixed "$run/fixed/$mechanism" --prior "$prior" --diagnosis "$diagnosis" \
  --provisional "$run/MECHANISM_SELECTION.json" --out "$run/PARENT_SCREEN_R2_1MRAD.json"
```

初次完整验证的接触指标未过门槛。以下使用相同 8 条固定 Validation 分别验证
积分保护与更小投影范围。通过接触筛查的配置再次做完整 31 条物理验证。

```bash
profiles=configs/mz2603_unified_contact_screen.yaml
for profile in R0 R2-integral-only R2-0.5mrad R2-0.75mrad; do
  study scripts/mz2603_corrected_e3.py --prior "$prior" --executor "$executor" \
    --profiles "$profiles" --out "$run/contact-screen/$profile" --mechanism "$profile" \
    --cohort fixed --episode-ids 625 6 836 934 1069 162 595 788 --models J0-000000
done
study scripts/mz2603_select_corrected_d6.py screen --profiles "$profiles" \
  --screen "$run/contact-screen" --out "$run/CONTACT_SCREEN_SELECTION.json"
mechanism=$(study -c 'import json,sys; print(json.load(open(sys.argv[1]))["mechanism"])' \
  "$run/CONTACT_SCREEN_SELECTION.json")
study scripts/mz2603_corrected_e3.py --prior "$prior" --executor "$executor" \
  --profiles "$profiles" --out "$run/fixed/$mechanism" --mechanism "$mechanism" \
  --cohort fixed --models J0-000000 B1-000512
study scripts/mz2603_select_corrected_d6.py freeze --profiles "$profiles" \
  --fixed "$run/fixed/$mechanism" --prior "$prior" --diagnosis "$diagnosis" \
  --provisional "$run/CONTACT_SCREEN_SELECTION.json" --out "$run/PARENT_SELECTION.json"
```

E3 从录制初态开始，以各独立物理世界自身的位姿反馈运行。Teacher 物理波形仅用于
配对评分。评分使用原始目标时间戳上的实测 FK，左右手位置 MAE 等权。拒绝、制动
及保持期间的有效目标参与评分。同时记录分手姿态、时延与对齐后误差，以及准入、
名义/实测限位、自碰撞和完成率。

## 生产和审核唯一训练配方

```bash
study scripts/mz2603_collect_corrected_dagger.py --prior "$prior" --profiles "$profiles" \
  --parent "$run/PARENT_SELECTION.json" --executor "$executor" \
  --out "$run/capture" --batch-size 12 --teacher-workers 8
study scripts/mz2603_audit_corrected_capture.py \
  --capture "$run/capture/manifest.json" --out "$run/CAPTURE_SUPERVISION_AUDIT.json"
study scripts/mz2603_prepare_corrected_d6.py --prior "$prior" --profiles "$profiles" \
  --capture "$run/capture/manifest.json" --parent "$run/PARENT_SELECTION.json" \
  --out "$run/prepared"
study scripts/mz2603_train_corrected_d6.py audit \
  --recipe "$run/prepared/uncalibrated-recipe.json"
```

输入清单从旧 Train 和新增真机 Train 取按设备和运动速度分层的完整录制，核对原始
录制、分卷与输入指纹。20 s 逻辑片段共享同一物理状态、Teacher 回执和 Student 历史。
原始记录保存每拍实际 482 维观测、源目标、物理反馈、两套 IK、Reference、请求与
实际 a、q/v/effort 回执、控制归属、几何误差和各监督掩码。独立 Student 状态、
同状态反事实 Teacher 标签以及真实接管物理波形各自带有来源标志。

原生 Teacher 保有独立 IK 与样条历史。IK 和臂型角仅在事件、时间、限位、
连续性及分支匹配时监督。Candidate Action 使用同状态 Teacher 的原始请求，
经相同 R2 执行器得到 a 标签。按下一参考节点的轴向 q/v 局部误差验证纠偏。
Reference q/v 与 Validity 当前只使用 BC 监督，未来启用 DAgger 这两类标签需
确认样条支持区间上的构型历史。所有原始 Teacher 参考仍在采集文件中。

BC 继续采用连续的 64 拍窗口和 4 拍 Kinematic 截断。DAgger 从已保存观测逐行读入。
稀疏 DAgger Loss 的分母按混合批次可能的标签槽计数，因此来源比例与有效标签密度
只反映一次。每模块以 BC 梯度范数的一半限制加权 DAgger 梯度，再加入独立的
IK Limit 梯度并执行全局裁剪。IK Limit 直接作用在未经投影的原始 IK，
按 0.030 rad 归一化。该项权重以实际无更新梯度标定，记入最终配方。
验证命令读取原始波形、逐拍核对观测和标签并核对父权重指纹。冻结采样存放在
`prepared/sample-plan.npz`，在正式运行完成后与实际采样索引交叉核对。

## 用户手动启动或恢复

```bash
study scripts/mz2603_train_corrected_d6.py train --manual \
  --recipe "$run/prepared/recipe.json" --out "$run/D6-Corrected-Joint-DAgger"

study scripts/mz2603_train_corrected_d6.py train --manual --resume \
  --recipe "$run/prepared/recipe.json" --out "$run/D6-Corrected-Joint-DAgger"
```

同一正式组默认训练 256 次，分别保存第 64、128、192 和 256 次更新的权重。
恢复读取检查点哈希、原日志前缀、优化器状态与 BC 因果历史。重新启动前请使用同一
原始配方及输出目录。完整性信息写入 `result.json`，逐更新数据写入
`training_metrics.jsonl`，实际采样写入 `actual_sampling_indexes.npz`。
正式评测等到用户确认这组训练完成后开展。

## 核对已完成的正式训练

```bash
post="$run/post-training"
study scripts/mz2603_audit_corrected_d6_run.py \
  --prepared "$run/prepared" --run "$run/D6-Corrected-Joint-DAgger" \
  --out "$run/D6_TRAINING_AUDIT.json"
study - "$run/D6_TRAINING_AUDIT.json" "$post/D6_WEIGHTS.json" <<'PY'
import json
from pathlib import Path
from sys import argv

audit = json.loads(Path(argv[1]).read_bytes())
assert audit["verified_updates"] == 256
with Path(argv[2]).open("x") as stream:
    json.dump(audit["checkpoints"], stream, indent=2)
    stream.write("\n")
PY
```

审计交叉核对逐步采样掩码、有效标签数和三模块梯度。四个完整优化器状态分别绑定
截至相应更新的日志前缀。冻结归一化、输出限位和父模型的文件哈希也参与校验。

## 诊断 E3、正式选型与 ONNX

```bash
profiles=configs/mz2603_unified_contact_screen.yaml
mechanism=R2-0.5mrad
e3() {
  study scripts/mz2603_corrected_e3.py --prior "$prior" --profiles "$profiles" \
    --executor "$run/native/libmz2603_acceleration_executor.so" \
    --mechanism "$mechanism" --additional-weights "$post/D6_WEIGHTS.json" "$@"
}
rank_d6() {
  study scripts/mz2603_rank_corrected_d6.py "$@" --study "$run" --prior "$prior"
}

e3 --out "$post/e3-diagnostic" --cohort diagnostic --models \
  J0-000000 D6-000064 D6-000128 D6-000192 D6-000256
rank_d6 diagnostic --out "$post/D6_DIAGNOSTIC_SELECTION.json"
advanced=$(study -c 'import json,sys; print(" ".join(json.load(open(sys.argv[1]))["advance_to_fixed"]))' \
  "$post/D6_DIAGNOSTIC_SELECTION.json")
if [ -n "$advanced" ]; then
  read -r -a checkpoints <<< "$advanced"
  e3 --out "$post/e3-fixed" --cohort fixed --models "${checkpoints[@]}"
fi
rank_d6 final --out "$post/D6_FINAL_SELECTION.json"
```

若选型记录的 `requires_new_validation` 含候选，使用原冻结配置和单独生成的
Teacher 物理波形，运行 `e3 --out "$post/e3-new" --cohort new --teacher-run
"$teacher_new" --models J0-000000` 并附加这些候选，再复算选型。末端误差
由原 Target Pose 时间戳和实测 FK 评分，候选各自推进物理环境。

```bash
# CPU PyTorch 及 ONNX Runtime 环境。归档中记录了实际验证的版本。
study scripts/mz2603_export_corrected_d6.py --selection "$post/D6_FINAL_SELECTION.json" \
  --prepared "$run/prepared" --profiles "$profiles" --out "$post/onnx"
```

`policy.onnx` 为静态 FP32 Batch-1 图，接收 `[1, 482]` 观测并输出六个张量。
R2 宿主读取其中的原始 IK 与臂型角，用实际事件时序、历史、FK 和自碰撞判定
可接纳构型。随后把该拍投影结果和准入位交给 `conditioned.onnx`，重算
Reference 与加速度。宿主按跟踪、制动或保持状态选择动作，由原生执行器完成
积分和前馈力矩，并以执行回执和接纳的 IK 更新下一拍历史。
`host_profile.json` 固定对应的约束、有效边界和执行器指纹。

## 读取发布归档

原件存放在本实验分支对应的 GitHub Release 中，归档清单记录包内相对路径、
原始文件大小、用途和 SHA-256。每个 `.tar.zst` 都可独立解包。清单内
`storage.release_tag` 指向已发布的历史证据时，从相应附件的
`storage.archive_member` 读取源文件，再按清单 `path` 还原位置。
`data/` 和 `home/admins/mjlab_mz2603/artifacts/` 对应原系统路径布局。
复查时可从任意临时目录读取包内成员。需要运行使用绝对路径的原配方时，
在独立复现环境挂载该布局。

[远程实验归档](https://github.com/AUSIM-xbw/mjlab/releases/tag/mz2603-corrected-d6-20261211) · [文件清单](ARTIFACT_MANIFEST.json)
