# 复核与复现

## 环境和边界

本轮从提交 `45046613fdd4530e6f35560ab5ce5747cc702a0a` 的现有实验工作树继续，亦依赖该工作树已有的 timed 模块。用本地 CUDA Python 环境运行。机器上的项目环境为 Python 3.12，和项目声明的 3.13 有差异，故运行时保留了 uv 警告。下面的路径按本机给出。另建空的输出目录复现，保留实际结果目录不动。

```bash
cd /home/admins/.codex/worktrees/no-ik-gate-20261212/mjlab_mz2603
original=/data/mz2603_pure_mlp_20261212
m=$(mktemp -d /data/mz2603-mlp-replay.XXXXXXXX)
stage=$(mktemp -d /home/admins/mjlab_mz2603/artifacts/compact.XXXXXXXX)
base=/data/mz2603_timed_policy_20261212
bc=/data/mz2603_unified_full_bc_20261209
joint=/data/mz2603_unified_joint_dagger_20261210
export UV_PROJECT_ENVIRONMENT=/home/admins/mjlab_mz2603/.venv
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
export PYTHONDONTWRITEBYTECODE=1 UV_OFFLINE=1 UV_NO_SYNC=1
cuda=/home/admins/mjlab_mz2603/artifacts/mz2603_distillation/cuda-local
ort=/home/admins/.cache/uv/archive-v0/Jetk3V5Rc1UTLCx0
export PYTHONPATH="$PWD/src:$PWD/scripts:$cuda"
study() { uv run --offline --no-sync --with rosbags python -u "$@"; }
cpuStudy() { PYTHONPATH="$PWD/src:$PWD/scripts:$ort" study "$@"; }
ortStudy() { PYTHONPATH="$PYTHONPATH:$ort" study "$@"; }
mkdir -p "$m"/{freeze,cache,reports,training,logs}
cp "$original"/freeze/plan.yaml "$m"/freeze/
g++ -O3 -fPIC -std=c++17 -shared -fopenmp -Wall -Wextra -Wl,-z,defs scripts/mz2603_mlp_lanes.cpp -o "$m/lanes.so"
g++ -O3 -fPIC -std=c++17 -shared -Wall -Wextra -Wl,-z,defs scripts/mz2603_mlp_observer.cpp -o "$m/observer.so"
```

`lanes.so` 调度各环境的原生句柄。每条轨迹拥有独立 Teacher 和执行器状态。Student 独立评测只创建执行器，不创建 Teacher。唯一进入策略宿主的动态库是观测缓存和受约束执行器。原生库、配置与机器人文件的标识见 `freeze/protocol.json` 及 `$base/reference/inputs.json`，新 ABI 对照见 `freeze/abi.json`。已有 Teacher、数据和哈希文件是复现依赖，未将历次所有原始大文件再复制一份。

## 数据

采用已冻结的 Train 来源和 Validation 的 31 条固定、29 条业务录制。只检查留出清单的身份，禁止打开 Test 波形。保留无共同时间基准的录制和先前拒绝记录的原因。训练与验证的输入在离线转换时按项目原方法重采样，控制时只释放已到达目标。独立到包实验直接取原始事件。两种实验的标签与评分不相互混合。

```bash
study scripts/mz2603_mlp_prepare.py "$m" "$bc" "$joint" "$base"
study scripts/mz2603_mlp_collect.py "$m" --proof --limit 128
study scripts/mz2603_mlp_cache.py "$m" first
study scripts/mz2603_mlp_cache.py "$m" existing
study scripts/mz2603_mlp_stage.py "$m" "$stage" old "$m/freeze/cache_existing.json"
study scripts/mz2603_mlp_collect.py "$m" --end 1430 --batch 288 --threads 22
study scripts/mz2603_mlp_collect.py "$m" --begin 1430 --end 2190 --frames 3300000 --batch 380 --threads 19
study scripts/mz2603_mlp_collect.py "$m" --begin 2190 --end 2798 --frames 4800000 --batch 330 --threads 19
study scripts/mz2603_mlp_collect.py "$m" --begin 2798 --frames 5000000 --batch 5 --threads 4
study scripts/mz2603_mlp_stream.py "$m" "$stage" --workers 2
study scripts/mz2603_mlp_coverage.py "$m"
study scripts/mz2603_mlp_raw.py "$m"
```

原始采集从 128 条验证 ABI 后继续，首批次调度在第 1,430 条完整记录处切换到三个不重叠分区。原运行中压缩缓存和训练与采集并发。为避免按机器速度改变子集，按原先两份实际训练清单的 ID 还原两轮数据和四轮访问集。原始随机种子、抽样索引、每步指标、学习率和参数更新量以各训练目录下的文件为准。并行物理求解和 GPU 训练不承诺逐位复现。

```bash
study - "$original" "$m" <<'PY'
import sys
from pathlib import Path
from mjlab.tasks.mz2603_distillation.unified.timed.corpus import read, dump
old, new = [Path(p) / "freeze" for p in sys.argv[1:]]
lookup = {r["id"]: r for r in read(new / "compact_all.json")}
for name in ("compact_wave1", "compact_wave2", "visit0", "visit1", "visit2", "visit3"):
    rows = []
    for p in read(old / (name + ".json")):
        row = lookup[p["id"]]
        assert row["source_sha256"] == p["source_sha256"]
        if name.startswith("visit"):
            row = {**{k: row[k] for k in ("id","input","input_sha256","source_sha256","ticks")},
                   "cohort":p["cohort"],"split":"train"}
        rows.append(row)
    dump(new / (name + ".json"),rows)
PY
```

## 结构、训练与纠偏

以下命令按依赖顺序串行列出。初筛的 12 条校准数据来自 Train，仅在初筛训练中留出。初筛之后使用更大 Train 集，校准数据不再保留作独立评价。原始扰动诊断在 14 条 Train 上运行，10 条用于拟合局部响应，另外 4 条只在拟合时留出。辅助头监督、构型扰动时对实测输入计算 FK、对最终动作或命令投影的几何损失，都只在训练中使用。低速诊断按已知的匀速或静止关节参考算 FK 并调用原生 MPC，未经过 IK 和物理闭环，另表保存。

```bash
train="$m/training"
study scripts/mz2603_mlp_train.py "$m"
i3="$train/screen/I3/step-008192.pt"
study scripts/mz2603_mlp_probe.py "$m" "I3=$i3"
study scripts/mz2603_mlp_full.py "$m" "$stage" BC1 "$i3"
bc1="$train/BC1/step-032768.pt"
study scripts/mz2603_mlp_unroll.py "$m" "$stage" U1 "$bc1"
study scripts/mz2603_mlp_refit.py "$m" "$stage" R1 "$bc1" --base 280 --weight .25
r1="$train/R1/step-012288.pt"
collectVisit() {
  study scripts/mz2603_mlp_run.py "$m" "$1" "$2" --train "$m/freeze/$1.json" --limit "$3" --batch "$4" --threads "$5"
  study scripts/mz2603_mlp_visits.py "$m" "$stage" "$1"
}
collectVisit visit0 "I3=$i3" 1500 120 12
collectVisit visit1 "BC1=$bc1" 3200 120 14
study scripts/mz2603_mlp_refit.py "$m" "$stage" D0 "$bc1" --base 280 --visits visit0 --counts 256 --weight .25
study scripts/mz2603_mlp_refit.py "$m" "$stage" D1 "$r1" --base 512 --visits visit0 visit1 --counts 64 416 --steps 16384 --seed 26121240 --weight .18
d1="$train/D1/step-016384.pt"
collectVisit visit2 "D1=$d1" 3600 160 14
study scripts/mz2603_mlp_full.py "$m" "$stage" BC2 "$r1" --data wave1 --coherent --weight .18 --spatial-lr .5 --lr .00018 --steps 65536 --batch 2048 --seed 26121247
bc2="$train/BC2/step-065536.pt"
study scripts/mz2603_mlp_unroll.py "$m" "$stage" U2 "$bc2" --data wave1 --lr .000016 --steps 512 --batch 96 --factor .14 --truncate 16
study scripts/mz2603_mlp_refit.py "$m" "$stage" D2 "$bc2" --weight .23 --steps 20480 --base 704 --visits visit1 visit2 --counts 112 208 --data wave1 --seed 26121258 --lr .00009
study scripts/mz2603_mlp_unroll.py "$m" "$stage" B64 "$bc2" --data wave1 --lr .000045 --steps 8192 --batch 48 --horizons 64 --bias --factor .06 --response-weight .2
study scripts/mz2603_mlp_full.py "$m" "$stage" R2 "$bc2" --data wave1 --coherent --separate --projection .027 --weight .24 --spatial-lr .5 --lr .000105 --steps 32768 --batch 2048 --seed 26121265
r2="$train/R2/step-032768.pt"
collectVisit visit3 "R2=$r2" 4200 192 15
study scripts/mz2603_mlp_full.py "$m" "$stage" R3 "$r2" --data wave1 --coherent --separate --projection .04 --weight .036 --spatial-lr .5 --lr .000088 --steps 24576 --batch 2048 --seed 26121266
r3="$train/R3/step-024576.pt"
study scripts/mz2603_mlp_refit.py "$m" "$stage" D3 "$r3" --data wave1 --base 1024 --visits visit2 visit3 --counts 48 176 --near-reference --weight .068 --separate --projection .035 --steps 16384 --lr .000070 --seed 26121269
study scripts/mz2603_mlp_full.py "$m" "$stage" BC3 "$bc2" --data wave2 --coherent --separate --projection .020 --weight .045 --spatial-lr .6 --lr .00014 --steps 65536 --batch 2048 --seed 26121271
bc3="$train/BC3/step-065536.pt"
study scripts/mz2603_mlp_steady.py "$m" "$stage" "BC2=$bc2" "R2=$r2" "R3=$r3"
study scripts/mz2603_mlp_refit.py "$m" "$stage" S3 "$bc3" --data wave2 --base 1280 --weight .047 --separate --projection .025 --steady .035 --steps 20480 --lr .000072 --seed 26121275
s3="$train/S3/step-020480.pt"
```

学习率、随机种子和训练清单实际展开值见 `training/<组>/config.json`。多步训练保存 `h04 ... h64` 的独立索引和逐步日志，名义积分展开使用历史教师实测反馈。U2 在反向传播时每 16 拍截断，B64 则用训练集拟合的线性化响应评估动作偏差随窗口的累积。评测阶段不使用这些近似。DAgger 在每个访问点先查询教师，再只提交学生执行回执。D3 还筛选了参考起点接近学生名义关节的位置，无法由此证明两者具有完全相同的 IK 分支。

## 全量训练和回正对照

Full 使用全部可监督拍。FS、G32、Clear、G20 分别抽取有记录的子集微调。FS 增加静止和匀速样本，G32 和 G20 增加一阶响应下的末端回正约束，32 和 20 表示训练近似展开的拍数。Clear 增加一项单边正则，只惩罚前臂与躯干接触之前、沿着增大间距的冗余方向的修正不足。方向从 Train 内的已知实测姿态离线计算。所有真值动作均保留，未改物理模型、接触配置或控制器。

```bash
study scripts/mz2603_mlp_full.py "$m" "$stage" Full "$bc3" --data all --coherent --separate --weight .036 --projection .09 --spatial-lr .6 --lr .000120 --steps 98304 --batch 2048 --seed 26121278
full="$train/Full/step-098304.pt"
study scripts/mz2603_mlp_refit.py "$m" "$stage" FS "$full" --data all --base 1500 --weight .039 --separate --projection .067 --steady .052 --steps 16384 --lr .000060 --seed 26121279
fs="$train/FS/step-016384.pt"
study scripts/mz2603_mlp_refit.py "$m" "$stage" G32 "$fs" --data all --base 1024 --weight .045 --separate --projection .05 --steady .019 --recovery .36 --recovery-steps 32 --steps 16384 --lr .000055 --seed 26121280
g32="$train/G32/step-016384.pt"
study scripts/mz2603_mlp_clearance.py "$m" "$stage"
study scripts/mz2603_mlp_refit.py "$m" "$stage" Clear "$g32" --data all --base 1024 --weight .04 --separate --projection .05 --steady .020 --recovery .28 --recovery-steps 32 --clearance .002 --steps 16384 --lr .00004 --seed 26121281
clear="$train/Clear/step-016384.pt"
study scripts/mz2603_mlp_refit.py "$m" "$stage" G20 "$g32" --data all --base 896 --weight .041 --separate --projection .044 --steady .026 --recovery .80 --recovery-steps 20 --steps 16384 --lr .000050 --seed 26121282
g20="$train/G20/step-016384.pt"
for p in "Full=$full" "FS=$fs" "G32=$g32" "Clear=$clear" "G20=$g20"; do
  study scripts/mz2603_mlp_probe.py "$m" "$p"
  study scripts/mz2603_mlp_motion.py "$m" "$p"
  study scripts/mz2603_mlp_steady.py "$m" "$stage" "$p"
done
study scripts/mz2603_mlp_audit.py "$m" "$stage" screen/{I3,I1,I2,I4,W640,W960} BC1 U1 R1 D0 D1 BC2 U2 D2 B64 R2 R3 D3 BC3 S3 Full FS G32 Clear G20
```

## 独立仿真评测

每个模型使用独立物理状态，只读自己的实测反馈和执行回执。A0 教师从同一项目的参考波形读取。每次评分先检查时钟、完整性、积分一致性和原始文件哈希。不得复用部分轨迹作为整套选型结果。

```bash
evalMlpRun() {
  run="$1"
  shift
  study scripts/mz2603_mlp_run.py "$m" "$run" "$@"
  study scripts/mz2603_mlp_score.py "$m" "$run"
}
screenModels=()
for tag in I3 I1 I2 I4 W640 W960; do
  screenModels+=("$tag=$train/screen/$tag/step-008192.pt")
done
evalMlpRun screen "${screenModels[@]}" --screen 3
evalMlpRun pilot "BC1=$bc1" "U32=$train/U1/h32.pt" "U64=$train/U1/h64.pt" "R1=$r1" "D0=$train/D0/step-012288.pt" --screen 3
evalMlpRun development "BC2=$bc2" "U2=$train/U2/h64.pt" "D1=$d1" "D2=$train/D2/step-020480.pt" "B64=$train/B64/h64.pt" --threads 14
evalMlpRun refine "R2=$r2" "R3=$r3" "D3=$train/D3/step-016384.pt" --threads 14
evalMlpRun wave "BC3=$bc3" "S3=$s3" --threads 12
evalMlpRun final "Full=$full" "FS=$fs" "G32=$g32" --threads 14
evalMlpRun supplement "Clear=$clear" "G20=$g20" --threads 12
```


## 回正和接触约束的联合复验

从同一个 G20 检查点开始，C20 和 C16 改变回正强度和时间。C16、C16L、C16H 只改变间距损失权重，使用同样的采样和初始权重。每个实验沿用相同的整套闭环规则。选型只看 200 Hz 的完整两组。

```bash
study scripts/mz2603_mlp_refit.py "$m" "$stage" C20 "$g20" --data all --base 1024 --weight .041 --separate --projection .044 --steady .026 --recovery .80 --recovery-steps 20 --clearance .00075 --steps 16384 --lr .000045 --seed 26121281
c20="$train/C20/step-016384.pt"
study scripts/mz2603_mlp_refit.py "$m" "$stage" C16 "$g20" --data all --base 1024 --weight .041 --separate --projection .044 --steady .026 --recovery 1.20 --recovery-steps 16 --clearance .00075 --steps 16384 --lr .000045 --seed 26121281
c16="$train/C16/step-016384.pt"
study scripts/mz2603_mlp_refit.py "$m" "$stage" C16L "$g20" --data all --base 1024 --weight .041 --separate --projection .044 --steady .026 --recovery 1.20 --recovery-steps 16 --clearance .00025 --steps 16384 --lr .000045 --seed 26121281
c16l="$train/C16L/step-016384.pt"
study scripts/mz2603_mlp_refit.py "$m" "$stage" C16H "$g20" --data all --base 1024 --weight .041 --separate --projection .044 --steady .026 --recovery 1.20 --recovery-steps 16 --clearance .00150 --steps 16384 --lr .000045 --seed 26121281
c16h="$train/C16H/step-016384.pt"
for p in "C20=$c20" "C16=$c16" "C16L=$c16l" "C16H=$c16h"; do
  study scripts/mz2603_mlp_motion.py "$m" "$p"
  study scripts/mz2603_mlp_probe.py "$m" "$p"
  study scripts/mz2603_mlp_steady.py "$m" "$stage" "$p"
done
study scripts/mz2603_mlp_audit.py "$m" "$stage" C20 C16 C16L C16H
study scripts/mz2603_mlp_run.py "$m" joint "C20=$c20" "C16=$c16" "C16L=$c16l" "C16H=$c16h" --threads 16
study scripts/mz2603_mlp_score.py "$m" joint
study scripts/mz2603_mlp_select.py "$m" joint_selection development refine wave final supplement joint
```

审核单个检查点时，模型参数键、优化器步数、归一化量和每步的梯度、实际参数改变量见 `training/<组>`。访问池元数据在压缩后额外记录 `visited_mae`，用于统计学生访问状态下的标签差异。临时压缩文件不依赖这个字段，保留的 `cache/*.npy` 和 `runs/visit*/cache/*.npy` 可以重新压缩。


## 双手接近时的训练对照

在联合复验后增加，仍使用原始验收条件。先在 Train 检查真实接触前的双手间距，再从整套 Train 中抽出接近的例子。离线按机械臂实际 FK 搜索候选，按模型胶囊几何精算距离和导数。双手相对运动只允许沿接触法线做一阶修正，同时保持腕部姿态和双手中点。使用已存在的真实动作作为损失基准，图中不增加任何运行时分支。

```bash
study scripts/mz2603_mlp_clearance.py "$m" "$stage" --grippers
study scripts/mz2603_mlp_clearance.py "$m" "$stage" --nearby
study scripts/mz2603_mlp_refit.py "$m" "$stage" H1 "$c16l" --data all --base 896 --weight .041 --separate --projection .044 --steady .026 --recovery 1.20 --recovery-steps 16 --clearance .00025 --nearby .00030 --steps 8192 --lr .000025 --seed 26121284
h1="$train/H1/step-008192.pt"
study scripts/mz2603_mlp_refit.py "$m" "$stage" H2 "$c16l" --data all --base 896 --weight .041 --separate --projection .044 --steady .026 --recovery 1.20 --recovery-steps 16 --clearance .00025 --nearby .0012 --steps 8192 --lr .000025 --seed 26121284
h2="$train/H2/step-008192.pt"
study scripts/mz2603_mlp_refit.py "$m" "$stage" H3 "$c16l" --data all --base 896 --weight .041 --separate --projection .044 --steady .026 --recovery 1.20 --recovery-steps 16 --clearance .00025 --nearby .0024 --hands .0004 --steps 8192 --lr .000025 --seed 26121284
h3="$train/H3/step-008192.pt"
for p in "H1=$h1" "H2=$h2" "H3=$h3"; do
  study scripts/mz2603_mlp_motion.py "$m" "$p"
  study scripts/mz2603_mlp_probe.py "$m" "$p"
  study scripts/mz2603_mlp_steady.py "$m" "$stage" "$p"
done
study scripts/mz2603_mlp_audit.py "$m" "$stage" H1 H2 H3
study scripts/mz2603_mlp_run.py "$m" bilateral "H1=$h1" "H2=$h2" "H3=$h3" --threads 14
study scripts/mz2603_mlp_score.py "$m" bilateral
study scripts/mz2603_mlp_select.py "$m" bilateral_selection development refine wave final supplement joint bilateral
```


在 H1 完整评分后保留原门限，另外比较 H1 的中间检查点与双手接近项权重降到四分之一和一半的两组。这两组沿用 H1 的起始权重、抽样和训练周期。

```bash
study scripts/mz2603_mlp_refit.py "$m" "$stage" H25 "$c16l" --data all --base 896 --weight .041 --separate --projection .044 --steady .026 --recovery 1.20 --recovery-steps 16 --clearance .00025 --nearby .000075 --steps 8192 --lr .000025 --seed 26121284
h25="$train/H25/step-008192.pt"
study scripts/mz2603_mlp_refit.py "$m" "$stage" H50 "$c16l" --data all --base 896 --weight .041 --separate --projection .044 --steady .026 --recovery 1.20 --recovery-steps 16 --clearance .00025 --nearby .00015 --steps 8192 --lr .000025 --seed 26121284
h50="$train/H50/step-008192.pt"
hmid="$train/H1/step-004096.pt"
for p in "H25=$h25" "H50=$h50"; do
  study scripts/mz2603_mlp_motion.py "$m" "$p"
  study scripts/mz2603_mlp_probe.py "$m" "$p"
  study scripts/mz2603_mlp_steady.py "$m" "$stage" "$p"
done
study scripts/mz2603_mlp_audit.py "$m" "$stage" H25 H50
study scripts/mz2603_mlp_run.py "$m" reduced "H25=$h25" "H50=$h50" "H1mid=$hmid" --threads 14
study scripts/mz2603_mlp_score.py "$m" reduced
study scripts/mz2603_mlp_select.py "$m" reduced_selection development refine wave final supplement joint bilateral reduced
```


## 复核导出与发布包

最终命令中的 `--report-contacts` 对应用户在实验后段明确的选择标准。接触计数保留，选型看控制指标。省略该参数可复核原门限，已有原始结果位于 `reduced_selection.json`。两种判定使用完全相同的物理波形。

```bash
study scripts/mz2603_mlp_select.py "$m" final_selection development refine wave final supplement joint bilateral reduced --report-contacts
sel="$m/reports/final_selection.json"
tag="$(jq -r '.chosen' "$sel")"
model="$(jq -r '.candidates[.chosen].model.path' "$sel")"
run="$(jq -r '.candidates[.chosen].run' "$sel")"
test -f "$model"
echo "Reviewing $tag from $run"
study scripts/mz2603_mlp_segments.py "$m" "$run" "$tag"
study scripts/mz2603_mlp_run.py "$m" rawTeacher --raw "$m/freeze/raw.json" --reference --threads 10
study scripts/mz2603_mlp_cadence.py "$m"
study scripts/mz2603_mlp_run.py "$m" rawPolicy "$tag=$model" --raw "$m/freeze/raw.json" --threads 10
study scripts/mz2603_mlp_score.py "$m" rawPolicy --ref rawTeacher
cpuStudy scripts/mz2603_mlp_export.py "$m" "$run" "$tag"
ortStudy scripts/mz2603_mlp_host_check.py "$m" "$m/exports/$run/$tag" selected
study scripts/mz2603_mlp_review.py "$m" final_selection
study scripts/mz2603_mlp_archive.py "$m" final_selection
```

建议在独立的源码副本内运行最后两条命令，以免复现实验的结果覆盖本次报告表格。复核表从实际 JSON 生成，正文分析针对原始运行。复现时若模型或分数变化，应独立记录分析。发布时使用同一图和执行器在两条完整仿真上逐步执行，并将每拍反馈顺序重放给公开的宿主接口。该重放耗时不包含物理引擎。大文件清单 `ARTIFACT_MANIFEST.json` 中标为 producer metadata 的条目采用产生文件时保存的摘要，archive read 的条目由归档脚本读取。原始录制、旧项目中的教师参考和原生库由冻结清单引用，未复制其他实验的整棵数据目录。

本轮本地验证使用项目 Python 环境，Ruff 和 ty 检查本轮修改的 Python 模块、脚本、测试文件。运行 `tests/test_mz2603*.py` 时，通过 `MZ2603_CORRECTED_NATIVE_TEST` 提供已冻结的执行器路径，并通过项目本地 `artifacts/mz2603_distillation/native` 提供对应教师库。此处运行的是自动化测试用例，不会加载封存集。

