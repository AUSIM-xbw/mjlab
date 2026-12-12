# MZ2603 R3 实验复核

[冻结目标](GOAL.md) · [选型协议](PROTOCOL.md) · [完整清单](ARTIFACT_MANIFEST.json) · [GitHub 研究附件](https://github.com/AUSIM-xbw/mjlab/releases/tag/mz2603-no-ik-gate-20261212)

## 先取得原始文件

代码和报告对应标签 `mz2603-no-ik-gate-20261212`。原生库及权重按 SHA-256 冻结。清单 `storage.git` 表示这个版本的仓库文件。其余文件用 `storage.download_url` 下载独立 tar.zst 包，再读 `storage.archive_member`。继承包的 `release_tag` 可能早于本轮，包内路径也可能与本轮目标路径不同。先校验整包 SHA-256，再校验解出的文件。示例从仓库根目录取出选定 D7 的图和权重，不需要原始工作机路径。

```bash
set -euo pipefail
r=reports/mz2603_no_ik_gate
mkdir -p review/bundles
model=$(jq -er .selected_D7 "$r/CHECKPOINT_SWEEP.json")
step=${model#D7-}
get_member() {
  local row source name path url sha output bytes
  row=$(jq -ce --arg suffix "$1" '[.files[] | select(.path|endswith($suffix))] | if length==1 then .[0] else error("ambiguous member") end' "$r/ARTIFACT_MANIFEST.json")
  name=$(jq -r .storage.asset <<< "$row")
  url=$(jq -r .storage.download_url <<< "$row")
  path=$(jq -r .storage.archive_member <<< "$row")
  sha=$(jq -r .storage.asset_sha256 <<< "$row")
  if [[ $sha == null ]]; then
    sha=$(jq -er --arg n "$name" '.assets[]|select(.name==$n)|.sha256' "$r/ARTIFACT_MANIFEST.json")
  fi
  source=review/bundles/"$name"
  if [[ ! -e $source ]]; then curl -fL --retry 3 -o "$source" "$url"; fi
  printf '%s  %s\n' "$sha" "$source" | sha256sum -c -
  output=review/$(jq -r .path <<< "$row")
  mkdir -p "$(dirname "$output")"
  tar --zstd -xOf "$source" -- "$path" > "$output"
  printf '%s  %s\n' "$(jq -r .sha256 <<< "$row")" "$output" | sha256sum -c -
  bytes=$(jq -r .bytes <<< "$row")
  test "$(stat -c %s "$output")" -eq "$bytes"
}
get_member "/D6-Corrected-Joint-DAgger/step-000128.pt"
get_member "/mz2603_unified_no_ik_gate_20261212/run/step-$step.pt"
for name in D6-000128 "$model"; do
  get_member "/onnx/$name/policy.onnx"
  get_member "/onnx/$name/host_profile.json"
  get_member "/onnx/$name/parity.npz"
done
```

有 NumPy 和 ONNX Runtime 1.30.0 的 CPU 环境可直接复核静态图。以下脚本只读取解出的文件和本分支校验记录。

```python
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

root = Path("review/data/mz2603_unified_no_ik_gate_20261212/onnx")
report = Path("reports/mz2603_no_ik_gate/onnx")
for name in ("D6-000128", "D7-000128"):
    path = root / name
    saved = json.loads((report / (name + "-verification.json")).read_text())
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.add_session_config_entry("session.disable_prepacking", "1")
    model = ort.InferenceSession(str(path / "policy.onnx"), options,
                                 providers=["CPUExecutionProvider"])
    with np.load(path / "parity.npz") as samples:
        x = samples["observation"]
        assert x.shape == (saved["samples"], 482)
        results = [model.run(None, {"observation": row[None]}) for row in x]
        for i, spec in enumerate(model.get_outputs()):
            output = np.concatenate([row[i] for row in results])
            delta = np.abs(output - samples["torch_" + spec.name]).max()
            print(name, spec.name, delta)
            assert delta <= saved["errors"][spec.name]["absolute_tolerance"]
```

## 独立复算和解释

* `run/step-*.pt` 含网络、归一化、优化器和历史状态。`run/training_metrics.jsonl` 每行一轮更新，含原始采样和梯度。`prepared/sample-plan.npz` 与 `run/actual_sampling_indexes.npz` 以及独立从日志读回的 `audit/actual_sampling_indexes.npz` 用数组值核验。`capture/recordings/<id>/{student,teacher,ik_events}.npz` 是同一 Student 访问的三份数据。保留失败前缀和终止原因。
* `<组>/<权重>/<录制>/waveform.npz` 含原始目标和时钟、实测状态、命令、原始、选择及实际执行加速度、IK、臂型角、Reference、碰撞和模式。`shadow/<组>-<权重>/<id>.npz` 用决策时刻和源波形哈希关联。旧波形的路径和对应 Teacher 在 `shadow/*/index.json` 中。Train 使用同状态标签，Validation 的独立 Teacher 仅做比较。二者不可互换。
* `body_state` 有 n+1 行，`body_cmd` 有 n 行。第 i 拍从状态 i 读反馈，命令终点是 i+1。主指标用目标原始时刻 t 处的实测 FK。对位置线性插值，对姿态作 Slerp。目标本身不做时移或插值。仅取有效目标且 [t, t+150 ms] 完整落在物理反馈范围内的共同支持。每手按目标点聚合，再左右等权。制动、保持不删。逐录制逐手在 0–150 ms 的整数毫秒上拟合延迟，优先位置均方误差，位置静止时用姿态。不可辨识的手不参与拟合汇总。时延表为录制中位数。
* R3 里历史兼容字段 `ik_admitted` 仅表示有限事件写入历史，与 `history_updated` 一致。逐更新日志中 `dagger_projection_decisions` 的 7 表示写入原始值，0 表示无事件。原始位置越限按模型与物理范围交集、任一轴超过上下界统计。`shadow_r2_reason` 的 1、2 和 3–6 分别为原始通过、投影接纳、拒绝。另对每个原始构型检测 12 对胶囊和两侧角度范数。影子判定使用本次实际历史，不能拿来代替 R2 独立部署结果。
* `scored/*.json` 保存逐录制、逐手分子和点数、每关节越限片段及返回时刻。片段遇到重置、间隔超过 40 ms 或录制结束视作删失。越限期末端误差按目标原始时间落在该控制拍 [tᵢ,tᵢ+5 ms) 内统计，各模型的条件样本集合不同。另有 [相同失败时段](MATCHED_STALLS.json)。`FULL_EVALUATION.json` 保存同录制对差值。配对区间对整条录制重采样 10,000 次，每次重算左右手加权主指标。
* 各 `protocol.json` 记录仿真输入和模型指纹。`CHECKPOINT_SWEEP.json` 是完整评测前保存的排序。`FINAL_SELECTION.json` 给出研究模型与保留基线。静态图和宿主详见 [ONNX 契约](HOST_CONTRACT.md)。

## 实验机运行方式

实际环境是 Linux x86-64、RTX 4090 48 GiB、Python 3.12.3、CUDA PyTorch 2.14.0、MuJoCo 和 MuJoCo Warp 4.0.1。完整版本见 [环境记录](checks/runtime_versions.json) 和 [MuJoCo 直接查询](checks/physics-versions.log)。项目请求的 Python 3.13 与实验机继承环境不同，运行使用 `--no-sync`，未切换历史依赖。静态导出另用 CPU PyTorch 2.14.0、ONNX 1.22.0 和 ONNX Runtime 1.30.0。原生库依赖匹配版本的 Pinocchio、URDFDOM、OSQP、YAML-CPP 与团队日志库。

下面是复核路径。归档的脚本和配置记录实际工作机原路径。若在其他机器运行，用清单的 `path` 在隔离的目录树中还原 `/data`、`/home/admins/mjlab_mz2603/artifacts` 及源树布局。若采用路径映射，保留原始文件，另生成复现配置及其依赖哈希。直接读取 NPZ、逐拍证据和 ONNX 不要求运行环境具有这些历史绝对路径。原始实机 MCAP 由数据持有者保管，严格从源重新采集时需要原录制校验。评测刺激和冻结的训练回放数据均列在清单中。

```bash
d=/data/mz2603_unified_no_ik_gate_20261212
prev=/data/mz2603_unified_dagger_iterative_20261211
prior=/data/mz2603_unified_joint_dagger_20261210
d6=/data/mz2603_unified_dagger_corrected_20261211
cfg="$PWD/configs/mz2603_d7_joint.yaml"
profiles="$PWD/configs/mz2603_no_ik_gate.yaml"
export UV_PROJECT_ENVIRONMENT=/home/admins/mjlab_mz2603/.venv
export PYTHONPATH="$PWD/src:$PWD/scripts:/home/admins/mjlab_mz2603/artifacts/mz2603_distillation/cuda-local"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
study() { uv run --offline --no-sync --with rosbags python -u "$@"; }
out=$(mktemp -d)
model=$(jq -er .selected_D7 "$d/CHECKPOINT_SWEEP.json")

# 无优化器的梯度对照与训练原始证据审计
study scripts/mz2603_r3_gradients.py --capture "$prev/DAGR-02/capture/manifest.json" \
  --profiles "$profiles" --out "$out/gradient"
study scripts/mz2603_audit_iterative_round.py --prepared "$d/prepared" \
  --run "$d/run" --updates 128 --out "$out/audit"

# 独立完整 Validation。在另一个输出目录中重跑
common=(--prior "$prior" --profiles "$profiles" --mechanism R3-NoIKGate
  --executor "$d6/native/libmz2603_acceleration_executor.so"
  --additional-weights "$d/d7.json" --models D6-000128 "$model")
study scripts/mz2603_corrected_e3.py "${common[@]}" --cohort fixed --out "$out/complete-fixed"
study scripts/mz2603_corrected_e3.py "${common[@]}" --cohort new \
  --teacher-run "$prev/phase-a-teacher/teacher/validation" --out "$out/complete-new"
```

实际运行命令也包含在附件的 `e3.sh`、`capture.sh`、`prepare.sh`、`train-audit.sh`、`formal.sh`、`verify-run.sh`、`post.sh`、`evidence.sh` 和 `shadows.sh`。这些文件保留原始输出位置，仅供核对。独立重跑须使用新输出目录。任何阶段都不需要访问 Test。

1. `mz2603_r3_freeze.py` 校验父权重、BC 窗口和训练来源。`zero-base`、`zero-first`、`zero-later` 和 `zero-sentinel` 分别运行三组旧模型 R3 和缺少的 R2 哨兵。每个 `protocol.json` 给出确切权重。用 `mz2603_r3_shadow.py` 回放单拍，用 `mz2603_r3_score.py` 复算每条录制，`mz2603_r3_compare.py zero` 与 `mz2603_r3_stability.py stalls` 出对照。
2. `mz2603_collect_corrected_dagger.py` 传入 `DAGR-02/stimuli/TRAIN_INPUTS.json`、父模型选择和受限执行器。批宽 24、16 个 Teacher 线程。仅对新采集执行 `mz2603_iterative_data.py`，预检为零次参数更新。`mz2603_r3_capture_audit.py` 和 `mz2603_r3_training_evidence.py preflight` 独立校验。
3. 本轮唯一实际训练命令为 `study scripts/mz2603_train_corrected_d6.py train-round --recipe "$d/prepared/recipe.json" --out "$d/run" --through 128`。无需重训即可复核。训练后先做日志、权重和采样审计，再用 `mz2603_r3_training_evidence.py final` 对齐 checkpoint 名称和真实采样。
4. `early` 同批 Step 32/64，`late` 同批 Step 96/128，各用 `--cohort screen`。`mz2603_r3_compare.py sweep` 写入冻结选择后，执行 `compatibility` 的 R2 九条及两套 R3 全量评测。`mz2603_r3_compare.py conclude` 汇总。`mz2603_r3_stability.py progression` 整理逐步、逐轴越限。`mz2603_r3_export.py --study "$d" --model "$model"` 负责导出和验证。
5. `mz2603_r3_archive.py` 依次按 inputs、baseline、training、screen、compatibility、complete-fixed、complete-new 与 final 分卷，manifest 建清单，verify-old 和 verify 验证远程副本。每卷本地创建时已完整解压逐文件校验。远端检查服务端 SHA-256、字节数、下载位置和可读性，对新权重、静态图与清单整包重下核对。

## 只从关节角复算主指标

[独立复算程序](../../scripts/mz2603_r3_fk_check.py) 逐行读取 19 个实测关节角，使用 CPU MuJoCo 对两个手腕执行正运动学，转换到 base_link。直接从冻结刺激文件取目标时刻和原始位姿。在相邻控制拍间按整数纳秒余数对实测位置做插值。计算完再与波形里的 FK 和已报指标比较。无需 GPU、策略推理或原始 MCAP。

```bash
# d 和 study 使用上一节的定义。也可以把已按清单路径还原的目录挂到 review
for cohort in fixed new; do
  study scripts/mz2603_r3_fk_check.py --study "$d" --out "$out/fk" \
    --cohort "$cohort" --groups teacher D6_R2 D6_R3 D7_R3
done
```

对于离线提取的副本，传入 `--evidence-root "$PWD/review"` 并将 `--study` 改为 `"$PWD/review/data/mz2603_unified_no_ik_gate_20261212"`。需要按清单还原输入、源波形、冻结协议、筛选结果、各组 shadow 索引和 scored 文件。参考输出在 [fk](fk)。

[选型记录](FINAL_SELECTION.json) 由 `mz2603_r3_selection.py` 在完整评测后写入。程序按保存时间、SHA-256、训练审计、完整闭环和 ONNX 校验逐项核对。其 `--pick` 和 `--rationale` 是审阅完整结果后的研究判断。完整评测前只冻结 D7 组内候选。历史 `PARENT_FREEZE.json` 中的 `protocol_sha256` 指向 `FROZEN_STUDY.json`，后者同名字段指向 `PROTOCOL.md`。

## 代码检查

本次改动的 Python 文件用 Ruff 和 ty 单独检查。全库 `make check` 会自动改写历史文件，因此在基线和候选两个隔离快照比较，工作分支不接受无关格式修改。两次 Ruff 诊断均剩 74 项，日志仅格式化跳过的文件总数不同。全库 ty 另有相同的 5 项历史诊断。见 [检查汇总](checks/qa-final.log)、[原始基线](checks/make-final-base.log)、[候选](checks/make-final-current.log)、[类型基线](checks/ty-final-base.log) 和 [类型候选](checks/ty-final-current.log)。

```bash
export MZ2603_CORRECTED_NATIVE_TEST="$d6/native/libmz2603_acceleration_executor.so"
uv run --offline --no-sync --with pytest --with rosbags python -m pytest -q \
  tests/test_mz2603_{no_ik_gate,corrected_dagger,unified_{joint,runtime,policy}}.py
ctest --test-dir "$prev/native-test-build" --output-on-failure
```

[Python 29 项](checks/pytest-final.log) 和 [原生 3 项](checks/ctest-final.log) 通过。后者使用实验机已有、与冻结原生源码匹配的 x86-64 测试构建。无需在板端复核本次仿真研究，不能据此判定真机适用。
