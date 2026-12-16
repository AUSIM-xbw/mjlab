# S01–S08 运行与复核记录

[实测报告](README.md) · [方法和口径](METHODS.md) · [运行矩阵](matrix.csv) · [自动核验数据](verification.json)

## 实际运行

2026-12-16 在 x86_64、RTX 4090 上使用实验室的 mjlab 环境。Python 3.12.3、Torch 2.14.0+cu130、MuJoCo 与 MuJoCo Warp 4.0.1、NumPy 2.5.1。uv 提示项目请求 Python 3.13，使用已有 3.12.3 环境离线执行，未改锁文件。调用经过 SHA-256 审核的原生库，无需编译或上板。版本和资产见 [manifest.json](manifest.json)。

先做双侧几何预检并固定 25 例，再单独执行 generate、smoke、replay、report。smoke 使用 S02_L20，每方 820 拍，三方完成后才跑完整矩阵。每次完整运行均使用独立目录。完成三轮完整闭环用于复核，报告只统计最终一轮的 **75 例次**，不把 smoke、复跑和 5 ms 样本计作新增试验。执行结果为 expected 75、completed 75、failed 0、blocked 0。13 次工程未达标的原因保留在 task_outcome 和 reason。

- 首轮与最终轮的 25 份输入、事件、初态、控制器、环境和两份配置相同。期间扩充了源码指纹，并将独立单例的神经推理批大小固定为 25。最终清单 SHA-256 为 `21ff9dc8fbbc2bf22f9579c09663870abfbb75f653138356dea13b516bfa0d68`。
- 三方每例首帧反馈哈希一致，重置与后继的名义积分历史检查通过。源时刻、速度有效位、首末拍、尾段与输入哈希通过检查。两份策略推理网络以及运行器 Actor、Critic 的前后指纹不变，更新次数 0。
- [原始索引](raw_index.csv) 共 186 个文件，包括 25 个输入、75 个 NPZ、75 份对应元数据、一份推理网络核验、7 个 smoke 文件及 3 个生成与回放日志。原件保存在本机 `~/mjlab_mz2603/artifacts/mz2603_standard_motion_b0_20261216/final/`。图与关键时窗已随 Git 提交，浏览无需原件。
- 由 [共享奖励函数](../../src/mjlab/tasks/mz2603_teleop/rewards.py) 算总分，另取单位权重跟踪项、独立历史与各分项贡献重构。逐拍绝对残差最大 **1.372×10⁻⁷**，含尾段自检 **4.420×10⁻⁷**，都小于冻结容差 2×10⁻⁶。尾段未纳入成绩。另有独立公式测试检查单位、符号、历史起点、失败覆盖和速度掩码。

## 可重复性

[复跑对照](repeatability.csv) 的 first 是第二轮，repeat 是正式报告的第三轮。前两轮 75 份 NPZ 逐字节相同。第二轮与第三轮有 74/75 相同。唯一不同的是 **S08_100mm 的 A1**。两轮原始动作、执行回执和 IK 记录完全相同，反馈从 1.190 s 开始有微小差异，无法仅凭日志确定成因。

| 最大绝对差或均值变化 | 两轮对照 |
|---|---:|
| 关节位置最大绝对差 | 8.345×10⁻⁷ rad |
| 关节速度最大绝对差 | 2.651×10⁻⁵ rad/s |
| 腰力矩最大绝对差 | 0.005173 N·m |
| 左手同步误差均值 | 100.004023 → 100.004000 mm |
| 主窗 B0 每拍均值 | 0.9357103776 → 0.9357104169 |

用相同代码重新评分。两轮 75 次任务判定和 75 对完整 B0、共同八项的判断逐行相同。两轮 A1 都未接纳此例的 601 个目标包。表中的 max_abs_body_state、max_abs_receipt 为数组跨列最大绝对差，列量纲不同，不能作为物理指标。

[单例对照](single_case.csv) 比较 S02_R20 单例和 25 例批回放。初次用每个 Actor 一行推理，首拍最大差仅约 4.23×10⁻⁶ rad/s²，H50 后续最大关节位置差达到 0.01616 rad。固定单例推理批大小后，只复制当拍观测并取对应的一行输出，不共享物理状态。复查三方状态、原始动作与回执逐元素相同。仅 A1 锁定的 roll 力矩有 2.22×10⁻¹⁶ N·m 的差异，B0 所用 yaw、pitch 一致。

## 复核命令

在仓库根目录执行。只检查提交的轻量证据可用第一组命令。加上 `--raw` 会核验本机原件。另用 `--compare EARLIER_RUN` 会把两次回放逐数组的对照写入指定报告目录的 repeatability.csv。

```bash
export UV_PROJECT_ENVIRONMENT="$HOME/mjlab_mz2603/.venv"
export UV_OFFLINE=1 UV_NO_SYNC=1
R=reports/mz2603_standard_motion_b0_20261216
uv run python scripts/mz2603_standard_verify.py "$R"
```

```bash
A="$HOME/mjlab_mz2603/artifacts/mz2603_standard_motion_b0_20261216"
uv run python scripts/mz2603_standard_verify.py "$R" --raw "$A/final"
scripts/mz2603_rl.sh standard score "$A/final" --out "$(mktemp -d)"
```

核对通过 75 份回放、384 个奖励窗口、75 对差分和 14 份三方同步图表。全量工程表 3,297 行，奖励表 3,840 行，事件表 1,938 行。独立重算使用本轮保存的实测状态和回执，无需启动新仿真。

## 测试与配方

以下为 Bash 命令。测试工具取自已有的开发环境，`PYTHONPATH` 始终优先使用本次提交源码。两个别名分别仅导出配置，均与 [b0_recipe.json](b0_recipe.json) 字节一致，SHA-256 为 `fcf0116a9687b15f53154b26ceb2a6a6092170240e265cfa7f5e97065c79029d`。导出在创建环境之前返回。

```bash
export PYTHONPATH="$PWD/src:$PWD/scripts:$HOME/mjlab_mz2603/artifacts/mz2603_distillation/cuda-local"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
OUT=$(mktemp -d)
for recipe in B0 K00
do
  uv run --with rosbags python scripts/mz2603_rl_train.py "$OUT/$recipe.json" \
    --iterations 0 --reward-recipe "$recipe" --export-reward-only
  cmp "$OUT/$recipe.json" "$R/b0_recipe.json"
done

export UV_PROJECT_ENVIRONMENT="$HOME/mjlab_mz2603/artifacts/worktrees/mjlab_unified_dagger_diagnosis_20261211/.venv"
T=src/mjlab/tasks/mz2603_teleop
files=(scripts/mz2603_{standard_*,rl_standard,rl_train}.py "$T"/standard_motion/ "$T"/{commands,b0}.py tests/test_mz2603_standard_motion.py)
bash -n scripts/mz2603_rl.sh
uv run ruff format --check "${files[@]}"
uv run ruff check "${files[@]}"
uv run ty check --python "$UV_PROJECT_ENVIRONMENT" "${files[@]}"
uv run --with rosbags pytest -q tests/test_mz2603_{standard_motion,teleop,target_buffer,validation68,teacher_a1}.py
```

- **57 passed，1 warning**。警告来自已有的 TorchScript 弃用提示。覆盖常量、匀速、时移、角度与四元数、周期歧义、近停、换向、超调、再次出带、历史隔离、无效位与失败替代。另测了 synthetic 来源隔离及原有回放契约。
- [独立 2 mm 测试](../../tests/test_mz2603_standard_motion.py) 的静差及 4 Hz 圆周运动位置项均约 0.97894，差分手速分别为 0 和 50.23 mm/s，位置项与线速度项之和分别为 1.05894 和 1.05673。此处速度指线速度，未加入关节加速度惩罚。
- Shell 语法、16 个 Python 文件的 Ruff 格式、lint 与 ty 检查通过。仓库级检查仍有基线问题，记录如下。

## 仓库级检查

`make check` 会批量改写文件。分别用 `git archive 41efeb4` 与 `git archive "$(git write-tree)"` 导出到临时目录，进入各自副本并将 PYTHONPATH 指向副本的 src 与 scripts，运行 `make check` 和 `uv run ty check --output-format concise`。未把自动修复写回工作树。

| 检查 | 基线与本次结果 |
|---|---|
| make check | 两边各格式化 77 个既有文件，Ruff 检出 160 项，副本内自动修复 86 项，余下 74 项相同，停止于 format。其余问题位于 controller-ik-source 和 tests/test_mz2603_unified_policy.py |
| 独立全库 ty | 两边相同的 7 项。2 项为开发环境未额外加载 rosbags，3 项在 unified/model.py，2 项在 test_mz2603_unified_policy.py |

全库检查未通过，变更文件没有新增诊断。未运行全库测试、整套 Validation68、独立 Test 或硬件验证。此次只评估合成仿真任务，既有模型、控制器、训练数据和权重保持不变。
