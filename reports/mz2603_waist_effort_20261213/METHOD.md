# MZ2603 腰部力矩奖励对照方法

## 比较问题

在其他条件不变时，只增加腰部电机反馈力矩的惩罚，是否能让 pitch 少进入仿真可信度较低的区间，同时维持双手跟踪？预先指定的比较为第 64 轮对第 64 轮。H50 是共同起点，8、16、32、48 轮仅用于定位变化。只用一个训练种子，不能据此估计跨种子方差。

## 控制范围和反馈来源

- `src/mjlab/asset_zoo/robots/mz2603/xmls/scene.xml` 给出 `Waist2_Joint` 范围 0 至 0.8 rad。XML 的 home 为 0.025 rad。每段回放使用记录的初态，PPO 训练还会按配置扰动初态。
- `src/mjlab/tasks/mz2603_distillation/detachment.py` 将关节范围与并联腰在 roll 为零时的约束取交集。`mz2603_teleop/native.py` 把范围传给加速度执行器。运行时用模型和执行器都读到 [0, 0.8]。策略仍输出 16 轴加速度，无独立的 pitch 角输出。命令受上下界约束，实测 pitch 下界为硬限制，上界为软限制，允许小幅动态越过 0.8。
- `actuators.py` 中气弹簧从约 0.000382 rad 到 0.025 rad 按 beta CDF 逐步加载，满载为每根 505.95 N。没有修改气弹簧、限位、关节增益、积分、控制步长或底层物理。0.025 只作为新统计项的边界，没有为它单独设置动作裁剪、提前结束或角度奖励。
- 每拍 5 ms 包含 5 个 1 ms 物理步。在完成物理步、刷新仿真反馈后，于分环境重置之前取一次力矩。yaw 直接读取单位传动电机的 `actuator_force`，pitch 与 roll 取 `J(q_measured).T @ [tau_left, tau_right]`。含闭环控制和前馈的合成电机输出，气弹簧力与机械限位的反力不另加到该项。模型输出的 `body_cmd.effort` 仅为前馈，不能替代反馈。这里度量电机负担，不直接度量电能。
- 新项为 `-w * ((tau_yaw/20)^2 + (tau_pitch/20)^2) / 2`。w 取 0.04，20 N·m 为归一化尺度。roll 目标恒为 0，左右电机原始力矩与 roll 只留作诊断，避免同一传动重复计费。默认 w 为 0，由 `--waist-effort-weight` 显式启用。训练日志包含每个轴的 RMS、平均绝对值、实测与命令低角度占比和正数形式的平均扣分。独立 E3 两组均使用相同的原始评分权重，额外记录未加权的逐拍代价，不参与动作选择。

## 训练与回放

原 PPO 与本轮都从 H50 起步，RSL-RL，种子 42，512 环境 × 每轮 128 拍 × 64 轮，2 epochs × 4 mini-batches。Actor 学习率 4e-7，Critic 学习率 1.5e-4，初始探索标准差 0.9，训练初始扰动概率 0.5。保留原有目标恢复、臂型、肘部、制动余量、跟踪及加速度一致性等项。独立回放不带扰动，不启用训练专用目标恢复。每个策略自行输出动作，经既有保护、执行器、内部积分和前馈控制进入独立 mjlab 物理环境。回放没有 Teacher 代打，评分文件中 Teacher 为历史参考。Test 未读。

`freeze.py` 检查两轮初始权重、采样及重置、扰动、优化器步数、每次更新和五个 checkpoint 的哈希。`scripts/mz2603_rl_waveforms.py` 校验原始波形的时钟、输入与权重哈希、积分和目标时间戳误差。`analyze.py` 另以原始 yaw/pitch 力矩逐拍复算未加权代价，与 `reward_terms` 核对。`consistency.py` 比较历史波形与重放波形，以及两次独立 H50 回放差异。

- `runs/e3/{模型}/{轨迹}.npz` 为本轮波形，`reference/runs/e3` 为同口径重放的旧模型。`PPO` 标记第 64 轮。以 `body_state[1:, 1]` 计算 0 ≤ pitch < 0.025 rad 的控制拍占比，包含起步和保护期间，每拍等权。`receipt[:, 0, 1]` 是对应的积分命令。另给出去掉每段前 1 秒、去掉保护拍的敏感性分析。
- `waist_effort_nm` 各列依次是 yaw、pitch、roll、左并联电机、右并联电机，保留符号和 N·m 单位。其第 i 行对应 `body_state_ns[i+1]`。`reward_terms` 按 `recipe.json` 中的列名解释。RMS 对每个控制拍先平方，汇总后开方。两轴合并时两轴等权。
- 每组固定 31 条与业务 29 条，各组跟踪误差按目标原始时间戳的 FK 位置计算，左右手各自按有效样本平均后再等权合并。对齐后误差另列。腰部占比使用 591,458 个控制拍，统计口径不同于末端目标采样点数。
- 以整条轨迹为最小重采样单元，配对 bootstrap 10,000 次，固定与业务分层，种子 20261213。区间只反映当前轨迹组合下的差值波动。新增的 0.005 至 0.010 rad 局部分箱为静态扫描后的诊断，不作为预设主判据。
- 静态对照从旧 Train 面板 16 段 H50 轨迹的中点取手臂命令，逐姿态保持同一组手臂关节指令及 yaw、roll，扫 22 个 pitch 值。以零速度、零加速度经原执行器生成目标位置和前馈，保持 3 秒，统计最后 0.5 秒。改变腰部会改变末端的世界位姿，因此此对照只检查仿真力矩曲线，不能代替相同目标下的完整闭环。

## 本地复核

在实验工作区根目录使用 uv。以下只读已有波形并重新汇总本地派生统计，不启动训练。原始权重和波形位于下方的实验目录。

```bash
export UV_PROJECT_ENVIRONMENT=/home/admins/mjlab_mz2603/.venv
export PYTHONPATH="$PWD/src:$PWD/scripts:/home/admins/mjlab_mz2603/artifacts/mz2603_distillation/cuda-local"
old=/home/admins/mjlab_mz2603/artifacts/mz2603_ppo_recovery_20261212
run=/home/admins/mjlab_mz2603/artifacts/mz2603_waist_effort_20261213
uv run --offline --no-sync python "$run/analyze.py" "$run" "$old"
uv run --offline --no-sync python "$run/consistency.py" "$run" "$old"
uv run --offline --no-sync python "$run/regions.py" "$run"
uv run --offline --no-sync python "$run/tables.py" "$run"
uv run --offline --no-sync python "$run/figures.py" "$run"
```

以下为本次实验执行命令记录，复现实验应单独指定全新的输出目录。复现时请先将本轮的 plan.json、freeze.py、hold_scan.py 及分析脚本复制到独立输出目录，并将 run 指向新目录。首条 PPO 命令将启动训练。

```bash
export MZ2603_REACQUIRE_DIR="$old/native/train_reacquire"
scripts/mz2603_rl.sh ppo "$run/combined" --iterations 64 --envs 512 --steps 128 --seed 42 --train-reacquire --perturb-probability 0.5 --save 8 16 32 48 64 --waist-effort-weight 0.04
uv run --offline --no-sync --with rosbags python "$run/freeze.py" "$run" "$old"
scripts/mz2603_rl.sh e3 "$run/reference/runs/e3" --frozen "$old/finalists/freeze.json"
scripts/mz2603_rl.sh e3 "$run/runs/e3" --frozen "$run/finalists/freeze.json"
scripts/mz2603_rl.sh waveforms "$run/reference"
scripts/mz2603_rl.sh waveforms "$run"
scripts/mz2603_rl.sh select "$run"
uv run --offline --no-sync --with rosbags python "$run/hold_scan.py" "$old" "$run"
```
