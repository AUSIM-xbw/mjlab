## 复现与原始证据

本地实验目录为 `/home/admins/mjlab_mz2603/artifacts/mz2603_ppo_smooth_20261213`，实际存储在 `/data/mz2603_ppo_smooth_20261213`。本报告、交互对比页和 CSV 可以单独阅读。大型文件、原始代码快照、具体输入和本机开发环境均为本地依赖。外部基线、仿真器和轨迹保留原位置，冻结记录包含原文件的身份。未将本地目录作为远程发布地址。

| 路径 | 实际内容 |
|---|---|
| `plan.json`、`criteria.md`、`experiments.md` | 开始时冻结的预算和审阅标准，逐次记录的改动动机及失败 |
| `training/<训练名>/` | 展开配置、初始化和随机种子、逐轮指标、优化器、检查点和可用的冻结参数清单。每轮记录实际采样先后顺序与扰动 |
| `logs/<训练名>.log`、`source/<训练名>.tgz` | 第二行是当时实际传给启动器的参数，源代码快照保存该次的实现。重复参数以运行时 `config.json` 的最终值为准 |
| `source/review-source.tgz`、`source/train_reacquire/observer.so` | 冻结本次复核时的工作区相关代码、配置和测试共 158 个文件，另存全部 59 个训练配置共同使用的恢复观察库。见[文件级哈希和 Git 基线](review-source.json)。实际训练内容以各次源码快照为准 |
| `analysis/checkpoints_final/`、`analysis/final_exposure/` | 全部检查点核对、实际采样重建、源文件哈希、各环境起点和截断情况 |
| `groups/<批次>/` | `audit.json`、`finalists/freeze.json`、旧脚本 `selection.json`、`wave_audit.json`、平稳性和额外诊断。旧脚本的 `promoted` 仅指该批次旧门槛 |
| `groups/<批次>/runs/e3/recipe.json` | 各模型、目标包路径、哈希和执行环境。配套 `scores/{fixed,new}.json` 为源时间评分，`scores/<ID>.npz` 为逐事件误差 |
| `groups/<批次>/runs/e3/<模型>/<ID>.npz` | 决策时钟、实测状态和状态时钟、原始和请求加速度、四行执行回执、保护、限位、接触和腰部实际力矩。相邻 JSON 含积分一致性和文件哈希 |
| `groups/<批次>/research_only/<模型>/` | 仅研究用的权重和固定 1×384 输入 ONNX、归一化数组、宿主文件、执行器、校验样本、`contract.json` 和该批次旧规则选型。若旧选型与目录名不同，模型身份以目录及合同权重哈希为准 |
| `sparse/`、`endurance/`、`teacher_replay/` | 稀疏输入、长时压力测试、Teacher 反馈估计分别保留 |
| `tools/`、`analysis/`、`motion/`、`animation/` | 全部本地审计工具、原始统计、叠加波形、三维对比。目录中包含开发时中间核对结果，以本报告对应的最终清单为准 |
| `decision.json`、`ARTIFACT_MANIFEST.json` | 补充长时评测前的选择记录和封存后的逐文件 SHA-256。完整性清单只覆盖本次实验目录，外部基线和输入另查各自冻结记录 |

**只读核对与重新评测**。以下命令从 mjlab 工作树根目录执行。仅最后一行启动独立闭环回放，需本机 CUDA 环境。回放要求新建目录，原有结果保持不变。

```bash
A=/home/admins/mjlab_mz2603/artifacts/mz2603_ppo_smooth_20261213
cat "$A/decision.json"
cat "$A/analysis/checkpoints_final/verification.json"
cat "$A/analysis/final_exposure/receipt.json"
bash "$A/tools/hash.sh" check report/ groups/joint/research_only/J02_288/
bash reports/mz2603_ppo_smooth_20261213/replay.sh joint /data/mz2603_replay_joint_01
```

`hash.sh check` 指定前缀时，仍核对清单内全部相对路径和字节数，随后重算选定前缀的哈希。去掉前缀会重读本轮所有文件。回放脚本读取冻结的模型清单，不会重新拟合或导出权重。切换批次名即可重放各组。对多环境 CUDA 物理仿真不承诺每一位浮点数一致。

如需复现实验配置，可只读查看一次训练的完整启动行和展开参数。

```bash
sed -n '1,2p' "$A/logs/J02.log"
cat "$A/training/J02/config.json"
cat "$A/groups/joint/finalists/freeze.json"
```

训练日志中的目标输出目录已经存在。新实验必须另用空目录，保留历史文件。原始命令的环境设置可在 `tools/env.sh` 和 [项目启动器](../../scripts/mz2603_rl.sh) 核查。本轮使用本地已有的 CUDA 环境，PyTorch 2.14.0+cu130、RSL-RL 5.5.2、RTX 4090，复用 Python 3.12 环境，uv 会提示与项目要求 3.13 不同。ONNX Runtime 使用本地兼容的 CPU 版本。未修改系统解释器。

如需核验整个已封存的本地实验目录，可从工作树运行下列命令。它会重新读全部文件，耗时取决于磁盘速度。另有 `--reuse-second-pass` 选项，仅在本机文件设备、inode、大小、修改时间及状态变更时间都未变化时复用独立的第二次读取结果。换机后默认走完整重读。封存清单排除自身。报告目录下的 `seal.json` 是封存完成后独立生成的核查回执。

```bash
uv run --offline --no-sync python reports/mz2603_ppo_smooth_20261213/verify.py "$A"
```

训练源码快照、环境配置和模型保存在本机。核验脚本同时检查训练步数、优化器、输入划分、逐条物理波形与清单之间的哈希绑定。外部基线、输入和独立复现另存清单。对方需要复制整个实验目录和对应外部资产后才能异机复跑。研究权重目录中的 `policy.onnx` 只接受与本次宿主完全一致的 384 维观测。不能直接输入 14 维双手目标。部署前还要复核宿主、执行器和目标板的数值与时序。

### 实际复现结果

从这份说明中的 `replay.sh` 在独立空目录完整重放 joint 组。13 个权重 × 60 条录制共 7,688,954 拍。与之前归档对比，780 个波形文件中 702 个 SHA-256 完全相同。按相同的目标原始时间戳重新评分后，13 个模型、两组的同步位置均值变化最大 0.00543 mm，逐轨迹双手均值变化最大 0.14668 mm。J02_288 的组均值变化为 −0.000814 / +0.000181 mm，单条最大变化为 0.02680 / 0.00669 mm。旧脚本的每个通过和失败项保持一致，自动选出的仍是 J01_192。这与按六维评审留用 H50 的结论无冲突。

本次独立复现使用 `/home/admins/mjlab_mz2603/artifacts/mz2603_ppo_smooth_20261213_replay_joint`，另有 `REPLAY_MANIFEST.json`，记录 1,670 个文件和逐项哈希。[复现回执](replay_receipt.json) 绑定清单和脚本 SHA-256。[每条差异](replay-joint-trials.csv)保留原始文件与复跑文件的哈希。原始评分没有被新结果覆盖。

