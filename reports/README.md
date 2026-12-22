# MZ2603 实验归档 · 2026-12-22

[代码与实验约定](../AGENTS.md) · [独立 A1 教师](../teacher_a1/README.md) · [PPO 奖励对照](../docs/mz2603_ppo_reward_comparison.md) · [下载模型、日志和动画](https://github.com/AUSIM-xbw/mjlab/tree/9c9c13678ec1d511e690862bc2561e33a5e315ed)

## A2 与 P2 离线复评

[汇总报告](mz2603_a2_p2_20261222/README.md) · [A2 教师](../teacher_a2/README.md) · [P2 资产](../configs/mz2603_p2/) · [复现步骤](../scripts/a2/README.md)

同环境 Benchmark、Validation68、标准动作、Train68、06 Pilot、P01-A 及 T02–T06 历史配对。原有 A1 与 P1 保留。

## Validation68 整机与双腕复评

[A1、H50、Mirror_288 独立闭环](mz2603_validation68_review_20261216/README.md) · [离线整机回放](mz2603_validation68_review_20261216/index.html) · [下轮复用命令和口径](mz2603_validation68_review_20261216/METHODS.md)。本轮 204 次闭环重跑，包含 68 条三机重叠概览、12 个逐拍片段和全量事件索引。下方历史表保留原始发布值。

## 合成标准运动评测

[S01–S08 与 B0 打分](mz2603_standard_motion_b0_20261216/README.md) · [逐例证据](mz2603_standard_motion_b0_20261216/cases.csv) · [逐对排序](mz2603_standard_motion_b0_20261216/pairwise.csv)。25 个合成子例独立于 Validation68，仅用于固定权重仿真和离线评分。

## 当前评测

Validation68 使用 67 份录制中的 68 段双手遥操轨迹。50 Hz 原始目标按位置线性插值、姿态四元数短弧插值到 200 Hz。控制器各自独立闭环，以下主指标在原始目标时刻统计，以 base_link 为参考系。时延按段、按手估计。

| 控制器 | 同时间戳位置误差 mm | 同时间戳姿态误差 ° | 时延 ms | 对齐后位置误差 mm | 对齐后姿态误差 ° | 原始表格 |
|---|---:|---:|---:|---:|---:|---|
| Teacher A0 | 33.246 | 5.824 | 47.897 | 11.997 | 1.989 | [12 月 14 日三方复评](mz2603_buffer68_20261214/evidence/tracking.csv) |
| H50 | 31.665 | 5.814 | 46.110 | 11.573 | 2.136 | [逐手数据](mz2603_buffer68_20261214/evidence/hands_zh.csv) |
| PPO Mirror_288 | 28.574 | 5.398 | 40.765 | 12.235 | 2.423 | [逐段数据](mz2603_buffer68_20261214/evidence/tracks_zh.csv) |
| Teacher A1 · 4992b2d9 | 32.614 | 5.778 | 47.934 | 10.833 | 1.900 | [12 月 15 日单独复评](mz2603_teacher_a1_union_20261215/evidence/comparison.csv) |

[三方复评报告](mz2603_buffer68_20261214/README.md)和[68 段回放](https://github.com/AUSIM-xbw/mjlab/tree/9c9c13678ec1d511e690862bc2561e33a5e315ed)中的教师为 **A0**。Mirror_288 的同步位置误差最小，A1 在按时延对齐后的位置误差最小。表中 A1 来自后一日的独立评测。

### 教师版本

- **12 月 14 日 A1** 使用 IK `bf72de4d`，871,224 次求解中有 45,983 次无解。见[无解统计](mz2603_teacher_a1_20261214/evidence/ik_diagnostics.csv)、[固定反馈消融](mz2603_teacher_a1_20261214/evidence/ik_ablation.csv)和 [790000 目标与教师回放](mz2603_teacher_a1_20261214/diagnose/A1/replay-790000-target/Teacher-A1-790000-Target.html)。
- **12 月 15 日 A1** 使用 IK `4992b2d9`，680,727 次精确解、190,497 次近似解、0 次无解。[逐段比较](mz2603_teacher_a1_union_20261215/evidence/tracks.csv)和[评测包清单](mz2603_teacher_a1_union_20261215/release/manifest.json)对应当日 URDF，腰部 yaw 范围为 ±0.5 rad。
- **最新独立版** 见 [teacher_a1](../teacher_a1/README.md)。源码与使用说明取自 `teacher-acceleration` 的 `9283064`，目录 Git tree 为 `b32ff2bb40fa095f2153d62f040796b3f96bcf64`。独立版 URDF 的腰部 yaw 已改为 ±1.04719755 rad。归档时重新编译并验证了 12 拍接口调用，未用这份 URDF 重跑 68 段。训练仓库内的[教师适配代码](../src/mjlab/tasks/mz2603_distillation/teacher.py)与[腰部采样配置](../configs/mz2603_teacher_a1/analytic_ik_service_node.yaml)同时保留。

## 实验路线与证据

| 阶段 | 主要问题 | 报告与记录 |
|---|---|---|
| 早期蒸馏 | IK + MPC 监督、阶段性训练和物理闭环 | [研究报告](mz2603_policy_distillation/REPORT.md) · [Stage 3](mz2603_policy_distillation/STAGE3_REPORT.md) · [R8 与 16 个模型的历史归档](mz2603_policy_distillation/stage3_review/README.md) |
| Unified Policy | 全量 BC、联合 DAgger、Loss 消融与选型 | [全量 BC](mz2603_unified_full_bc/FINAL_REPORT.md) · [联合训练](mz2603_unified_joint_dagger/FINAL_REPORT.md) · [D6](mz2603_corrected_d6/FINAL_REPORT.md) · [D7](mz2603_no_ik_gate/FINAL_REPORT.md) |
| 200 Hz 蒸馏 | 时序输入、纯 MLP、闭环和可部署性 | [C32](mz2603_timed_policy/README.md) · [H50](mz2603_pure_mlp/README.md) · [训练配置与曝光](mz2603_pure_mlp_20261212/training/H50) · [H50 跟踪复核](mz2603_h50_tracking_review_20261212/recordings.csv) |
| RSL-RL | 环境一致性、吞吐量、早期 PPO | [Phase 0](mz2603_rl_phase0/README.md) · [初期训练](mz2603_rl_20261212/README.md) · [稳定性诊断](mz2603_stability_review_20261212) |
| 强化学习 | 长轨迹恢复、腰部反馈力矩、平稳性 | [恢复消融](mz2603_ppo_recovery_20261212/README.md) · [腰部实验](mz2603_waist_effort_20261213/README.md) · [平稳性研究](mz2603_ppo_smooth_20261213/README.md) · [59 组训练记录](mz2603_ppo_smooth_20261213/training) |
| 旧评测协议 | 固定 31 段与业务 29 段上的筛选 | [218 个候选](mz2603_ppo_review_20261214/evidence/screen_218.csv) · [J02_288 选择记录](mz2603_ppo_review_20261214/evidence/selection.json) · [双臂诊断](mz2603_arm_diagnostic_20261214/summary.csv) |
| 镜像奖励 | 沿用已选 PPO 流程，右臂按左臂标准镜像 | [训练配置](mz2603_mirror68_20261214/training/Mirror/config.json) · [320 次更新](mz2603_mirror68_20261214/training/Mirror/metrics.jsonl) · [训练审计](mz2603_mirror68_20261214/evidence/training_audit.json) · [12 个检查点](mz2603_mirror68_20261214/evidence/checkpoints.csv) |
| 目标缓存 v2 | 固定权重复评，核对目标时间窗口 | [差异诊断](mz2603_mirror68_20261214_gap_review/README.md) · [缓冲一致性](mz2603_buffer68_20261214/qa/buffer_parity.json) · [修正前后](mz2603_buffer68_20261214/evidence/before_after.csv) |

镜像奖励训练沿用当时的观测实现，选定第 288 步后再使用目标缓存 v2 复评。旧的 60 段、缓存修正前的 68 段与当前 68 段分开解读。归档没有启动训练、重新选模或解封 Test。

## 下载与校验

普通 Git 分支 `experiment/mz2603-ppo-a1-20261216` 存放代码、报告和直接可读的训练记录。配套附件使用没有共享提交历史的 `artifacts/mz2603-ppo-a1-20261216` 分支。使用普通 Git 即可获取实际文件，无需 LFS。下面的命令将两个分支下载到不同目录。

```bash
url=https://github.com/AUSIM-xbw/mjlab.git
git clone --depth 1 --single-branch -b experiment/mz2603-ppo-a1-20261216 "$url" mjlab-run
git clone --depth 1 --single-branch -b artifacts/mz2603-ppo-a1-20261216 "$url" mjlab-assets
(cd mjlab-run && sha256sum -c reports/SNAPSHOT_SHA256SUMS)
(cd mjlab-assets && sha256sum -c ARCHIVE_SHA256SUMS)
uv run --no-project mjlab-run/reports/verify_mz2603_archive.py mjlab-assets
cat mjlab-assets/experiments/mz2603_20261216/replay68/MZ2603-68.html.gz.part-* | gzip -dc > MZ2603-68.html
echo '214a3c698c8f450592180f1496e1a0917e988067660348683e6edd98a28a87cf  MZ2603-68.html' | sha256sum -c -
```

- [新增运行文件索引](RUN_FILES.csv.gz) 收录 22 个实验目录的 31,053 份原始记录。`branch` 和 `stored_as` 指定下载位置，`member` 是原实验目录中的相对路径。校验程序逐项核对原始大小与 SHA-256，包括压缩包里的成员。
- [本次提交文件校验表](SNAPSHOT_SHA256SUMS) 覆盖相对 `4504661` 新增和变更的常规文件，排除自身和符号链接。附件以 [ARCHIVE_SHA256SUMS](https://github.com/AUSIM-xbw/mjlab/blob/9c9c13678ec1d511e690862bc2561e33a5e315ed/ARCHIVE_SHA256SUMS) 为准。历史清单中的绝对路径和哈希保持实验时的记录。
- [关键权重](https://github.com/AUSIM-xbw/mjlab/tree/9c9c13678ec1d511e690862bc2561e33a5e315ed/experiments/mz2603_20261216/checkpoints)包括 C32、H50、J02_288 和 Mirror_288。H50 的 `selected.pt` 是蒸馏检查点，`initial_h50.pt` 对应 RSL-RL 初始策略。复评使用的 [H50 与 Mirror_288 ONNX 包](https://github.com/AUSIM-xbw/mjlab/tree/9c9c13678ec1d511e690862bc2561e33a5e315ed/experiments/mz2603_20261216/bundles)分别带有运行依赖、归一化参数、契约和一致性样例。
- 归档保留已有结果和复现脚本。原始实机数据、训练集、完整物理波形、其余中间权重及缓存未随本次上传。历史脚本中的实验机路径需要按实际安装和数据位置配置。
