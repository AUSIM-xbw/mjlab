# MZ2603 P01-A 开发入口

> 本页记录原始 A1/P1 步骤，使用[保留的 P1 版本](https://github.com/AUSIM-xbw/mjlab/tree/a4563cdb43389ca57794bb82d4b1719f72e80515)。当前分支的 A2/P2 复评见 [A2 运行说明](../a2/README.md)。

使用与 06 同机的 x86_64 P1 标称仿真。入口读原始 06 快照、波形、V1.0.2 清单和共享库。
必须将 `P01` 指向独立输出目录。`PILOT06`、`BENCH` 和 `MZ2603_LAB_HOME` 及 `T03` 指向原实验目录。
实验代码使用 `scripts/p01.sh` 指定的 06 环境和 CUDA 版本，开发检查使用项目开发环境。

## 开发验收

在工作树根目录按下列顺序执行。`P01` 指定本次运行的目录，复现时用另一个新目录。
`audit` 逐项核对签名、输入、波形和 06 标签。`prepare` 逐轨迹顺序生成样本，约需 3.5 GiB。
`plant` 捕获冻结教师拒绝超限回执的契约反例。其余命令均限开发验收。

```bash
export P01=$(mktemp -d ${TMPDIR:-/tmp}/mz2603_p01_a_XXXXXXXX)
scripts/p01.sh audit
scripts/p01.sh prepare
scripts/p01.sh plant
scripts/p01.sh tests
scripts/p01.sh examples
scripts/p01.sh causality
scripts/p01.sh fits
scripts/p01.sh independence
scripts/p01.sh limits
scripts/p01.sh train smoke
scripts/p01.sh evaluate smoke
scripts/p01.sh evidence
scripts/p01.sh package
```

## 时序与文件

- `flags/<id>.npz` 保存原始跟踪、精确、逐轴原因和工程标记。`features/<id>.npz` 保存输入、训练轴、双手和分层掩码。`features/<id>.npy` 每行按 514 个观测、16 个物理请求和 2×6×9 个 Jacobian 分量排列。缺失值为 NaN。真实请求零值保留。
- 名义 q/v 起点与上一拍实际采用加速度取自学生回执。决策 k 使用反馈 k 和已到达包。全部 06 和 V1 输入已核对为逐 5 ms 同拍可用。接口只接受该网格。实测 FK、空间速度、名义 FK 和 Jacobian 均依 P1 的固定基座和 Arm09 原点求得。
- 当前窗不足 6 帧时不送网络。开始于 k=5，段首最多左补 3 帧。相邻源跳变门限 22.5 mm，另检查可信目标 90 mm 和 30°。缺一手时沿用已锁定的手，没有历史时用初始 FK。状态和回执历史不跨案例。已启动后缺口先在有剩余预览时制动，预览耗尽后固定位置、速度和加速度清零，保留前馈。
- `review/scale.json` 在 Train 可采样原始拍定标。q 按限位中心、半幅，v 按静态速度上限，a 按 120，位置按米，Rot6D 按列。双手线、角速度用向量模长 RMS，各设 1e−4 下限。动作 9 组下限 0.10。任务尺度用解码后物理量，单手有效时按该手计。验证集不参与。
- `review/val.csv` 和 `review/denominators.csv` 的分层允许交叠。静止和慢移沿用 06。启动取开始运动后 40 拍，换向取双手 mm、度后向增量拼接向量内积小于 −1e−11 起的 10 拍。动态为有运动且非慢移，显著变化为当前请求与上拍采用量的 16 轴 RMS 差至少 1 rad/s²。所有分层仅用于测量。
- `run` 只用独立 `integrate`。冻结 A1 每次按 k−5 的播放钟查询，名义起点核对精度 1e−10。若暂时漏查，在新的教师上下文按序重放同一真实反馈和历史学生回执。若教师拒收超自身上限的真实回执，后续无法复原正确历史，该轨迹后续停止标注，学生继续。详见 `review/independence.csv`。不要将这种缺失填成零标签。

## P01-B 命令接口

以下命令留给正式执行稿。当前仅验证过短配置和参数解析。默认 FP32、AdamW、0.01 衰减、余弦调度、批量 2,048。
默认候选学习率 3e−4、λJ 0.30 和两轮次序可在执行前评审。`--group` 支持 N0L0、N0L1、N1L0、N1L1 或 all。
`--arm` 支持 base、BC、DA 或 both。正式评测用模型端点、归一化、计划、清单摘要隔离输出。
快速集包含 8 次标定和 16 个测试案例，完整集包含 8 次标定和 162 个测试案例。

```bash
scripts/p01.sh train formal --group all --arm both --lr 0.0003 --lambda-j 0.30
scripts/p01.sh train resume --group N0L1 --arm DA --lr 0.0003 --lambda-j 0.30
scripts/p01.sh evaluate quick --checkpoint "$P01/formal/N0L1/base/end.pt"
scripts/p01.sh evaluate full --checkpoint "$P01/formal/N0L1/DA/segment2.pt"
```

`base/end.pt` 为第 8,192 步。每分支继续 512+512 步，`segment1.pt`、`segment2.pt` 为累计 8,704 和 9,216 步。
`latest.pt` 每 128 次有效更新和分段结束保存。序号为 manifest 行序 × 4,000 + k，CPU 独立生成器有放回抽样。
DA 每轮先冻结网络，按 roster 采集全部入选案例，汇总后再更新。批次顺序为 BC、当轮、上轮。
轮次目录内有权重摘要、逐拍证据、索引和训练数组。恢复时沿用原根目录、配置和缓存。
一次未完成的采集从该轮冻结快照重新执行，不从仿真子步续跑。开发权重及优化器随临时目录销毁。
