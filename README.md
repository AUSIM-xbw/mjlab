# MZ2603 实验附件 · 2026-12-16

配套 [实验代码与报告](https://github.com/AUSIM-xbw/mjlab/tree/experiment/mz2603-ppo-a1-20261216/reports)。这个独立分支存放实际文件，使用普通 Git 即可下载。

| 目录 | 内容 |
|---|---|
| [checkpoints](experiments/mz2603_20261216/checkpoints) | 早期 C32、H50 蒸馏权重、H50 在 RSL-RL 里的初始权重、J02_288 与 Mirror_288 |
| [bundles](experiments/mz2603_20261216/bundles) | H50 与 Mirror_288 的 68 段复评包，含 ONNX、归一化参数、观测库、执行器和一致性样例 |
| [A1_standalone](experiments/mz2603_20261216/A1_standalone) | 按实验分支 teacher_a1 源码构建的 x86_64 动态库。配套 URDF 的腰部 yaw 上下限为 ±1.04719755 rad |
| [A1_validation68](experiments/mz2603_20261216/A1_validation68) | 12 月 15 日实际评测用的教师、执行器、配置和哈希，使用当时的 ±0.5 rad URDF |
| [reports](reports) | 较大的压缩日志和逐段结果。小型记录及完整索引在实验分支 |
| [replay68](experiments/mz2603_20261216/replay68) | 12 月 14 日的 68 段三方回放，比较 A0、H50 与 Mirror_288 |

下载本分支后，在根目录执行以下命令校验所有附件并还原单文件动画。

```bash
sha256sum -c ARCHIVE_SHA256SUMS
cat experiments/mz2603_20261216/replay68/MZ2603-68.html.gz.part-* | gzip -dc > MZ2603-68.html
echo '214a3c698c8f450592180f1496e1a0917e988067660348683e6edd98a28a87cf  MZ2603-68.html' | sha256sum -c -
```

原始实机录制、训练集、逐拍物理波形和其余训练中间权重保留在本地。ONNX 包用于实验复核。独立教师的依赖、配置和调用方式见[教师使用说明](https://github.com/AUSIM-xbw/mjlab/blob/experiment/mz2603-ppo-a1-20261216/teacher_a1/README.md)。
