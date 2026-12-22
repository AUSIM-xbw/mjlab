# P01-B · A2 示范与 P2 闭环

[统计口径](METHODS.md) · [本批报告](../../reports/mz2603_p01_b_20261222/README.md) · [A2/P2 基础环境](../a2/README.md)

本目录在已验收的 A2/P2 入口上运行 2 小时合成轨迹正式实验。原始数据、可恢复检查点、原生库及逐拍波形由训练机保管。公开仓库仅含代码与汇总结果。

## 运行依赖

复用 A2/P2 复评环境和 P01 缓存。环境变量 `Z`、`P01`、`RUN`、`BENCH` 分别指向 A2/P2 根目录、P01 根目录、pilot06 根目录和 Benchmark V1.0.2 根目录。使用已验收的 `MZ2603_PHYSICS=P2`、P2 资产、A2 原生构建树及相同依赖。`contract` 需要执行器 CMake 对象和链接命令。`PYTHONPATH` 应包含仓库的 `scripts`、`src` 和训练机依赖。使用 `uv run` 启动，临时虚拟环境的绝对路径无需复用。

下列命令使用新建空结果目录 `PB`。运行前先加载验收环境。`audit` 会校验输入及创建本轮特征缓存，`gate` 会写正式初值。恢复时只在已有结果目录接续对应的训练或评测命令，保留现有的缓存、初值及采样记录。

```bash
export PB="$(mktemp -d /data/mz2603_p01_b_XXXXXXXX)"
mkdir -p "$PB"/{cache,checks,models,logs,review/config}
p01b_run() {
  uv run --offline --no-sync --with rosbags python -u -m "p01b.$1" "${@:2}"
}
p01b_run audit
p01b_run contract
p01b_run sampling
p01b_run gate
p01b_run train BC
p01b_run train BCplus
for group in N0L0 N0L1 N1L0 N1L1; do
  p01b_run collect "$group" 1
done
p01b_run train DA --until 8704
p01b_run round_two --proof
p01b_run round_two
p01b_run train DA
p01b_run val
p01b_run evidence
p01b_run probe_cases
p01b_run online
```

四组共享 BC 顺序，两个续训分支读取本组相同的 BC-8192 文件。`train DA` 从已保存端点或最近的训练状态继续，轮次和 Adam 状态随检查点保存。`train` 还接受单组参数，如 `train DA N1L1 --until 8704`。遇到没有有效标签的整轮应保留最近端点并跳过该组对应更新。

## 固定评测

串行 `replay` 和并行 `fleet` 使用相同学生入口，每个输入有独立的执行器、历史、目标缓存和物理状态。并行时仅把不同场景送到同一个 P2 批次，每个网络仍独立推理。以下命令使用 Bash 数组以免更改模型顺序。`fleet --proof` 需要首个端点的标定波形，先逐字段核对，再启动批量回放。已完成端点可直接用于后处理。

```bash
quick=(N0L0-BC-{2048,4096,6144} {N0L1,N1L0,N1L1}-BC-{1024,2048,4096,6144} {N0L0,N0L1,N1L0,N1L1}-BCplus-{8704,9216})
later=({N0L0,N0L1,N1L0,N1L1}-BC-8192 {N0L0,N0L1,N1L0,N1L1}-DA-9216 {N0L0,N0L1,N1L0,N1L1}-DA-8704)
p01b_run replay N0L0-BC-1024
p01b_run fleet --proof N0L0-BC-1024
p01b_run fleet "${quick[@]}"
p01b_run fleet "${later[@]}"
p01b_run preview
p01b_run score references N0L0-BC-1024 "${quick[@]}" "${later[@]}"
p01b_run overview
p01b_run contrast
p01b_run panels
```

`preview` 是 C6 诊断，独立于 2,032 次回放。`score references` 读取三套冻结参考，学生与 A2 重新对齐到共同源拍。`contrast` 进一步计算按网络、监督项、续训分支以及四方二次差分配对的指标。用于重算的每拍中间数组写入 `PB/scores`，轻量表格在 `PB/review`。正式运行使用的命令、并发批次、代码指纹、导出清单及异常恢复记录见交付包。

## 检查与导出

生成代表窗和教师越界清单后在同一环境执行以下命令。

```bash
p01b_run figures
p01b_run verify --training
p01b_run verify
```

`verify --training` 逐步核对优化更新、采样顺序、Val 掩码计数、初值和收集记录，复核三套历史参考的数值，并记录本地资产路径和 SHA-256。`verify` 核对固定任务清单、原始输入摘要、模型摘要、时延缺失处理、案例表和每份回放文件的 SHA-256。输出分别为 `review/local/training.json` 和 `review/local/checked.json`。轻包另含运行日志、启动脚本、验证结果与按相对路径生成的校验清单。所有 `*.csv.gz` 均为压缩 CSV，空值表示无可用结果。
