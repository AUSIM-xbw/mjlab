# MZ2603 P02 数据生产

本目录只运行仿真、数值统计和本地浏览。基础示范调用 A2 的原生执行器。纠偏窗口调用 P01-B 验收的学生执行器，每个控制周期重新查询 A2，提交各支自己的真实回执。所有步骤均可在没有学生网络的情况下执行。

## 运行环境

在具备 A2、P2、P01-B 和 Benchmark V1.0.2 验收资产的机器上运行。先加载 P01-B 的只读输入环境，设置一个全新的数据根。环境中的 `Z`、`PB`、`RUN`、`P01`、`BENCH`、`T03`、`W`、`M`、`H` 分别指向 A2/P2、P01-B、旧 06、旧 P01、固定开发集、T03、验收工作树、项目和共享资产。保留验收环境的动态库路径、CPU 线程设置和 P2 Mesh 路径。不得运行历史训练入口。

```bash
export P2W="$PWD"
source "$PB/env.sh"
cd "$P2W"
export P02="$(mktemp -d /data/mz2603_p02_XXXXXXXX)"
export PYTHONPATH="$P2W/scripts:$W/scripts:$W/src:$H/mz2603_distillation/cuda-local"
export X="$P2W/scripts/p02"
mkdir -p "$P02"/{review,logs,source,build}
date -Is > "$P02/begin"
git rev-parse HEAD > "$P02/source/base"
p02_python() { uv run --offline --no-sync --with rosbags python -u "$@"; }
mj="$(p02_python -c 'import mujoco, pathlib; print(pathlib.Path(mujoco.__file__).parent)')"
g++ -O3 -std=c++17 -fopenmp -shared -fPIC "$X/fork.cpp" -o "$P02/build/fork.so"
g++ -O3 -std=c++17 -shared -fPIC -I"$mj/include" "$X/projection.cpp" "$mj"/libmujoco.so.* -Wl,-rpath,"$mj" -o "$P02/build/projection.so"
```

`fork.cpp` 只负责独立原生上下文的并行调度和时轴核对。`projection.cpp` 调用与 P01 相同的 MuJoCo 几何 Jacobian，每个统计分片独立对照 Python 实现。两者均在数据根编译。

## 独立核验与分批生产

```bash
p02_python -m p02.bank
p02_python -m p02.inputs
p02_python -m p02.limits
p02_python -m p02.probe 288 200 36
p02_python -m p02.generate DEV 15
p02_python -m p02.simulate DEV 100 28 0 1
p02_python -m p02.anchors DEV
p02_python -m p02.forks DEV 80 28 0 1
p02_python -m p02.validate DEV base
p02_python -m p02.validate DEV forks
p02_python -m p02.snapshot_check
p02_python -m p02.calibrate
p02_python -m p02.slices DEV native 2
p02_python -m p02.slices DEV forks 2
p02_python -m p02.coverage DEV 2
p02_python -m p02.pairs DEV 2
p02_python -m p02.review DEV
bash scripts/p02/produce.sh B01 B02 B03 B04
```

`DEV` 的重复零支只用于测量噪声。正式生产前一次性锁定 `review/recovery/severity.json`。每个正式批次独立锁定母族、种子和输入摘要，新批次的加权抽样只读取前批的覆盖计数。工作进程按轨迹和锚点分片，双路参数见 `produce.sh`。中断后在相同环境下重跑分批命令，使用同一工作目录并保持运行中使用的动态库原样。已落盘的有效分片通过校验后跳过。每个批次都要通过 `review` 才允许生成下一批。

## 记录与抽取

- 每个批次的 `manifest.json`、`anchors.json` 给出父子关系和源时间索引。C3 复用目标文件，第二个构型由清单中的 `q0` 覆盖。取输入时使用 `p02.base.target`。
- `native/` 每条保存整段回执和首尾物理反馈。纠偏文件 `forks/` 按锚点保存零、正、负三支，仅保存分叉后的数据。当前版本在候选拍保存完整物理积分快照，含求解器、执行器延迟历史、接触历史和腰部保持状态。回放控制器时按实际反馈及回执逐拍核对，恢复物理快照后检查分叉反馈。原生教师和学生执行器保持独立。读取压缩 NPZ 用 `p02.records.load`。
- 原始请求为 `raw`。额外驱动为 `drive`。回执按位置、速度、力矩、实际采用加速度排列。主监督取 `axis`，每手的依赖掩码取 `hand`。运动与时延统计使用 `statistics/native` 中的支持集。保留近似解、拒收和自然零动作。
- 通过下列 `p02_python -m p02.extract` 命令还原 514 维向量、标签、真实回执和 Jacobian。起止拍为左闭右开的本地拍号，锚点第零拍位于脉冲开始。抽取时从母轨迹起点重建全部所需历史。

```bash
p02_python -m p02.extract B01-F0001-1 --start 0 --stop 100
p02_python -m p02.extract B01-A0001 --sign plus --stop 220
p02_python -m p02.rollup
p02_python -m p02.evidence
p02_python -m p02.figures
p02_python -m p02.serve --port 8766
```

在第二个终端运行浏览器核验。浏览器需要本机 Chrome 和 Playwright。服务只绑定本机回环地址，运行时读取 P2 的 STL 网格与所选片段的实际反馈。

```bash
node scripts/p02/viewer_check.cjs http://127.0.0.1:8766 "$P02/review/figures/browser"
```

在已加载同一环境的终端生成本地交付。运行根应保留环境入口、实际命令日志及起始提交。将 OUTBOX 指向本机交付目录。轻量包包括重建说明、分片摘要、定向索引、分层指标和浏览器截图。

```bash
p02_python -m p02.delivery
```

对使用过旧采集器且未保存积分快照的首批，`p02.repeat` 可按已有两轮逐拍一致性核验的失败 ID 补录同一母输入的原生历史。它不修改原基础波形、分叉拍、干扰配置或配额。使用 `manifests/history.csv.gz` 指向的历史重建各支，额外的 `native_repeat` 文件不进入基础训练源。

原始资产、生成记录、数值分片、网页、报告和分析包均留在本机。禁止把开发参考、封闭测试、留出验证和独立核验样本加入训练池。
