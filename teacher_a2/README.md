# MZ2603 离线教师 A2

[复评报告](../reports/mz2603_a2_p2_20261222/README.md) · [P2 资产](../configs/mz2603_p2/) · [完整评测步骤](../scripts/a2/README.md) · [独立 A1](../teacher_a1/README.md)

目标输入、IK、MPC、执行与反馈均为 200 Hz。控制周期 5 ms，播放延迟 25 ms。使用 `target_feedforward`，按目标构型补偿气弹簧。并联腰电机速度目标保持为零。

## 使用仓库中的冻结源码构建

在仓库根目录运行。验证环境为 Linux x86_64、Python 3.12、NumPy、CMake、GCC、Eigen、OSQP、Pinocchio、yaml-cpp、GTest 和 morphilog。`H` 指向包含 `mz2603_distillation/deps/morphilog` 的依赖目录，也可通过 CMake 的搜索路径提供本地依赖。使用已经配置好依赖的 Python 环境。

```bash
export H="${MZ2603_LAB_HOME:-$PWD}/artifacts"
export Z="$(mktemp -d)"
export PYTHONPATH="$PWD/scripts${PYTHONPATH:+:$PYTHONPATH}"
uv run --no-sync python -m a2.build --frozen
uv run --no-sync python -m a2.release
(cd "$Z/release/teacher_a2" && sha256sum -c SHA256SUMS)
PYTHONPATH="$Z/release:$PWD/scripts" uv run --no-sync python -P -c 'from teacher_a2 import open_teacher
with open_teacher() as (teacher, executor):
    print(teacher.playback_delay_ns)'
```

构建器将共享的 [离线源码](../controller-ik-source/) 复制到新目录，再应用 [A2 专用的五个源码文件](native_src/)。无需 ROS 工作区。CMake 构建和测试在 `$Z/native` 中进行，`$Z/assets/P2` 存放配套资产，网格引用仓库的 mesh 目录。整个过程保留 A1 的原生源码、配置和库。

仓库中的 Python 入口固定了此次实验的配置与动态库 SHA-256。重新编译时编译器和路径可能改变库摘要。`a2.release` 为本地构建单独生成带校验的 `$Z/release/teacher_a2`。使用这份本地构建时，从仓库外部启动程序并将 `$Z/release` 加入 `PYTHONPATH`，避免仓库根目录同名包优先加载。只使用原实验库时，可直接向本目录的 `open_teacher(library_dir=...)` 提供原始库目录。

## 接口

输入为 `PUBLIC_JOINT_NAMES` 排列的 19 轴位置和速度。目标事件时间戳、到达时间戳与控制时间均相对本段起点，单位为 ns。每拍可以传入多个 `PoseEvent`，无新事件时传空元组。输出为 `JOINT_NAMES` 排列的 16 轴命令。每次求解后只提交一次执行回执。

```python
from teacher_a2 import CONTROL_NS, open_teacher

with open_teacher() as (teacher, executor):
    for k, (q, v, events) in enumerate(frames):
        tick = teacher.teacher_tick(k * CONTROL_NS, q, v, events)
        receipt = executor.execute(tick, tick.acceleration)
        teacher.commit(receipt)
```

完整闭环还有收包、预览不足保持和仿真器反馈逻辑，见 [Benchmark 运行入口](../scripts/benchmark_v1/runtime.py)。配置仅用于离线复评。未在机器人上验证实时性能。
