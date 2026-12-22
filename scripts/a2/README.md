# MZ2603 A2 与 P2 离线复评

[复评结果](../../reports/mz2603_a2_p2_20261222/README.md) · [独立 A2 构建](../../teacher_a2/README.md) · [P2 仿真资产](../../configs/mz2603_p2/) · [A1/P1 复评依赖版本](https://github.com/AUSIM-xbw/mjlab/tree/a4563cdb43389ca57794bb82d4b1719f72e80515)

本次发布从公开仓库的 Validation68 版本整理出复评所用的代码。`a4563cdb` 保留 P1 入口。本分支最新的 Benchmark 和 P01 脚本用于 A2/P2，原始录制、模型权重、实验缓存、逐拍数据与交付包留在训练机。原生教师可以单独编译。完整历史复评需持有原实验的只读输入。

## 版本选择与时序

- 先设置 `MZ2603_PHYSICS=P2`，再导入 mjlab。用 `teacher_files(revision="A2")` 取得带指纹检查的教师。A1 仍使用原库、控制器和 URDF。H50 仍使用原权重、观测器、归一化和执行器库。P2 条件下使用 P2 仿真、脱离判据与有效域。原始 P01-A 及原始 Benchmark 继续使用原来的代码和 P1 目录。
- 目标到达、IK、MPC、加速度、力矩、执行和反馈采用 5 ms 周期。仿真每拍五个 1 ms 物理步。在正常连续流中，播放时间为决策时间减 25 ms，四个参考节点为 k−5 到 k−2。有效性和失联保持沿用各原始评测的入口规则。历史目标采样时间、原始目标评分节点和评分时间基准不变。
- 保持 `target_feedforward` 和目标构型的气弹簧补偿。离线入口只解析该模式，ROS 的 `use_target_waist_context` 字段不参与该计算。并联机构的两侧电机速度目标为零。位置按目标构型映射，力矩按实测构型映射。物理气弹簧模型仍作用于实际构型。
- 版本冻结包含 ROS 源码工作区补丁、原始 YAML、V1.1 URDF、实际运行资产及 sha.json。Express 核心逐文件对照，MPC 使用 ROS 中的实现，保留离线积分和提交接口。学生先在自己的执行器校验回执，再同步影子教师。教师的求解边界独立生效。
- 接收参考跳变为 22.5 mm 和 7.5°。首次使用实测 FK，原生 IK 同步间隔 300 ms，控制器超时 150 ms。腰 yaw 依据源 URDF 更新。pitch 的 IK 搜索域为 [0, 0.8]，URDF 标称范围为 [0, 1.0472]，P2 机构范围为 [−0.01, 0.85]，roll 锁定后有效范围为 [−0.008/0.89, 0.85] rad。J4 双侧速度 10 rad/s、加速度 120 rad/s²，启用停止距离。
- 本目录执行离线仿真。计时数据包含并发调度开销，不能作为机器人实时验收。没有修改 ROS、部署到板端、正式训练模型或晋级。

## 在训练机复现

在仓库根目录启动，使用与实验匹配的 Python 3.12、MuJoCo 4、CUDA、OSQP、Pinocchio、原生依赖和 Node.js Playwright。将 `MZ2603_LAB_HOME` 指向具备运行环境与共享资产的目录。将 `BENCH`、`O6`、`U` 分别指向原 Benchmark、06、P01-A 的实验目录，将 `T02`、`T03`、`T04`、`T04_SUPPLEMENT`、`T05`、`T06` 指向相应历史结果根目录。各输入均为只读。使用新的输出目录 `Z`。

```bash
export W="$PWD" H="$MZ2603_LAB_HOME/artifacts" S=scripts/a2
export Z="$(mktemp -d)"
export RUN="$Z/pilot06" P01="$Z/p01"
export UV_PROJECT_ENVIRONMENT="$MZ2603_LAB_HOME/.venv" PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$W/src:$W/scripts:$H/mz2603_distillation/cuda-local"
export MZ2603_A1_NATIVE="$H/mz2603_teacher_a1_union_20261215/native"
export MZ2603_H50_ROOT="$H/mz2603_pure_mlp_20261212"
export MZ2603_RL_NATIVE="$H/mz2603_rl_phase0_20261212/native/teleop.so"
export MZ2603_OBSERVER_CACHE="$T03/assets/observer_P1" MZ2603_VALIDATION_CACHE="$T03/assets/validation68_P1"
export MZ2603_PHYSICS=P2 MZ2603_P1_ASSETS="$Z/assets/P1" MZ2603_P2_ASSETS="$Z/assets/P2" MZ2603_A2_NATIVE="$Z/native"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
export PYTHONHASHSEED=42 CUBLAS_WORKSPACE_CONFIG=:4096:8
run_a2_python() { uv run --no-sync --with rosbags python -u "$@"; }
mkdir -p "$Z"/{review,assets,delivery,delivery-checks}
run_a2_python -m a2.build --frozen
cp reports/mz2603_a2_p2_20261222/engineering/plant.json "$Z/review/"
g++ -std=c++17 -O3 -fopenmp -fPIC -shared "$S/fast.cpp" -o "$Z/native/lanes.so"
MZ2603_PHYSICS=P0 run_a2_python src/mjlab/asset_zoo/robots/mz2603/profile.py "$Z/assets/P1"
run_a2_python -m a2.setup
run_a2_python -m a2.release
run_a2_python -m a2.h50_hold
run_a2_python -m a2.check_stream
run_a2_python -m a2.fixed
run_a2_python -m p01.plant
for model in A2 A1 H50; do run_a2_python -m a2.bench "$model" L1; done
for level in L1 L2; do
  if [[ "$level" == L2 ]]; then
    for model in A2 A1 H50; do
      run_a2_python -m a2.bench "$model" L2
      run_a2_python -m a2.bench "$model" L2 B2B3B4 152
      run_a2_python -m a2.bench "$model" L2 B1 10
    done
  fi
  run_a2_python -m a2.score "$level" A2 A1
  run_a2_python -m a2.score "$level" A2 H50
  run_a2_python -m a2.score "$level" A1 H50
done
```

H50 在 P2 触及 pitch 边界时，零速度保持可产生机器精度残差。正式 L2 对 H50 的保持速度和加速度检查使用绝对容差 1e−12，位置仍按原判据检查。此检查代码单独签名。原始回执没有清零，原有失效和限位规则不变。

```bash
cp -a "$Z/benchmark/L1/calibration" "$RUN/calibrate/"
run_a2_python -m a2.pilot 180 20
run_a2_python -m a2.engineering
run_a2_python -m a2.motor
run_a2_python -m pilot06.metrics --watch --workers 6
for action in pairs limits aggregate; do run_a2_python -m pilot06."$action"; done
run_a2_python -m pilot06.actions --workers 6
for action in audit prepare limits fits tests examples causality independence evidence; do
  run_a2_python -m p01."$action"
done
run_a2_python -m p01.train smoke
run_a2_python -m p01.evaluate smoke

for suite in standard validation68 train68; do run_a2_python -m a2.legacy "$suite"; done
for suite in standard validation68; do run_a2_python -m a2.historical "$suite"; done
for kind in Legacy Train68 Pilot06 Benchmark; do
  run_a2_python -m a2.view "$kind"
  node "$S/test_view.cjs" "$Z/viewer/$kind" "$Z/review/viewer-$kind"
done
run_a2_python -m a2.verify68
run_a2_python -m a2.previous
for part in train68 validation68 T05 T06; do run_a2_python -m a2.references "$part"; done
for part in legacy pilot benchmark; do run_a2_python -m a2.ledger "$part"; done
run_a2_python -m a2.standalone
```

运行顺序可按依赖并行。Benchmark 的三组端点独立标定，每一对的共同分母各自计算。A1–H50 的表在对应层根目录，另两对通过 comparisons 定位。06 复用原始目标、初始状态与数据分区，在新仿真里独立闭环。P01 仅做开发验收，评测冒烟模型没有训练资格。Train68 保持既有清单的初态。T02–T06 的历史策略使用其原有仿真波形和已有模型身份，配对表新增 P2/A2，读数跨环境。T05 保留原有 e、d、u 共同节点，T06 同时按源戳、pitch 掩码复算。历史实验组名 A1、A2 与教师编号独立。


## 版本与来源

`--frozen` 使用库内冻结的 A2 原生源码和 P2 资产，不读取 ROS 工作区。实验时的 ROS 适配流程也保留在 `build.py` 和 `assets.py` 中。只有持有对应源快照时才使用该流程，设置 `R` 后在另一个空输出目录以 `run_a2_python -m a2.build` 构建，在生成 P1 后用 `MZ2603_PHYSICS=P1 run_a2_python -m a2.assets` 生成 P2 和 `plant.json`，省去上面的冻结构建和复制步骤。转换后的资产可以对照 [SHA-256](../../configs/mz2603_p2/sha.json) 逐项检查。原始硬件配置和离线配置存在差异。

`stages.sh` 是实验机并行执行的辅助脚本，依赖该机的服务前缀 `A2_SERVICE_PREFIX` 和运行环境。按上面的顺序逐步复现无需 systemd 队列。`archive.sh` 和 `a2.standalone` 可在本地生成交付包。
