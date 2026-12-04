# MZ2603 数据生产与蒸馏

当前数据生产使用一个采集模块，入口为 `scripts/mz2603_distill.py --check-only`。
它读取并回放 50 Hz 目标轨迹，驱动 200 Hz 仿真闭环，记录信号并对齐落盘。
传统 Express IK、MPC、参考积分和 `TargetFeedforward` 由同一份 C++ `.so` 提供，
采集脚本通过 `NativeController` 在进程内调用。

采集在进程内从轨迹取 `target_pose`，从 `.so` 取教师加速度 `a`，从仿真和指令
接口分别取 `body_state` 和 `body_cmd`。按仿真时钟记录后，把 `t+80 ms` 的
`a`、`body_state`、`body_cmd` 与 `t` 的目标配对，输出教师样本和原始追踪。

任务 `Mjlab-Distillation-MZ2603` 复用现有 MZ2603 模型、并联腰运动学和限位，
继续使用 1 ms 物理子步和 5 ms 控制周期。双臂关节 1–4 的 Kp/Kd 为 `500/10`，
5–7 为 `200/5`。GPU 运行使用 MuJoCo Warp 和 CUDA Graph。

支持 CUDA Graph 的 GPU 默认捕获执行器控制写入和状态更新。可通过
`cfg.sim.capture_actuator_graphs = False` 切回逐算子执行。轨迹采样和教师
控制分别使用 20 ms 和 5 ms 仿真时钟。
单环境在本机 RTX 4090 的基准用时约 7.34 ms/拍，对应约 136 Hz 的墙钟速度。
导出的样本时间戳仍按 5 ms 递增。

```bash
uv run play Mjlab-Distillation-MZ2603 --agent zero \
  --motion-file /path/to/trajectories.npz
```

给闭环采集器或推理代码构建环境时，使用
`make_mz2603_distillation_env_cfg(trajectory_file, num_envs=...)`。
默认由调用者处理终止并重置，可以用 `auto_reset=True` 启用自动重置。
使用命令项的 `queue_trajectories(env_ids, ids)` 为下一次指定环境 reset 选择轨迹。
其余 reset 从文件中的轨迹随机选择。20 秒片段包含 4000 次策略执行。

## 策略观测

- 当前目标位姿按左手、右手、头部顺序展平。每个位姿为 `xyz + xyzw`，相对
  `base_link`。第 `k` 个 200 Hz 控制拍使用第 `k // 4` 帧 50 Hz 目标。
- 观测中每帧状态包含 16 维实测关节位置、16 维实测关节速度以及同序的三个
  实时仿真位姿。历史按从旧到新排列，默认 4 帧含当前帧，全部以 200 Hz 更新。
- reset 用新一条轨迹的首个仿真状态填充该环境的历史。其余环境继续各自的历史和目标时钟。

默认 actor 观测为 233 维。样本动作是 16 维关节加速度，单位 rad/s²。
顺序为腰 yaw、pitch、左臂 1–7、右臂 1–7。流式教师按原控制器执行 17 轴，
腰 roll 走 MZ2603 V1.1 配置的保持参考。采集时从这组指令中选出 16 轴标签。
蒸馏仿真启用模型的 `zero_hold_Waist3` 约束，16 轴控制在下发关节目标时为
并联腰写入零位 roll 参考。

## 力控对接

创建环境后、首个 reset 前，通过
`env.action_manager.get_term("joint_acceleration").force_control = adapter`
接入实现了 `ForceControl` 接口的适配器。

- `reset(env_ids)` 在手动或自动切换轨迹时通知适配器清空对应环境的缓冲区。
- `compute(q, dq, q_ref, dq_ref, ddq_ref)` 每个策略拍调用一次，返回 16 维关节
  前馈力矩。任务在下一批 5 个物理子步复用这一拍的控制目标。

任务初次执行时以 reset 后的实测状态初始化参考积分，随后维护位置和速度参考，按资产
位置范围约束参考目标。默认调试模式给原生 PID 写入位置和速度参考，前馈力矩为零。
C++ 教师采集器和离线优化器可通过环境的 `reset` 和 `step` 接入。

## 不依赖 ROS 的 C++ 求解器构建

源码入口为 `controller-ik-source/offline/CMakeLists.txt`。它构建 Express IK、轨迹
缓冲、MPC 和 `TargetFeedforward`。默认加载路径为
`artifacts/mz2603_distillation/native/libmz2603_distillation_native.so`，也可以通过
`--library` 指定。当前本机已构建。修改 C++ 源码后，在仓库根目录重新编译。

```bash
build=artifacts/mz2603_distillation/native
logger="$PWD/artifacts/mz2603_distillation/deps/morphilog"
cmake -S controller-ik-source/offline -B "$build" \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF -DMZ2603_BUILD_DISTILLATION=ON \
  -DCMAKE_PREFIX_PATH="$logger;/opt/openrobots;/home/admins/miniconda3"
cmake --build "$build" --target mz2603_distillation_native --parallel 4
```

构建需要 Eigen3、OSQP 1.x、morphilog、yaml-cpp、Pinocchio 和兼容的 urdfdom。
本机共享库通过 rpath 加载系统的 urdfdom 动态库，采集进程直接调用 `.so`。
`NativeController` 每个仿真环境创建一个原生实例，读取 V1.1 的 IK 和 controller
YAML 及 MZ2603 资产的原始 URDF。启用全局中断处理的 OSQP 构建串行求解，实际
并行度写入 `teacher.json`。

## ROS IK 轨迹时间戳

MZ2603 V1.1 的 IK YAML 在 `general_config` 和 `auto_general_config` 中启用
`ros_ik_trajectory_use_target_stamp`。由目标位姿生成的关节轨迹把
`header.stamp` 和 `points[0].time_from_start` 都填为 `target_pose.header.stamp`。
控制器要求非零的 ROS 绝对时刻。ROS teleop 的回放延迟是 80 ms，求解时域是 60 ms。
原有离线流式库 `teacher_tick()` 使用自己的发布与采集时钟。

## 五帧教师与加速度执行器

在仓库根目录沿用上面的 CMake 配置，构建两个独立的库。

```bash
cmake --build artifacts/mz2603_distillation/native \
  --target mz2603_preview_teacher mz2603_acceleration_executor --parallel 4
```

两个接口的 `dt_ns` 都表示本拍的控制时长，单位是整数纳秒。默认
`5_000_000`（5 ms），支持 5 到 80 ms 内每隔 5 ms 一档。例如 20 ms 传
`20_000_000`。运行中可以切换，每一拍给教师和执行器传相同的 `dt_ns`。

两个 Python 接口默认都用 `JOINT_NAMES` 的 16 轴顺序，依次是腰 yaw、pitch、
左臂和右臂。roll 固定在零位。兼容调用可在创建两个实例时指定
`control_roll=True`，用 `PUBLIC_JOINT_NAMES` 顺序传入 `q/dq[19]`，
按 `POLICY_JOINT_NAMES` 顺序传入和接收 17 轴控制量。

### 预览教师

`libmz2603_preview_teacher.so` 通过 `NativePreviewTeacher` 调用。
`preview_step(t_ns, (q, dq), target_pose_5, a_prev_applied, dt_ns=5_000_000)`
为 `[t_ns, t_ns + dt_ns)` 生成一拍标签。
`t_ns` 使用整数纳秒，`q/dq` 各为 `[16]`，按 `JOINT_NAMES` 排列。
`target_pose_5` 是 `[5, 2, 7]`。教师以本次 `t_ns` 为起点，依次给五帧标记
`t、t+20、t+40、t+60、t+80 ms`。每帧按左手、右手顺序输入在 `base_link` 下的
`xyz + xyzw`。目标每 20 ms 更新时，中间的控制拍继续传相同的五帧位姿值。

IK 逐帧使用收到的位姿。每只手先归一化四元数并转成齐次变换矩阵，再右乘对应的
`target_pose_link8_T_ee` 末端标定矩阵，最后叠加 `target_pose_z_offset`
（MZ2603 V1.1 默认为 0）。这些空间转换只使用当前帧的位姿。

每条轨迹开始调用 `teacher.reset()`。首拍给 `a_prev_applied=None` 并用实测
`q/dq` 初始化 MPC 名义状态，首拍的 `Δa` 基准为零。之后每拍传入执行器对
上一拍返回的限幅后加速度 `a_applied[16]`，按 `JOINT_NAMES` 排列。
教师用上一拍的实际步长和加速度把名义 `q/v` 积分到 `t`，也用这一加速度作为
本拍的 `Δa` 基准。下一拍的 `t_ns` 取本拍返回的 `control_end_ns`。
例如首拍执行 20 ms，下一拍改为 5 ms，教师在 20 ms 时先补完上一段 20 ms
的名义积分，再计算 `[20 ms, 25 ms)` 的加速度。

每拍重新求解五帧 IK。第一帧用最新实测关节角和由它估算的肘角作为初值，后四帧
沿用本次调用中上一帧的 IK 解和肘角。IK 用零位 roll 构型计算双手几何，
`ik_position[5,16]` 提供腰 yaw、pitch 和双臂各七关节的参考轨迹。
MPC 对这 16 轴做三次 Hermite 插值，以 5 ms 间隔读取参考
关节位置和速度，再从积分到 `t` 的名义状态出发规划 80 ms。
`acceleration[16]` 是 `[t, t+dt_ns)` 内保持的同一组加速度，单位 rad/s²。
MPC 将该段覆盖的 5 ms 区间约束为同一个加速度，余下预览段每 5 ms 分段求解。
触发制动时同样按本拍的 `dt_ns` 求制动加速度。
`position_start`、`velocity_start` 和 `previous_acceleration` 记录本次求解的
名义起点和 `Δa` 基准。

`OK` 和 `BRAKING` 都携带一拍标签。逐轴 `mpc_status[16]` 中 `1` 为跟踪，
`3` 为制动。`ik_result[5]` 中 `0/1/2/3` 分别为未尝试、精确解、近似解、失败。
输入无效、IK 失败或制动无法生成时，`acceleration` 为 `None`，可以记录状态、
失败时刻和原因。有效的执行回执在求解前提交，IK 失败时这一拍的名义状态仍可读取，
下一拍继续使用新的执行回执。偏离上一拍结束时刻的时间戳返回 `TIME_MISMATCH`。
步长无效时返回 `INVALID_INPUT`。收到无效步长、无效加速度或错误时钟时，可以
修正输入并重试尚未提交的时刻。

锁腰回放用 IK YAML 的 `general_config.waist_control_mode: hold` 和
`reset_home_waist_qpos` 固定 yaw、pitch。双手中点作为 yaw 参考时使用
`yaw_midpoint_source: target_pose`。16 轴 C 入口是 `mz2603_preview_create_16`
和 `mz2603_preview_step_16`。17 轴兼容入口是 `mz2603_preview_step_v5`（传入
步长）和 `mz2603_preview_step_v4`（5 ms）。

### 有状态执行器

`libmz2603_acceleration_executor.so` 通过 `NativeAccelerationExecutor` 调用。
每个仿真环境创建一个执行器实例。

| 接口 | 用法 |
| --- | --- |
| `reset()` | 仿真 reset 后、每条轨迹首拍之前调用。清空参考积分和时间，等待首拍实测状态 |
| `body_cmd_from_acceleration(a, (q, dq), dt_ns=5_000_000)` | 接收 `a[16]` 并按 `dt_ns` 积分。首拍读 `q/dq[16]`，后续沿用内部参考位置和速度。返回 `body_cmd` 和实际采用的 `a_applied[16]` |

逐轴限幅沿用 controller YAML。执行器以相同的 `a_applied` 更新内部积分，并用目标
`q/v/a` 计算前馈力矩。前馈计算时内部补齐 roll 的零位、零速度和零加速度。
`body_cmd` 的位置、速度和力矩都是 `[1,16]`。
每次成功调用把内部时间推进 `dt_ns`。输入无效或生成指令失败时抛出异常，
积分停在上一拍。轨迹重启时再次调用 `reset()`。16 轴 C 入口是
`mz2603_executor_create_16` 和 `mz2603_executor_body_cmd_from_acceleration_16`。
17 轴兼容入口 `mz2603_executor_body_cmd_from_acceleration_v2` 接收步长，
原无步长入口按 5 ms 调用。

### 模块调用示例

示例中的 `body_state_0` 和 `body_state_1` 是相邻两拍的 16 轴实测 `(q, dq)`，
`target_pose_5_0` 和 `target_pose_5_1` 是这两拍收到的五帧原始目标。
`a_to_execute_0` 和 `a_to_execute_1` 是两拍实际要执行的 16 轴加速度。示例首拍用
20 ms，第二拍切换到 5 ms。首拍执行完成后，将执行器返回的 `a_applied_0` 作为
下一拍教师的执行回执。

```python
from pathlib import Path

from mjlab.tasks.mz2603_distillation.executor_native import NativeAccelerationExecutor
from mjlab.tasks.mz2603_distillation.native import CONTROL_NS
from mjlab.tasks.mz2603_distillation.preview_native import NativePreviewTeacher

root = Path.cwd()
native = root / "artifacts/mz2603_distillation/native"
source = root / "controller-ik-source"
ik_config = source / "mq02_kinematics/config/MZ2603_V1.1/analytic_ik_service_node.yaml"
controller_config = source / "controller/config/MZ2603_V1.1/controller.yaml"
urdf = (
  root
  / "src/mjlab/asset_zoo/robots/mz2603/xmls"
  / "source_8bb48fbbefb0152869187336a8f2e1db63cf2fff0c07d82d5267b6a88de9e80f.urdf"
)

with (
  NativePreviewTeacher(
    native / "libmz2603_preview_teacher.so", ik_config, controller_config, urdf
  ) as teacher,
  NativeAccelerationExecutor(
    native / "libmz2603_acceleration_executor.so", controller_config, urdf
  ) as executor,
):
  teacher.reset()
  executor.reset()
  dt_0_ns, dt_1_ns = 20_000_000, CONTROL_NS
  tick_0 = teacher.preview_step(0, body_state_0, target_pose_5_0, None, dt_ns=dt_0_ns)
  body_cmd_0, a_applied_0 = executor.body_cmd_from_acceleration(
    a_to_execute_0, body_state_0, dt_ns=dt_0_ns
  )
  # 首拍 body_cmd_0 执行完成并取得新的实测状态后调用第二拍。
  tick_1 = teacher.preview_step(
    tick_0.control_end_ns, body_state_1, target_pose_5_1, a_applied_0, dt_ns=dt_1_ns
  )
  body_cmd_1, a_applied_1 = executor.body_cmd_from_acceleration(
    a_to_execute_1, body_state_1, dt_ns=dt_1_ns
  )
```

## 真机 MCAP 锁腰回放

`scripts/replay_mz2603_preview.py` 从 MCAP 读取双手 `/target_pose`、`/body_cmd`
和 `/body_state`。仿真从第一帧目标时刻的真机臂关节状态开始。回放实例用关节
约束把腰三轴固定在零位，IK 也将三轴设为 `hold`。

每个 5 ms 控制步取当前已到达的录制目标和之后四个原始目标，录制结束处保持末帧。
教师和执行器闭环驱动原 MZ2603 模型，每次执行五个 1 ms 物理步，并把实际采用的
加速度回传给教师。首次运行前按上节构建两个库，在仓库根目录执行下列命令。

```bash
uv run --no-sync --with rosbags --with matplotlib python scripts/replay_mz2603_preview.py \
  "$BAG_DIR" --output "$NEW_OUTPUT_DIR"
```

`trace.npz` 记录仿真的指令和状态、逐拍加速度及目标索引。`comparison.json` 分别
提供双臂指令、实测位置和速度的原时钟误差、常量时移对齐后的误差，以及用同一
模型做 FK 得到的左右手差异。时移根据双臂关节位置拟合，速度和 FK 共用同一时移。
用 `--fixed-lead-ms 85` 可以额外计算仿真指令提前真机 85 ms 时的误差。
19.14 s 实机包的测试条件与结果见[锁腰真机回放测试报告](mz2603_preview_real_replay_report.md)。

## 轨迹生成

`scripts/mz2603_generate_trajectories.py` 独立生成 `trajectories.npz`、
`initial_states.npz` 和 `manifest.json`。参数集中在
`configs/mz2603_trajectory_generation.yaml`，其中的输入文件路径相对 YAML 解析。

```bash
uv run --offline --no-sync --python /usr/bin/python3.12 python \
  scripts/mz2603_generate_trajectories.py \
  --config configs/mz2603_trajectory_generation.yaml \
  --out-dir artifacts/mz2603_distillation/trajectories/run_01
```

默认从已有初态中选 8 个构型，每个生成 2 条几何路径。选择同时考虑左右手的空间
位置、朝向和两手间距。动作族包括单手动、双手同向、双手反向、腰臂联动和单手腕
转动。可改 `motion.weights` 和 `motion.overrides` 调整动作比例和各类幅度。
`anchors.sources` 支持初态文件与关节轨迹文件，后者可用 `frame_stride` 选参考帧。
手选初态可填 `anchors.manual_q0`，每个构型用 16 个关节名映射到 rad。若指定
`quality_report`，构型来源限于这份报告的 `accepted_trajectory_ids`。

生成器在单个起始构型附近选航点，按现有资产和 IK 的交集限位、并联腰可行域、
双臂距奇异构型的余量、以及模型胶囊间距预检整条几何路径。腰 roll 使用资产的
保持角度。通过的路径用五次速度过渡连接航点，段首和段末的关节速度、加速度都为零。
形成 `q(t)` 后做 FK，按 50 Hz 导出 20 秒、1,001 帧的左手、右手和头部位姿。
同一构型给出起始 `q0/dq0`，初始 `dq0` 为零。

| 配置 | 用途 |
| --- | --- |
| `sampling`、`coverage` | 随机种子、构型/几何路径数量、筛选候选数和位置/朝向/双手间距分桶 |
| `limits` | 读取 teleop MPC 逐轴速度和加速度。生成手臂速度/加速度默认最高为 6 rad/s、60 rad/s²，腰部采用配置中的 4 rad/s、30 rad/s² |
| `speed_profiles` | 独立分层采样关节峰速和峰加速度比例，指定每只手的 TCP 线速度和角速度上限。`segments` 可将较快的定时应用到最短段或最长段，`cycles` 控制次数 |
| `precheck` | 几何采样关节步长、动态检查采样率、最短速度过渡时间、限位和碰撞余量 |

默认每条几何路径生成 `slow`、`normal`、`high_accel`、`fast` 四种定时，共 64 条。
高加速档用短段，高速档用长段，其余段和剩余循环按慢档定时。在 `manifest.json`
中可查看每条的构型来源、关节航点、目标和实际达到的速度/加速度，以及实际 50 Hz
参考数据的正负样本数、逐轴直方图与速度/加速度联合分桶。

把生成目录下的 `trajectories.npz` 传给采集入口，再对采集结果运行独立质检。
最终可用分布以通过闭环质检的轨迹及其实际 `body_cmd`、`a` 为准。`manifest.json`
的 `path_id` 可用来挑选同一几何路径的不同速度档做对照。

## 本机运行

在仓库根目录运行下列命令，可复采已有的同步和交替摆动两条轨迹。
两条轨迹各 20 秒，分别用 ID `0` 和 `1`。新的运行使用独立的 `--run-id`。

```bash
PYTHONPATH="$PWD/artifacts/mz2603_distillation/cuda-local" \
uv run --offline --no-sync --python /usr/bin/python3.12 python scripts/mz2603_distill.py \
  --trajectory-file data/mz2603_distillation/example_2x20s_shift80ms/trajectories.npz \
  --out-root artifacts/mz2603_distillation/collection --run-id examples_20s \
  --train-ids 0 --validation-ids 1 --check-only
```

本机这条命令使用 `.venv` 的 mjlab 和 `cuda-local` 下的 CUDA 版 PyTorch，后者复用
本机 Conda 安装中的 NVIDIA 动态库。标准 CUDA 环境可用
`uv sync --locked --extra cu130 --python /usr/bin/python3.12` 安装，随后用
`uv run --no-sync --python /usr/bin/python3.12 python ...` 调用。现有 CPU 环境用
同一采集脚本，去掉命令前的 `PYTHONPATH` 并指定 `--device cpu`。

`--check-only` 下两组 ID 只用于选轨迹及记录分组。批量采集时把 `--trajectory-file`
换成正式输入文件，并选择相应 ID。需要调用现有 BC 时省略 `--check-only`。

## 一条 20 秒轨迹的闭环

1. **读入并初始化。** `trajectories.npz` 的 `time` 为从 0 到 20 秒的 1001 个
   50 Hz 时间戳，`poses` 为 `[B,1001,3,7]`。三个点按左手、右手、头部排列，
   在 `base_link` 下用 `xyz + xyzw` 表示。同目录的 `initial_states.npz` 包含
   16 轴 `joint_names` 和 `[B,16]` 的 `q/dq`，用于一次轨迹 reset，清空 IK、
   MPC 缓冲和积分历史。轨迹生成器只需提供这两份文件。
2. **50 Hz 解 IK。** 每 20 ms 发送一个双手目标。每个 5 ms 决策拍先读反馈
   `body_state` 并送给原生模块。目标到达的拍使用 Express 原预处理和求解，
   启动或重同步以实测构型初始化，连续帧沿用上次已发布的 IK 解。输入 IK
   时把第三点的胸腰槽置空，使用 V1.1 的被动腰策略。合格的关节解进入
   `SharedTrajectory`，节点时间戳为目标时间加 20 ms。IK 结果和接收状态随目标时间记录。
3. **200 Hz 求解和出指令。** `SharedTrajectory` 按 80 ms 播放延迟执行原 MPC，
   处理启动保持、正常跟踪和制动。MPC 使用内部参考积分状态，返回 17 轴实际
   加速度及积分终点的 `q/dq`。`TargetFeedforward` 用完整目标 `q/dq/a` 生成
   前馈力矩，组成 19 轴 `body_cmd`。头部走原控制分组。
4. **仿真执行并记录。** Python 把 `body_cmd` 交给 `set_body_command()`，之后用
   MuJoCo Warp 推进五个 1 ms 子步。每拍保存执行前的实测 `body_state`、本拍的
   `a` 和实际应用的 `body_cmd`。指令无效时延续上拍指令并保留无效标记。
   更新后的反馈进入下一拍。发送完 `t=20.000 s` 的末帧后继续推进，完整执行
   4020 拍，仿真结束于 `20.100 s`。额外的 100 ms 用于教师缓冲和 IK 时间偏移。
5. **固定 80 ms 配对。** 每条轨迹导出 4000 行，样本时刻为 `0.000–19.995 s`，
   三种记录统一取原始决策时刻 `0.080–20.075 s`，也就是切掉开头 16 拍后取
   4000 拍。同一个 50 Hz 目标对应四行。第一帧目标配原始时钟的 `80、85、90、95 ms`。
   MPC 内部对应的目标参考时间另存。原始追踪包含配对区间两端及初始化过程。

## 输出与时间戳

| 相对 `--out-root` 的路径 | 内容 |
| --- | --- |
| `data/<run-id>/teacher_samples.pt` | 80 ms 配对后的目标、233 维 `obs`、17 轴 `a`、16 轴 `acceleration` 和按轴 `valid`，另有 `body_state`、`body_cmd`、`status`、`command_valid` |
| `data/<run-id>/teacher_trace.pt` | 4020 个原始决策拍、目标发送和 IK 时间戳、IK 结果、积分起点、MPC 参考、实际加速度和反馈/指令 |
| `logs/<run-id>/teacher.json` | 80 ms 配对的位姿误差、有效样本数，以及完整闭环的 IK 与制动计数 |

`body_state` 共 59 维，依次为 19 轴实测位置、19 轴实测速度和三个 FK 位姿。
`body_cmd` 末两维为 `[19,3]`，三列依次为位置、速度和前馈力矩。保存的轴顺序见
`body_joint_names` 和 `acceleration_joint_names`。训练标签按 `joint_names` 取 16
轴，排除保持的腰 roll。`obs` 的目标来自 `t`，四帧状态历史截至 `t+80 ms`。

- 样本的 `sample_stamp_ns` 是配对后的 200 Hz 时刻，`target_pose_stamp_ns` 是所用
  50 Hz 帧的时刻，`source_decision_stamp_ns` 比样本时刻晚 `record_advance_ns`
  即 80,000,000 ns。`mpc_pose_reference_stamp_ns` 记录控制器实际参考的目标时刻，
  默认配置下比原始决策时刻早 100 ms。
- `valid` 表示所选轴有有限的加速度、有效的 MPC 状态且本拍指令有效。保持和
  brake 的有效加速度仍可使用。原始 `ik_result` 的 `0/1/2/3` 分别表示未发送
  目标、精确解、近似解、失败，失败原因和目标时间见 `ik_events`。
- 原始追踪还按 50 Hz 保存 `ik_target_pose`、`ik_joint_position`、`ik_elbow_angle`
  和 `ik_residual`。它们依次对应输入的双手目标、实际提交给 MPC 的 17 轴关节解、
  左右肘角（rad）和左右手的 IK 位置/姿态残差（m、rad）。行时刻取自
  `target_stamp_ns` 中实际发送目标的拍。
- 两条保留的示例里，双手 FK 拟合时延均为约 156 ms，用于跟踪评估。生产采样
  按固定 80 ms 配对。分手误差见
  [示例 FK 报告](../data/mz2603_distillation/example_2x20s_shift80ms/fk_accuracy.json)。

## 独立数据质检

采集结束后，可在 CPU 上运行 `scripts/mz2603_data_quality.py`。输入目录包含同一批
`teacher_samples.pt` 和 `teacher_trace.pt`。脚本逐条验收，输出目录保存
`quality.json` 以及通过的样本和原始追踪，两份文件中的轨迹 ID 和训练/验证划分同步筛选。
报告记录拒收原因、触发时刻、关节或手、数值和阈值。

```bash
uv run --offline --no-sync --python /usr/bin/python3.12 python \
  scripts/mz2603_data_quality.py \
  artifacts/mz2603_distillation/collection/data/examples_20s \
  --config configs/mz2603_data_quality.yaml \
  --out-dir artifacts/mz2603_distillation/quality/examples_20s
```

`--report-only` 单独生成报告。旧记录缺少 IK 诊断时，其他检查正常执行。
没有命中拒收条件的旧样本会标成 `unverified`，重采后可完成分支检查。

| 检查 | 默认验收条件 |
| --- | --- |
| IK | 双手求解成功且被 MPC 接收。每手 IK 残差在 30 mm 和 10° 以内。目标连续时，按逐轴速度上限、关节解跳幅和肘构型变化检测 IK 跳变 |
| 双手跟踪 | 按 80 ms 配对评估左右手的位置和姿态 P95、单拍最大值和持续超限时长，门槛由该手目标的速度档决定 |
| 数据完整性 | 原始和样本时钟、配对字段、四拍状态历史、加速度标签和有效标记一致，信号有限、四元数归一 |
| 控制 | 状态和指令关节位置按资产限位，速度与加速度按 teleop MPC 逐轴限值。检查反馈过期、持续饱和、运动中末端停滞、brake 或复用旧指令的连续时长与比例。整条轨迹的控制门槛取双手中较高的档 |
| 接触 | 有 `self_contact_events` 时检查禁止自碰、超过深度上限或持续时间的穿透 |

默认加载相对宽松的 `configs/mz2603_data_quality.yaml`。脚本从 50 Hz 目标计算每手
60 ms 滑窗平均线速度和角速度的峰值，其中任一指标达标就进入对应的最高档。

| 档位 | 线速度或角速度下界 | 位置 P95 / 单拍上限 | 姿态 P95 / 单拍上限 | 持续超限时长 |
| --- | --- | --- | --- | --- |
| 低 | 0 m/s 或 0°/s | 35 / 110 mm | 6 / 17° | 130 ms |
| 中 | 0.20 m/s 或 40°/s | 50 / 140 mm | 9 / 24° | 170 ms |
| 高 | 0.50 m/s 或 90°/s | 75 / 175 mm | 13 / 32° | 225 ms |

`defaults` 给出基础门槛，`speed_groups` 声明每档的分界和 `overrides`，脚本按速度
下界排序。每档直接继承 `defaults`。`quality.json` 记录加载的文件、目标速度、左右手分档、
各档实际生效的阈值和通过/拒收数量。原有扁平阈值 YAML 可以用 `--config` 或
`--thresholds` 加载，按 `fixed` 档应用于整批。

报告按手给出跟踪误差和在目标运动段拟合的时延。拟合以 5 ms 为步长，目标位移很小而
姿态有变化时用姿态拟合。配对和验收使用固定 80 ms。如果采集使用了自定义控制器配置，
在质检时用 `--controller-config` 和 `--scene` 指定对应的 controller YAML 和 MJCF。

当前采集文件无接触事件时，报告里的 `contact_data_available` 为 `false`。可提供一组
`self_contact_events` 放入原始追踪。每条事件携带 `trajectory_id`、5 ms 时钟上的
`stamp_ns`、两个 geom 名称 `geom_pair`、`penetration_m` 和布尔值 `forbidden`。

## 本机保留的数据与清理记录

- `data/mz2603_distillation/example_2x20s_shift80ms/` 含两条示例的输入、配对样本、
  原始追踪和 FK 报告。用于生成初始构型的 `ros_ik16_slow4/ik_joint_input.npz`
  也保留。
- `data/mz2603_distillation/teleop_300x20s_50hz/` 与
  `data/teleop_300x20s_50hz_waist4_arm6_acc30/` 提供两套各 300 条的批量输入。
- `artifacts/mz2603_distillation/validation.json` 保存正式入口的验收结果。RTX 4090
  完整复采两条 20 秒示例，各得 4000 个有效配对样本，观测和控制记录逐值一致。
- `artifacts/mz2603_distillation/cleanup.tsv` 列出已移入回收站的历史对照、早期 BC
  样本、临时构建和重复采集。表中保存原路径和回收站 URI，按需使用
  `gio trash --restore <URI>` 恢复。

## 旧流式库的外部加速度接口

创建 `NativeController(library, ik_config, controller_config, urdf, num_envs)`。
外部调用传入 17 轴的本拍加速度和积分起点，按 `POLICY_JOINT_NAMES` 排列。
步长和可选的积分起始时间使用整数纳秒。返回 17 轴关节位置、速度、前馈力矩和
限幅后实际采用的加速度。调用方可以用这次的终点作为下一次的起点。

```python
body_cmd, a_applied = controller.body_cmd_from_acceleration(
  acceleration, q_ref, dq_ref, 5_000_000
)
```

教师的 `teacher_tick` 使用 `PUBLIC_JOINT_NAMES` 顺序的实测 `q/dq` 和整数纳秒
决策时间。50 Hz 目标到达的控制拍传入这一帧，按双手与胸腰的顺序。直接把
计算好的 `tick.command` 交给 `action_term.set_body_command()` 后推进环境。
切轨迹时调用 `reset(env_ids)`，结束后调用 `close()`。
