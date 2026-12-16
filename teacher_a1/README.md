# MZ2603 V1.1 遥操教师 A1

这份目录包含 A1 的 C++ 求解器、配套执行器、Python 接口和固定配置。可以单独复制
`teacher_a1/` 使用。运行时无需启动 ROS 节点，无需 mjlab、GPU、训练权重或数据集。

每 5 ms 输入最新的关节反馈和本拍收到的手部目标。教师先解 IK，按目标原始时间戳
写入缓冲，再由 MPC 输出本拍 16 轴加速度。执行器完成积分和全目标前馈，返回
关节指令和实际采用的加速度。调用方将执行回执交回教师，再进入下一拍。

## 编译

在包含 `teacher_a1/` 的父目录执行以下命令。需要 Linux、CMake 3.18+、C++17、
Eigen3、yaml-cpp、OSQP 1.x、Pinocchio 和配套的 urdfdom，以及项目使用的
morphilog 开发包。Python 接口需要 Python 3.11+ 和 NumPy。

安装前缀可按本机环境调整。`MORPHILOG_PREFIX` 下应有 `include/morphilog.h`
和 `lib/libmorphilog.a` 或对应的共享库。如果所有依赖都安装在系统搜索路径中，
可以省略 `-DCMAKE_PREFIX_PATH` 参数。

```bash
export MORPHILOG_PREFIX="${MORPHILOG_PREFIX:-$PWD/artifacts/mz2603_distillation/deps/morphilog}"
build=teacher_a1/artifacts/native
cmake -S teacher_a1 -B "$build" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$MORPHILOG_PREFIX;/opt/openrobots;$HOME/miniconda3"
cmake --build "$build" --parallel 4
```

该目录生成 `libmz2603_distillation_native.so` 和 `libmz2603_acceleration_executor.so`。
请配套加载这两份库。若选择其他构建目录，调用
`open_teacher(library_dir="/path/to/build")`。加载器检查教师版本、IK 提交、ABI、
关节顺序、两份 YAML 和 URDF 的 SHA-256。遇到共享库缺失时，用
`ldd "$build/libmz2603_distillation_native.so"` 和
`ldd "$build/libmz2603_acceleration_executor.so"` 检查依赖。

## 运行一个可复现的调用示例

下面用一组固定关节角和由其正运动学得到的双手目标检查 12 拍调用。
样例不连接机器人，也不进行物理仿真。实际闭环每拍应更新 `q19`、`v19` 和目标。

```bash
uv run --no-project --with numpy python - <<'PY'
import numpy as np
from teacher_a1 import CONTROL_NS, PoseEvent, open_teacher

q19 = np.array([
    0, 0.12, 0,
    0.09, 0.18, 0.16, -1.67, -1.60, 0.17, -0.13,
    -0.09, -0.18, -0.16, 1.67, 1.60, -0.17, -0.13,
    0, 0,
])
v19 = np.zeros(19)
left = [0.4491425, 0.2307448, 0.1724466, 0.0528638, 0.6878123, 0.0242965, 0.7235533]
right = [0.4491647, -0.2307801, 0.1720416, -0.0528576, 0.6878223, -0.024294, 0.7235443]

with open_teacher() as (teacher, executor):
    for i in range(12):
        t_ns = i * CONTROL_NS
        event = PoseEvent.hands(i, t_ns, left, right)
        tick = teacher.teacher_tick(t_ns, q19, v19, (event,))
        ik = tick.ik_events[0]
        assert ik.result in (1, 2) and np.isfinite(ik.position).all(), ik.reason
        assert tick.command_valid and tick.acceleration.shape == (16,)
        receipt = executor.execute(tick, tick.acceleration)
        assert np.isfinite(receipt.effort).all()
        teacher.commit(receipt)
        print(i, ik.result, tick.status[0], receipt.acceleration[0])
PY
```

## 接入闭环

| 接口 | 输入与返回 |
| --- | --- |
| `open_teacher(origin_ns=...)` | 每条轨迹创建一个上下文。录制数据用轨迹起始时刻的原始纳秒时间，合成时钟可沿用默认值。 |
| `PoseEvent.hands(i, stamp_ns, left, right, available_ns=...)` | 两只手分别传入 `[x, y, z, qx, qy, qz, qw]`，位置单位为 m，四元数用 xyzw。以 `base_link` 为参考系，末端为 `Larm09_link` 和 `Rarm09_link`。不指定腰部目标。 |
| `teacher.teacher_tick(t_ns, q19, v19, events)` | 实测位置和速度的形状均为 `(19,)`，单位 rad 和 rad/s。`events` 为本拍新到事件组成的元组。返回 `tick.acceleration`、`tick.status`、`tick.ik_events` 等。 |
| `executor.execute(tick, tick.acceleration)` | 接受 16 轴有限加速度，单位 rad/s²。返回的 `position`、`velocity`、`effort` 为本拍 16 轴关节指令，`acceleration` 为实际采用值。 |
| `teacher.commit(receipt)` | 每拍提交一次与 `tick.sequence` 匹配的回执。下一拍 MPC 从回执中的 q、v 和实际 a 继续，实际 a 也是 Δa 的基准。 |
| `teacher.reset()` | 开始新轨迹时清除历史并从 `t_ns=0` 重新计时。若时间原点也改变，重新创建上下文。 |

**关节顺序**　输入顺序为腰 yaw、pitch、roll，左臂 1–7，右臂 1–7，头部 1–2。
输出为腰 yaw、pitch，左臂 1–7，右臂 1–7。roll 固定为 0。可直接读取
`PUBLIC_JOINT_NAMES` 和 `JOINT_NAMES` 核对顺序。反馈来自仿真或实测，不能用
执行回执里的指令位置代替实测关节位置。

**时间和缓存**　`t_ns` 从 0 开始严格递增 5,000,000 ns。`stamp_ns` 和
`available_ns` 与它使用同一相对时间轴，满足源时间 ≤ 到达时间 ≤ 当前决策时间。
真实延迟输入保留原始源时间。没有新目标时传 `()`，不要重复提交旧包。
若原始回放为 50 Hz，先在调用端按位置线性插值、四元数短弧 SLERP 生成 200 Hz
序列，保留原始采样点，每拍只释放当拍已到达的目标。教师内部缓冲 25 ms，MPC
预览 15 ms，正常跟踪参考时刻依次为 t−25、t−20、t−15 和 t−10 ms。

**诊断和执行**　`ik.result` 的 1、2、3 分别表示精确解、近似解、失败。
`ik.admitted` 仅表示参考已被接收，不能据此判定成功。检查 `ik.position`
是否完整并结合 `ik.reason` 排查。启动时可能先保持，跟踪、保持、制动和复用
由各轴的 `tick.status` 标示。遇到无效指令时停止该次调用并排查，不以零加速度
或 NaN 伪造回执。执行器的 `target_feedforward` 使用目标 q、v 与实际采用的 a
计算力矩。腰部气动弹簧补偿也使用目标构型。

## 版本和配置

- A1 的 Express IK 来源为 `4992b2d9a763b995baefaa13e9dd91479c8020c7`。
  肘部满足躯干朝向或肩腕连线定义的任一外侧条件即可，修复和裁剪后再用实际 FK 检查。
- [IK 配置](config/analytic_ik_service_node.yaml) 保留本次回放的 yaw ±0.5 rad、
  pitch [0, 0.8] rad。IK 轨迹使用目标源时间戳。
- [控制器配置](config/controller.yaml) 与 [动力学模型](config/robot.urdf)
  配套使用。离线接口直接传入该 URDF 路径，无需启动 ROS 或安装模型网格。
  执行器沿用 `55af492238ad869ba2a7c7b573818cea8287bcab` 的版本。
