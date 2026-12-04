# RK3588 (arm64) 部署指南

本文档说明如何在 RK3588（arm64 / aarch64）板上从零部署并运行 `mpc_robot`
（DDR + 整身 WB 两条 MPC 链路，基于 `mpc_base` 通用求解库）。

> 代码本身与架构无关（纯 C++17 + CMake），arm64 完全兼容。需要做的只是
> 在板上**重新编译**第三方求解库和整个 colcon workspace，不能直接搬运
> x86 编译产物（.so / .a / install 目录）。

## 1. 依赖总览

| 依赖 | 用途 | arm64 获取方式 |
|------|------|----------------|
| ROS2 Humble | 中间件 + 消息 | 官方 arm64 deb |
| Eigen3 | 线性代数 | `apt` |
| OSQP | QP 求解器底层 | 源码编译 |
| OsqpEigen | OSQP 的 Eigen 封装 | 源码编译 |
| `morphi_msgs` | 统一接口消息（含 NavPolyTraj） | 随 `msgs` 一起 build |
| `traj_opt` | 轨迹基础库（gcopter/minco） | 随 workspace 一起 build |

> 注：`mq03_description`（URDF 可视化）只在 rviz 仿真时需要，真机部署可不构建。

## 2. 系统级依赖安装

```bash
# ROS2 Humble（若板上已装可跳过）
# 参考 https://docs.ros.org/en/humble/Installation.html （arm64 deb 源）

# 基础构建工具与 Eigen
sudo apt update
sudo apt install -y build-essential cmake git \
    python3-colcon-common-extensions \
    libeigen3-dev

# ROS2 依赖包
sudo apt install -y \
    ros-humble-pcl-conversions \
    ros-humble-tf2 ros-humble-tf2-geometry-msgs \
    ros-humble-robot-state-publisher ros-humble-rviz2
```
## 3. 编译安装 OSQP + OsqpEigen（arm64）

x86 上的 `/usr/local/lib/libosqp.so`、`libOsqpEigen.so` **不能搬运**，必须在
板上重新编译。

```bash
# --- OSQP ---
cd ~/deps
git clone --recursive https://github.com/osqp/osqp.git
cd osqp && mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j$(nproc)
sudo make install

# --- OsqpEigen ---
cd ~/deps
git clone https://github.com/robotology/osqp-eigen.git
cd osqp-eigen && mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j$(nproc)
sudo make install

# 刷新动态库缓存
sudo ldconfig
```

MZ2603 的共享关节 MPC 采用并行度大于 1 时，给上面的 OSQP CMake 命令增加以下参数：

```text
-DOSQP_ENABLE_INTERRUPT=OFF -DOSQP_ENABLE_PROFILING=ON
```

使用与 OsqpEigen 一致的 OSQP 版本、数值和索引类型。构建 controller 时指向该 OSQP 安装，
并在 ARM64 包中一起发布匹配的 `libosqp.so`。检查运行环境的动态库解析路径，
确认加载该库，并通过 `readelf -Ws` 核对库不含 `osqp_start_interrupt_listener`。

安装后确认：

```bash
ls /usr/local/lib/libosqp* /usr/local/lib/libOsqpEigen*
ls /usr/local/lib/cmake/OsqpEigen/OsqpEigenConfig.cmake
```

> 当前 x86 验证环境用的是 OSQP + OsqpEigen 0.11.x，建议板上保持同主版本，
> 避免 API 差异。

## 4. 获取代码

需要的源码包（放在 `mpc_ws/src/` 下）：

```
mpc_ws/src/
├── mpc_base/         # 通用 MPC 求解库（软链或实体目录）
├── mpc_robot/        # DDR + WB 控制节点（本包）
├── msgs/             # 提供 morphi_msgs
├── ddr_nav/          # 提供 global_planning、path_search、traj_optimizer 等
└── mq03_description/ # 可选：URDF 可视化（真机可省）
```

`mpc_base` 在 x86 上是软链（`src/mpc_base -> ../../mpc_base`）。板上建议直接放
**实体目录**，避免软链路径在新机器上失效：

```bash
# 若用 git 拉取，确保 mpc_base 是实体目录而非悬空软链
ls -l mpc_ws/src/mpc_base   # 应为目录，不是断链
```

## 5. 构建 workspace

构建顺序由 colcon 自动按依赖拓扑解析（`morphi_msgs`/`traj_opt` → `mpc_base`
→ `mpc_robot`），无需手动指定。

```bash
source /opt/ros/humble/setup.bash
export LD_LIBRARY_PATH=/usr/local/lib:$LD_LIBRARY_PATH   # 让 colcon 找到 OSQP

cd ~/mpc_ws
# 首次全量构建（含消息和依赖库）
colcon build --symlink-install \
    --cmake-args -DCMAKE_BUILD_TYPE=Release

# 仅重编控制节点（改了 mpc_base/mpc_robot 后）
colcon build --packages-select mpc_base mpc_robot \
    --cmake-args -DCMAKE_BUILD_TYPE=Release
```

> RK3588 内存有限时，并行编译可能 OOM。可加 `--parallel-workers 2` 或
> `MAKEFLAGS="-j4"` 限制并发。

## 6. 运行时环境

`mpc` 启动时通过设备树或 SoC ID 识别 RK3588/RK3588S。`/device_info/identity` 中的 `HARDWARE_VERSION=MZ2603_*` 启用 CPU 4–5 的 MPC 掩码，为普通和 auto IK 分别留出 CPU 6、7。其他 RK3588 机型使用 CPU 4–7。节点构造时，求解、发布、共享轨迹 worker 和里程计线程继承启动掩码。MZ2603 要求 cpuset 同时允许 CPU 4 和 CPU 5。初始化绑核失败时，节点输出错误并退出。

启用力控共享轨迹时，节点构造完成后将主线程切换到 CPU 0–3。ROS `MultiThreadedExecutor` 在 `spin()` 时从主线程继承该掩码，FSM、IK 订阅、`/body_state` 和停机请求等回调都由这组线程运行。容器 cpuset 允许至少一个小核时可启用这项分配，切换失败会记录 `[executor affinity]` 告警并沿用启动掩码。部署后可对照发布间隔、反馈到达和停机回调响应。

在 RK3588 上，controller 通过 Morphilog 启动独立的 `mlog-cleanup` 线程，把日志老化清理放到 CPU 0–3。日志写入和刷盘仍由原来的日志线程负责。编译 controller 前需重建并安装提供 `init_for_node_with_cleanup_affinity` 的 Morphilog。若运行环境禁止使用小核，Morphilog 会告警并由日志线程执行老化清理。

启用力控共享轨迹时，controller 在 ROS 执行器启动前识别本进程的 Fast DDS 2.6
异步 FIFO 发送线程，并将该线程绑定到 CPU 0–3。识别依赖板端 Fast DDS 2.6
动态库导出的发送函数符号。启动日志 `[fastdds affinity]` 会给出目标 TID，
识别不唯一、符号不可用或绑核失败时保留原亲和性。板端验收同时比较 MPC 分发间隔
和接收侧 `/body_cmd` 的间隔。

启动后可在板上检查线程名和有效绑核。RK3588 启用力控共享轨迹且所有核均可用时，主线程（TID 等于 PID）、ROS 执行器和 `mlog-cleanup` 显示 `0-3`。MZ2603 求解和发布线程显示 `4-5`，其他机型显示 `4-7`。

```bash
mpc_pid=$(pgrep -n -x mpc)
grep -HE '^(Name|Cpus_allowed_list):' /proc/"$mpc_pid"/task/*/status
```

每个新终端都要 source，并把 OSQP 库路径加入 `LD_LIBRARY_PATH`（否则节点
启动会报 `libOsqpEigen.so: cannot open shared object file`）：

```bash
source /opt/ros/humble/setup.bash
source ~/mpc_ws/install/setup.bash
export LD_LIBRARY_PATH=/usr/local/lib:$LD_LIBRARY_PATH
```

建议把上面三行写进 `~/.bashrc` 或一个 `env.sh`，避免每次手敲。

启动控制节点：

```bash
ros2 run mpc_robot mpc_robot --ros-args \
    --params-file ~/mpc_ws/src/mpc_robot/config/MZ2501_V0.5/controller.yaml \
    -r __node:=mpc_node
```

> 仓库自带的 `launch/mpc_real.launch.py` 引用的是旧包名 `mpc_controller`，
> 当前包名是 `mpc_robot`，直接用上面的 `ros2 run` 启动，或自行更新 launch。

## 7. 话题接口

| 方向 | 话题 | 类型 | 说明 |
|------|------|------|------|
| 订阅 | `/mpc_trajectory` | `JointTrajectory` | 整身 WB 参考轨迹 |
| 订阅 | `traj` | `morphi_msgs/NavPolyTraj` | DDR 底盘轨迹 |
| 订阅 | `/body_state` | `JointState` | 关节反馈（WB 激活必需） |
| 订阅 | `odom` | `nav_msgs/Odometry` | 底盘里程计（激活必需） |
| 发布 | `/body_cmd` | `JointState` | 整身关节指令输出 |
| 发布 | `cmd_vel_ttttt` | `Twist` | 底盘速度指令 |

WB 链路激活需要同时满足：收到 `/mpc_trajectory`、`/body_state`（含目标关节）、
`odom`，且轨迹关节角在 `config` 限位内（超限会被 `validateTraj` 整条拒收）。

## 8. 性能与调参

- WB 单次 QP：`nx=nu=19, N=30`，约 1140 维。RK3588 A76 核上预计
  10~30ms / 次，`osqp_solve_rate_limit=20Hz`（50ms 预算）有充足余量。
- DDR 内层 SQP 每次 `solveMPCV` 都重置 OSQP（warm-start 失效），
  `max_iter=150` 在 arm 上可能偏慢。**若 DDR 求解超时，优先把
  `config/MZ2501_V0.5/controller.yaml` 里的 `max_iter` 降到 10~20。**
- 建议构建时务必带 `-DCMAKE_BUILD_TYPE=Release`（`-O3`），Debug 构建在
  arm 上会慢一个数量级。

## 9. 部署自检清单

```bash
# 1. OSQP 库就位
ls /usr/local/lib/libOsqpEigen.so && echo "OSQP OK"

# 2. 节点可执行
ros2 pkg executables mpc_robot

# 3. 裸启动不崩（3 秒自检）
timeout 3 ros2 run mpc_robot mpc_robot --ros-args \
    --params-file ~/mpc_ws/src/mpc_robot/config/MZ2501_V0.5/controller.yaml \
    -r __node:=mpc_node
# 退出码 124 = 正常存活；127 = 缺库；其它 = 参数/崩溃

# 4. 话题齐全
ros2 node info /mpc_node | grep -E "Subscribers|Publishers" -A8
```

## 10. 常见问题

| 现象 | 原因 | 解决 |
|------|------|------|
| `libOsqpEigen.so: cannot open` | `LD_LIBRARY_PATH` 没含 `/usr/local/lib` | export 后重启节点 |
| `find_package(osqp) failed` | OSQP 没 `make install` 或 ldconfig | 重装 + `sudo ldconfig` |
| WB 一直 `chain=idle` | 缺 `/body_state` 或 `odom` | 确认上游在发这两个话题 |
| `[WB callback reject] out of limit` | 轨迹关节角超 config 限位 | 放宽对应版本目录下的 `controller.yaml` 限位或上游裁剪 |
| 编译 OOM | 3588 内存不足 | `colcon build --parallel-workers 2` |
| DDR 求解慢/超时 | `max_iter=150` + 每次重置 OSQP | 降 `max_iter` 到 10~20 |
