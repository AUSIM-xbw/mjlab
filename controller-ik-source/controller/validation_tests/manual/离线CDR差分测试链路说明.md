# mpc_controller 离线 CDR 差分测试链路说明

本文说明 `mpc_controller` 离线 CDR 差分测试中各个文件的职责、调用关系，以及
`prepare_mpc_offline_overlay.py` 如何驱动测试专用入口生成和构建。重点是区分：

- 从 rosbag 生成输入归档；
- C++ 侧读取/写出归档；
- 驱动完整控制器执行离线计算；
- 对比两个版本的输出。

## 一、整体链路

```text
rosbag2 目录
    │
    │ tools/mpc_offline_input_archive.py
    ▼
input.mpcbin + input.mpcbin.manifest.json
    │
    ├─────────────────────────────┐
    │                             │
    │ P1-7 离线 overlay            │ 重构版本离线 overlay
    │                             │
    ▼                             ▼
mpc_offline_runner             mpc_offline_runner
    │                             │
    ▼                             ▼
p1_7.mpcout                   candidate.mpcout
    └──────────────┬──────────────┘
                   │
                   │ tools/compare_mpc_offline_outputs.py
                   ▼
              typed 差分报告
```

## 二、端到端调用关系

下面这张图展示“人工/测试脚本”如何依次驱动归档准备、overlay 构建、离线 runner
和输出比较。这里的 `mpc_offline_runner` 不是自动发现或自动生成的，必须先由
`prepare_mpc_offline_overlay.py` 准备临时源码，再通过 `colcon build` 编译出来。

```text
人工 / 测试脚本
      │
      ├── git archive <commit>
      │       └── 创建临时生产源码树
      │
      ├── prepare_mpc_offline_overlay.py
      │       └── 修改临时源码、注入 offline API 和 runner target
      │
      ├── colcon build
      │       └── 编译 mpc_offline_runner
      │
      ├── mpc_offline_runner
      │       ├── load(input.mpcbin)
      │       ├── 调用 offlineSolveStep()
      │       ├── 调用 offlinePublishStep()
      │       ├── 调用 offlineWheelOdomStep()
      │       └── 写出 output.mpcout
      │
      └── compare_mpc_offline_outputs.py
              └── 比较 baseline.mpcout 与 candidate.mpcout
                  └── 生成 typed 差分报告
```

对应的职责关系是：

```text
git archive
  = 固定待测源码版本

prepare_mpc_offline_overlay.py
  = 在临时副本中增加离线测试 seam

colcon build
  = 把临时副本编译为 mpc_offline_runner

mpc_offline_runner
  = 读取输入、驱动完整 MpcController、采集输出

compare_mpc_offline_outputs.py
  = 对两个版本的输出做语义和数值差分
```

## 三、谁负责生成 `.mpcbin`？

### `tools/mpc_offline_input_archive.py`

这个 Python 工具负责：

```text
rosbag2 → .mpcbin
```

它使用 `rosbag2_py.SequentialReader` 读取 rosbag，完成以下工作：

1. 读取 bag 中的 topic 名称和 ROS 消息类型；
2. 选择需要注入 `MpcController` 的输入 topic；
3. 保留每条消息的原始 CDR 二进制 payload；
4. 将绝对时间戳转换为相对于首条消息的 `offset_ns`；
5. 写入 topic 表和消息记录；
6. 生成 `.mpcbin.manifest.json`，记录来源 bag、topic/type、记录数、参数文件哈希和归档哈希。

例如：

```bash
python3 tools/mpc_offline_input_archive.py \
  /path/to/rosbag \
  refactoring/P1-10_LargeClass/offline_inputs/real_wb.mpcbin \
  --params-file config/controller.yaml
```

输入归档格式使用文件头 `MPCINP01`。

## 四、`mpc_offline_archive.hpp` 的职责

文件：`test/offline/mpc_offline_archive.hpp`

它**不读取 rosbag，也不负责生成 `.mpcbin`**。它是 C++ 侧的归档格式读写实现，负责：

- 读取已经生成的 `.mpcbin`；
- 创建并写出 `.mpcout`；
- 保存和恢复 topic 元数据及原始 CDR 字节。

### 1. 读取输入归档

```cpp
auto archive = mpc_offline::load("real_wb.mpcbin");
```

`load()` 会校验：

- 文件头 `MPCINP01`；
- 归档版本；
- topic 表；
- 每条消息的时间偏移、topic ID、payload 长度和 CDR 字节。

对应的数据结构是：

```text
Archive
├── first_timestamp_ns
├── topics[]
│   ├── id
│   ├── name
│   └── type
└── records[]
    ├── offset_ns
    ├── topic_id
    └── payload (CDR bytes)
```

### 2. 写出控制器输出归档

```cpp
mpc_offline::Writer writer("candidate.mpcout", output_topics);
writer.write(offset_ns, topic_id, serialized_message);
```

`Writer`：

- 创建输出文件；
- 写入输出 topic 表；
- 接收 `rclcpp::SerializedMessage`；
- 保留 ROS 消息重新序列化后的 CDR 内容；
- 写出时间偏移、topic ID、payload 长度和 payload。

输出归档使用文件头 `MPCOUT01`。

因此它只负责“归档格式的 C++ 读写”，不负责算法，也不负责差分比较。

## 五、`mpc_offline_runner.cpp` 的职责

文件：`test/offline/mpc_offline_runner.cpp`

它是离线测试执行器，负责把固定的 `.mpcbin` 输入送入完整的 `MpcController` 业务逻辑，
并采集所有关键输出。

### 执行步骤

1. 调用 `mpc_offline_archive.hpp::load()` 读取 `.mpcbin`；
2. 根据 topic 类型将 CDR payload 反序列化成 ROS 消息；
3. 构造 `MpcController(false)`；
4. 使用 `SingleThreadedExecutor` 管理测试节点；
5. 按归档时间推进虚拟 ROS 时间；
6. 调用离线输入回调；
7. 手动执行 solve、publish 和 wheel odom 单步；
8. 通过 `HarnessNode` 订阅输出并交给 `Writer` 写入 `.mpcout`。

### 输入注入

例如：

```cpp
controller->offlineWholeBodyTraj(...);
controller->offlineBodyState(...);
controller->offlineOdom(...);
```

这些函数最终调用生产回调：

```text
offlineWholeBodyTraj() → WholeBodyTrajCallback()
offlineBodyState()     → BodyStateCallback()
offlineOdom()          → OdomCallback()
```

### 虚拟调度

runner 不依赖 rosbag playback 的墙钟调度，而是固定按以下周期手动执行：

| 单步 | 周期 |
|---|---:|
| solve | 10 ms |
| publish | 5 ms |
| wheel odom | 10 ms，`dt = 0.01 s` |

同一虚拟时间点的处理顺序固定为：

```text
输入注入 → solve → publish → wheel odom
```

## 六、`offlineSolveStep()` 等函数在哪里实现？

这些函数不是生产源码中长期存在的业务接口，而是由
`tools/prepare_mpc_offline_overlay.py` 在临时 overlay 中注入的测试 seam。

脚本会向临时副本的 `mpc.h` 增加：

```cpp
explicit MpcController(bool start_threads);
void offlineSolveStep() { solveStep(); }
void offlinePublishStep() { publishStep(); }
void offlineWheelOdomStep(double dt) {
    if (wheel_odom_) wheel_odom_->offlineStep(dt);
}
```

同时把原来的循环拆成“线程循环外壳 + 单步业务函数”：

```cpp
void MpcController::solveLoop() {
    while (rclcpp::ok() && running_) {
        solveStep();
        sleep_until(...);
    }
}

void MpcController::solveStep() {
    // 原 solveLoop 中的业务主体
}
```

发布循环采用同样方式：

```text
publishLoop() → publishStep()
```

轮式里程计则在临时 overlay 中增加 `WheelOdomComputer::offlineStep(double dt)`，
复用原有的状态校验、轮速计算、车体速度计算、里程计积分和发布逻辑。

因此：

```text
生产模式：solveLoop()/publishLoop()/odomLoop() 按墙钟线程周期运行
离线模式：runner 手动调用 offlineSolveStep()/offlinePublishStep()/offlineWheelOdomStep()
```

离线模式执行的是相同的业务主体，只改变调度方式。

## 七、`prepare_mpc_offline_overlay.py` 是谁调用的？

这个脚本不会由 `mpc_offline_runner.cpp` 自动调用，也不是普通 `colcon build` 自动执行的。
它是离线差分构建流程中的显式准备步骤，通常由测试脚本或工程师手动调用。

### 完整构建流程

#### 1. 从指定 commit 创建临时源码树

```bash
git archive <commit> | tar -x -C /workspace/stageN_offline/src/controller
```

临时树只包含已提交的生产源码。

#### 2. 执行 overlay 准备脚本

```bash
python3 tools/prepare_mpc_offline_overlay.py \
  /workspace/stageN_offline/src/controller
```

脚本会在临时树中：

- 复制 `mpc_offline_archive.hpp` 和 `mpc_offline_runner.cpp`；
- 修改临时的 `mpc.h`、`mpc.cpp`、`wheel_odom.h/.cpp`；
- 向临时 `CMakeLists.txt` 添加 `mpc_offline_runner` target；
- 输出 `harness_sha256`。

#### 3. 编译临时 overlay

```bash
colcon build \
  --packages-select mpc_controller \
  --cmake-args -DCMAKE_BUILD_TYPE=Release
```

构建结果通常包括：

```text
mpc
mpc_offline_runner
```

其中 `mpc` 是正常生产节点，`mpc_offline_runner` 仅用于离线测试。

#### 4. 运行离线 runner

```bash
/workspace/stageN_offline/build/mpc_controller/mpc_offline_runner \
  input.mpcbin \
  candidate.mpcout \
  --ros-args \
  --params-file controller.yaml \
  -p use_sim_time:=true
```

#### 5. 比较两个版本输出

```bash
python3 tools/compare_mpc_offline_outputs.py \
  baseline.mpcout \
  candidate.mpcout \
  --report report.json
```

## 八、为什么使用临时 overlay？

离线 seam 只服务测试，不应写入生产节点的长期业务接口。临时 overlay 可以保证：

- 生产 `mpc` 不携带离线测试入口；
- 不改变正式部署产物；
- 每次测试都可绑定具体源码 commit、harness hash 和 runner hash；
- 测试调度代码与控制算法实现隔离；
- P1-7 与候选版本使用相同 harness，差异更容易归因。

最终边界如下：

```text
生产源码
  └─ 正常构建 → mpc

生产源码副本
  └─ prepare_mpc_offline_overlay.py
       └─ 临时测试 seam
            └─ 构建 → mpc_offline_runner
```

一句话总结：

> `mpc_offline_input_archive.py` 负责 `rosbag → .mpcbin`；
> `mpc_offline_archive.hpp` 负责 C++ 取 `.mpcbin` 和写出 `.mpcout`；
> `mpc_offline_runner.cpp` 负责驱动完整控制器进行离线回放；
> `prepare_mpc_offline_overlay.py` 负责在临时源码副本中注入测试入口并准备 runner 构建；
> `compare_mpc_offline_outputs.py` 负责比较两个输出归档。
