# P1-12 Stage 0 特征测试报告

## 基线身份

- 分支：`refactoring_20260827_p1_12_long_function`
- 固定累计基线：P1-7 `dae668d`
- 相邻归因基线：P1-10 `612ee85`
- 容器：`9e8356f9265b`
- 镜像：`rk3588_compile:V1.6`
- 隔离 workspace：`/workspace/p1_12_stage0_ws`
- 构建类型：`Release`，`BUILD_TESTING=ON`

## 新增测试契约

- target：`test_wb_chain_characterization`
- case：`WbChainCharacterizationTest.ArmOnlySolveProducesFiniteReadablePlan`
- 责任/分支：刻画 `WbChain` 在 arm-only 轨迹、有效 body state 下的成功求解和 plan 读取行为。
- 确定性输入：内存内构造固定三点 `Larm1_Joint` 轨迹、固定关节状态和固定 MPC 参数；不依赖 rosbag、DDS 或 wall clock sleep。
- 期望结果：轨迹成功激活；`tick()` 后存在活动 plan；`readControlInto()` 能读到 `Larm1_Joint`；position、velocity 和底盘 Twist 均为有限值。
- 线程/锁属性：测试线程同步调用，不启动 solve/publish 后台线程；覆盖 plan 写入与带锁读取边界。
- 覆盖输出：`body_cmd` 与 `cmd_vel` 的内存消息等价接口。
- 仍未覆盖：该用例不单独断言 OSQP 数值最优解、不覆盖 chassis+arm 混合轨迹，也不替代全节点 topic 差分门禁。
- fixture/source SHA-256：`3CE5CB40A9C29EB2B064A761C2C169F1B255CBDEF0E49CE68FA957DCB6BD4A7B`

## 命令与结果

构建：

```bash
colcon build --packages-select mpc_controller \
  --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
```

结果：`mpc_controller` 构建通过，耗时 2 分 21 秒。

测试：

```bash
cd /workspace/p1_12_stage0_ws
source /opt/ros/humble/setup.bash
source install/setup.bash
ctest --test-dir build/mpc_controller \
  -R test_wb_chain_characterization --output-on-failure
```

结果：1/1 CTest wrapper 通过，0 失败，耗时 0.35 秒。

## 决策

Stage 0 特征测试在相邻基线 `612ee85` 上通过，可以开始提取 `WbMpcProblemBuilder`。本阶段仅增加测试和文档，不改变生产二进制行为。
