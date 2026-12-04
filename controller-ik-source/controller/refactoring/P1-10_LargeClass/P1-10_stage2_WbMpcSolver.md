# P1-10 Stage 2：WbMpcSolver

## 目标

把 WB 链路中与 MPC/OSQP 实例生命周期和结构约束相关的职责从 `WbChain` 移出，同时保持求解行为、线程所有权和热点路径成本不变。

## 实施拆分

Stage 2a（`c7e34e0`）：

- 提取执行参考点构造；
- 提取预测时域参考状态/控制序列构造；
- 集中 base/gripper 关节分类和权重回退规则；
- 保留原索引公式、失败原因和日志语义。

Stage 2b（`df58311`）：

- 新增 `include/wb_mpc_solver.h` 和 `src/wb_mpc_solver.cpp`；
- `WbMpcSolver` 独占 `mpc_base::MpcSolver` 和关节签名缓存；
- 迁移 A/B 模型、速度/位置上下界、OSQP 设置和 Δu 稀疏约束构造；
- `WbChain` 通过非虚成员调用 `ensureConfigured()` 和 `solve()`。

## 保留在 WbChain

- `pending_`、`running_`、`holding_` 轨迹生命周期；
- 活动关节和 QP 顺序的业务筛选；
- 外层迭代收敛与超时逻辑；
- standstill fallback；
- `current_plan_` / `hold_plan_` 及 `plan_mutex_`。

## 性能与线程不变量

- `WbMpcSolver` 只在 `WbChain` 构造时分配一次；
- OSQP 继续由 solve thread 独占；
- solver 仍只在关节签名变化时重建；
- warm start、10000 次迭代上限、`1e-5` 绝对/相对容差不变；
- 没有新增互斥锁、虚函数、矩阵深拷贝或逐拍 solver 创建。

## 验证

- 镜像：`rk3588_compile:V1.6`；容器：`9e8356f9265b`；
- Release 构建成功；
- 4/4 CTest 通过；
- `colcon test-result --verbose`：19 tests、0 errors、0 failures、0 skipped；
- 300 帧真实 rosbag 提取数据回放：舵角 300/300、轮毂速度 300/300。

## 恢复点

- Commit：`df58311`；
- 快照：`controller_p1_10_stage2_df58311.tar.gz`；
- SHA-256：`82F60849559E0A642EB1820CF29926BB79D95405ECC225085A6EBC8605A83DBE`。
