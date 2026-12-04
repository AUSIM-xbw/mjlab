# P1-12 重构计划：拆解 solveWholeBodyMpc

## 1. 基线与范围

- 特性分支：`refactoring_20260827_p1_12_long_function`
- 固定累计基线：P1-7 `dae668d`
- 相邻归因基线：P1-10 文档收口提交 `612ee85`
- 目标函数：`WbChain::solveWholeBodyMpc`
- 性质：纯重构，不修改控制算法、参数、topic、状态转换、失败降级或日志判定语义

本项只拆解 WB 单拍 MPC 问题准备过程。参数加载职责属于后续独立任务
`CONFIG-1_ParameterLoading`，不在本项中修改。

## 2. 必须保持的不变量

1. `solveWholeBodyMpc` 仍仅由 solve 线程调用，OSQP 继续由 `WbMpcSolver` 独占。
2. 活动关节、QP 关节顺序和 gripper/arm 子索引规则不变。
3. staged/two-stage 权重选择、fallback 数值和 terminal 权重规则不变。
4. Waist1/Waist2 越界时 clamp，其它上肢关节越界时拒绝本拍的规则不变。
5. body state 缺失时从执行轨迹点补初始状态的规则不变。
6. `x_ref/u_ref` 的扁平布局和传给 solver 的列矩阵布局不变。
7. solver 失败原因、standstill plan、plan mutex 和发布线程处理顺序不变。
8. solve 热路径不增加锁、虚调用、轨迹深拷贝或额外的逐拍容器分配。

## 3. 目标职责

新增 `WbMpcProblemBuilder`，只承担：

- 按 `qp_joint_order` 构造 Q/R/Rd 及 staged/terminal 权重；
- 从底盘状态、body state 和执行轨迹点构造 `x0`；
- 将扁平参考向量整理为 solver 所需的列矩阵；
- 把首拍优化控制量回填到 body reference point。

`WbChain` 继续负责轨迹生命周期、活动关节选择、参考序列采样、solver 调用、
失败降级、plan 构造与交换。

## 4. 实施阶段

| 阶段 | 内容 | 完成条件 |
|---|---|---|
| Stage 0 | 固化基线、补成功求解特征测试 | 新测试在相邻基线通过 |
| Stage 1 | 提取权重构造 | staged/two-stage/terminal UT 通过 |
| Stage 2 | 提取 x0、参考矩阵和结果回填 | 正常、fallback、Waist clamp、越界拒绝 UT 通过 |
| Stage 3 | 收敛编排函数并完成全量门禁 | CTest、合成场景、固定 CDR、真实 bag、性能门禁通过 |

## 5. 新测试契约

### WbChain 成功求解特征测试

- target：`test_wb_chain_characterization`
- 输入：固定 arm-only 三点轨迹、固定 body state、固定 MPC 参数
- 期望：链路激活并生成可读 plan；输出关节存在，position/velocity 为有限值
- 线程属性：测试同步调用 `tick/readControlInto`，不启动控制线程

### WbMpcProblemBuilder UT

- target：`test_wb_mpc_problem_builder`
- 覆盖：staged/two-stage 权重、terminal fallback、底盘/body/轨迹 x0 来源、
  Waist clamp、普通关节越界拒绝、参考矩阵布局、首拍控制量回填
- 输入：内存内固定 Eigen/ROS message，不依赖 wall clock 调度

## 6. 门禁

依次执行：

1. 新增 target 单独构建和运行；
2. `mpc_controller` 全量 CTest；
3. 全节点合成场景；
4. `real_wb.mpcbin`、`ddr.mpcbin`、`stop.mpcbin` 固定累计离线差分；
5. 真实 bag 业务检查；
6. 五轮交替性能门禁。

P1-7 累计差分是最终业务等价判断；`612ee85 -> candidate` 仅用于归因。

## Scope decision (2026-09-02)

The production implementation is intentionally limited to `buildWeights` and
`reshapeReferences`. `fillFirstControl` and `buildWholeBodyInitialState` remain inline
in `WbChain`; their extracted variants are retained only for attribution and are not
part of this release candidate.
