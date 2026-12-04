# P1-10 Stage 1：提取 WbCommandPublisher

## 目标

从 `WbChain` 中提取发布线程专属的命令构造职责，保持业务行为、线程归属和实时周期不变。

## 当前边界

`WbCommandPublisher` 负责：

- 从 `WbControlPlan` 选择当前发布步和夹爪 lookahead 步；
- 上肢位置/速度 PD、关节限位和 Waist 容差处理；
- 世界系底盘速度到 base_link 的转换；
- 底盘速度限幅、4WIS 逆解和舵角连续性历史；
- hold plan 去除底盘关节。

`WbChain` 继续负责：

- `pending_`、`running_`、`holding_` 生命周期；
- `current_plan_` / `hold_plan_` 与 `plan_mutex_` 的所有权和快照交换；
- 轨迹校验、激活、MPC/OSQP 求解和 solve-thread 状态；
- 工作链状态机引用和完成/退出回调。

## 线程与性能约束

- `WbCommandPublisher` 只由 publish loop 调用，内部历史不跨线程访问；
- `WbChain::readControlInto` 仍先在原有 `plan_mutex_` 下复制 `shared_ptr`，再执行发布计算；
- 未增加发布热路径锁、虚函数或逐拍动态分配；
- 4WIS 求解器在构造时创建一次，发布循环只调用 `solveWithContinuity`；
- 发布顺序保持为：plan 读取 -> 上肢 PD/限位 -> 底盘死区/4WIS -> MpcController 后处理。

## 验证门禁

- `test_wb_command_publisher`：底盘/上肢输出有限值、hold 去底盘；
- 原有 `test_four_wis_kinematics`、`test_four_wis_integration` 和其他 CTest；
- 300 帧 rosbag 的舵轮/轮毂输出帧数保持不变；
- 隔离 ROS domain 运行 `mpc`，确认节点不立即退出；
- 对比 solve 100 Hz、publish 200 Hz、odom 100 Hz 和 WB 发布耗时。

## 回滚

本阶段使用独立 Git 提交。若编译或集成测试失败，回到上一提交，不在编译容器的源码目录中手工修补。
