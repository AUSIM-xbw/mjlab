# Hotel / Express 解析求解隔离

本实现基于 `codex/ik_seperate_func@3733cbd`，用于 remote-merge/1859 的
mq02_kinematics（MR !236，main → br_feature_demo_express）代码整合。
本地实现分支为 `codex/ik-hotel-express-isolation`；不代表远端 MR 已更新或合并。

## 选择与模块边界

每个机型仍只有 `config/<model>/analytic_ik_service_node.yaml` 一个生产主配置。
`pipelines.general/auto.solvers` 继续选择 analytic_ik / skeleton_wbc / jacobian_wbc；
解析实现由同一个文件的以下配置指定，不新增 ROS 入口或运行时切换：

```yaml
analytic_ik:
  implementation: hotel  # 或 express
pipelines:
  general:
    solvers: [analytic_ik]
  auto:
    solvers: [analytic_ik]
```

- MZ2501 V1.0/V1.1/V1.2 选择 hotel；文档原先的 MZ2601 为型号笔误。
- MZ2603 V1.0/V1.1 选择 express，数值配置来自物流基线 db58fd5。
- 未声明选择器的旧非 WBS 配置沿用 hotel；含 wbs_solver 却未明确选择 express、
  未知实现、实现与 WBS schema 不匹配均报错，禁止静默回落。
- 物理模型、标定、数值参数保持各自原 schema；物流旧输入策略专用的三个
  `target_pose_max_position_jump_m` / `target_pose_max_orientation_jump_rad` /
  `target_pose_ema_alpha` 不属于当前共用预处理，不保留无效配置项。

```mermaid
flowchart TD
  C[单一机型 YAML] --> F[makeAnalyticSolver]
  F --> H[HotelAnalyticSolver / hotel]
  F --> E[ExpressAnalyticSolver / express]
  ROS[ROS 解码] --> P[共用 Preprocess FIFO 与完整快照]
  P --> S[Solver.step]
  H --> S
  E --> S
  S --> O[共用 Postprocess]
  O --> PUB[发布成功后提交 Solver / 头控历史]
```

公共输入输出为 `analytic_types.h`。外层不包含 hotel / express 运动学类型；
工厂只负责实例化，Runtime 仍只通过 `init/step/reset` 执行求解。
`hotel/core` 保存原有模型及碰撞实现，Skeleton 继续复用这套能力；
`express/core` 使用 `ik::express_core` 独立命名空间，模型独立持有参数、
腰部 worker pool、单臂和碰撞对象。物流四个运动学类也已去掉 MQ02_ 前缀。
两套数值算法不相互调用，不新建单臂 Solver 包装对象。

Express 的内存 YAML 构造使用原 `unifiedIkSection` 参数展开，复制值后初始化；
生产路径不生成临时 YAML、不依赖另一工作区。原文件入口保留供离线对照。
`express/SOURCE.json` 记录原始文件、提交和哈希。

## 运行语义与确认范围

用户于 2026-11-26 明确选择：**保持当前共用 Preprocess，验证相同完整快照下
求解结果一致**。物流旧 Runtime 的输入 TF、EMA、跳变拒绝及其接收调度不迁入。
因此本实现不宣称从相同原始 ROS 到达序列得到与物流旧 Runtime 完全相同的输出序列。

- FIFO、选帧、完整反馈年龄、夹爪 40 ms 合帧继续采用现有生产链路。
- 物流计算只读取交付快照，包括单手最终碰撞检查；不在求解后回读最新反馈。
- 每来源独立维护已发布的参考关节、theta、held 锚点和腰部运动历史。
  `step` 只提出历史；必要出口发布成功才提交。失败发送不提前推进历史。
- 中断需新鲜反馈重新 seed；失败后中断继续锁存，不能下一帧恢复使用旧 seed。
  reset 清会话历史；物理插值仍由原 Runtime 执行。
- 不引入旧物流 worker/收件箱、求解后 generation 取消或目标过期门控。
- 物流正常 pose 的 JointState 保留源时间，轨迹 Header 和单点绝对
  time_from_start 为同一源时间 +20 ms（含零时间与跨秒归一化）。独立夹爪、
  初始化、reset 不加偏移。hotel 偏移为 0，共用一个 Postprocess 实现。
- Skeleton 底盘跟随、WBC 联合底盘及现有独立底盘控制保持原链路。
  WBC 不新增独立夹爪发布分支。

## 数值验证

两个独立参考版本：

- hotel：`c80ee2c9c34079c34ed31233573544f4982b3863`（main）
- express：`db58fd554e5a6343b50ee88fbf15e32221aaa81c`（br_feature_demo_express）

`test/analytic_isolation/compare_branches.py` 从 Git 导出原版，分别编译原版与
迁移版核心，同一个回放驱动输入相同 YAML、目标、参考及历史。
直接比较序列化数值，不通过修改容差接受差异，不比较运行耗时。
酒店覆盖三个型号的 general/auto；物流覆盖两个型号 general/auto，另覆盖
1/2/4 worker 配置。每组含固定身体/腰部采样各 24 帧，覆盖连续目标、远目标、
交叉身体目标、单手掩码、发布参考与运动历史累计。
此驱动是确定性合成输入，不是录包或实机验证，也不证明所有输入都等价。

复现（zsh，logger 为实际构建出的依赖）：

```zsh
/usr/bin/python3 test/analytic_isolation/compare_branches.py \
  --work /tmp/ik-hotel-express-parity \
  --logger /tmp/mq02-solver-boundary-logger/source
source /tmp/mq02-solver-boundary-runtime/environment.bash
ctest --test-dir /tmp/mq02-solver-boundary-build \
  -R 'analytic_isolation_test|solver_backends' --output-on-failure
```

新增 `analytic_isolation_test` 检查 12 个物流 profile 的 Solver.step/核心对照、
来源隔离、失败发布后重试、reset/中断反馈年龄、轨迹 20 ms 跨秒及夹爪不偏移。
酒店原有 solver_backends 回归继续使用酒店实现。
旧酒店算法的物流模型测试显式引用 `test/fixtures/hotel/MZ2603_*` 的原配置，
不把新的物流 WBS 配置交给酒店模型，也不放宽原算法断言。

最终执行结果见本次实现记录；不以构建通过代替数值和接口验证。

## 2026-11-26 执行记录

- Release 全量构建通过；独立 `IK_PREPROCESS_ONLY` 构建/CTest 通过；安装后外部
  程序同时使用原模型 include 路径、hotel 新路径与 Preprocess 导出库通过。
  旧模型头路径只作转发，不保留另一份模型实现。
- 原分支独立构建差分：22 组、1056 帧全部比较字段一致；五份生产 YAML 的模型、
  标定、碰撞和求解数值段与对应原分支逐项相同。
  可追溯结果及基线/二进制哈希见 `test/analytic_isolation/reference_results.json`。
- C++ 全量初跑 52/56。两项旧酒店测试误读新物流配置，改为显式使用历史夹具后
  定向复测通过；再加入物流真实节点测试，结合复测为 **55/57**。
  剩余 `analytic_ik_service_analytic_fallback`（finite publishable outputs）和
  `wbc_runtime_additional_test`（guard condition invalid）与已有基线记录一致。
- Python 全量初跑 9/12；头控物流分支原先按同一时间戳配对两个话题，已改为
  精确校验轨迹 +20 ms（独立夹爪为 0），定向复测通过，结合复测为 **10/12**。
  剩余 waist1_control 的 held 冻结 NaN 与 passive_waist 左/右 held 冻结 NaN
  与既有记录一致。未放宽几何、碰撞、限位或 NaN 断言。
- 新增接口回归还覆盖真实 Unix 时间量级的运动历史步长：先证明总纳秒直接转
  double 会使结果不同，再保留原版 `double(sec) + double(nanosec)*1e-9` 顺序。
  这不是输出时间改写。原始失败记录 `/tmp/ik-isolation-time-before.log`。
- 真实物流事件测试验证生产工厂接线、独立夹爪、单手掩码、无新事件不重发和
  JointState/轨迹时间差；只使用 localhost ROS 域、隔离话题和合成反馈，无实机。

主要日志：`/tmp/ik-isolation-final-validation-build.log`、
`/tmp/ik-isolation-parity.log`、`/tmp/ik-isolation-cpp-tests.log`、
`/tmp/ik-isolation-cpp-retest.log`、`/tmp/ik-isolation-final-contracts.log`、
`/tmp/ik-isolation-python-tests.log`、`/tmp/ik-isolation-head-retest.log`、
`/tmp/ik-isolation-core.log`、`/tmp/ik-isolation-consumer.log`。
这些结果不构成“全量回归全通过”或实机部署验证。

## MZ2501 V1.2 main 节点差分

2026-11-26 应用户要求，进一步核对当前 MZ2501 V1.2 与 main 的输入输出一致性。
`git ls-remote origin refs/heads/main` 确认远端仍为 `c80ee2c9c34079c34ed31233573544f4982b3863`；
当前生产代码为 `ce289453df2c94f66953e251575a373445ed2f47`。工作区另有 RViz 工具和
本轮差分测试/文档，未修改生产算法或主 YAML。

原版从该提交导出，106 个 src/include/third_party、CMake 和机型 YAML 文件按
Git 原始 blob 校验一致（哈希时禁用工作区换行过滤）。两个原版生产可执行程序
完整独立 Release 编译，不链接当前分支的迁移数值库。当前分支使用已有 Release
生产构建。两版运行相同 logger、ROS 和数学依赖。

| 层次 | general | auto | 结果 |
| --- | --- | --- | --- |
| 独立原版/当前数值核心 | 48 帧 | 48 帧 | 所有序列化比较字段相同 |
| 实际节点完整输入输出 | 37 个事件 | 37 个事件 | 三个出口逐字段相同 |
| 其中：双臂成功、反馈跟随已发布命令 | 10 帧 | 10 帧 | 两侧成功、17 轴有限且相同 |

数值核心使用各自分支 YAML。节点夹具在启动前检查选中 general/auto 的业务字段、
模型/标定/限位/碰撞/求解/头控配置一致；旧 `run_whole_body: false` 与当前显式解析
选择作等价处理。临时配置仅改节点名、话题与 action 名，不关闭回零许可、不修改
限位、碰撞、采样或确认参数。ROS 域 207、localhost-only，未向用户 RViz 域 199
发送测试目标。首轮因本机缺 logger 固定路径配置退出，补齐临时日志配置后重跑通过，
不把这个启动失败算作数值不一致；测试结束移除本轮临时日志链接。

`test/analytic_isolation/compare_hotel_nodes.py` 向两个实际节点发送同一个 PoseArray
和同一份完整关节反馈，逐事件等待三个出口。比较 JointState、JointTrajectory 的
名称、位置、速度、力矩、NaN 掩码、Header、轨迹点与 time_from_start，以及 ik_result。
有限数值直接相等，不使用误差容差；NaN 按同槽掩码比较。两版各收到 74 个目标事件，
形成 222 对出口消息。新目标仅发送一次，有截止时间等待，不用固定睡眠假设求解完成。

覆盖连续双手目标、左右单手/held、双手无效、不可达目标及恢复、交叉身体目标、
空闲不重发、中断后反馈变化及重同步；源时间覆盖零、重复、倒序和跨秒边界。
auto 的全零 reset 反馈主要触发受限结果，因此另加弯臂可达反馈序列，并断言双臂
成功、17 轴有限；随后将同一输出作为两版的模拟反馈，验证连续历史推进。
这只是理想模拟反馈，不涉及实机动力学。

复现节点对照（先独立构建固定 main 原版与当前分支两个节点，并准备真实 logger
配置及 ROS 环境；以下沿用本次构建目录，命令兼容 zsh）：

```zsh
source /tmp/mq02-solver-boundary-runtime/environment.bash
/usr/bin/python3 test/analytic_isolation/compare_hotel_nodes.py \
  --main-source /tmp/ik-hotel-express-parity/hotel \
  --main-build /tmp/ik-main-c80ee2c-build \
  --current-build /tmp/mq02-solver-boundary-build \
  --work /tmp/ik-mz2501-main-parity/replay-new --domain 207
```

脚本拒绝已占用 ROS 域，结束时只回收自己启动的子进程。二进制、驱动和原始结果
哈希见 `test/analytic_isolation/mz2501_main_reference_results.json`。逐事件输入输出
保存在 `/tmp/ik-mz2501-main-parity/nodes-tracking/{general_config,auto_general_config}/replay.json`，
核心结果位于同一工作目录，节点构建日志为 `/tmp/ik-main-build.log`。
`analytic_ik_service_solver_backends` 本轮定向复测通过。

本轮结论仅覆盖上述输入、相同反馈与对应历史：未发现生产差异，无需修改求解代码。
未重跑全量测试，不覆盖独立夹爪/cmd_vel、物理 reset 插值时序、开启头控的配置、
auto 的第二 model 来源、ROS 收件竞争及时间阈值临界情况，也不证明所有可能输入
都完全等价。不能将已有全量基线失败改写为通过，或据此声称实机验证。
