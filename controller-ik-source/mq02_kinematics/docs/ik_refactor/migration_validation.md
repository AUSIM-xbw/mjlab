# 迁移与验证方案

本文件是整体迁移清单。2026-11-21 首批单类 Preprocess 核心已完成独立构建、C++ CTest 及 ASan/UBSan 检查，见 preprocess 实现方案；后续新增统一 Solver、三个后端和模型参数实例化，验证记录见 solver/implementation。未完成下表全链路迁移，不能将核心测试泛化为生产行为或实机验证。

## 现有文件到目标组件的映射

| 原位置 / 入口 | 目标 | 搬迁时不可遗失的行为 |
|---|---|---|
| main 配置/命令行、线程启动 | runtime 装配 + common/config | general/auto 选择、CPU 掩码、WBC 构造线程隔离 |
| main reset helpers / ResetExecutionState | runtime/reset_coordinator | 纯关节插值、真实反馈达标、cancel/timeout、seed 恢复 |
| main 正常循环、held、被动历史 | runtime + solver/analytic_ik | 目标事件驱动、held 目标生命周期、发布提交、部分来源共享 |
| ros_wrapper callback / takeTargetPose / gripper | transport/input + preprocess | 原子快照、pending、新旧帧覆盖、中断锁存、40 ms 合帧 |
| ros_wrapper publishJointCommand 等 | postprocess/analytic + transport/output | 命令空间、逐轴掩码、时间、19/21 槽及 model 路由 |
| head_control.h | postprocess/analytic 的独立组件 | 原始手输入、两层确认、无手保持、reset 与提交 |
| kinematic 模型 / FK / 单臂 solve | 复用 WholeBodyKinematic、WaistKinematic 和 SingleArmKinematic | 标定、零偏、肩轴偏置、theta 推荐区间、REMOTE_CONTROL |
| solveWithThetaSamplingImpl / solveWithWaistSampling | solver/analytic_ik | 候选阶段顺序、数值预算、连续性、回零与恢复排序 |
| solveWithThetaSamplingFree / chassis sampling | solver/skeleton_wbc 策略 + common 工具 | 独立 Free 语义、近似阈值及原排序，不混入普通 IK |
| self_collision_check.* / arm67_joint_limit.hpp | common/constraints | FK 夹爪、底盘球固定坐标、耦合单位、最终组合检查 |
| retarget.* / retarget_solver.* | solver/skeleton_wbc | mapper/标定、Theta/ChassisWaist 模式、发布后历史 |
| retarget_ros.* | preprocess/adapters + postprocess/skeleton + transport | 原 36 字段、odom/时间/使能、夹爪和底盘停止边沿 |
| whole_body_mode 订阅/输入状态 | preprocess + transport | 单 input_source、参考独立字段、地图/TF 快照 |
| whole_body_mode SolveAndPublish 数值部分 | solver/jacobian_wbc | 迭代、积分、active-set、gain/scale 时机 |
| whole_body_mode 轨迹/平滑/publish | postprocess/wbc + transport | MPC 绝对时间、诊断相对时间、速度前移和窗口 |
| realtime_reference / environment_map / point_cloud | 对应输入适配与只读服务 | 异步地图、负坐标体素、字节序、TF 与有效字段 |
| CMakeLists / coverage_scope / 旧测试入口 | 分层构建目标与测试分组 | 实际生产链接、Python 标签、覆盖物理行去重 |

旧 include 或类的兼容适配只作为过渡层；不得让新模块反向 include 旧 main 或重新继承 Node。测试中重命名 main 入口等耦合应逐步替换为可注入运行时接口，仍保留真实节点验收，不能只测 mock。

## 实施阶段

| 阶段 | 工作内容 | 出口条件 |
|---|---|---|
| P0 基线与配置细化 | 固定 main/消息/生产配置身份；按 D4/D7/D8–D10 细化状态选帧、窗口与路由 schema，核验 D11–D12 部署输入，明确 D13 TELEOP 输出时间编码；保存已有失败和离线回放结果 | 可区分既有问题与新回归，配置引用和能力完整 |
| P1 公共类型与模型 | 提取值对象、模型/FK/约束、单臂核心；实例化 gSolverParams | 同输入数值及异常语义等价；多实例不互相覆盖 |
| P2 Preprocess legacy | 搬迁缓存、门控、反馈、stream latch 与历史读取，仍使用原求解器 | 真实节点输入事件、夹爪、时间、resync 行为保持 |
| P3 Solver 后端 | 分别封装 analytic、Skeleton、Jacobian；拆出 reset coordinator | 每条旧链独立差分通过，保留调度与输出基线 |
| P4 Postprocess 与发送线程 | 输出编码独立，有界发送队列及本地发布结果登记 | 已交付帧不因输入替换或目标时间已过被丢弃；发送失败不误提交历史 |
| P5 TargetCmd 与 YAML 路由 | 接入锁定消息包、四后端 FSM/消息配置、TELEOP 最新包末帧、MODEL 时间锚点及 n1/n2 窗口、交付前整包替换、权限、FSM 缓存清空与单执行点 | 隔离输入→IK 发布边界验证时间编码、路由、输入替换及停止输出；不依赖下游改造 |
| P6 收尾 | 删除已完成迁移的旧重复实现，整理构建/安装/文档/覆盖范围 | main 为装配入口，所有目标目录独立、公共能力无副本 |

每阶段可独立 review；先证明旧基线结果再比较新实现，不把代码搬迁、策略调参和 TargetCmd 新行为混成同一差分。构建性能/耗时只记录环境和测量，不宣称桌面结果代表板端实时性。

## 行为验证矩阵

| 范围 | 复用回归 / 新增验收 |
|---|---|
| 几何和标定 | geometry_boundary、kinematic_forward_consistency、MZ2501/MZ2603 独立 URDF；原 origin/axis 链，不复制解析公式 |
| 连续选解 | arm_command_continuity、arm_distance_preference、approximate_branch_selection、analytic_fallback、passive_arm_continuity |
| 碰撞 | self_collision、chassis_collision、gripper_collision，覆盖候选 FK、保持、最终组合；涉及变化同步 IK 可视化 |
| 被动腰 | waist_ik_sampling、passive_joint_smoothing、录包自由回放；回零许可开/关、held、最长保持/恢复、预算 |
| 接收与时间 | ros_wrapper_gripper、gripper_pose_window、target_pose_stream_history、loop_timing、analytic_node_event、target_pose_resync |
| reset/节点 | reset_feedback_contract、analytic_reset_action、analytic_passive_node、main_runtime_contract；临时配置与完整独立反馈 |
| 头控 | head_control、head_follow_hand；原始手与 held 分离、限速、区域/跟踪切换、丢帧/发送失败不提交实际值 |
| Skeleton | retarget、retarget_timestamp、retarget_chassis_contract 及集成；Theta/ChassisWaist、Free 差分、odom 缺失与停止边沿 |
| WBC | whole_body_config/runtime/helpers、realtime_reference、point_cloud/environment_map、wbc_iteration_timebase、joint compatibility/runtime |
| FIFO | 反馈历史 N 与目标 n1/n2 独立需求、容量不足、历史上下文保留、坏帧标记、快照生命周期、并发无状态交叉；反馈无未来帧 |
| YAML / FSM | 四后端可配置状态与消息内容、类型/能力/资源冲突拒绝、未知状态、重复状态、A→B→A、切换清理尚未交付输入、当前帧继续输出及后端串行 reset |
| 异步发送 | 单执行域顺序、慢发送、新输入合并、当前帧完成后切换会话、部分发布失败、重复 receipt、发布历史登记 |
| TargetCmd | 真消息序列化、同 stamp 多 frame、mode/waist、名字映射、整包替换、空包、实例重启、纯夹爪、丢失持续速度 |
| TargetCmd 选帧 | TELEOP 最新有效包末帧，过去/未来 stamp 均供计算；MODEL 首个 stamp >= now，等于边界、n1/n2 为零、闭区间长度、前后不足、无锚点、重复唤醒去重、同 stamp 合帧、替换不混窗、ROS 跳时；不补执行上下文 |
| IK 输出边界 | 一个 TargetCmd 锚点只发一个执行点；MODEL 保留 t，即使求解后/发送时已过 t 也继续发送；TELEOP 编码待 D13。输入窗口与完整迭代不展开执行轨迹；交付后新包/FSM 变化不取消当前帧，速度停止与当前帧输出顺序验证 |

CTest 名称以届时 CMake 注册为准，上表是现有测试文件/主题映射。C++ 使用仓库要求的排除标签方式，Python 单列且不纳入 C++ 覆盖率。示例命令采用 zsh：

```zsh
ctest --test-dir <实际构建目录> --output-on-failure -LE 'pytest|lint'
ctest --test-dir <实际构建目录> --output-on-failure -L pytest
git diff --check
```

所有 Python CTest 保留 pytest 标签；覆盖率搬迁同时更新物理文件清单，gcovr 函数上下文重复行按 file/line 求并集，原始统计保留。

## 完成标准

三层可分别构造和测试；核心求解不依赖 ROS；不同后端共享一个 FK/单臂核心而保留独立策略；所有关键状态有唯一写入者；输出可追溯到不可变输入及发布版本；旧协议和新协议测试分开；无生产标定/限位/容差顺手修改。

完成范围到 IK 内部计划管理与发布边界：包括 YAML 路由、按状态选帧与目标窗口、Preprocess 交付前计划覆盖/清空、交付后顺序处理和单执行点输出，不以实现或验证下游取消为前置条件。消息依赖、机型坐标/权限映射和部署配置仍须在实施时核验；TELEOP 输出时间编码须明确后才能宣称新协议实现完成。独立 ROS 域、隔离话题与合成反馈验证不等于实机验收或下游全链路验证；回放报告须包含操作侧误差、held FK、冻结/最长保持、恢复和求解次数。
