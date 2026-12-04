> 2026-11-26：解析 IK 已按机型隔离为 `hotel` / `express`，由同一主 YAML 的
> `analytic_ik.implementation` 选择，保留共用 FIFO → Solver → Postprocess。
> [目录、运行差异和原分支差分验证](docs/ik_refactor/solver/hotel_express_isolation.md)。

# mq02_kinematics

2026-11-26 FIFO 统一：Analytic、Skeleton、Jacobian WBC 已共用 Preprocess 的目标/反馈 FIFO、窗口选择与快照组装，删除适配器的独立最新输入缓存。窗口需求由 Solver.init 声明，当前算法仍为单点；容量在同一 YAML 的 preprocess 段配置。物理 reset、底盘控制、求解/发布规则保留。详见 [输入数据流](docs/ik_refactor/preprocess/implementation.md)；全量构建、独立核心与安装消费验证通过；C++ 53/55、Python 10/12，保留已有失败。验证结果见 [本批记录](docs/ik_refactor/solver/implementation.md#生产-fifo-统一2026-11-26)。

2026-11-26：生产链路选择统一为同一 YAML 顶部的 `pipelines.general/auto.solvers`，
支持解析、Skeleton、WBC 单独运行及显式并行；五个机型默认仍为解析链路。
配置字段、组合样例和旧配置迁移见 [当前生产配置说明](docs/ik_refactor/pipeline_configuration.md)。
Release 全量构建、12 项相关 C++ 回归及 4 项 Python 集成通过；本批未重跑全量测试集。

2026-11-25 Preprocess 生产接入：普通/auto、Skeleton、Jacobian WBC 的输入缓存、FIFO 与快照组装已迁入 `src/preprocess/adapters/`。ROS 负责解码，runtime 只取完整 `prepared.frame` 调用 `Solver.step`，Postprocess 使用同帧上下文，必要出口发布成功后提交历史。物理 reset、独立底盘控制、夹爪单发和 WBC 周期/断流停止语义保留；没有新增 YAML 或发送线程。正式 TargetCmd ROS/FSM 路由仍待实现。详见 [当前架构](docs/ik_refactor/module_layout.md) 和 [Preprocess 输入契约](docs/ik_refactor/preprocess/implementation.md)。 全量构建、独立核心与安装接口消费通过；C++ 52/54，Python 初跑 8/11，reset 定向及整组复测通过，初跑异常与遗留失败保留在 [验证记录](docs/ik_refactor/solver/implementation.md#preprocess-生产接入验证2026-11-25)。

ROS 2 analytic IK package for MQ02 whole-body kinematics. The main node consumes arm target poses, gripper targets, and waist targets, then publishes IK joint commands.

2026-11-25 功能目录收敛：`main.cpp` 已变为薄入口，启动、三条运行链路、物理 reset 和底盘控制进入 `src/runtime/`；消息适配与发布进入 `src/transport/ros/`；解析/Skeleton/WBC 输出处理进入 `src/postprocess/`。共享运动学、约束、配置分别归入 `src/common/` 子目录，C++ 回归统一归入 `test/`。实际边界与调用图见 [功能目录说明](docs/ik_refactor/module_layout.md)。本次目录迁移没有新增 YAML 或发送线程；后续 Preprocess 接入进展见上文。全量构建及独立安装消费验证通过；C++ 51/53、Python 9/11 通过，遗留失败与对照见 [验证记录](docs/ik_refactor/solver/implementation.md#功能目录收敛2026-11-25)。

2026-11-20：基于飞书架构与 SMR 1390 的 [IK 分层重构设计](docs/ik_refactor/README.md)
已按 preprocess / solver / postprocess 分目录编写，包含用户确认的
三线程及连续/Free 策略隔离。2026-11-21 更新 [Preprocess 选帧设计](docs/ik_refactor/preprocess/implementation.md)：
TELEOP 取最新有效 TargetCmd 包末帧，不按时间戳调度；MODEL 找首个 stamp >= now 的帧 i，
按 Solver 需求提供 [i-n1,i+n2] 目标窗口。反馈只有历史，目标指令包含历史和未来帧；
这取代旧版统一未来点提前调度。补充 [YAML 路由与 FSM 生命周期](docs/ik_refactor/routing_configuration.md)：
四类后端的响应状态与接收内容可配置，FSM 切换清空 IK 待执行计划，TargetCmd 每时间组
仅输出一个执行点，输入前后窗口不展开为执行轨迹。TELEOP 输出时间编码单列待定。
整体设计范围到 IK 发布边界。2026-11-21 已按用户要求实现单类输入核心
[`ik::Preprocess`](src/preprocess/preprocess.h)（[实现](src/preprocess/preprocess.cpp)）：
目标合帧、按 FSM 选帧/窗口、反馈历史、事件锁存、来源/计划版本及线程安全值快照。
接口和接入顺序见 [单类实现方案](docs/ik_refactor/preprocess/implementation.md)。
构建目标 `ik_preprocess`，可通过 `-DIK_PREPROCESS_ONLY=ON` 独立编译与执行 C++ CTest；
Debug 与 ASan/UBSan 验证已通过。该类尚未接入生产 ROS callback/main，正式消息适配和
发布结果登记等仍由外层接入，不能把独立核心测试视为整条 IK 链路或实机验证。
2026-11-21 后续设计简化：Preprocess 交付后直接 Solver → Postprocess → 发送；
新包替换/FSM 清空仅处理尚未交付输入，不再取消在途结果或做求解后/发送前目标时间检查。
MODEL 输出保留锚点 t，反馈新鲜度、算法约束和发布后历史提交仍保留。本次仅修订设计，
isCurrent 仅保留为输入缓存身份查询；2026-11-25 生产适配已接入，该接口不作为下游发送门控。

2026-11-21 Solver 代码：新增 [统一接口](src/common/solver.h)
以及 [Analytic](src/solver/analytic_ik/analytic_ik_solver.h)、
[Skeleton](src/solver/skeleton_wbc/skeleton_wbc_solver.h)、
[Jacobian](src/solver/jacobian_wbc/jacobian_wbc_solver.h) 三个后端，复用已有求解核心。
`gSolverParams` 已实例化；回零许可窗口显式绑定所属模型参数。
后续按用户要求移除冗余单臂包装，直接复用 [WholeBodyKinematic](src/common/robot_model/kinematic.h)
及其持有的 WaistKinematic、左右 SingleArmKinematic 和 CollisionChecker；四个类统一去掉 MQ02_ 前缀。
此次简化后全量构建通过，22 项相关 C++ 回归 21 项通过；唯一未通过项仍为已确认的旧解析回放断言。
`step` 返回只读输出与历史提案，`recordPublication` 在实际发布后提交；不检查下游轨迹替换或目标过期。
2026-11-21 生产 main 的普通/auto、Skeleton 分支及 WBC 节点现已统一通过 `Solver::init/step/reset` 调用；
IK 采样、seed 恢复、retarget 求解与 WBC 迭代均在对应后端内。
2026-11-25 进一步移除外层模型依赖：`init` 返回只读模型描述，`MQ02_Ros` 仅保存腰型、方向和发布符号的值副本，WBC 节点仅保存关节映射及默认状态，不再创建额外 RobotModel。
头看手需要的 body 系原始手位置由同一次 `step` 使用实测腰位转换，独立于 IK 成败和 held 补偿。
物理 reset 插值由 runtime/reset 经 transport 发布，底盘独立 tick 与速度停止逻辑保留；无新增 YAML。
2026-11-25 验证：Release 全量构建通过，52 项 C++ 回归结合配置夹具定向重跑有 50 项通过；
另行 8 项相关 Python 集成全部通过。剩余解析回放、WBC executor 两项错误与既有记录一致，
具体用例、环境和日志见 [Solver 实现文档](docs/ik_refactor/solver/implementation.md)。
后处理模块构建输出，transport 发送，成功后提交历史；Skeleton 不再做求解后的目标时间过期检查。
仍使用同一个机型 YAML；三条现有输入已接入 Preprocess，正式 TargetCmd 适配、FSM YAML 路由及独立发送线程待后续实施。
2026-11-21 验证：全量构建通过；52 项 C++ 用例结合定向重跑有 50 项通过，另行 10 项 Python 集成有 8 项通过。
剩余旧解析回放、WBC executor 生命周期及在修改前入口复现的重同步/腰轴失败，
证据和调用示意见 [Solver 实现文档](docs/ik_refactor/solver/implementation.md)。
初次后端交付时全量构建和新增后端回归通过；52 项 C++ 回归中 48 项通过，4 项既有解析/运行环境/
旧 WBC 生命周期失败及核查证据见实现文档，不能表述为全量测试通过。

## Main Node

一套代码同时支持两款机型，靠加载不同的 `config/<model>/analytic_ik_service_node.yaml` 区分。
**机型必须显式声明，没有默认值**——两款机型的腰部关节定义、连杆尺寸和关节限位完全不同，
猜错型号会把错误的运动学发到实机上，因此未指定时节点直接报错退出。

RK3588/RK3588S 的 MZ2603 Express 普通解析入口在 CPU **0–3** 初始化日志与 ROS/DDS，
主线程和接收线程也在该范围运行，常驻 Solver 线程使用 CPU **6**。
auto IK 和其余解析入口的主线程使用 CPU **4–7**。
启用 WBC 时，其构造阶段和执行线程均排除 CPU 4–7；8 核设备上使用 CPU 0–3。
亲和性只限制可运行的 CPU，不保证独占，也不会自动并行化一次 IK 求解。
启动时回读各自的 CPU 掩码。宿主机或容器不允许所需范围时，输出启动错误。

MZ2501 V1.0/V1.1/V1.2 的左右臂 J4 物理关节限位均为 `[-122°, 8°]`（约 `[-2.12930, 0.13963] rad`）。
手臂配置的 `joint_lower_bound` / `joint_upper_bound` 单位为度，第四项分别写作
`-122` / `8`，加载时转换为弧度。该区间包含本次右手无法遥操
bag 中约 `+0.0303 rad` 的 J4 反馈，消除其因旧上限 `-3°` 触发的参考关节越界拒绝；
实际目标仍须通过原有连续性、可达范围与碰撞检查，不能仅凭限位修改认定遥操已恢复。

```zsh
# 酒店版 MZ2501
MQ02_ROBOT_MODEL=MZ2501_V1.0 ros2 run analytic_ik_service analytic_ik_service_node

# 物流版 MZ2603
MQ02_ROBOT_MODEL=MZ2603_V1.0 ros2 run analytic_ik_service analytic_ik_service_node

# 物流版 EVT2（配置安装后使用）
MQ02_ROBOT_MODEL=MZ2603_V1.1 ros2 run analytic_ik_service analytic_ik_service_node
```

机型解析优先级：

| 优先级 | 来源 | 取值 |
|---|---|---|
| 1 | `--cfg-dir <dir>` / `cfg_dir:=<dir>` | 含 `analytic_ik_service_node.yaml` 的**目录**（绝对路径） |
| 2 | 环境变量 `MQ02_ROBOT_MODEL` | `config/` 下的型号目录名，如 `MZ2501_V1.0` |
| 3 | 都没有 | `LOG_ERROR` 并以 1 退出 |

日常启动用环境变量即可，`--cfg-dir` 是给「配置不在安装目录」的场合准备的：跑其他型号目录
（如 `MZ2501_V1.1`、`MZ2501_V1.2`）、临时试一份改过的 YAML、或让节点直接读源码树而不必先
`colcon build`。

### `--cfg-dir` 用法

三条硬性要求，写错会以「配置文件不存在」失败：

1. 传的是**目录**，节点自己在后面拼 `/analytic_ik_service_node.yaml`。写成
   `--cfg-dir .../analytic_ik_service_node.yaml` 会拼出
   `.../analytic_ik_service_node.yaml/analytic_ik_service_node.yaml`。
2. 用**绝对路径**。相对路径按 `ros2 run` 的当前工作目录解析，不是按包目录。
3. 优先级高于 `MQ02_ROBOT_MODEL`；两个都给时环境变量被忽略。

```zsh
# 安装目录里的型号（等价于 MQ02_ROBOT_MODEL，但可指向任意型号目录）
ros2 run analytic_ik_service analytic_ik_service_node \
  --cfg-dir ~/ros2_ws_dev/install/analytic_ik_service/share/analytic_ik_service/config/MZ2603_V1.0

# 指定其他版本目录
ros2 run analytic_ik_service analytic_ik_service_node \
  --cfg-dir ~/ros2_ws_dev/install/analytic_ik_service/share/analytic_ik_service/config/MZ2501_V1.1

# 直接读源码树，改完 YAML 不用重新 colcon build
ros2 run analytic_ik_service analytic_ik_service_node \
  --cfg-dir ~/ros2_ws_dev/src/mq02_kinematics/config/MZ2603_V1.0

# ros2 参数风格的等价写法（用 := 而不是空格）。
# 注意 zsh 不会展开 := 后面的 ~，这里必须用 $HOME 或写全路径。
ros2 run analytic_ik_service analytic_ik_service_node \
  cfg_dir:=$HOME/ros2_ws_dev/src/mq02_kinematics/config/MZ2603_V1.0
```

节点日志**不打到终端**（morphilog 的 `enable_console` 在部署配置里是关闭的），
包括启动失败的原因。终端只会看到 `[ros2run]: Process exited with failure 1`，
具体原因在：

```zsh
tail -n 30 /data/logs/analytic_ik_service_node.log
```

`analytic_ik_service_node.yaml` 内含 `general_config`、`waist_shoulder`、`left_arm`、`right_arm`、
`self_collision_check`、`solver_params`、`velocity_control` 各段；自动 IK 可执行文件读同一
文件的 `auto_general_config` 段。

MZ2501 V1.0/V1.1/V1.2 的普通和 auto 解析 IK 通过
`self_collision_check.chassis_spheres_link: base_link` 直接复用本型号 YAML
`links` 中的底盘碰撞球（当前各 15 个），不复制球心或半径。球固定在
`base_link`，不随升降、pitch/yaw 移动；启用侧的肘—腕胶囊与任一底盘球
相交或相切时拒绝该候选，包含解析、数值恢复和历史保持。原身体/手臂胶囊
及双臂互检保持原样，不叠加 WBC `safety_distance`。
缺少引用字段时保持旧行为；显式引用缺失、重复或非法球组时拒绝启动。
前臂—底盘检查不包含夹爪几何，夹爪由下述独立胶囊覆盖；两者均不覆盖
reset 插值或帧间扫掠，也不单独拦截主动腰命令。
三条链路共用球组：2026-11-03 将三款 MZ2501 的前 11 个底盘周缘球
相对原始模型统一沿 `base_link` 的负 X 方向后移 50 mm，后 4 个柱子球、
全部半径和 y/z 坐标保持不变。修改共享球心会同时影响普通/auto/WBC，
需重新加载所选 YAML 才生效；WBC 碰撞任务及其余参数保持不变。

三款 MZ2501 的普通/auto IK 另使用 `self_collision_check.gripper_capsules`
下的 `left/right.p1`、`p2`、`radius` 定义左右夹爪胶囊（米）。端点在各侧
输入目标的末端局部 frame 中，实际位置由候选七轴 FK 和末端标定逆变换计算，
跟随 J5/J6/J7，不沿小臂固定延长。三款按用户 V1.2 可视化调参统一采用
`[0,0,0.01]` 到 `[0,0,0.20]`、半径 0.025 m 的简化包络，不等价于完整
静态 mesh 或实机最大开度包络。检查身体、底盘、对侧前臂及另一夹爪，
同侧前臂/上臂豁免。缺段维持旧行为，显式非法配置拒绝启动；沿用当前侧有效
掩码及夹爪独立发布规则，不新增 reset/扫掠检测，也不改变 WBC 球模型。
底盘球及夹爪胶囊的半径成员默认初始化为零；实际半径仍从 YAML 加载并校验为
有限正数，缺失或非法配置不会使用零值继续运行。
配套 `collision_visualizer_1102` 的 `display_runner` 可显示新增两胶囊，
重新启动原可视化命令并加载同份 IK YAML 生效。

MZ2603 adds `shoulder_offset` values in radians (`joint2_offset=-15°` for both shoulders,
with `left_joint2_offset=+15°` and `right_joint2_offset=-15°` for the arm J2 conversion).
The waist-to-shoulder transform is composed as `raw_transform * Ry(joint2_offset)`,
rotating about the shoulder's own Y axis. Public joint commands and YAML limits remain physical
angles; the analytic solver converts J2 to a canonical angle by subtracting the offset and
converts it back on output by adding the offset. An arm may additionally declare a seven-element
`joint_zero_offset` (radians): the solver subtracts it from physical feedback and physical limits,
then adds it back to the solved command. Missing values mean seven zeros, preserving legacy files;
an incorrect-length or non-finite vector stops startup.

MZ2603 also models its non-intersecting J1/J2 shoulder axes with
`shoulder_inter_axis_translation`: `R1(q1) * T(t12) * R2(q2)`. The configured 15 mm translation
is applied after J1 and before J2; the matching `waist_shoulder.*.p` values are unfolded so the
offset is not counted twice. MZ2501 files omit this field and retain zero translation and their
existing behavior. `length_upper` still limits the effective target of the two-link arm after
the shoulder-axis translation is removed; it remains derived from `l1` and `l2`.

MZ2603's rotation waist also models `base_link_X_waist` (fixed base-frame X
translation) and `pitch_roll_axis_distance` (local Z translation after pitch,
before roll). Both default to zero; lift-mode geometry is unchanged.
`base_link_Z_waist` remains the **zero-pose total height**, including the axis
distance. MZ2603 V1.0 uses `x0=0.00073909`, `z0=0.141101`, `d=0.005` metres:
`T(x0,0,z0-d) * Rz(yaw) * Ry(pitch) * T(0,0,d) * Rx(roll)`.
The 5 mm offset must not be treated as a fixed vertical offset when bending.

`MZ2603_V1.1` 为 EVT2 配置，对应 `robot_urdf/main` 提交 `bb9b07d` 的
`urdf/MZ2603_V1.0.2/robot_description.urdf`；URDF 目录后续单独更名。
该配置从 IK V1.0 复制，仅将左右肩 `p.z` 增加 0.03 m 至 `0.391008887`，
并按新版腰部安装高度设置 `base_link_Z_waist=0.1410506350947` m。
双臂几何、link9 末端标定、限位、reset 及普通/auto 的 hold 默认保持原值；
并联腰部的显示随动关节不加入 IK 控制轴。

For MZ2603, both lower-arm lengths are `l2=0.26404` m. The original URDF wrist
and gripper dimensions differ by -0.1849 mm on the left and -0.2 mm on the right; the URDF therefore requires
left/right X translations `-0.0001849` / `-0.0002` m. This UT SMR withdraws the production calibration change and restores the merge-base left X `+0.0002` m (right X remains `-0.0002` m). The restored geometry is known to disagree with the current real URDF and is not claimed to have passed its validation. Independent URDF tests and assertions remain unchanged and may expose the defect; the calibration correction belongs in a separately validated business MR. The current control
point is link9, 0.15 m along link8's local Z axis, so Z is `-0.214` m;
`-0.064` m belongs to the older link8 control point. The historical YAML key
remains unchanged. These are control-link-frame translations, not body-frame corrections.
`length_upper`, joint limits, and reset-home values are unchanged.
The URDF-required left/right X translations are `-0.0001849` / `-0.0002` m, distinct from the restored production left X `+0.0002` m. The current
MZ2603 target is **link9**: its fixed +0.15 m extension from link8 makes the
configured local Z translation `-0.214` m (link8 alone would use `-0.064` m).
The YAML key retains its historical name; these are local-frame translations,
not body-frame corrections.

MZ2603 V1.0 uses the same arm posture for startup and reset home. The left arm is
`[0.09, 0.18, 0.16, -1.67, -1.60, 0.17, -0.13]`, and the right arm is
`[-0.09, -0.18, -0.16, 1.67, 1.60, -0.17, -0.13]`. Keep `left/right_joint_cmd`
and `reset_home_left/right_qpos` synchronized when updating this calibration.

MZ2501 V1.2 对齐 `robot_urdf` main 提交 `bb9b07d` 的对称双臂几何。左臂
`joint_zero_offset` 为全零，`target_pose_link8_T_ee` 同步移除旧安装角补偿，
左侧 Y 平移归零；左右 X 平移仍为 `±0.083514` mm，Z 平移仍为 `-67.2` mm。
`base_link_Z_waist=0.112` m、双臂 `l2=0.240` m、reset home、限位和工作球壳保持原值。
目标控制点仍为 `Larm08_link` / `Rarm08_link`；这些 V1.2 参数不复制到 V1.0/V1.1。

The unified file is parsed once at startup. Missing or invalid general, waist, or arm sections
stop startup; optional collision and solver sections keep their compiled defaults when absent.

### 头部腰部补偿与头看手

四款机型均支持独立的 `enable_head_compensation` 和 `enable_head_follow_hand`，
分别读取实际选中的 `general_config` / `auto_general_config`。功能缺省关闭；
当前物流 `general_config` 保留用户本地启用值，其余配置保留各自设置。
MZ2501 V1.0/V1.1/V1.2 保留 21 槽输出；MZ2603 两开关均关闭时保留 19 槽，
任一开启时在原有 19 槽后追加 `Head1_Joint`（pitch）、`Head2_Joint`（yaw）。
两个输出话题使用同一份头部结果，原 19 槽、17 轴反馈和 reset 判据不扩展。

四个共享参数迁至顶层 `head_control`，供普通/auto 共同配置零位及最终限位，
状态按输入来源隔离。酒店配置示例（角度单位 rad，数组顺序为 pitch、yaw）：

```yaml
head_control:
  pitch_base_position: -0.2
  yaw_base_position: 0.0
  joint_lower_bound: [-0.6, -0.65]
  joint_upper_bound: [0.15, 0.65]

head_follow_hand:
  center_y_range: [-0.15, 0.15]  # 头部保持零位的目标 Y 范围，m
  negative_y_yaw_position: -0.325  # 负 Y 区域头部 yaw 位置，rad；腰补偿前的绝对位置
  positive_y_yaw_position: 0.325   # 正 Y 区域头部 yaw 位置，rad；腰补偿前的绝对位置
  switch_y_hysteresis: 0.03     # 切换跟踪目标 Y 绝对值差的阈值，m
  switch_confirm_sec: 0.20      # 切换跟踪目标前需持续满足阈值的时间，s
  zone_y_hysteresis: 0.03       # 切换区域前需超出边界的距离，m
  zone_confirm_sec: 0.20        # 切换区域前需持续满足条件的时间，s
  yaw_max_velocity: 0.5         # 头部最终 yaw 指令最大变化速度，rad/s
```

`pitch_base_position`、`yaw_base_position` 表示腰部零位时的头部关节位置，
只在任一功能开启时生效，必须有限且处于软件限位内。限位必须有限、有序且包含零。
旧顶层 `head_compensation` 可作为共享四参数的兼容入口；与 `head_control` 同时出现
时拒绝启动，不能两处分别配置。开启看手要求完整合法的八项 `head_follow_hand` 配置；
显式部分配置或坏配置即使功能关闭也拒绝启动。两侧 yaw 位置必须有限且各自在
`head_control` 的 yaw 软件限位内，不强制正负号或相对零位的大小关系。
中心 Y 区间须包含零且宽度为正，即
`center[0] <= 0 <= center[1]` 且 `center[0] < center[1]`。迟滞非负，确认时间和速度为正。
区域迟滞须严格小于中心区宽度的一半，保证两侧返回中心的条件都能满足。
所有配置数值必须有限。`max_y_range` 已删除，旧配置保留该字段会被明确拒绝，
请从自定义 YAML 中移除；三区域只使用中心区两个边界。

头看手仅使用本轮收到的有效原始 `/target_pose` 末端位置，统一到 body 系后取 Y。
不使用解析腕点、IK 是否成功或被动模式补齐的 held-arm FK 目标选择兴趣点。
单手有效立即选择；首次双手有效选择 `|Y|` 大者。另一手的 `|Y|` 与当前跟踪手的
`|Y|` 之差须严格超过 `switch_y_hysteresis`，并持续满足 `switch_confirm_sec`，
才切换跟踪目标。条件中断就重新计时；当前跟踪手失效且另一手有效时立即切换。
确认使用 steady 接收
时间，新目标中断会清空确认，不把空档计作持续时间或积累为可移动额度。

头看手只保留左、中、右三个区域，不再保留连续位置映射和侧面内外区划分。
中心区名义目标角为 yaw 零位，两侧直接使用配置中的 yaw 位置；不再由限位推算。
这两个参数是腰部零位下的名义绝对位置，不是相对零位的偏移；内部减去 yaw 零位后叠加看手偏移：

| 区域 | 名义 Y 范围 | 名义目标 yaw | 相对零位的看手偏移 |
| --- | --- | --- | --- |
| 负 Y 侧 | `Y < center[0]` | `negative_y_yaw_position` | `negative_y_yaw_position - yaw_base_position` |
| 中心区 | `center[0] <= Y <= center[1]` | yaw 零位 | 0 |
| 正 Y 侧 | `Y > center[1]` | `positive_y_yaw_position` | `positive_y_yaw_position - yaw_base_position` |

例如物流中心区为 `[-0.30,0.30]` m、yaw 零位为 0 时，三个区域的名义目标依次为
`[-0.5,0,0.5]` rad（两侧参数配置为 `-0.5`、`0.5`，与 yaw 限位独立调节）。
酒店初始两侧位置为 `[-0.325,0.325]` rad，保留原中心区、区域迟滞和 `0.5 rad/s` 速度；
物流保留已合入分支的中心区、`0.05 m` 区域迟滞和 `3.0 rad/s` 速度，
跟踪手及区域确认时间均为 `0.05 s`，生产配置默认关闭头控。
表中以 Y 正负侧描述区域，实机左右转向仍按当前关节符号验证。

区域带记忆，首次启动以中心区为当前区域。手须严格越过当前区域对应方向的边界
`zone_y_hysteresis`，且同一个候选区域连续满足 `zone_confirm_sec` 才切换区域。
候选区域变化、条件中断、双手无效或目标流中断均清空待确认计时。
例如当前物流配置从中心区进入正 Y 侧，需要 `Y > 0.35 m` 持续 `0.10 s`；
正 Y 侧返回中心须 `Y < 0.25 m` 持续同样时间。手直接跨越两侧时，
确认后可直接切换到另一侧；即使首次有效手在侧面区域也须先确认。

`switch_*` 仅控制跟踪哪只手，`zone_*` 仅控制区域，两套确认状态独立。
跟踪手切换清空区域待确认并保留当前区域，因此可能依次经历两次确认窗口。
区域确认使用连续新目标的 steady 接收时间；重复、倒序帧清除待确认且不积累
速率额度。离散的是目标，实际转动仍由最终 yaw 速率上限平滑过渡。
补偿采用同帧最终腰指令：pitch 使用 Waist2；yaw 在酒店使用 Waist3、物流使用 Waist1。
计算顺序为：

```text
pitch目标 = pitch零位 - 腰pitch指令（补偿关闭则不减）
yaw目标   = yaw零位 - 腰yaw指令（补偿关闭则不减）+ 看手yaw偏移
最终指令  = 先按头部软件限位裁剪，再对开启看手的最终yaw限制变化速率
```

零位只加一次；头部读取经过限位、掩码及 direction/output_sign 转换后的最终腰值，
不重复乘符号，不从旧腰命令或反馈补齐。开启看手时双手无效保持最后实际发布的两个
头部指令，即使腰部继续运动也暂停补偿更新；有手重新有效后从保持值恢复，yaw 仍限速。
若所需腰轴非有限，对应头轴保持最近有限头指令。尚无发布历史时从配置零位开始。
只开补偿时沿用逐轴 NaN 语义；两功能均关闭的酒店头槽保持发零。

夹爪单发的两个头槽均为 NaN，不改变选择/发布历史；没有新 pose 不重复发布。
reset 暂停看手并清除跟踪手及确认计时，实际 reset 发布将看手区域归中心，
沿用原 reset 腰部补偿过程，并用实际发布的头角更新后续跟随起点。
discard 或目标中断清除待确认，保留当前头指令及已确认区域。
有效头槽 velocity/effort 为零。model/auto 的目标、切换状态
和头指令历史分别维护，不通过新增定时器或独立话题驱动头部。

物流软件限位为 pitch `[-0.5,0.15]`、yaw `[-1.50,1.50]` rad，零位为 `[-0.2,0]`。
yaw 按用户要求改为对称限位，pitch 保持原值。该配置不代表已验证板端控制器配置、
实机偏转方向或机械限位；不能按 URDF 头部关节编号推断硬件映射和符号。
映射区间和速度是调参起点，需实机检查相机可见范围、速度和限位；离线正确不保证视线恒定。

### Waist Type

The `waist_type` field in `waist_shoulder` selects the Waist1/2/3 joint semantics:

| waist_type | Robot | Waist1 | Waist2 | Waist3 | Forward kinematics |
|---|---|---|---|---|---|
| `"lift"` (default) | MZ2501 (酒店版) | Height (m) | Pitch (rad) | Yaw (rad) | `T(0,0,h+z0) * Ry(pitch) * Rz(yaw)` |
| `"rotation"` | MZ2603 (物流版) | Yaw (rad) | Pitch (rad) | Roll (rad) | `T(x0,0,z0-d) * Rz(yaw) * Ry(pitch) * T(0,0,d) * Rx(roll)` |

#### 腰部符号：`waist_joint_direction` 与 `waist_joint_output_sign`

`waist_shoulder` 段有两个独立的符号项，**不要合并、不要当作冗余项清理**：

| 键 | 作用范围 | 说明 |
|---|---|---|
| `waist_joint_direction` | 双向换算 | 参与「物理量 ↔ 关节值」互转，会影响手臂 IK 的腰部参考帧 |
| `waist_joint_output_sign` | 仅发布边界 | 只在 `publish_joint_cmd` 对最终发布值逐位相乘，不参与任何运动学换算 |

`waist_joint_output_sign` 缺省 `[1, 1, 1]`（不修正）。酒店版 MZ2501 配 `[1, 1, -1]`，
显式复刻历史 `main` 发布函数索引错位形成、并经实机验证的 Waist3 净发布行为。它描述的是
`publish_joint_cmd` 输入到最终命令的边界变换，并不表示 ROS 话题层的 `/ik_joint_cmd`、
`/body_cmd`、`/body_state` 应互相反号；真机上三者数值接近。由
`ros_wrapper_gripper_test` 的 `waistOutputSignIsAppliedAtPublishBoundary` 锁定。

#### 腰部指令裁剪

`waist_shoulder` 的上下界表示最终 `/ik_joint_cmd` 关节位置，与 reset 和吸引目标同号。
MZ2501 的 height 单位为 m，pitch/yaw 为 rad；MZ2603 的 yaw/pitch/roll 对应
Waist1/2/3，均为 rad。例如 pitch 配置 `[-1.57, 0]`，主动、被动和 hold 正常发布的
Waist2 都限制在这个负区间。yaw 配置 `[-0.8, 0.2]` 时，各模式也遵守同一区间。
MZ2501 V1.0/V1.1/V1.2 的默认 pitch 限位为 `[-1.57, 0.0]` rad。
初始化时将区间转换为运动学限位，FK、被动采样和吸引目标校验共用；主动/hold 在对应
运动学空间裁剪后恢复发布输入，保留区间内的历史控制方向。非法区间拒绝启动。
旧配置若使用非对称限位，需要核对迁移：MZ2501 旧 pitch 的有效关节区间是
`[-upper, -lower]`；旧 yaw 主动路径也是该区间，被动路径则是 `[lower, upper]`。
对称区间不受影响，不能用一组新 yaw 边界同时保留旧主动/被动两种不一致的区间。

### 操作员主动/被动控制腰

`general_config.waist_control_mode` 选择全局模式：`operator_active` 读取上游腰目标，
`operator_passive` 根据手臂目标反算腰部，`hold` 优先固定三轴到
`reset_home_waist_qpos`。MZ2501 的升降关节单独由 `waist1_mode` 控制：

| `waist1_mode` | 全局 `operator_active` | 全局 `operator_passive` | 全局 `hold` |
| --- | --- | --- | --- |
| `disabled` | reset 高度 | reset 高度 | reset 高度 |
| `hold` | reset 高度 | reset 高度 | reset 高度 |
| `active` | 上游高度 | 上游高度，不参与被动采样 | reset 高度 |
| `passive` | 拒绝启动 | 参与被动采样 | reset 高度 |

`disabled` 与 `hold` 等效，均发布对应 reset 值，不表示电机下使能或不发命令。
`active` 复用 `/target_pose` 的 `poses[2].position.z`（m），缺少有效高度时发布
`NaN`，不沿用上一条高度。Waist2/3 保留 `waist2_enabled` / `waist3_enabled`：
false 固定对应 reset 值，true 服从全局主动/被动模式。MZ2501 不接受旧
`waist1_enabled`，出现即拒绝启动，不做兼容映射；也不支持旧 `sample_waist1/2/3` 开关。

MZ2603 V1.0（rotation）使用 `waist1_enabled` / `waist2_enabled` /
`waist3_enabled`，分别控制 yaw / pitch / roll，不使用 `waist1_mode`。
`waist_control_mode` 统一选择主动、被动或保持：逐轴开关为 false 时，最终指令
固定为该段 `reset_home_waist_qpos` 的对应值，不参与被动采样；为 true 时服从
全局模式，主动模式下缺少腰部姿态目标则输出 NaN。全局 hold 始终固定三轴。
`general_config` 和 `auto_general_config` 独立读取这些参数，MZ2501 的四态控制不变。
MZ2603 两段生产默认均为 `waist_control_mode: hold`，逐轴开关为
`[true, true, false]`，因此三腰固定到各段 reset home（当前均为零），不跟随上游腰目标。
需要主动或被动控腰时，应显式修改对应段的全局模式；逐轴开关继续生效。

V1.0/V1.1 的 `general_config` 保留 `operator_active + waist1_mode: active`，
`auto_general_config` 保留 `operator_passive + waist1_mode: hold`。
V1.2 自 2026-11-07 按用户要求，两段均为 `operator_passive`：普通 IK 的
`waist1_mode: active` 保留主动升降，仅 pitch/yaw 被动；auto IK 的
`waist1_mode: passive` 使升降与 pitch/yaw 三轴共同参与被动采样。
三款的 `waist2_enabled` / `waist3_enabled` 均为 `true`。
仅让 pitch/yaw 被动、升降主动可配置：

```yaml
waist_control_mode: "operator_passive"
waist1_mode: "active"
waist2_enabled: true
waist3_enabled: true
```

这种混合模式用 `/body_state` 实测高度作为本轮手臂 IK 的固定参考，只采样 Waist2/3；
上游高度独立发布，不改变本轮 IK 参考，也不参与高度吸引评分。两侧手臂均无目标时仍允许
独立主动升降。正常跟踪由新 `/target_pose` 触发，`hold` / `disabled` 也不会在无新消息时
定频重发 reset。MZ2603 rotation 的原有控制路径不变。

被动模式下若一侧手柄没有有效 `/target_pose`、另一侧仍在遥操，节点不会再把未使能侧简单
视为“不参与腰部约束”。它会用 200 ms 内的新鲜 `/body_state` 和解析 FK 锚定该侧当前末端
在 body 系下的位姿，把它作为 held target 与遥操侧一起参与腰部采样，并发布该侧手臂的关节
补偿，目标是保持已松开的手在 body 系的位置。主动升降存在反馈和跟踪延迟，混合模式
不能保证运动过程中 held arm 全程精确锁定。该侧重新收到有效目标时，
操作员目标立即接管，并在下次松开时重新锚定。收到双手目标均无效的一帧时，清除两侧
held target，双臂输出 `NaN`，仍允许独立主动升降；再次开始单手遥操时，按此时新鲜反馈
重新锚定另一侧，避免追赶升降前的旧位置。连续单手遥操期间保留原锚点，以补偿腰部运动；
没有新 `/target_pose` 不等同于收到双手无效帧。只有首次锚定时反馈缺失/陈旧或 FK 失败，
无法建立可信目标 H，本周期才进入 held 专用冻结，把全腰保持在上一次实际发布的命令，包括主动
Waist1 高度，只解算并发布仍在遥操的一侧。两侧手臂均无目标不属于这项安全失败。这个强制
手臂有效掩码只用于 `operator_passive`，不改变 `operator_active`、`hold` 或普通无目标手臂
输出 `NaN` 的规则；没有新 `/target_pose` 时节点也不会重复解算旧目标。

H 建立后，`[操作员目标, H]` 与双手同时使能的目标使用同一求解链路，包括解析候选、
投影、数值恢复、腰臂评分及发布历史；不再要求 held 存在时双臂必须联合解析精确，
也不因非精确结果额外冻结全腰。连续性和腰部历史按补齐后的有效双臂维护，目标来源
切换本身不清空历史。H 是持续跟踪目标，安全恢复期间允许暂态位置/姿态误差，
仍检查限位、碰撞和连续性；这项行为同时适用于 MZ2603 V1.0 和 MZ2501 V1.0/V1.1/V1.2。

主动输入的有效性按关节分别判断：MZ2501 Waist1 由 `position.z` 决定，主动 Waist2/3
由 `orientation` 决定；Waist1 `disabled` / `hold`、Waist2/3 gate 关闭时单独发布 reset。
因此仅有双手目标、腰部目标无效时，固定轴发布 reset，主动轴保持 `NaN`，不会把
`/body_state` 的反馈腰角当成新命令。全局被动也不能放行缺失的主动高度；被动求解轴和
全局 `hold` 则可以发布确定值。MZ2603 rotation 的三轴仍以 `orientation` 为主动输入。

MZ2603 V1.0 与 MZ2501 V1.0/V1.1/V1.2 统一使用下文的
联合平滑策略和独立三轴吸引目标：先保证双手可达，再向配置目标回归，并减少近等价
候选之间的反向。酒店三款吸引目标为 `[0.16 m, 0 rad, 0 rad]`，V1.0/V1.1 的吸引
权重为 `[1600,1,1]`，V1.2 为 `[800,4,4]`；
物流按 Waist1=yaw、Waist2=pitch、Waist3=roll，目标 `[0,0,0]` rad，权重 `[1,1,1]`。
此次同步只涉及控制策略参数，各机型的几何、标定、关节限位和初始化配置仍独立维护。

MZ2501 的米制 height 与弧度制 pitch/yaw 分别配置采样窗口。运动代价中，V1.0/V1.1
的 0.5 mm 升降、V1.2 的约 0.707 mm 升降分别与 0.02 rad 单角增量等价；
粗搜索和同分裁决使用该代价，最终精确候选按腰臂联合评分选择。两轴被动、固定升降使用
`waist1_mode: hold` 或 `disabled`，固定值来自 `reset_home_waist_qpos`；三轴被动
使用 `waist1_mode: passive`。`active` 则固定实测高度求解，并独立发布上游高度。

被动求解器的 Waist1/2/3 结果属于运动学槽位，双臂正是在该腰位假设下求解；发布接口随后
还会乘 `waist_joint_direction * waist_joint_output_sign`。因此被动结果进入发布接口前会先除以
`waist_joint_output_sign`，保证最终 `/ik_joint_cmd / waist_joint_direction` 与双臂求解假设一致。
这项转换只用于被动求解结果；混合模式的主动高度独立沿用主动发布语义。MZ2603 的输出
符号缺省全为 `+1`，转换为逐位恒等，不改变其行为。

> `max_samples_per_cycle` 与 `sample_range_waist*` 的当前取值是按 20 ms 预算估算的，尚未经过
> 上机实测校准。调参依据是 `[IK_LATENCY]` 遥测（见下文 IK Diagnostics）。

求解顺序是先采样腰部、再在采样值下求解双臂；单手遥操时，“双臂”包含另一侧由反馈 FK
锚定的 held target。判据分三层：

1. **Tier 1** — 在已验证精确的采样点中按统一腰臂联合评分选择候选。
2. **Tier 2** — 没有精确解时，使用最终关节相对原目标的实际 FK 残差
   评估候选。存在几何可能候选时先比较最大位置误差，再在数值等价带内
   比较最大姿态误差，恢复步骤须改善本轮中心；全部几何不可达时保留欠缺近优选择。
3. 连近似解都构造不出来才算失败：腰部保持不动，双臂发布 `NaN`。

### 两款腰型的唯一腰臂联合平滑策略（2026-10-27）

MZ2501 V1.0/V1.1/V1.2 与 MZ2603 V1.0 统一采用 `joint_smooth_return` 的联合
平滑算法，不再提供策略选择开关。只有实际选中的 general/auto 段为 `operator_passive`
时执行；hold 和主动模式继续使用原手臂求解路径。
V1.0/V1.1 的 general 默认主动 + 升降 active，auto 默认被动 + 升降 hold；
V1.2 的 general 默认被动 + 升降 active，auto 默认被动 + 升降 passive；
MZ2603 两段默认均为 hold，yaw/pitch gate 开启、roll gate 关闭。

外部 YAML 迁移时删除 `passive_preference`、`zero_cost_equivalence` 和
`motion_tie_epsilon`；任何残留值都会明确拒绝腰部求解器，不能静默启用另一种行为。
必须使用 `sample_range_waist1/2/3`、`sample_step_waist1/2/3` 的槽位配置，并提供下述
六项平滑参数。各机型几何、标定、reset 和发布符号不随策略统一改变。
旧非槽位配置及 `sample_roll`、`zero_weight_roll/pitch/yaw` 也须迁移，不能继续使用。

新策略先执行原有限位、碰撞、连续性和联合可达判据，再比较同帧腰部与双臂指令。
归一化单位固定为腰部角轴 0.02 rad、被动升降 0.5 mm、手臂 0.1 rad；不等于限幅。
代价为最大单关节增量平方，加 `smooth_mean_weight` 倍分组均方运动、
`smooth_delta_weight` 倍分组均方增量变化。腰/左臂/右臂分别计算加权均值再平均，
肩部权重沿用 `shoulder_joint_weight`。增量变化以目标处理的 steady 时刻间隔折算上一发布增量，
首次无可靠周期时不使用该项。方向与 `output_sign` 语义保持独立，主动升降不计入被动运动历史。

- 恢复可达不等待，不以回零代价淘汰平滑候选；精确候选优先，评分完全相同时再用
  少反向、少运动、少零位代价及固定槽位序裁决。
- 回零需连续已发布精确中心加上本轮目标满足 3 帧、300 ms 两项确认。保持也提交零增量，
  中心失去精确性重新确认。回零候选仍要求逐轴不远离/跨过吸引目标、原改善门槛成立。
  在平滑代价中减去 `smooth_return_reward * min(零位改善 / zero_improve_epsilon, 2)`；
  只有优于同帧中心解至少 `smooth_return_hysteresis` 才移动腰部。保持腰部仍求解新手臂目标。
- 细化与粗搜索共用 6 次非中心预算，中心与最终正式求解另计，默认最多 3 次完整细化试解。
  恢复阶段先找精确粗候选，找不到就继续粗搜索；中心精确时通常先试 3 个粗点。
  回零细化从整个粗网格生成 1/2、1/4、1/8 腰位候选，覆盖单轴和组合方向，也允许从
  几何不通过的粗方向缩回安全中心；重复点、改善不足和几何不可达点在完整 IK 前排除。
  先尝试粗优胜方向的小步，若不能胜过保持，则转向其他轴组合，避免只沿较小误差轴细化
  而把所有点都挡在改善门槛外。其他方向按“腰部运动估计减原回零奖励”安排试解次序，
  估计中手臂暂取发布参考；它不代表完整解的评分或可达性，最终仍比较真实双臂 IK 的联合成本。
  快速筛掉的点不消耗 IK 次数；细化不足 3 点时，剩余次数继续验证未试过的粗点。
  全部试解使用同一命令/seed 快照，失败时保留安全粗解或中心，不插值双臂指令。
- held 保留一次 FK 锚点，之后复用普通双臂恢复。试解只读，发布成功才提交历史；无法锚定的冻结回退清空历史。
  不新增定时重发，不对最终关节输出独立滤波，不保证实机动态空间保持或最终回到吸引目标。

新增六项必须显式提供且合法，类型错误/NaN/Inf/越界关闭腰部求解器，由被动模式启动检查拒绝：

```yaml
zero_return_confirm_sec: 0.30      # 有限 >= 0，仍同时检查 zero_return_confirm_frames
smooth_mean_weight: 0.25          # 有限 >= 0
smooth_delta_weight: 0.5          # 有限 >= 0
smooth_return_reward: 1.5         # MZ2501 V1.0/V1.1/V1.2；有限 > 0
smooth_return_hysteresis: 0.05     # 有限 >= 0 且小于 reward
smooth_refine_samples: 3          # 整数 [0,3]，不增加总候选预算
```

`passive_joint_smoothing_test` 覆盖时间确认、变周期历史、左右 held、预算 0/1/3/6、
粗点均不精确时的安全细化、失败恢复和配置异常。回放说明见
[test/passive_waist_smoothing_replay.md](test/passive_waist_smoothing_replay.md)。
`[WAIST_IK]` 原有限频日志增加 joint_smooth、smooth_cost、center_smooth_cost、refined 字段。

### 可选回零许可

`solver_params.solver_params.waist_ik.return_gate` 为被动回零增加许可。MZ2501
V1.0/V1.1/V1.2 均显式开启。2026-11-12 三款配置统一使用 100 mm 累计收手距离、
`smooth_return_reward=1.5` 和 `zero_improve_epsilon=0.015`。
MZ2603 缺段沿用旧行为。开启后，**任一操作手正在回收**
或**全部求解手臂通过参考零腰位球壳检查**即可放行。放行后仍执行原来的精确确认、
采样、改善门槛和平滑评分；当前腰位无法完成目标时，恢复可达性不受此许可限制。

以下示例为 V1.2：

```yaml
return_gate:
  enabled: true
  retract_window_frames: 50
  retract_noise_tolerance_m: 0.0005
  retract_min_distance_m: 0.100
  retract_max_wait_frames: 500
```

每只操作手独立缓存目标腕点。每帧以当前参考肩重新计算整个窗口的肩腕距离：参与
回零的轴取吸引目标，未参与轴保留本轮中心；active 升降用 `body_state` 实测高度。
窗口内每步外移不超过噪声容差、且窗口净收进严格超过该容差才算持续回收；净收进
达到 `retract_min_distance_m` 或连续回收覆盖 `retract_max_wait_frames` 帧后放行。
首个合格窗口计 N 帧，后续每帧加一，趋势中断清零；静止不能靠等待触发。
连续以 50 Hz 消费新目标时，50 帧覆盖约 980 ms，100/150 mm 门槛分别约对应窗口平均
0.102/0.153 m/s；连续回收
500 帧（约 10 s）仍可不满足该距离门槛而放行。0.5 mm 噪声下限约对应 0.51 mm/s；更慢的动作可能不被
识别。停止后最多保留 N−1 帧趋势。这些参数为用户指定的试用配置，不保证消除低位区域内向内微调的误触发。

held 手不参与回收计数，但参与零腰位球壳及最终候选检查。球壳通过仅表示几何可能
可达，不验证姿态、碰撞或关节限位，不增加 IK 试解。任一操作手回收可能引起另一只
静止手的补偿运动。开关关闭时不维护新窗口、不做额外几何判断。

逐臂失效事件在接收端锁存，后续有效帧不能覆盖；重新使能必须重新积累。model/auto
来源隔离，目标中断、reset、重同步、退出被动或异常冻结清理相关窗口；正常保持不
清空原回零确认。无失效信号的消息停发只能按现有接收间隔阈值识别。
N 必须至少为 2，最长等待帧数至少为 N，距离阈值须有限且满足
`retract_min_distance_m > retract_noise_tolerance_m >= 0`；开启时缺项或非法配置拒绝启用求解器。

### 公共恢复与发布历史

2026-11-12 物流功能合入 main 时，保留 main 的被动恢复位置优先、姿态决胜
及 `return_gate` 回零许可；不采用物流分支的加权任务范数和质量等价带策略。
头看手、EVT2 配置、目标唤醒及源时间戳透传独立保留。
头控与回零许可使用同一帧接收时间；历史吸引/平滑回归在内存夹具中关闭许可，
专用许可测试显式开启，不修改生产 YAML。头控集成测试用逐帧源时间戳配对输出。

MZ2501 高度采样由 `waist1_mode: passive` 选择，角轴由 gate 选择；MZ2603 使用三轴 gate。
联合平滑不设置速度/加速度限制或输出滤波。回归仍要求参与吸引的各轴相对目标误差不增、
不跨过目标；目标在窗口内时显式补点，没有合适精确解就保持。

- 全部候选几何不可达时，相对最小伸展欠缺允许多 `0.0005 m`，但只在严格改善当前中心
  的候选中选择。存在几何可能候选但没有精确解时，按未裁剪原目标的实际 FK 位置残差
  （双臂取最大）比较；在本轮最小位置残差的 `1e-6 m` 数值等价带内，优先减小最大姿态
  误差。m 与 rad 分别比较，不相加；这不是实机精度。即使手臂任务的姿态权重为 0，
  腰部仍可在位置等价时逐步恢复姿态，避免腕部限位导致返回可达范围后持续停住。
  正式恢复候选还须优于同参考、同 theta 步长的中心解，否则从原关节/seed 快照恢复中心。
  held 目标使用同一恢复规则，非精确结果不触发额外全腰冻结。
- 方向来自最终发布腰位的非零槽位增量。普通保持帧保留最近方向；reset、有效求解手臂组合
  变化、冻结回退或目标间断超过 200 ms 会清除方向及确认计数。试解不能更新历史。

两款腰型的三个吸引目标放在当前节点所选 `general_config` / `auto_general_config`
的 `waist3_enabled` 后，启动时加载；不支持运行中热更新：

```yaml
  # 与 reset 相同的最终关节命令空间：Waist1(m)，Waist2/3(rad)。
  # 建议与 reset_home_waist_qpos 逐位一致；两者不同会产生回归运动。
  attraction_target_waist1: 0.16
  attraction_target_waist2: 0.0
  attraction_target_waist3: 0.0
```

显式目标独立于 reset，修改 `reset_home_waist_qpos` 不会改变吸引目标。参数表示最终
`/ik_joint_cmd` 关节位置，与 reset 同号。启动时转换一次：
`target_kinematic = target_command / waist_joint_direction`。
校验和求解均使用转换结果，不额外套用 `waist_joint_output_sign`。
MZ2501 的 pitch 配置 `-0.31` 因而对应最终关节 `-0.31`，高度与 yaw 符号保持不变。
旧版本将吸引配置直接解释为运动学位置；沿用旧行为时须将旧非零 pitch 配置取反，零值不变。
三个参数必须一起提供，部分缺失、非数值、非有限或转换后超运动学限位均拒绝启动。
三项全缺失时兼容旧配置：升降目标使用 `reset_home_waist_qpos[0] / direction[0]`，
角轴目标为零；rotation 三轴均以零角为缺省目标，不使用升降参数。
独立目标要求配置逐槽位采样窗口，旧物理轴名参数只保留兼容入口。

物流与酒店使用相同字段，只有物理量和数值不同：

| 按 Waist1/2/3 排列的参数 | 酒店 V1.0/V1.1 | 酒店 V1.2 | 物流 rotation |
|---|---|---|---|
| 物理轴及单位 | height(m)/pitch(rad)/yaw(rad) | height(m)/pitch(rad)/yaw(rad) | yaw/pitch/roll，均 rad |
| `attraction_target_waist*` | `[0.16,0,0]` | `[0.16,0,0]` | `[0,0,0]` |
| `sample_range_waist*` | `[0.001,0.04,0.04]` | `[0.04,0.02,0.02]` | `[0.04,0.04,0.04]` |
| `sample_step_waist*` | `[0.0005,0.005,0.005]` | `[0.02,0.005,0.005]` | `[0.02,0.02,0.02]` |
| `motion_weight_waist*` | `[1600,1,1]` | `[800,1,1]` | `[1,1,1]` |
| `zero_weight_waist*` | `[1600,1,1]` | `[800,4,4]` | `[1,1,1]` |

V1.2 的升降粗网格为相对中心 `0、±20、±40 mm`，回零补点和最多三次细化可产生更小
位移；非中心试解总预算仍为 12，最终联合评分的升降归一化仍为 0.5 mm。较大的搜索
窗口便于考察明显不同的高度，吸引权重相对更容许高度偏离、更重视 pitch/yaw 回归；
它们不建立严格的升降优先级。V1.2 auto 的 `waist1_mode: passive` 已启用高度
采样与吸引，高度同样趋向配置的 0.16 m 吸引目标；普通 IK 升降仍由上游主动控制，
不参与被动采样或高度吸引。左臂几何与标定沿用 main。

2026-11-06：仅 V1.2 同步捡垃圾调参：`smooth_return_reward=2.0`、
`zero_improve_epsilon=0.02`、`zero_weight_waist2/3=4.0`。前者增加回归收益，后两者
提高候选改善门槛及角轴吸引权重；效果取决于双臂可达性与联合平滑评分，不保证回零。
2026-11-07：V1.2 普通/auto 均改为 `operator_passive`，普通升降保持 active，
auto 升降改为 passive。V1.0/V1.1 与物流参数保持各自配置。

2026-10-28：MZ2501 V1.0/V1.1/V1.2 的 pitch/yaw 网格步长统一为 0.005 rad；
角轴搜索半径按上表配置，联合评分归一化及试解次数不变。该步长不是单帧位移上限。
显式零点插入回归单独固定旧 0.02 rad 内存夹具，不依赖三款生产默认步长。

物流手动、自动节点默认都为 `operator_active + [true,true,true]`。启用手动被动控腰时，
只将物流 YAML 的 `general_config.waist_control_mode` 改为 `operator_passive`；自动节点
保持自己的模式。若不希望 roll 参与，将 `waist3_enabled` 设为 false，固定到对应 reset
值；不要再添加旧 `sample_roll` 或 `waist_ik.enable`。三轴角度权重不应复制酒店升降权重。

权重在 `waist_ik` 中，吸引评分使用转换后的运动学目标和各机型的 `zero_weight_waist*`：
`sqrt(w1*(height-target1)^2 + w2*(pitch-target2)^2 + w3*(yaw-target3)^2)`。
V1.0/V1.1 的 0.5 mm 高度偏差、V1.2 的约 1.414 mm 高度偏差分别与 0.02 rad 单角偏差
等价。未参与采样的轴不计入吸引代价：
Waist1 `active` 保留主动高度来源，`disabled` / `hold` 固定 reset；权重为 0 的轴
不参与吸引。双臂可达性优先，恢复可达时允许远离
吸引目标，单手补齐的 held 目标与普通双臂目标使用相同准入规则。

现有 `zero_tolerance: 0.01` 在仅有高度误差时，V1.0/V1.1 相当于 **0.25 mm**
保持范围，V1.2 约为 **0.354 mm**。三款的 `zero_improve_epsilon: 0.015` 在 V1.0/V1.1
对应 **0.375 mm** 改善门槛，在 V1.2 对应约 **0.530 mm**。这是评分阈值，
不是实机精度保证。高度与角度同时偏离时，阈值作用于合成代价。

除上述六项平滑参数外，还必须显式提供
`reach_deficit_equivalence: 0.0005`（米）、`zero_return_confirm_frames: 3`、
`direction_history_timeout_sec: 0.20`（秒）。等价带须为有限非负数，确认帧数至少 1，
超时须为有限正数；缺失、类型错误或非法值使被动求解器不可用。公开 C++ 采样接口
必须传入调用方持有的 `WaistSelectionHistory`；空指针在试解前抛 `std::invalid_argument`。
C++ 接口通过 `attractionTarget` 传入三轴运动学目标；非空时忽略兼容参数 `resetHeight`。
旧调用省略三轴目标时仍使用原接口，升降正权重且使能时必须传入有限的 `resetHeight`。
这组初值需经实机验证，减小折返并不保证所有输入下完全消除反向。

`[WAIST_IK]` 限频日志包括 `joint_smooth`、`center_exact`、`reverse_axes`、
`best_exact_zero`、`verified_exact`、`verified_nonreversing`、`radial_margin`（米）。两个
`verified` 计数只覆盖非中心已验证候选；余量是几何径向量，不代表碰撞/限位裕量。移动阶段区分
`reach_recovery` / `zero_return`，回零等待为 `zero_return_pending`。预算内最优不等于全网格最优；
应同时检查精确率、无法锚定时的冻结、held 目标跟踪误差、回零进展和求解耗时。

### 「精确可达」的定义与可达欠缺量

`REMOTE_CONTROL` 下，超出臂长的目标会被 `SingleArmKinematic::solve` **静默径向
裁剪**到可达球面上，随后只要关节限位满足就报精确解——这是遥操作的有意设计（操作者把手
推出工作空间时不应直接失败），但它意味着**「精确解」并不等于「手真的到达了目标」**。

因此腰部可行性判据额外要求目标未被裁剪：`exact && !reachClamped`。否则「手够不到」这个
动腰的根本目的永远触发不了采样——腰部会一直停在原地，而手默默地少伸一截。
注意这条收紧**只作用于腰部判据**，求解器自身的候选选择与关闭开关时的常规路径不变。

可达欠缺量（`reach_deficit`，米）是目标离肩距离超出 `[length_lower, length_upper]` 的
部分，双臂**取较大者**（不是求和）：可行性要求两臂同时够得到，约束由更差的那只手决定；
求和会接受「牺牲一臂换取另一臂」的无效取舍，而 yaw 转体必然一肩前移一肩后退。
取最大值等价于到双臂同时可行区域的距离，最小化它就是朝可行域下降。

这个量可以解析算出，**不需要跑 IK**，因此搜索分两阶段：先免 IK 地算出全部候选的欠缺量，
只对「几何上可能够得到」（欠缺量为 0）的候选做 IK 探测；若一个都够不到，则零次 IK 探测，
直接取欠缺量最小的候选，让腰部朝够得到的方向倾。欠缺量是连续量，所以即使单周期补不齐，
在相同目标下可选择改善中心的候选；目标跨帧变化时不能保证欠缺单调收敛。

物流非共点肩轴的几何欠缺是乐观下界，0 不保证关节限位下真正可达。各策略为仍被
径向裁剪的候选计算实际残差，不再把缺失的近似误差当作无可用恢复步骤。需要比较时即使
中心几何不可达也会补一次中心探测；非中心预算仍为 6，正式恢复校验另需一次中心求解。
诊断 `approx_error` 统一表示最大位置残差(m)，`recovery_orientation_error`
表示最大姿态残差(rad)，不再使用原越限量加权误差。
局部采样不保证任意目标存在连续回零路径；固定另一手的越界返回由离线回归覆盖，板端
耗时和实机闭环仍需验证。

安全性质：Tier 2 提交失败时会退回采样中心再提交一次，中心即上一帧发布的腰部指令，
因此**不会**把「手静默少伸一截」变成「双臂发 NaN」。

各轴对可达性的帮助取决于双手目标；物流三轴均参与候选，不能预先假设只有 pitch 有用。

采样以上一帧成功发布的腰部指令为中心，按各槽位范围/步长生成候选，越界候选由腰部
限位筛除。候选经过完整联合求解后使用上文平滑评分，不在首个精确解处提前退出。
角轴 gate 关闭时固定对应 reset 值，不能通过历史 `sample_roll` 配置另选旧算法。

两个需要注意的量化关系：

- `sample_range` 是单次候选的位置搜索范围；正常 IK 只消费新目标且周期会变化，不能
  将它当作速度限制。`0.04 rad / 20 ms = 2.0 rad/s` 仅是固定周期下的位置差分示例。
- `max_samples_per_cycle` 限制非中心候选探测次数，中心与正式求解另计。预算截断可能
  漏掉精确或更稳定的候选，不保证完整网格最优，也不等于整轮耗时上限。

探测与正式求解统一使用调用方传入的 theta 步长（主循环为 0.05），都完成连续候选
选择与邻域优化。`probe_theta_step` 已移除；试解只关闭诊断输出，且不提交命令或 seed。

已知局限：某一轮的手臂关节指令是针对**该轮解算出的**腰部姿态求解的，而机器人此刻
尚未到达该腰部姿态，因此存在跟随瞬态误差。这靠较小的 `sample_range` 限制单周期腰部
运动量来缓解。此外该模式下手臂 IK 的参考帧是被假设的腰部姿态而非 `/body_state` 实测
姿态——否则采样没有意义，这是相对常规路径的有意差异。

`[WAIST_IK]` 日志按 500 ms（成功）/ 1 s（失败）限流输出，key 为
`exact_center`、`exact_moved`、`reach_limited`、`approx_fallback`、`no_exact_no_approx`，
并附带选中姿态、离零位 cost、`reach_deficit` / `center_deficit`、试解次数、候选总数与
预算是否耗尽。

`reach_limited` 与 `approx_fallback` 都表示没解出精确解，但根因不同：前者是手几何上够
不到（腰部正在朝够得到的方向倾，`reach_deficit` 应逐周期下降），后者是够得到但被关节
限位或碰撞挡住。排查时先看这两个 key 和 `reach_deficit` 的变化趋势。

## 目标中断后的状态同步

`general_config.target_pose_resync_timeout_sec` 与
`auto_general_config.target_pose_resync_timeout_sec` 分别设置目标接收中断阈值，
单位秒，缺省 `0.3`，四款生产配置均显式声明。修改后重启生效；
参数必须有限且大于零，错误类型、null 或非法值拒绝启动。

同来源目标的本机 steady 接收间隔严格超过阈值时，下一条新目标必须先用接收年龄
不超过 **100 ms**、最新消息有效且完整有限的 `/body_state` 重新建立双臂连续性参考、
theta seed 和被动腰部采样中心，同时清除旧 held-arm 目标、腰部方向/增量及回零确认。
单手恢复从同一份反馈重新 FK 锚定另一侧；关节反馈不直接作为手臂命令发布。
中断标记跨接收缓存覆盖保留，model/auto 分别计时。没有目标时不求解、不重发。

反馈不可靠或双臂 seed 恢复失败时丢弃当轮目标，等待后续新目标重试；
夹爪继续按现有规则独立发布。正常连续流保留发布历史，主动腰目标及 hold/reset
语义不变。100 ms 仅用于本次中断恢复，首次初始化、reset 和普通 held 锚定仍沿用
各自现有 200 ms 门槛。接收年龄不代表上游生成时延，也不保证实机没有跟踪误差。

## 普通 IK 主循环频率

`general_config.main_loop_rate_hz` 与 `auto_general_config.main_loop_rate_hz` 分别控制
普通、auto 实例无新目标时的兜底检查频率，单位 Hz，缺省均为 `50.0`（20 ms），四款生产配置均显式声明。
修改实际机型 YAML 中对应段后重启节点生效；例如普通实例设为 `100.0`、auto 设为 `50.0`
时，两者分别以 10 ms、20 ms 为兜底周期。该配置不是动态 ROS 参数，也不是正常 IK 输出频率上限。
数值必须有限且大于零，周期必须能用正纳秒表示；显式 null、错误类型或非法值拒绝启动，
不会静默退回默认频率。启动日志记录所选配置段、频率和周期。

正常路径等待到“本轮起点 + 配置周期”，保留纳秒精度；接收线程缓存新 pose 后立即通知，
让等待中的主线程提前进入下一轮。求解期间到来的同来源目标仍只保留最新值；
当前轮完成并发布后，有 pending 目标就立即继续，超时不补发积压帧，也不抢占当前求解。
正常 IK 仍只在消费到新的 `/target_pose`（auto 使用其配置的话题）后求解、发布，
无新目标不重复发旧目标；独立夹爪事件仍可触发发布。输入采用 KeepLast(1)，不保证逐帧处理。
reset 插值、到位等待和 seed 恢复等待沿用这个周期；reset 的秒数期限和反馈新鲜度不变。
提高频率会缩短每轮计算预算，也会改变按帧定义的连续性步长、回零确认的时间尺度。
例如 YAML 为 50 Hz、上游为 100 Hz 时，正常输出可接近 100 Hz，仍要求整轮回调、求解、
发布稳定在 10 ms 内。提前唤醒受线程调度影响，不保证硬实时，实际能力需板端实测。
`retarget.rate_hz` 仍只控制独立 retarget 分支，WBC 的调度配置不受此参数控制。

## Reset to Home

`reset_action_name`（默认 `/reset_to_home`）暴露一个 action，把腰部与双臂从当前姿态
**纯关节空间线性插值**到 `general_config` 里配置的 home 姿态，耗时
`reset_default_duration_sec`（默认 2.7 s）。这条路径**不调用 IK**——它直接对关节值插值，
所以 home 姿态是否「IK 可解」只影响插值结束那一刻 theta seed 的反推，不影响插值本身。
腰部的 `reset_home_waist_qpos` 是录制得到的最终 `/ik_joint_cmd` 命令空间值；
运行时会把当前 `/body_state` 腰部反馈和 `reset_home_waist_qpos` 都先按
`waist_joint_output_sign` 反补偿成 `publish_joint_cmd` 输入所需的内部关节空间，
再在这个统一空间里插值。因此酒店版 Waist3 即使配置
`waist_joint_output_sign: [1, 1, -1]`，reset 第一帧最终发布值仍贴住当前反馈，
结束时最终发布值也逐位等于配置值。
启动时检查实际选中配置段的三轴 home 均有限且位于 `waist_shoulder` 关节限位内；
超限明确报出槽位、配置值和范围并退出，不静默裁剪 home。reset 插值过程不新增裁剪，
因此允许从已经超限的反馈位置连续返回合法 home，插值前段不保证立即处于限位内。
reset 开始时优先从最新 `/body_state` 捕获腰部和双臂的真实当前关节作为插值起点；
只有反馈不可用或接收时间已超过 200 ms 时才回退到 IK 节点内部命令缓存。这样可以避免腰部在正常遥操作后，
因为缓存未同步而在 reset 第一帧直接跳回 home。
reset 完成后反推得到的 theta seed 会按角度等价关系投影到推荐区间，避免接近 0 的
左臂臂形角被表示成 `2*pi` 附近后，在下一轮 IK 中跳到 `pi/2` 分支。
插值结束后仍按所选 `main_loop_rate_hz`（默认 50 Hz）持续发布 home，进入 `settling`。主循环连续 5 次读取到新的、
完整且接收年龄不超过 200 ms 的达标 `/body_state` 后才返回成功；重复读取同一帧
不计数，超差或失效会清零计数。只计入插值结束后接收的反馈。判定使用每轮最新反馈：
转动关节最大误差不超过 `reset_joint_tolerance_rad`（默认 0.01 rad），lift 腰部的
升降轴误差不超过 `reset_lift_tolerance_m`（默认 0.002 m）。

`reset_timeout_sec` 默认 4 s，从 reset 开始计时，包含插值与等待；达到期限仍未到位
则返回失败，不会自动再执行一次 reset。Action 的非零 `phase1_duration_sec +
phase2_duration_sec` 覆盖插值时长，非零 `timeout_sec` 覆盖总超时。`progress=1`
仅表示指令插值结束，实际是否完成以 action result 为准。
`max_joint_error` 报告实测最大转动关节误差（rad）；升降误差（m）在 `message` 中。
陈旧反馈注明 `missing_or_stale`，无有效反馈或未测量的末端误差使用 NaN。

reset 期间（含退出当轮）丢弃积压的位姿目标，夹爪保持 reset 起点值；独立夹爪
事件保留到结束后处理。退出后新到达的位姿在 theta seed 同步后按正常遥操作处理。
复位成功时使用 home 指令同步双臂 theta seed；超时或取消后，首次正常手臂 IK
前改用 200 ms 内的新鲜 `/body_state` 关节反馈同步 seed，避免目标末端不动而
七自由度手臂换到另一臂形。home 完全伸直、无法唯一反推 theta 时，也使用同轮新鲜
反馈恢复：仅在关节副本中沿解析分支微弯肘部，再经 FK 生成与当前构型相邻的 seed。
虚拟内部肘角默认 0.001 rad，随关节方向及标定转换到物理角；它不会作为运动命令发布，
也不会替换真实反馈或连续性参考。恢复不依赖复位前旧 seed，左右候选均有效才一起提交。
反馈陈旧、无效或其他几何异常时继续暂缓手臂 IK，独立夹爪仍可发布。
恢复 seed 仍使用推荐区间投影；区间外的边界裁剪不等于几何等价转换。
解除同步等待后，实际运动仍须通过原有连续性、限位和碰撞检查；单手补齐需先建立可信 FK 锚点。
此修复不改变下游控制权：若控制器提前停止接收，IK 持续发布也不能保证真机到位，
此时会按反馈超时失败。缩短插值后的速度及到位阈值仍需真机验证。

酒店版 MZ2501 V1.0 / V1.1 的 home 姿态保持如下：

```yaml
reset_home_left_qpos:  [0.21953869, 0.01621246, 0.06809425, -0.53807163, -0.06923771, -0.02269745, 0.31681538]
reset_home_right_qpos: [-0.21953869, -0.01621246, -0.06809425, -0.53807163, 0.06923771, 0.02269745, 0.31681538]
reset_home_waist_qpos: [0.16, 0.0, 0.0]  # 最终 /ik_joint_cmd: [height, pitch, yaw]
```

V1.0/V1.1 的 `J4=-0.53807163` 对应肩腕距约 0.555018 m，略超出
`length_upper=0.555 m`；其历史配置保持原样，不通过放宽球壳或限位消除裁剪。

V1.2 捡垃圾场景的 home（2026-11-07 在首版基础上仅上移双手 25 mm）：

```yaml
reset_home_left_qpos:  [0.35495162, 0.02531132, 0.06526551, -0.87565249, -0.06331495, -0.03607164, 0.51835245]
reset_home_right_qpos: [-0.35495162, -0.02531130, -0.06526546, -0.87565249, 0.06331490, 0.03607161, 0.51835245]
reset_home_waist_qpos: [0.16, 0.0, 0.0]
```

V1.2 前臂长为 0.240 m，旧 home 肩腕距约 0.559767 m，超过软件外球壳约
4.767 mm。reset 不走 IK，但随后以该 home 的 FK 作为被动目标时会触发弯腰恢复。
2026-11-06 首版 home 肩腕距约 0.552 m，软件余量约 3 mm。2026-11-07 按用户
采用值在首版基础上仅将双手沿 body 系 Z 上移 25 mm，X/Y 和末端方向保持不变，
不采用向前 10 mm 或额外外展的候选。当前肩腕距约 0.527 m，软件余量约 28 mm。
独立 URDF FK 核验位移与方向；肘部约后移 31 mm、向两侧各增加约 2 mm。
加载后需重新 reset 并建立遥操目标基准。该余量不是实机末端精度保证，
也不代表已修复 reset 退出后的连续目标接管问题；本次不改 reset 判据或输入门控。
`passive_joint_smoothing_test --reset-home` 使用生产配置的 home/FK、连续性与碰撞
检查，验证连续 120 帧静止新目标均到达且腰位不变；不替代实机验证。

三款 `auto_general_config` 均保留全零双臂 home，其 `reset_action_name` 为空，
auto 不提供 reset action。初始化配置、几何标定、关节限位和碰撞参数不随
本次 V1.2 调参改变。

### Auto and model routing

`auto_analytic_ik_service_node` selects the `auto_general_config` section of its
model-specific `config/<model>/analytic_ik_service_node.yaml`. With
`enable_model_input: true`, it additionally subscribes to `/model/target_pose` and
`/model/target_gripper`, publishing **only** `/model/ik_joint_trajectory_cmd` and
`/model/ik_result` for that source. These standard names can be ROS-remapped.
The configured auto inputs still publish to the original auto outputs; model
results are not mirrored to `/auto/ik_joint_cmd` or `/auto/ik_joint_trajectory_cmd`.

Model and auto have independent latest pose, gripper, validity and pending-event
caches. Consumption alternates sources when both have events, including gripper-only
events, while retaining at most one command publication per loop. Both sources reuse
the same IK solver and measured body state. Base IK leaves model input disabled.
The model emits NaN when it has no waist target. Both input sources use the
existing configured IK waist mode, sampling, reset and publish masks; routing
does not add a model-specific waist lock or force final waist commands to NaN.
Do not also list model topics in the legacy `target_pose_topics` / `target_gripper_topics` aliases.

The model output is consumed by controller only in `STATE_MODEL`; auto retains its
existing FSM gates. Neither this routing nor `/model/ik_result` provides a task-ID
or cancellation acknowledgement protocol.

## Topics

- `/target_pose`: `geometry_msgs/msg/PoseArray`, three poses in order `[left, right, waist]`; `poses[2]` provides the waist command. Its height and orientation are published as waist joint commands, while arm IK uses the measured waist pose from `/body_state`. With `target_pose_arms_in_arm_base_link: false` (default), arm targets keep the current body-frame interpretation. When set to `true`, `poses[0]` and `poses[1]` are interpreted in `Larm_base_link` and `Rarm_base_link`, then converted to the analytic shoulder frame before IK.
- `/target_gripper`: `sensor_msgs/msg/JointState`, `Lgripper_Joint` and `Rgripper_Joint` in `position`.
- `/ik_joint_cmd`: `sensor_msgs/msg/JointState`, full-body command.
- `/ik_joint_trajectory_cmd`: `trajectory_msgs/msg/JointTrajectory`, single-point trajectory mirror of `/ik_joint_cmd`.
- `/ik_result`: `std_msgs/msg/Int32MultiArray`, left/right IK success flags.

Normal IK tracking is event-driven by `/target_pose`: without a new message, the node does not repeat IK for an old pose. For each consumed `/target_pose`, only joints mapped from non-NaN target fields and successfully solved arms receive numeric commands:

- finite `poses[0]`: `Larm1_Joint` through `Larm7_Joint`;
- finite `poses[1]`: `Rarm1_Joint` through `Rarm7_Joint`;
- lift mode: finite `poses[2].position.z`: `Waist1_Joint`; finite `poses[2].orientation`: `Waist2_Joint` and `Waist3_Joint`.
- rotation mode: finite `poses[2].orientation`: `Waist1_Joint`, `Waist2_Joint`, and `Waist3_Joint` together (`position.z` is ignored), with `Waist3_Joint` forced to 0.

Arm IK uses the current waist height, pitch, and yaw from `/body_state` as its kinematic reference. The waist values from `/target_pose[2]` remain independent command outputs and do not affect that IK reference.

启用被动腰部 IK 时，手臂参考帧来自每个采样假设。MZ2501 Waist1 为 `active` 时，
假设中的高度固定为实测值，上游高度独立发布并保留有效性掩码；为 `passive` 时参与采样，
为 `disabled` / `hold` 时固定 reset。被动求解轴不依赖 `/target_pose[2]` 的有效性。
详见上文操作员主动/被动控制腰一节。

The arm target-frame switch is configured in `config/<model>/analytic_ik_service_node.yaml` 的 `general_config` 段:

```yaml
target_pose_arms_in_arm_base_link: false
```

The switch is evaluated per node startup. It does not alter target pose validity, theta sampling, joint-limit checks, collision checks, approximate-solution acceptance, or theta seed clamping.

Unspecified waist/arm joints and arm joints whose IK failed are published as `NaN` in `/ik_joint_cmd` and `/ik_joint_trajectory_cmd`. The successful arm and valid waist fields remain publishable when another arm fails. MZ2501 head outputs follow the independent head-compensation switch described above.

Gripper commands are event-driven independently by `/target_gripper`. A gripper-only update publishes both latest gripper values while the original 17 waist/arm positions are `NaN`; MZ2501 also appends the configured head output. A `/target_pose` update carries the latest gripper values even when either arm has no IK solution. Each loop publishes at most one command: when `publish_target_joint_cmd` runs, it carries the gripper values and suppresses `publish_gripper_cmd` for that loop; a newer pending gripper update is preserved for the next loop. Before the first gripper message, both gripper commands default to `1`. A `NaN` entry in `/target_gripper` keeps that side's previous valid value.

## IK Diagnostics

`[IK_DIAG]` 每 500 ms 最多汇总一次双臂最终状态：是否可发布、解析精确、保持、数值/投影跟随，
以及解析分支数量和输出 theta seed。试解关闭该日志，日志不改变求解行为。
旧越限量 proxy、近似准入阈值、逐样本拒绝统计及 theta 跳变告警已随旧选解路径移除。
输出 seed 不等于数值跟随结果的实际臂型角；判断是否跟上目标需结合实际 FK 残差。

After each solve, the next theta seed is projected onto an equivalent angle in the configured preferred branch from YAML `recommended_*_theta_*` (current MZ2501/MZ2603 configs: left `[-0.1, pi/2]`, right `[1.47, pi]`). The seed update does not first normalize to `[0, 2*pi)`; values near the periodic boundary such as `2*pi-epsilon` are converted back to the near-zero side before clamping so the next solve stays on the same arm-shape branch.

`[IK_LATENCY]` 输出单轮求解耗时：成功路径按 500 ms 限流记录，单轮超出所选 `main_loop_rate_hz` 对应的主循环周期（默认 20 ms）
时额外告警。提前唤醒不改变这个告警阈值；日志只覆盖求解段，不能替代接收、
取帧、主线程调度和发布阶段的完整耗时。

### 手臂连续性与近似分支

每个 theta 收集全部有限解析分支，与关节邻域候选一起进入同一套约束与最终选择，
避免过早丢弃可用分支。旧越限量近似准入和旧选解路径已删除，不再先计算旧结果
再由连续求解覆盖。

MZ2603 V1.0 和 MZ2501 V1.0/V1.1/V1.2 均默认配置
`solver_params.solver_params.arm_continuity_max_joint_step: 0.1`，在主动、hold、被动
模式约束每个新目标相对上一条已发布指令的逐关节数值差，单位 rad。
该参数必须显式提供有限的 `(0, pi]` 值，缺省、0 或非法值拒绝启动；它不是速度或
加速度限幅。公开整身 `solveWithThetaSampling` / `solveWithWaistSampling` 的首参数
必须为 `const ArmCommandContinuity&`，遗漏时编译报错，不提供空指针兼容入口。
整身旧 `solve` / `sampleSolve` 入口已移除，避免绕过连续性契约。
发布历史独立于反馈，
首次启用从反馈锚定，reset/禁用清除；网络没有新目标时不求解也不更新历史。

末端误差为 `position_weight * position_error² + orientation_weight * angle_error²`，
位置单位 m、旋转角单位 rad，复用各臂 `approximate_ik` 权重（四款均为 1 / 0.2）。
旧 `approximate_error_threshold` 配置已移除，尚未到达目标但有改善的小步统一按
实际误差、连续性和安全约束判断。目标和 FK 同时乘
`target_pose_link8_T_ee.inverse()`，统一比较原 `/target_pose` 控制点（物流 link9）。
选解按每条手臂分两个阶段：先完整检查原始解析分支，有可用解析候选时不执行
投影或数值优化；没有时才收集投影候选并运行数值兜底。投影结果不算原始解析解。
解析分支沿用限位、连续性、球壳、碰撞及误差接受检查，REMOTE_CONTROL 的
reach-clamped 接纳规则不变；解析来源不代表真正到达未裁剪目标。
每个阶段内部先选真正到达原目标的候选；没有时选能改善上述末端误差的候选。
已到达的安全原始解析解允许不严格改善，避免静止目标误入数值兜底。
在同一阶段和到达层级内使用
`d = sqrt(shoulder_joint_weight * (dq1²+dq2²+dq3²) + dq4²+dq5²+dq6²+dq7²)`，
四款当前肩部权重均为 8.0。找到全体最小距离 `d_min` 后，只在
`d <= d_min + joint_distance_tie_break_epsilon`（当前 0.03）的候选中比较末端误差。
容差作用于开方后的距离，不是平方距离，也不是逐关节步长。不能逐对比较累积
放宽容差带。与误差优先相比，这允许用更慢的误差下降换取较小的关节变化。
未到达目标的零运动上一指令仅在没有推进候选时作为回退，不能凭零距离一直击败运动候选。

数值兜底先将解析分支投影到上一指令的步长/关节限位交集，再从上一指令和
误差最低的投影候选各做最多 12 次阻尼最小二乘迭代，每方向最多 8 次回溯。
每轮 Newton 和负梯度都失败后，尝试 7 个关节的正负坐标方向，每个方向使用
`0.05 / 2^k rad (k=0..7)` 的 8 个步长，保留安全且误差改善最多的候选；
每个停滞迭代最多额外检查 112 个候选，无改善仍停止。所有迭代相对同一个发布参考，
不累计放宽单帧步长；每次
接受均检查真实误差、限位和已有胶囊碰撞。J6/J7 动态耦合按投影后的 J6 重算。
数值路径同时保留 `length_lower/upper` 肩腕球壳的伸展裕度；已有越界历史可以保持
或向内恢复，不能增加越界。它不修改解析 `REMOTE_CONTROL` 的目标裁剪。

只有未调整的解析精确候选推进 theta seed；数值/投影结果和保持均保留输入 seed。
解析优先不保证速度连续：从数值跟随切回解析、或相邻 theta 采样姿态切换时，
即使真实关节步长不超过 0.1 rad，也可能产生明显动作。不能把 Exact 比例提高或
连续性检查通过当成消除抖动的证据；需连续回放统计反向动作与 theta 切换。
`analytic_fallback_test` 覆盖解析优先、静止到达目标、1024 包1碰撞边界单帧及175帧连续窗口，
夹具来源与格式见 `test/fixtures/1024_analytic_fallback.README.txt`。
双臂独立最优组合碰撞时，安全的单臂推进组合也按加权距离优先、容差内比较误差
改善量，再考虑双臂保持；不穷举全部左右解析分支组合，也不因组合碰撞重新启动数值优化。没有找到
更优可发布解时才重验上一指令后保持；上一指令也不可用或参考无效仍输出该侧 NaN。
主动/hold 未遥操侧继续输出 NaN。被动单手模式的 held arm 由新鲜反馈 FK 一次锚定，
随后与操作员目标一起进入普通双臂求解，允许满足公共安全检查的邻域跟随和保持。
仅无法建立可信锚点时冻结全腰、只解算操作员侧并令 held 侧 NaN；已有 H 后的求解
失败按普通双臂规则处理，不因非精确解额外冻结。
连续入口要求有效刚体末端变换、有限非负且不同时为零的任务权重。

被动腰部每个试解使用同一只读发布历史、命令和 seed 快照，统一采用正式
theta 步长及完整邻域搜索；试解独立关闭诊断，不提前退出 theta 采样。
正式采用的结果通过 `WaistIkResult.armDetail` 回传，只有真正发布才更新双臂及腰部历史。
被动腰部原有欠缺量、恢复残差和回零排序保持，非中心候选仍受原预算限制。
普通双手及单手补齐模式允许通过独立 FK 检查确认目标已到达（位置 1e-5 m、姿态 1e-4 rad，
且处于原始球壳内），避免数值解或零步长使三帧回零确认永久等待。这是数值容差，
不代表实机精度；解析精确标志与实际到达判据仍分别报告。

`WholeBodySolveResult.*TargetLimited` 表示数值/投影跟随，`*Held` 表示保持，二者均不
宣称获得原目标的解析精确解；即使数值结果残差很小，`/ik_result` 也保守输出 0，
有效关节指令仍发布。不能根据此状态位统计末端是否跟上，应同时检查实际 FK 残差。
日志 `[IK_CONTINUITY]` 限频报告这两种状态。有限搜索不保证任意目标都能继续跟随，
胶囊检查也不等于完整环境碰撞验证；板端需关注增加的求解耗时。

## Test

2026-11-17 rbm-1479 将 main 与 platform 的文档说明合并：保留 EVT2、头控及
恢复行为说明，同时保留 platform 的测试入口和 URDF 判据。此次手工解冲突
只修改文档，不调整生产标定或测试容差；历史测试结果仍只适用于各自记录的版本。

2026-11-02 两侧 yaw 独立配置功能先提交推送，再通过普通/auto colcon 编译安装。
`head_control`、`general_config_switch`、`ros_wrapper_gripper` 三项定向 CTest
及 `head_follow_hand` 真实节点集成回归通过；集成脚本直接使用新安装的普通/auto
二进制。覆盖非中点角度、限位变化不改变区域目标、参数校验、防抖、保持及补偿。
未运行全套回归，未重启当前仿真或验证实机；修改 YAML 后需重启 IK 节点加载。

2026-11-02 三区域中点角度修正通过 `head_control`、`general_config_switch`、
`head_follow_hand`、`ros_wrapper_gripper` 四项定向 CTest，包含真实普通物流/auto
酒店节点。当时两侧区域取零位与对应限位的中点；回归验证非零零位、非对称限位、
边界防抖、保持及补偿，并保留原有消息与来源隔离检查（合计 33.35 s）。
普通/auto 已通过 colcon 编译安装；未运行全套回归，
未重启现有仿真，实机效果仍需验证。

当前实现仅保留三区域，两侧位置由 `negative_y_yaw_position` 和
`positive_y_yaw_position` 显式配置，已不使用的 `max_y_range` 仍拒绝加载；
具体变更及验证结果见 `tasks/todo.md` 顶部记录。

2026-11-02 首版头部功能在本地 Jazzy/Release 编译普通和 auto 节点，并通过五项定向
CTest：`head_control`、`general_config_switch`、`ros_wrapper_gripper`、
`kinematic_forward_consistency` 和 `head_follow_hand`（名称均带
`analytic_ik_service_` 前缀）。状态机用确定性时间验证迟滞、200 ms 边界和限速；
wrapper 用真实消息覆盖四机型、reset/discard 与来源隔离；生产入口测试并发启动
普通物流/auto 酒店节点，验证配置选择、原始 Y 跟随、保持和事件发布。
这是定向验证，未运行全套回归，也不代表板端或实际视野验证。

C++ 回归可使用 `ctest --test-dir build --output-on-failure -j1 -LE 'pytest|lint'`，
Python 集成测试另行执行。运行前加载 ROS/包环境，并将 `TMPDIR` 指向已存在的
隔离目录；节点测试使用合成反馈，串行执行避免 ROS 域碰撞。
V1.2 retarget 集成检查保留正常成功判据，不使用 `WILL_FAIL`。

`realtime_reference_test` 验证 WBC 实时参考消息的字段独立更新、错误字段拒绝、
地图坐标系检查、底盘 XY 跳变阈值及更新时间语义。
`environment_map_test` 检查点云体素化、PCD 加载及静态/动态地图快照；
`whole_body_point_cloud_test` 检查点云字段、字节序、无效数据和坐标变换。
`retarget_chassis_contract_test` 验证底盘坐标系、锁存和输入边界；
`analytic_node_event_test` 在隔离 ROS 域和临时配置下运行真实节点，验证夹爪、
目标事件、启动拒绝及输出掩码，不代表实机闭环测试。
`main_runtime_contract_test` 检查真实节点的夹爪、reset 和受限推进；值/掩码探针
在原截止时间内等待回执并重试，单发事件语义仍由前述事件测试独立验证。
`wbc_config_validation_test` 使用实际配置和 URDF 测试 WBC 配置非法值与边界值。
`wbc_runtime_additional_test` 验证反馈与目标门控以及目标中断后的保持和恢复；
`analytic_reset_action_test` 验证反馈持续偏差时 reset 超时；
`analytic_passive_node_test` 用独立 URDF 验证被动腰部单手 held 臂补偿。
`test/coverage_unique_lines.py` 可汇总 gcovr JSON 的物理行覆盖：同一文件和行号
在不同编译上下文中任一执行即计为覆盖。`reset_feedback_contract_test` 将
`main.cpp` 的入口改名后编译，因此 gcovr 的上下文统计可能重复计算同一源码行；
保留 gcovr 原始结果，与物理行统计分别报告。报告输入须先筛选本仓生产代码、
排除测试及第三方文件，且各目标须在同一轮插桩运行。

```zsh
python3 test/coverage_unique_lines.py <gcovr-json-report>
```

Cppcheck 静态检查要求显式初始化标量成员；候选和夹具仍使用原有完整赋值路径。
`deltaMask()` 保持按值返回独立快照；被动腰部每次正式求解后独立读取精确性结果，
保留原有候选、粗解及中心回退顺序。

```zsh
colcon test --packages-select analytic_ik_service
colcon test-result --verbose
```

The `analytic_ik_service_mz2603_urdf_consistency` and
`analytic_ik_service_mz2501_v1_2_urdf_consistency` CTests independently compose the original
URDF joint origins/axes from `test/fixtures/`, check FK and repeated URDF→IK→URDF enable cycles,
using explicit endpoints: MZ2603 link9 (including the original fixed link8→link9
joints), and MZ2501 V1.2 link8. Both sides of each comparison use the same control point,
and verify legacy defaults / invalid geometry handling. MZ2603 uses a 0.4 mm position tolerance
to allow the known left-end configuration / URDF difference; the orientation tolerance is unchanged.
MZ2501 V1.2 retains its 0.1 mm position tolerance. Passing these tests does not replace an
end-to-end teleoperation test or establish physical calibration accuracy. The older
shoulder test checks a simplified analytic chain, not the full URDF.

V1.2 夹具固定上述 `robot_urdf` 提交与源文件 SHA256，逐关节保留 23 个腰臂关节的
原始 origin/axis。该用例另外在生产逐轴限位内用固定种子 `20261104` 检查 1024 个
FK 姿态，并保留录包姿态的重复使能验证；随机 FK 样本不要求通过碰撞或球壳筛选。
retarget 集成测试在私有话题提供新鲜静止里程计，遵守生产节点的底盘位姿输入契约，
仍不提供 `/body_state`；独立部署 URDF 的 FK 断言与误差阈值保持不变。
V1.2 的三项 retarget 集成检查恢复正常成功判据，不再标记为预期失败。

The fixture joint's `prismatic` flag defaults to false and is set from each URDF joint type when loaded.

物流独立几何测试使用同源 URDF 的 21 关节快照，明确以 link9 为目标；酒店仍为 link8。
几何与历史 bag 用例显式固定内存中的测试限位，避免生产限位变化裁剪原始姿态；
生产限位裁剪独立验证，解析 FK 与 URDF 使用同一有效腰姿。wrapper 回调检查使用
有界等待，断言失败直接输出到 stderr，便于 CTest 显示原因。
`waist_ik_sampling_test` 覆盖两款腰型的联合平滑策略、物流非对称 yaw/roll 限位、独立目标、逐轴
gate、非法参数和旧物流配置兼容。独立吸引目标的试解次数上限为所选配置的
`max_samples_per_cycle + 1`，其中一次为额外的中心探测；生产采样预算保持原值。
main 的已完成集成记录见 [任务归档](tasks/archive/main-20261105.md)。
实际节点被动集成测试使用独立 URDF FK 和理想跟随反馈，
覆盖左右单手保持、反馈过期冻结、NaN 掩码及独立夹爪；不代表实机闭环或板端实时性。

```zsh
source /opt/ros/jazzy/setup.zsh
source /home/hu/ros2_ws_dev/install/setup.zsh
python3 /home/hu/ros2_ws_dev/src/mq02_kinematics/test/passive_waist_test.py \
  --source /home/hu/ros2_ws_dev/src/mq02_kinematics \
  --executable /home/hu/ros2_ws_dev/install/analytic_ik_service/lib/analytic_ik_service/analytic_ik_service_node -v
```

## Build 环境

同一份源码同时支持两个 ROS2 发行版：板端 RK3588（`rk3588_compile` 镜像，Humble）与开发机
（Jazzy）。rosbag2 的 `SerializedBagMessage` 接收时间戳字段在两个发行版里名字不同
（Humble `time_stamp`、Jazzy `recv_timestamp`），`main.cpp` 的 `rosbagRecvTimestamp()`
用编译期字段探测吸收这个差异，两边都不需要改代码或加编译开关。

### 必须用 Release 编译（漏了优化会慢十几倍）

本包——尤其 WBC 链路的 Eigen / Pinocchio 部分——强依赖编译器的内联与向量化。`colcon build`
**不传** `-DCMAKE_BUILD_TYPE=Release` 时，CMake 不会加任何 `-O` 标志，等价于 `-O0`。

实测后果（RK3588，8 核）：`-O0` 的二进制单次全身求解约 **22ms**，对照优化版约 **1.3ms**，
差约 17 倍；30 次迭代的**一拍要 650ms**，`/mpc_trajectory` 掉到 **1.5Hz**（正常 ~26Hz），
机器人输出一卡一卡。同一台机器、同一份源码、只换优化级别就能复现，所以**这是构建问题，
不是算法问题**。

正确写法：

```shell
colcon build --packages-select analytic_ik_service \
  --cmake-args -DCMAKE_BUILD_TYPE=Release \
               -DMORPHILOG_WORKSPACE_ROOT=<logger 绝对路径>
```

怀疑手上的二进制没开优化时，看 `.eh_frame` 与全部 `.text*` 之和的比值即可判断：
`-O0` 约 **0.40**，`-O3` 约 **0.15**（`.eh_frame` 大小正比于函数个数，不做内联时函数多、
表就大）。实测板端 `auto_analytic_ik_service_node` 是 0.48、`whole_body_ik_deploy_node` 是 0.17。

## Feature-specific waist interpretation

In lift mode (MZ2501), `poses[2].position.z` sets waist height when `waist1_mode`
is `active` and the global mode is not `hold`; orientation sets pitch/yaw in
`operator_active`. In rotation mode (MZ2603), orientation supplies Waist1=yaw,
Waist2=pitch and Waist3=roll; `position.z` is ignored and Waist3 is currently
forced to zero. `target_pose_arms_in_arm_base_link` independently selects the
In lift mode (MZ2501), `poses[2].position.z` sets waist height and its orientation
sets pitch/yaw. In rotation mode (MZ2603), orientation supplies Waist1=yaw,
Waist2=pitch and Waist3=roll; `position.z` is ignored. Disabled slots hold their
reset values; passive mode infers all enabled slots from hand targets.
`target_pose_arms_in_arm_base_link` independently selects the
body-frame or arm-base-frame interpretation for `poses[0]` and `poses[1]`.
# Build compatibility note

The reset theta-seed synchronization uses `projectEquivalentAngleToRange` to preserve the
nearest periodic representation within the recommended arm-shape range. Gripper regression
tests use the shared joint-name constants from the `whole_body` namespace.

## OpenMP 构建依赖

当前源码没有 OpenMP 调用、pragma 或条件编译，已移除 main.cpp 的无用 `omp.h` 引用；无需 CI 注入占位头文件。求解器与运行逻辑未变。未来使用 OpenMP 时应在源码和 CMake 中正式声明依赖。

## whole-body (WBC) 链路

链路由 `pipelines.general/auto.solvers` 显式选择：`[jacobian_wbc]` 仅运行 WBC，
`[analytic_ik, jacobian_wbc]` 并行运行解析与 WBC。两个入口不可同时声明 WBC。
WBC 使用自己的 `input_source` 与 `topic_names`，不受解析的 `enable_model_input` 开关控制。
完整配置见 [生产 YAML 说明](docs/ik_refactor/pipeline_configuration.md)。

WBC 的实现分两处：

- `third_party/embodied_robot_model/` —— vendored 的 Pinocchio 浮动基座模型 + 数值全身 IK
  核心，逐文件哈希钉在该目录的 `SOURCE.json`；本包不再依赖外部 `embodied_robot_model` 包。
- `src/runtime/wbc_*` 与 `src/transport/ros/wbc_*` —— 运行编排及 ROS 传输；
  输入整理在 `src/preprocess/adapters/wbc_preprocess.*`，输出在 `src/postprocess/wbc/`。

原来的 `third_party/lazybase`（`lazy_base_filter` 的副本）已并入 vendored 模型，仓库里只剩一份。

WBC 的 URDF 由 `whole_body.deploy_config.urdf_path` 配置，默认是机器人侧路径；模型从 YAML
**顶层**读取 `activeJoints` / `command_limits` / `jointLimits` / `links` / `reference_state`
/ `selfCollision`，因此这六个键必须留在顶层。

### 已知边界

- WBC 目前只验证到「本机 URDF + 伪造 TF/`/body_state` → 正确产出 `/mpc_trajectory`
  （22 关节，前三个为 vx/vy/omega）」，**未做真机或仿真闭环**。
- 原先的独立 `embodied_robot_model` / `embodied_robot_ros` 包已删除；其 `test/` 与
  仿真/可视化/标定工具仍保留在上游 `embodied_ws` 仓库。

# C++ 边界回归补充

完整 C++ 单测在构建目录运行 `ctest --output-on-failure -LE 'pytest|lint'`。Python CTest 入口均标记 `pytest`，不执行或计入 C++ 覆盖率；现有已知失败标签与断言保持原语义。

`geometry_boundary_test` 检查耦合关节限位、位姿向量和物流腰部轴顺序；`reset_feedback_contract_test` 检查 reset 反馈新鲜度、米/弧度误差、输出符号与配置入口。在构建目录执行 `ctest -R 'geometry_boundary_test|reset_feedback_contract_test' --output-on-failure`。独立 URDF 一致性测试仍须单独通过。

`reset_feedback_contract_test` 链接当前 `pico_retarget` 和 `whole_body_mode` 生产依赖；物流 URDF 夹具逐关节对照 `robot_urdf/urdf/MZ2603_V1.0/robot_description.urdf`，源摘要保存在夹具头部。
### 解析 IK 输入接收与求解线程

普通/auto 解析路径的 pose、gripper、body_state（含启用时的 model 输入）属于独立
callback group，由持续 `spin()` 的 SingleThreadedExecutor 接收。主线程保留持久
executor，只在循环边界处理默认 group 的 reset action；正常路径由新 pose 唤醒，
无新目标时按所选段 `main_loop_rate_hz` 兜底检查。接收 executor 必须先绑定输入 group，再向主 executor
添加节点。独立使用 MQ02_Ros 和 PICO retarget 路径保留原有单线程 spin 行为。
在上述 MZ2603 Express 普通解析入口，接收线程继承主线程已校验的 CPU 0–3 掩码。
主线程同步交接一个 `Solver::init/step/reset` 调用，继续负责现有回零流程、取帧、
发布与历史提交。`step` 使用主线程交付的同一帧和原 `SolverContext`。其余入口的
接收线程尝试排除逻辑 CPU 4–7 并回读验证，失败记录警告。

接收回调只更新缓存，主循环短锁取出每来源最新目标后解锁求解。
每轮 IK 的腰臂反馈与 held-arm 新鲜度判断取同一快照；普通 IK 保留上次完整反馈
的回退行为，但坏帧不会更新旧反馈的年龄或为 held arm 提供有效新反馈。求解期间到达的
新目标覆盖同来源 pending pose，不重发旧目标。此机制消除应用层每轮只接收一次
的限制，但不保证 DDS/网络中没有旧消息，也不保证求解器达到实机实时期限。
条件变量与 pending 共用 pose 缓存锁，通知先于等待或发生在求解期间也不会丢失；
等待不消费快照。feedback、gripper 不唤醒 pose 等待，夹爪仍按原轮询和合帧规则处理。

reset 接受时原子关闭 pose 缓存并清 pending；插值、退出当轮、超时/取消后的
seed 恢复等待均不接收新 pose 到缓存。恢复正常循环时原子清理并开放，只对之后
接收到的新 pose 求解；回调入口的 steady 时刻早于重新开放时刻也会被拒绝，
防止已开始但等待缓存锁的回调跨过 reset。feedback 和独立 gripper 始终接收，reset 插值仍保持进入时
夹爪值。夹爪沿用同来源最新值合并和 pending 语义，并遵守下述 40 ms 合帧窗口；快于
消费的多条夹爪消息仍可合并为最新值，不承诺逐条排队执行。取出快照后新到的
夹爪事件留到下一轮，不因上一快照发布而清除。model 的缓存、pending 和输出路由
保持隔离，seed 恢复分支也保留来源，不写入普通 reset 的夹爪缓存。

回归代码：`ros_wrapper_gripper_test` 增加独立接收、求解暂停后最新帧、默认 group
线程归属、reset 门控、两来源夹爪保留和求解期间夹爪事件检查；
`test/reset_to_home_test.py` 保留真实 action 成功/取消/超时/seed 恢复测试，并增加
reset hold 期间连续 pose 输入。本轮已运行 wrapper、轮询周期及目标中断状态回归；
实际节点的目标时间戳验证见下节，reset action 集成脚本未在本轮运行。

### 解析 IK 输出的源目标时间戳

正常 pose 求解输出沿用本轮实际消费的 `target_pose.header.stamp`。
接收缓存将 stamp 与目标内容一起保存，主线程同锁取快照后解锁求解；
期间新到达的目标不会改写本轮输出的源时间。普通/auto/model 来源继续隔离。
`ik_joint_cmd.header.stamp`、`ik_joint_trajectory_cmd.header.stamp` 和单点
`time_from_start` 使用同一值；点时间继续采用本仓库的绝对时间约定。
仅透传 stamp，不继承 pose 的 frame_id。

零值、重复、倒序及未来时间均原样保留，不静默换成 now。
reset、qpos/rosbag 初始化、独立夹爪以及 pose 无法求解时的夹爪单发没有
对应求解目标，仍使用本次发布事件时间。反馈新鲜度、目标中断及夹爪合帧
继续依赖 steady 接收时间，不受源 stamp 影响。

Header 此后表示目标来源时间，不能再用它的相邻间隔衡量实际发布抖动；
实际空档应结合接收/录包时间或发布诊断检查。该改动不缩短求解时间。
依赖源时间插值的控制器还需检查零/倒序时间、预览余量，以及夹爪/reset
事件后迟到 pose 的混合时间顺序，不能仅凭 IK 测试通过宣称实机跟随改善。

本机验证包括 wrapper 时间戳回归及普通/auto 节点构建；普通节点使用录包抽取的
154 条目标和对应反馈，输出源 stamp 全部精确匹配，无新目标时没有额外输出。
此为本机隔离域验证，不代表板端 MPC 或实机手感验收。

### 夹爪与 pose 的 40 ms 合帧窗口

正常输入按来源（auto/model 独立）记录最近一次有效处理的 target_pose 回调的
steady-clock 接收时间，不使用 header.stamp。距该时刻不足 40 ms 时，独立夹爪
pending 保留到下一帧 pose 一起发布，不产生夹爪专用 NaN 帧，也不重发旧 pose。
恰好达到 40 ms 即允许单发；实际发布还取决于主循环调度，并非硬实时期限。
从未收到 pose 时夹爪立即可消费。被延后的来源不得阻塞另一来源的新 pose。
reset/seed 恢复显式丢弃 pose 时清除窗口，继续允许独立夹爪；正常 pose 消费仍携带
最新夹爪并清除对应 pending。只沿用现有 JointState/JointTrajectory 输出，controller
及消息布局不变。窗口不能保证超过 40 ms 的输入中断仍不出现夹爪单发帧。

首次有效手臂目标到来时，必须从接收年龄不超过 200 ms 的完整有限 `/body_state`
快照反推双臂 theta seed，且要求该快照的 latest_message_valid 为真；不能用坏帧前的
完整反馈完成首次初始化。复用 `recoverThetaSeedFromJoint` 的伸直微弯恢复及推荐区间
投影；双臂成功后一起提交。同一份真实反馈用于首次连续性参考，微弯副本不发布、
不写入参考。初始化失败丢弃当轮目标并等待下一条新目标，夹爪仍可独立发布；无手臂
目标不消耗初始化状态，成功后不逐帧重建。复位流程不提前消耗首次遥操初始化状态。

连续性参考小幅越限时，仅在求解器局部副本将越限关节收至最近边界内侧
（裕度 min(1e-5 rad, 区间宽度/2)），合法关节不动；耦合 J7 用修正后的 J6 重算边界。
修正量及最终候选都必须满足相对原始真实参考的 arm_continuity_max_joint_step，
投影同时取真实/修正参考步长交集。超过单帧预算仍失败，不引入多帧越限恢复。
保留候选限位、球壳及碰撞检查，不修改反馈、发布历史或限位 YAML；修正后的回退
若发生实际移动应标 TargetLimited，不能标 Held 或 Exact。

### WBC 关节范围与 URDF 改名兼容

MZ2501 V1.0/V1.1/V1.2 的 WBC 只选择 **17 个关节**：Waist1–3 和左右臂各 7 轴。
当前双手目标、腰/臂/底座碰撞球均不在头部或车轮分支上，独立 URDF 回归确认这些分支的
对应任务 Jacobian 列为零；22 槽 `/mpc_trajectory` 也不输出头部或轮子关节。
因此头部和八个转向/轮毂关节不再出现在 `activeJoints`、`jointLimits` 和
`reference_state.jointPositions` 中，不要求其反馈或旧名称，也不参与参考回归、速度统一
缩放、关节限位 active set 和逐轮积分。它们可以改名或删除整个无关分支；URDF 本身仍须是
合法的单根树。夹爪沿现有独立目标透传，底盘沿浮动底座速度路径控制，不新增四轮解算。

`activeJoints[].urdfName` 是稳定的内部关节身份，供限位、参考姿态、逐轴 scale、实时参考和
MPC 发布索引使用；`bodyStateName` 仍是反馈话题名称。三款配置的每个参与关节均显式提供：

```yaml
- urdfName: Waist1_Joint
  urdfParentLink: base_link
  urdfChildLink: waist01_link
  urdfJointType: prismatic
  bodyStateName: Waist1_Joint
```

模型通过明确的 parent/child/type 绑定识别实际 URDF 关节，所以只改 joint 名称的新旧 URDF
可使用同一配置，不按数组位置、左右前缀或大小写猜测。解析出的实际名称仅用于 Pinocchio
映射；状态和 Jacobian 的选中列都在配置选择完成后重建，保持配置顺序，发布名保持不变。
未提供结构绑定的通用旧配置仍使用严格的名称匹配；提供绑定时三项必须齐全。
这不是 link 改名、关节类型/拓扑变化或任意几何变化的自动兼容：参与关节缺失、fixed 化、
父子 link/type 不符、原名被另一关节占用、重复内部/反馈/实际关节身份，都拒绝加载。
任何带目标或碰撞球的 link 若还有未选中的可动祖先，也拒绝加载，避免把必要腰/臂轴
静默冻结到零位。以后若加入头部跟踪或头/轮碰撞球，应重新评估并显式纳入所需关节。

回归 `analytic_ik_service_wbc_joint_compatibility` 使用仓库内独立 URDF origin/axis 树，
不依赖外部 URDF、不跳过：证明排除轴不影响任务几何，比较改名/删除无关分支及参与轴改名
后的 FK、逐列有限差分 Jacobian、含/不含底座和自碰撞的速度及积分位置，检查关节重排和
必要依赖失败语义。`analytic_ik_service_wbc_joint_runtime` 在隔离 ROS domain 中仅发送
17 轴反馈，覆盖 lazy base、单点/迭代轨迹、单手禁用保持及独立夹爪透传，
对照实际节点在新旧名称下的 22 槽 MPC 位置/速度及酒店基线的时间字段。
这些是本机回归，不代表实机闭环或板端实时性验证。

静态检查修复保留求解与发布语义：加速度限位键的去后缀使用等价 `resize()`，
独立关节回归入口兜底捕获 setup 异常、临时目录清理使用不抛异常的重载，失败仍返回非零。


### WBC 时间轴、收敛步长与底盘提前取速度

`/mpc_trajectory.points[].time_from_start` 使用与 `header.stamp` 同钟的绝对源时间戳，
首点严格等于 header；截取尾部窗口后从发布时刻重新排栅格，不能保留 rollout 前瞻偏移。
普通发布、平滑重排和 hold 帧均使用整数纳秒。`/full_wbc_mpc_trajectory` 保留逐迭代
相对时间，点 i 仍对应第 i 次迭代，供诊断取样对照。

```yaml
whole_body:
  deploy_config:
    ik_options:
      publish_period_s: 0.033
    input_source:
      iteration_step_scale: 2.0
      velocity_gain: 1.0
      enable_iterative_refinement: true
      refinement_iterations: 10
      publish_iteration_trajectory: true
      publish_last_m_points: 1
      chassis_vel_start_iter: 2
```

这是 MZ2501 V1.2 与 `feat/lazy-base-chassis-iterations` / `1028best.yaml` 相同的已启用
底盘提前取速度组合。`chassis_vel_start_iter` 从 0 计数：2 取第 3 次迭代的底盘速度，
手臂与腰部位置/速度以及底盘位置仍来自尾部窗口；只作用于 rm_ctrn 三个速度槽，
沿用轮心变换和死区，不改变诊断 rollout。-1 保持原窗口。启动校验必须容纳整个窗口；
非迭代求解只有一次，单点发布的窗口宽度为 1，不能用未执行的迭代索引。
提前速度可能增强底盘响应，实际轨迹与稳定性仍需板端闭环验证。

`iteration_step_scale` 取 [1,5]，在 NullspaceSolver 后、所有速度/位置夹子前生效，
包括 active-set 重算；`velocity_gain` 保持 1.0。`publish_period_s=0` 回退 time_step，
正值仅改变 solver request、逐步积分、发布栅格和平滑器 dt，不能改变 wall timer、
cycle_period_ms 或 lazy_base 滤波器 dt。V1.0/V1.1 保守默认 alpha=1、周期=0、提前索引=-1；
各型号的物理几何与零位不从 V1.2 复制；WBC 参考姿态与腰部限位按下述对应机型配置对齐。三款 WBC 的双臂 J4 限位统一为
[-2.12930,0.13963] rad（解析手臂 YAML 仍使用 [-122,8] 度）。

已有越限反馈允许按求解器给出的合法速度逐步向内恢复，不能要求一步回界；积分也须接受
仍在界外但违规量减少的步。最终夹子不能凭空生成恢复速度，零命令/未选关节保持不动，
不得借此绕过碰撞任务。界内关节继续禁止越界，速度上限保持有效。

本次只移植已启用的提前速度功能；`chassis_iterations`（分阶段参与）、`arm_base_iter`
（冻结手臂使用的底座参考）和 `chassis_slow_cmd_vel_mps`（按上一轮命令低速抑制底盘）
在参考配置均关闭，没有移植。`chassis_scale_selftest` 为额外诊断，亦未启用。
部署保持实际板端 WBC 开关；没有 `/model/baselink_target_pose` 发布者时不直接复制
1028best 的外部底盘目标开关、odom 坐标系或 retarget 开关。

回归新增 `wbc_iteration_timebase_test`，使用仓内 URDF，缺失时失败而非跳过；覆盖增益、
积分步长、速度/位置限位及界外恢复/屏蔽。`wbc_joint_runtime_test` 对比新旧 URDF 的
17 轴反馈、单点/尾部窗口、底盘提前速度、33 ms 绝对时间、诊断相对时间和夹爪透传。


WBC 的 `reference_state` 与 `jointLimits` 中三腰 lower/upper 按用户选择，以
`feat/lazy-base-chassis-iterations` 的 `19fc42a` 对应机型配置为准；只同步选中17轴的
参考项，不重新加入头/轮。V1.0/V1.2 的参考为 Waist2=-0.2 rad，左臂 J1→J7
`[-0.5,0.5,0.5,-1,0,0.45,-0.5]`，右臂
`[0.5,-0.5,-0.5,-1,0,-0.45,-0.5]`；升降参考0.15 m且followReference=false，yaw参考0。
WBC 腰部范围为升降[0.03,0.27] m、pitch[-1.5,0.1] rad、yaw[-1,1] rad，速度上限维持
0.1 m/s、0.8 rad/s、0.8 rad/s。V1.1 已与该分支对应文件一致，保留其值。
这些是 WBC 求解约束与回归偏好，不改解析 IK 的 `waist_shoulder`、reset home、几何
标定或普通/auto控制模式；平滑设置及本次未选择的其他参数保持原配置。
参考任务仍先应用已有的0.05内侧裕量，新的pitch参考-0.2不会被裁到边界。

物流几何回归仍按原始 URDF 左夹爪 33.6151 mm 要求 link9→解析腕点 X 为 -0.1849 mm，右侧仍为 -0.2 mm；本次仅撤回生产左 X 至 +0.2 mm，不撤回真实缺陷说明或独立断言，位置容差按用户确认调整为 0.4 mm，测试通过不代表偏差消除；校准修正移至独立业务 MR。保留 link9 和 Z=-0.214 m。FK 与独立 URDF 使用相同且未被裁剪的腰指令。历史 bag 用例显式恢复录制时限位，当前生产 pitch/yaw 限位保持不变。

- whole_body_helpers_test 链接生产 whole_body_mode，验证逐字段参考接收、frame/jump/NaN/重复输入、体素负坐标/溢出与地图初始化失败路径；不执行 Python。

- whole_body_point_cloud_test 链接生产 PointCloudToWorldMatrix，核对 FLOAT32/FLOAT64、大小端、非有限点过滤、缺字段/越界缓冲与真实静态 TF 坐标变换。

- retarget_chassis_contract_test 直接链接 pico_retarget 与真实 LazyBaseFilter，验证首帧无冲刺、配置拒绝、异常输入不改状态、平移/旋转帧、stall dt 限幅、速度上限、跨 ±pi 偏航和 reset 重锁存。在构建目录执行 `ctest -R '^retarget_chassis_contract_test$' --repeat until-fail:3 --output-on-failure`。

- tf_searcher_contract_test 使用实际 ROS TF 广播和单线程 executor，验证完整静态坐标变换及其逆、动态时间插值、最新帧与失败时清空输出。在构建目录执行 `ctest -R '^tf_searcher_contract_test$' --repeat until-fail:3 --output-on-failure`。

- whole_body_config_contract_test 链接实际 whole_body_mode，检查逐节点 WBC 开关、非布尔配置、参考超时/jump/lazy 参数和 smoothing 缺限位的启动拒绝；核对具体失败原因，不能把模型缺失异常当作配置拒绝成功。

- matrix_conversion_contract_test 验证生产 transform.h 的相对坐标变换，以及 Eigen 自身的列优先内存布局、空矩阵形状和结构零；不验证 CasADi 转换。utils.h 当前无引用且未安装，覆盖率范围显式列为未引用头文件；未来被生产引用时范围审计会失败。

UT 适配器同步相邻 `alg/algorithms/robot_urdf`，供 WBC 运行契约读取原始模型。

适配器在 C++ 测试后用 `test/coverage_owned.py` 核对 `coverage_scope.json` 的完整自有生产范围（含四个本地适配的 human2robot 文件）。普通 gcov 漏掉的编译器行按未覆盖保留；原始 XML 另存为 `coverage-raw-unfiltered.xml`，不作为达标数值。范围新增或无代码头文件的摘要变化均拒绝旧口径。

- WBC 配置拒绝覆盖 input_source 的关节缩放、feedforward 速度/滤波参数和碰撞/跟踪/参考权重；逐项核对实际错误，保留生产校验与安全约束。

- rotation_euler_contract_test 验证矩阵与缩放四元数构造的一致性、xyz 的独立 Eigen 重构（含 gimbal lock/半周旋转）、弧度/角度和非法序列拒绝；其他序列只核对构造一致性，不代表其全部轴约定验证。

- whole_body_runtime_contract_test 使用本仓生产 YAML 与相邻 robot_urdf 原始模型，执行实际 CreateWholeBodyNode、反馈和轨迹；只替换部署文件/话题，保留限位、碰撞、迭代及平滑参数。核对 NaN hub、腰部速度单位、夹爪部分更新、完整迭代轨迹时间及未请求手臂的 NaN 目标。

- main_runtime_contract_test 使用实际生产可执行程序与物流生产 YAML，在独立话题/配置夹具验证夹爪、双臂受限推进的实际误差改善与非成功状态和 reset 拒绝、超时、取消、到位；独立反馈不回显发布命令，生产时长/限位不修改，子进程有界停止并回收。

## MZ2603 V1.1 RViz 交互

当前 express 配置配合同型号 URDF 的双臂拖动入口、构建与停止方法见
[RViz 交互说明](tools/rviz_interact/README.md)。模型从 mq02_urdf 的
`br_feature_demo_express` 分支读取，独立 ROS 域内运行，不连接实机控制器。

MZ2501 V1.2 使用相同统一 Solver 交互适配器：
`bash tools/rviz_interact/launch_mz2501.sh --domain 199 --session /tmp/ik-mz2501-live`。
双手柄控制 link8，general 的 active 升降目标保持 reset 高度 0.16 m，角轴按原被动逻辑求解。

MZ2501 V1.2 已对 main@c80ee2c 与当前分支执行独立差分：general/auto 共 96 帧
数值核心结果、74 个真实节点输入事件的 JointState / JointTrajectory / ik_result
逐字段一致，含 20 帧双臂成功求解及模拟反馈跟随。使用原生产参数，未修改求解代码。
复现入口与验证边界见 [main 一致性验证](docs/ik_refactor/solver/hotel_express_isolation.md#mz2501-v12-main-节点差分)；
这是有限合成输入回归，不是实机或任意时序等价证明。

remote-merge/1859 的 IK 子仓采用上述隔离实现解决 main → br_feature_demo_express
冲突，合并关系、旧入口替换及提交范围见
[1859 冲突解决说明](docs/ik_refactor/solver/rm1859_resolution.md)。SMR 创建不表示已合入。

2026-11-26 SMR 1871 静态检查修复：四个测试文件补齐入口异常报告和成员默认值，
保持原断言与求解数值不变。CI 同版 Cppcheck 2.22.0 四文件复扫通过，相关 C++
3/3、hotel/express 1056 帧差分和 8 个回放失败路径检查通过。未重跑全量套件。
详情见 [静态检查修复记录](docs/ik_refactor/solver/rm1859_resolution.md#静态检查修复2026-11-26)。
