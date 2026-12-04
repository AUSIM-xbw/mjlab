# 2026-11-17：rbm-1479 main → platform 文档冲突

- [x] 固定 main `61d3221` 与 platform `7f6ea4a`，在独立 worktree 处理。
- [x] 合并 AGENTS.md、readme.md、tasks/todo.md 的双方说明和历史记录。
- [x] 保留 EVT2/头控说明、测试清单以及生产 TCP 与 URDF 期望值的区别。
- [x] 核对手工调整仅涉及文档，检查 LF、冲突标记和 Git 合并关系。

本轮未重跑 C++ 构建、ROS 集成或实机验证；CI 结果以远端为准。

# 2026-11-10：MZ2603 V1.1（EVT2）配置适配

- [x] 核对远端分支，在独立工作树从 `origin/codex/ik-target-wakeup` 的
  `364db71c9208f820c2de26490d7cdcdad4586f6e` 创建 `EVT2_1110`。
- [x] 原样复制 `config/MZ2603_V1.0` 为 `config/MZ2603_V1.1` 并逐字节核对。
- [x] 对比 `robot_urdf/main` 的 V1.0 与 V1.0.2，确认完整腰臂链、末端及限位差异。
- [x] 核对差异到现有 YAML 字段的映射，给出最小修改范围和离线验证方案。
- [x] 用户确认新配置、readme/AGENTS/todo 共 4 文件范围，修改三个几何数值。
- [x] 同步 readme 的型号说明与启动方式，以及 AGENTS 的目录和几何约束。
- [x] 对新配置运行生产 C++ FK 与原始 URDF 全链离线验证，区分旧 TCP 偏差。
- [x] 核对改动范围与 LF，整理用户授权的 4 文件提交；推送目标为 `origin/EVT2_1110`。

URDF 固定来源为 `bb9b07dec2933454cb7fc80ff0a7f97d2c9bdbc8`；本轮
IK 内命名为 `MZ2603_V1.1`，对应 URDF 目录 `MZ2603_V1.0.2`，URDF 仓不改名。
原主工作区的未提交改动保留；不部署、不启动实机节点。

已确认共有 23 个关节中仅 5 个 origin 变化，axis、连接及限位均相同：
双肩和头安装局部 Y 增高 30 mm，Waist2 安装高度减少 0.0503649053 mm，
Waist2/3 的固定直角从 1.5708 rad 改为精确 pi/2。新增的 10 个可动辅助关节
不在腰臂主链。本次改动仅为新配置左右肩 p.z 增加 0.03 m，以及
`base_link_Z_waist=0.1410506350947`；其余几何、限位、模式和旧配置保持。
用户已确认上述 4 文件范围；生产配置未额外调整左 TCP。
独立原始 URDF 链共验证 512 组限位内姿态；仅在内存应用 3 处 xyz 变化后，
与新版双侧 link9 的最大位置/姿态差为 7.84988 um / 7.09374 urad，来源为
固定直角的舍入差；完整 5 个 origin 更新后残差为零。此项不是生产 IK 验证。
复查脚本与结果位于
`/home/hu/.codex/visualizations/2026/11/10/01a1c4dd-0b32-7e51-94ba-3e1e4cb00feb/mz2603_evt2_analysis/`。
旧左 TCP 与这次 EVT2 差异独立：新旧 URDF 的左夹爪固定 z 均为 -0.0336151 m，
当前配置仍按 -0.034 m 配套，存在约 0.3849 mm 既存几何偏差；本轮未改动。

生产 C++ 验证：直接编译本工作树的三个 solver core 源文件和纯离线探针，
用 512 组固定随机姿态及零位、reset home、非零三腰/腕角，共 515 组，
与固定提交的原始 URDF 逐关节 FK 对照。所有输入同时落在生产配置和 URDF 限位内，
两边使用相同 float32 关节值；没有 ROS 节点、IK 求解或实机动作。
双臂几何增量相对 V1.0 基线均为 515/515 通过，最大位置残差左/右
6.354/6.204 um，最大姿态增量残差 5.687 urad，沿用 20 um / 1e-4 rad 判据。
旧配置直接配 EVT2 URDF 的最大位置差左/右 30.349/29.970 mm，修改后降至
0.398687/0.020541 mm；旧 V1.0 配原 URDF 的对应最大值为 0.402961/0.022848 mm。
绝对 20 um 检查仍有左侧 515 组、右侧 1 组失败（旧版右侧已有 7 组失败），
不得将本次增量验证报告为绝对 FK 全通过；没有修改 TCP、生产限位或测试容差。
编译命令、样本、输出和结果位于同父目录的 `mz2603_evt2_validation/`，
`validate_fk.py --strict-production-fk` 保留严格绝对检查入口。
编译数据库符号链接和首次 IDE 配置均为忽略的本地辅助文件，不纳入提交。
后续实机建议核验同版本 URDF 下的非零腰角双臂跟随、reset 和单手 held 补偿。
提交与远端 SHA 在交付时通过 `git ls-remote` 独立核对。

# 2026-11-10：IK 输出透传所消费目标的时间戳

- [x] 用户确认 2 个生产文件、1 个测试文件及 readme/AGENTS/todo 的范围。
- [x] 先补实际 ROS 消息边界回归，证明旧实现无法透传源时间戳。
- [x] 同锁保存和取出源 stamp，在统一出口选择源时间或事件时间。
- [x] 验证覆盖期间快照、来源隔离、零/倒序 stamp、夹爪与直接发布。
- [x] 构建普通/auto 节点、运行相关回归，更新文档与 IDE 配置。

不修改求解、调度、控制器和机器人配置；不部署。

旧实现红测 exit 1（源时间断言失败），修改后 wrapper CTest 通过（7.81 s），
loop_timing 与 target_pose_stream_history 两项通过。普通/auto Release 构建通过。
实际普通节点处理 1110 新包抽取的 154 条目标与对应反馈，154 次响应均唯一、右臂
有限且 Header 精确等于输入源 stamp，无目标结束窗口 0.8 s 内无输出。
验证材料：`/home/hu/.codex/visualizations/2026/11/08/01a1b9d7-c75a-7902-93ef-f371f87a87a7/ik_source_stamp_1110/implementation/`。
本机隔离 ROS 域验证，不代表板端 MPC 混合时间排序、预览余量或实机手感验收。

# 2026-11-02：两侧区域 yaw 改为独立 YAML 位置

- [x] 新增 negative_y_yaw_position / positive_y_yaw_position，配置完整性及有限值校验。
- [x] 直接使用区域配置位置，验证软件限位，保留中心零位、补偿、防抖和速度限制。
- [x] 更新四款 YAML、配置及发布回归、README 与项目规则。
- [x] 排除三个本地布尔改动，先提交并推送开发分支。
- [x] 推送后编译安装普通/auto，运行定向回归并核对 IDE 和安装文件。

用户已确认上述范围，并要求执行顺序为修改、commit/push、编译。
两侧角度为腰部零位下的名义头部位置，rad；不限制符号及相对零位的排序，
但必须有限且在 head_control 的 yaw 软件限位内。补偿仍在选区后叠加。
生产初值保留当前角度：物流[-0.75,0.75]、酒店[-0.325,0.325] rad。
回归使用非零零位、非对称限位与非中点角度，验证调整限位不改变区域目标，
以及缺失/非法/超限配置、腰补偿最终裁剪、区域防抖、无手保持和来源隔离。
推送前已通过四款 YAML 完整性/限位/原调参保留、Python 语法、LF 与差异检查。
此提交尚未编译，按用户顺序推送后再执行构建和回归，不沿用上轮中点版本的通过结果。
后续验证：功能提交 d238fa2 已先推送到 origin/head_follow_hand_1102；随后 colcon
编译安装普通/auto 成功（包构建24.9 s），独立 Release 回归目标也编译成功。
三个定向 CTest 通过：general_config_switch（0.07 s）、head_control（0.01 s）、
ros_wrapper_gripper（7.03 s）。head_follow_hand 集成脚本直接使用本次已安装的普通/
auto 二进制，通过真实节点回归（25.187 s），未重复运行同一集成用例。
回归覆盖非中点目标、改变限位不改变区域角度、非零零位/非对称限位、非法参数、
补偿后裁剪、区域防抖、无手保持及事件/来源隔离。安装二进制和四款 YAML 已核对，
编译数据库链接及既有 IDE JSON 有效，LF 与差异检查通过。
日志位于 /tmp/head_explicit_yaw_{build,colcon,unit_test,wrapper_test,integration_test}.log。
仅保留三个本地布尔差异；没有重启当前仿真或部署实机。调参后需重启 IK 加载 YAML，
建议仿真观察两个区域角度、边界往复和开启腰补偿后的最终 yaw。

# 2026-11-02：三区域两侧角度修正为零位与限位的中点（已由上方显式位置替代）

- [x] 先补回归复现直接使用限位的问题，覆盖非零零位和非对称限位。
- [x] 将两侧看手偏移改为 (对应限位－yaw 零位)/2，保留区域确认及最终补偿/限速。
- [x] 同步配置与文档，保留物流 yaw 限位 ±1.50 rad 及用户调参。
- [x] 编译安装普通/auto 节点，通过头部相关定向回归并检查 IDE 配置。
- [x] 核对提交范围并排除本地布尔开关改动，准备提交推送开发分支。

范围：现有头控算法、三类回归、四款 YAML 与项目文档；用户已确认完整修改及提交。
物流三个区域名义 yaw 为 [-0.75,0,0.75] rad，限位仍为 [-1.50,1.50] rad。
修复前新增回归失败：非零 base=0.1、限位[-0.7,0.8] 时，旧输出[-0.7,0.8]，
预期侧角为[-0.3,0.45]；叠加腰 yaw=1.0 后旧值-0.2，预期-0.55。
提交须保留工作区物流 general 的三个本地布尔值，索引使用原提交的开关值；
其余现有变更及原始需求 PROMPT.md 一并提交。
修复后 head_control、general_config_switch、head_follow_hand、ros_wrapper_gripper
四项定向 CTest 全通过（33.35 s），真实普通/auto 测试额外覆盖非零零位与非对称限位，
wrapper 保留补偿后上下限裁剪、无手保持、来源隔离及事件断言。
colcon 编译安装普通/auto 成功（包构建29.7 s）；保留既有 pcap 和未使用函数警告。
安装配置与源文件一致，编译数据库链接及现有 IDE JSON 有效；LF、差异检查通过。
没有重启当前仿真或部署实机；建议仿真检查 ±0.75 rad 两侧停留、边界往复和腰补偿。
提交及推送结果以当前开发分支 Git 历史和远端一致性为准。

# 2026-11-02：头看手简化为三个区域并重写参数说明（侧区取限位已由上方中点修正替代）

- [x] 将目标区域简化为负 Y 侧、中心、正 Y 侧，分别使用 yaw 下限、零位、上限。
- [x] 从四款 YAML 移除 max_y_range，其余酒店参数和物流最新本地调参保持原值。
- [x] 重写六项 head_follow_hand 注释，明确跟踪手切换与区域切换的条件、时间及单位。
- [x] 同步 README 与项目规则，保留独立确认时间、区域迟滞、保持及速率限制。
- [x] 完成三区域边界、防抖、配置校验和真实发布的定向验证，并记录结果。
- [x] 编译安装普通/auto 节点，核对安装配置、LF、差异与 IDE 配置。

当前规格只使用 center_y_range 两个边界；max_y_range 已删除，旧字段须明确拒绝。
首次中心区，同一目标区域须越过相应边界及迟滞并持续满足确认时间；可直接跨越两侧。
中心边界包含零且宽度为正，区域迟滞须非负且严格小于中心区宽度的一半。
物流当前本地设置保留：general.enable_head_follow_hand=true、中心[-0.30,0.30] m、
zone_y_hysteresis=0.05 m、yaw_max_velocity=1.0 rad/s。酒店所有现有数值保持原值。
配置静态检查通过：四款 YAML 可解析且各有六项看手参数，中心区与区域迟滞约束合法，
物流本地调参值核对一致；本次配置/文档无 CRLF，git diff --check 通过。
三区域新断言先在五区域实现上失败（输出半幅角而非完整限位），替换后
head_control、general_config_switch、head_follow_hand、ros_wrapper_gripper 四项
定向 CTest 全部通过（33.57 s）。真实普通物流/auto 酒店节点验证三种目标角及
边界往复，wrapper 保留原始末端、held 排除、失败发布不提交、来源隔离、reset 和
arm-base 断言。新增配置测试拒绝已删除的 max_y_range、空中心区和非法区域阈值。
新头控模块 Cppcheck 无新增诊断。colcon 编译安装普通/auto 节点成功（29.7 s），
安装后的四款配置与源码一致，编译命令索引和已有 IDE 配置已核对；没有重启现有
仿真或部署实机，改动尚未提交推送。下方五区域验证仅代表历史版本。

# 2026-11-02：头看手替换为五区域离散目标（已由上方三区域版本替代）

- [x] 将连续 Y 映射替换为五区域 yaw，新增独立区域迟滞与持续确认状态。
- [x] 补充区域边界、跨区域、确认中断、时间异常和原有保持/限速回归。
- [x] 四款 YAML 增加区域防抖参数，保留用户最新物流调参值。
- [x] 同步 README 和项目规则，明确区域确认与主导手确认的独立性。
- [x] 编译普通/auto 节点并运行相关定向测试，核对 LF、差异与 IDE 配置。

范围：独立头控模块、配置加载、四款机型 YAML、针对性测试与项目文档。
不保留连续映射模式；首次从中心区域起步，区域变化须距离迟滞及持续新目标共同确认，
大跨度确认后可直接切换目标区域，实际运动仍使用既有最终 yaw 速率限制。
`switch_*` 只决定跟踪手，`zone_*` 只决定区域，两套计时互不复用；
跟踪手切换清空区域待确认并保留当前区域，可先后经历两个确认窗口。
无有效手保持实际发布的头部指令并清待确认；reset/discard/目标中断不累计确认时间，
实际 reset 发布清区域至中心；首次目标同样需要区域确认。
配置静态验证通过：四款 YAML 可解析且恰有七项看手参数，新增区域默认值及迟滞
宽度约束合法，原中心/最大区间和速度调参均保留；本次七个配置/文档文件无 CRLF，
`git diff --check` 通过。
新回归先在旧连续实现上失败，复现区域内运动仍改变头角及无区域确认；替换后，
head_control、general_config_switch、ros_wrapper_gripper、head_follow_hand 四项定向
CTest 均通过。独立状态机覆盖 199/200 ms、候选改变、跨全区域、换手重计时、重复/
倒序帧、目标中断、保持、补偿和速率；真实 wrapper 验证四机型与两个来源的事件边界。
普通物流/auto 酒店真实节点测试通过（26.33 s），覆盖五个目标角及边界往复/短暂越界不切换。
按同帧最终腰部指令修正了酒店 output_sign 的测试夹具预期，未改变生产符号逻辑。
colcon 编译安装成功（30.9 s），普通/auto 产物及四款安装配置已核对，IDE 索引更新。
新头控模块 Cppcheck 无新增诊断；未跑全套回归，未重启现有仿真或部署实机。
实机验证重点为相邻边界来回运动、跨区域延迟和叠加腰补偿后的头部平稳程度。

# 2026-11-02：共享头部控制配置与头看手

- [x] 基于最新 main 确认开发分支，确定共享四参数迁至 `head_control`。
- [x] 核对四机型现有配置、物流参考 URDF 和本地 controller 头部范围。
- [x] 实现有效原始手目标、主导手迟滞/持续确认、保持及最终 yaw 速率限制。
- [x] 接入同帧发布、两种腰型、reset 和 model/auto 隔离。
- [x] 为四款配置增加默认关闭开关、共享头部段及看手参数。
- [x] 覆盖映射/状态机/配置与 ROS 发布回归，记录实际构建测试结果。
- [x] 同步 README、项目规则与目录，检查 LF、差异和 IDE 配置。

范围：配置、独立头控模块、wrapper/主循环接线、针对性测试和项目文档；
共享零位/限位只配置一次，旧 `head_compensation` 单段兼容，双段冲突拒绝启动。
物流软件限位采用参考 URDF 与本地 controller 范围的保守子区间，功能默认关闭；
不以参考文件证明部署控制器、实机方向或相机可见范围，实机验证待完成。
验证结果由本次实际执行结果补充，不沿用旧任务通过数。
配置静态验证：四款 YAML 可解析，共享四参数/双段默认关闭/五项看手默认值和
Y 区间关系均通过断言；本次配置和文档无 CRLF。
本地 Jazzy/Release 普通与 auto 可执行程序编译成功。五项定向 CTest 通过：
head_control、general_config_switch、ros_wrapper_gripper、kinematic_forward_consistency、
head_follow_hand；后者并发启动普通物流/auto 酒店真实节点，验证实际配置选择、
正负 Y 跟随、无效双手保持、停帧不重发、夹爪 NaN 和双输出一致性，耗时 22.82 s。
wrapper 回归覆盖四机型及 model/auto 隔离，实际 discard/关闭重开接收边界均验证。
初次 wrapper 回归暴露物流夹具把 0.16 m 高度喂入 yaw 槽位，修正夹具后通过。
新头控模块 Cppcheck 2.13 检查无新增诊断，仅报告既有 general 配置循环风格提示。
compile_commands.json 已指向本次独立构建，既有 VS Code 两配置文件保留。
未运行完整测试集、未部署，实机方向/视野与板端限位验证仍待执行。

# 2026-10-30：目标中断后从真实反馈恢复 IK

- [x] 从最新酒店 `55ef12b` 新建 `dagger_1030`，保留原工作区改动。
- [x] 先复现中断后旧发布参考造成首帧跳变。
- [x] 接收端按来源记录中断，默认 300 ms、general/auto 独立配置。
- [x] 使用 <=100 ms 最新有效完整反馈同步双臂参考/seed、腰中心及 held 历史。
- [x] 验证边界、反馈失效/恢复、连续流、夹爪和既有安全回归。
- [x] 更新项目说明、目录与 IDE 配置，检查 LF 和差异。

范围：接收层、主循环、general 配置及四机型 YAML、针对性测试和项目文档；
不修改 reset/首次初始化/正常 held 锚定的 200 ms 门槛，不部署实机。

PC/Jazzy 验证：普通/auto 节点构建成功；新增两项真实 ROS 节点用例通过，
独立 URDF 生成目标。旧节点恢复首帧双臂最大反馈差 0.251564760 rad，
新 MZ2603 为 0.001496811 rad，held 重锚为 0.001497049 rad；
酒店 V1.2 为 0.000030451 rad，反馈升降 0.18 m、主动目标及输出仍为 0.21 m。
覆盖最新坏帧、>100 ms 反馈、连续输入、独立夹爪、无目标不重发及 held FK。
定向 CTest 8/9 通过，包括参数/时间边界、实际 model/auto 接收隔离、发布掩码、
双臂连续性、FK、酒店独立 URDF 和 reset 反馈契约。
MZ2603 独立 URDF 测试仍有约 0.374 mm 的左臂 FK 误差，未修改几何或容差。
已从 `55ef12b` archive 重编全部三个 core 对象及测试，原始配置/头/夹具下
与当前输出逐字相同；证据 /tmp/dagger_1030_baseline_h8ps37qb/verification.json。
reset 实际节点 rotation 回归在旧、新节点同样失败于超时后立即单发目标未得到
有限右臂输出；没有把该项算作通过，也未扩大本次修复范围。
日志：/tmp/dagger-resync-integration-quantified.log、/tmp/dagger-1030-regressions.log、
/tmp/dagger-1030-reset-regression.log、/tmp/dagger-1030-reset-baseline.log。
本次不部署；原工作区保持原有七项未提交改动。提交及远端分支以 Git 历史为准。

# 2026-10-28：SMR932 静态检查告警清理

- [x] 用 CI 同版本、同参数复现 5 个文件的 16 条 Cppcheck 告警。
- [x] 核实旧 theta 成员的调用与接口边界，只补初始化及保持语义的等价写法。
- [x] 清除所有本次静态检查告警，保持接口、业务逻辑、配置及求解回退不变。
- [x] 运行相关 C++ 回归，核对差异、LF 和 IDE 编译数据库配置。
- [x] 同步 readme.md / AGENTS.md，记录验证结果与未验证边界。

范围：上述五个 C++ 文件和三份项目文档；不删除公共成员。
用户已授权新增提交并推送 `passive_waist_ik_smooth_1027`，再为 SMR932 上传本次修复。

验证：固定原 CI 工具提交 `a5ded9d`，Cppcheck 2.22.0（包 1.5.3）及 ruff 0.17.2。
原 38 文件扫描复现 21 通过、5 失败、12 跳过，含 15 条 warning 和 1 条 performance；
修复后同一脚本、同一规则得到 26 通过、0 失败、12 跳过，所有级别诊断为零，
未新增抑制规则。普通/auto 节点和相关测试目标构建成功，14 项定向 CTest 全部通过。
Release 核心库反汇编仅 5 处日志源码行号常量变化，其余指令及地址一致。
构建仍保留既有 GCC `-Wsubobject-linkage` 和 `matrixHasNaN` 未使用警告，不扩展修复范围。
日志与报告：`/tmp/smr932-cppcheck.60r1it/` 下的 `baseline-full.log`、`final-full.log`、
`final-full-reports/`、`final-build.log`、`final-ctest.log`、`core-disasm-summary.txt`。
LF、diff 空白及现有 IDE JSON / 编译数据库链接核对通过；未部署或做实机闭环验证。

# 2026-10-16：Express 合入 SMR704 与 CPU 4–7 亲和性

- [x] 独立 clone 从远端 Express `8fdaf8e` 创建 `codex/express-smr704-cpu4-7`，不操作共享工作区。
- [x] 无冲突合入 SMR704 快照 `682700b`，保留 Express 后续 retarget 与 MZ2501 配置。
- [x] 普通/auto 解析线程使用 CPU 4–7，WBC 排除同一组核，覆盖构造与线程启动阶段。
- [x] 复现并修正 SMR 的默认 hold 与生产配置测试不一致。
- [x] 验证亲和性回读、子线程继承与恢复，构建普通/auto 并运行相关回归。
- [x] 更新项目文档、IDE 配置，检查 LF 与最终变更范围。

构建、测试与日志均放在此独立 clone 内；不部署、不修改远端 Express。

验证（PC/Jazzy）：普通/auto 完整构建成功；亲和性、配置切换、发布层、FK、
吸引目标命令空间、腰限位六项 CTest 全部通过。真实 pthread 测试覆盖四核完整
回读、两类子线程继承和主线程恢复；普通/auto 实际进程的主线程均回读 `4-7`。
MZ2603 rotation gate 实际节点回归通过（23.596 s），ROS 测试使用独立网络、
进程、IPC 和日志挂载，未连接实机或共享 ROS 域。

SMR 合并后腰部采样套件原有 7 条失败中的默认值断言已消除。剩余 6 条
rotation FK 恢复/零预算断言与未修改的 Express `8fdaf8e` 对照完全一致；
没有修改算法或放宽这些断言。基线使用原提交的头文件、配置和测试源码，链接
相同且未改动的 IK core。未宣称完整套件全绿或板端实时性能已验证。
本地证据位于 `build/verification/`；IDE 数据库指向此 clone 的 `build/`。

# 2026-10-14：恢复 MZ2603 Waist1 独立 gate

- [x] 核对 Hotel 623147e 与物流配置，确认仅 rotation 恢复 waist1_enabled。
- [x] 先补参数和真实节点回归，证明原实现拒绝新字段或未固定 yaw。
- [x] 区分 rotation/lift 参数语义，恢复 yaw 采样、固定值与发布掩码。
- [x] 验证普通/auto 构建、MZ2603 gate 和 MZ2501 原有行为。
- [x] 更新项目说明，检查变更范围、LF、IDE 配置及其他机型配置不变。

范围：MZ2603 general/auto 两段使用 waist1_enabled；MZ2501 保留 waist1_mode。
仅调整 Waist1 参数与 gate，不合入 SMR695 的 retarget 或其他差异。

旧参数测试和旧真实节点均拒绝 `waist1_enabled`，证据分别为
`/tmp/mz2603-waist1-gate-before.log`、`/tmp/mz2603-waist1-rotation-baseline-node.log`。
修改后普通/auto 节点构建通过；参数、发布层、FK、吸引目标命令空间、腰限位五项
CTest 通过（`/tmp/mz2603-gate-tests.log`）。新增真实节点 rotation 回归通过
（23.715 s，`/tmp/mz2603-waist1-rotation-fixed-runtime.log`），覆盖主动/被动/hold、
非零 reset、缺失输入掩码及实际双手被动采样开关。输入遵循生产胸部坐标标定及
三 Pose 协议，未修改生产几何或放宽断言。

未宣称完整套件全绿：现有腰部采样套件的六条失败断言与原 Hotel 完全相同，
原版对照见 `/tmp/mz2603-gate-baseline-waist.log`；MZ2501 节点测试中 held 生命周期
通过，控制来源测试的新旧版本均在同一断言得到 0.1864412874 与 0.2195288837，
差 0.0330875963 rad。对照日志 `/tmp/mz2501-waist1-baseline.log` 和
`/tmp/mz2603-waist1-new-runtime.log`。这些既有问题未纳入本次修复。
三款 MZ2501 YAML 字节不变；MZ2603 除两处 Waist1 字段与注释外参数不变。
现有腰部采样测试同步显式选择 rotation 加载入口，因此最终涉及九个文件。
LF、diff 检查及 IDE 编译数据库配置完成；未部署或实机验证。

# 2026-09-30：头部按最终腰指令补偿并增加基准位置

- [x] 从同帧最终 Waist2/3 指令计算头部，移除专用 body_state 缓存与超时判断
- [x] 增加 pitch_base_position / yaw_base_position，缺省回退 0.0，严格校验有限性和限位
- [x] 按用户要求三款 MZ2501 的 pitch_base_position 统一设为 -0.2，yaw 保持 0.0
- [x] 三款 MZ2501 保留当前限位，逐轴 NaN 保持，关闭补偿仍发零
- [x] 更新发布层回归、配置注释、启动日志、readme.md 和 AGENTS.md

发布层目标编译成功，`analytic_ik_service_ros_wrapper_gripper` 通过（4.02 s）。
覆盖三款机型的默认/非零基准、指令与反馈不一致、direction/output_sign 后的最终值、
非对称限位、逐轴无效指令、夹爪单发、reset/qpos 共用出口的逐帧值、原 19 槽语义、
双话题一致性及非法配置。测试未启动完整 reset action，不作为实机同步性验证。
日志 `/tmp/head_command_base_build.log`、`/tmp/head_command_base_test.log`。
完整节点构建受现有 macOS Linux CPU 绑核接口 `cpu_set_t` 不兼容阻断；
节点构建日志 `/tmp/head_command_base_node_build.log`。按用户要求不继续在 macOS 上编译。
未部署或实机验证。下方“按腰部反馈补偿”的历史记录已由本次规则取代。

# 2026-09-30：修正头部 pitch 补偿方向

- [x] 按实机反馈将 Head1 改为 -Waist2 反馈，Head2 保持 -Waist3 反馈
- [x] 同步测试、配置注释、启动日志和项目说明

发布层测试目标编译成功，`analytic_ik_service_ros_wrapper_gripper` 通过（5.07 s），
覆盖三款 MZ2501 的方向、非对称限位、无效/过期反馈和双话题输出。
普通/auto 完整节点构建被现有 macOS 的 Linux CPU 绑核接口兼容问题阻断
（`main.cpp` 的 `cpu_set_t`，日志 `/tmp/head_pitch_0930_build.log`）。
未部署或实机验证。下方初版记录的 Head1 同号规则已由本次修正取代。

# 2026-09-30：MZ2501 头部观察方向补偿

- [x] 确认三仓 hotel 基线及现有头部接口，明确 Head1=pitch、Head2=yaw
- [x] 增加 general/auto 开关与共享头部限位，严格校验配置
- [x] 独立缓存 Waist2/3 反馈，在现有统一出口追加头部位置
- [x] 回归关闭发零、补偿方向、限位、无效/陈旧反馈及原 19 槽语义
- [x] 更新项目说明，构建测试并核对 IDE、LF 与改动范围

范围：仅 mq02_kinematics；MZ2501 lift 输出 21 槽，MZ2603 rotation 保留 19 槽。
不增加定时发布；Head1=Waist2 反馈，Head2=-Waist3 反馈，限位分别为
[-0.5, 0.5] / [-0.65, 0.65] rad。开关关闭时两头发零；开启且腰部反馈
不可用或超过 200 ms 时两头发 NaN。不改原有腰臂/夹爪输出、反馈和 reset 判据。

验证：普通/auto 节点及全部测试目标构建成功，12 项功能 CTest 全部通过
（`/tmp/head_compensation_build.log`、`/tmp/head_compensation_tests_build.log`、
`/tmp/head_compensation_ctest.log`）。隔离 ROS domain 的真实节点启动验证覆盖
general/auto 开关四种组合、两个输出话题、补偿方向、限位及过期反馈，全部通过
（`/tmp/head_compensation_startup_probe_result.log`）。客户端重启遗留的测试节点
已清理，临时脚本的 Python 数组赋值问题已修正后重跑；生产代码未因此调整。
项目说明、IDE 编译数据库链接、VS Code JSON、diff 空白及 LF 检查完成。
controller/comm_proxy 无修改；未提交、推送或部署，尚未验证实机观察方向与跟踪延迟。

# 2026-09-29：MZ2603 URDF 测试对齐 link9 控制点

- [x] 复现旧测试约 150 mm 偏差并核对真实 URDF 固定关节
- [x] 测试显式指定机型末端，补齐 MZ2603 link9 夹具及来源 SHA256
- [x] 更新项目控制点说明；生产 YAML 和求解算法不变
- [x] 构建并验证 MZ2603/MZ2501 两项独立 URDF 回归，检查 IDE 和 LF

修改前失败日志 `/tmp/mz2603_link9_before.log`；修改后目标构建成功，两项 CTest
通过（`/tmp/mz2603_link9_build.log`、`/tmp/mz2603_link9_ctest.log`）。MZ2603 的
15 组样本全部通过，最大单次 FK 误差 0.016096 mm，保持原 0.02 mm 容差；两组
连续 10 次往返最大累计漂移 0.146814 mm，亦满足原阈值，未放宽任何容差。
21 个夹具关节的 parent/child/origin/axis 与源 URDF 逐项一致，SHA256 已更新。
下方历史记录中的 MZ2603 150 mm 已知失败在本次消除；未修改生产参数或 IK 算法。
IDE 编译数据库链接、VS Code JSON、diff 空白及 LF 检查通过，未提交或推送。
# 2026-10-13：reset 后直臂 theta 恢复

- [x] 先复现全零 reset 后 seed 同步阻塞，保留失败证据。
- [x] 基于当前构型、沿解析正内部肘分支虚拟微弯恢复 seed；异常数据继续拒绝。
- [x] reset 使用新鲜反馈恢复退化姿态，双臂 seed 一起提交，日志限频。
- [x] 验证几何分类、真实连续推进和 reset 成功/取消/超时回归。
- [x] 更新项目文档并检查 LF、差异及 IDE 编译数据库配置。

旧版新增集成用例失败：启动时同一目标可推进，成功 reset 后 18 帧无有限手臂命令；
实测摘要 `/tmp/ik_straight_reset_before.log`。新版完整 reset 套件 3 项通过，耗时
90.021 s（原 100 s 预算内）；单用例启动/成功/超时/取消四阶段均收到 18 条手臂命令，
J4 最终约 [-0.400164,0.400091] rad，最大逐关节步长 0.100000 rad。
`/tmp/ik_straight_reset_after.log` 保存单用例输出，套件摘要见
`/tmp/ik_straight_reset_suite.log`。测试使用隔离 ROS 域和临时配置。
几何、被动连续性、手臂连续性和 ROS 包装 4 项 CTest 通过，记录
`/tmp/ik_straight_geometry_tests.log`。零腰/非零腰 12 帧 FK 加权代价从 0.410955
降至约 1e-12，首帧推进；最长保持 4/3 帧包含末端已到达后的保持。
用户本地全零 home 不再充当既有 MZ2603 tracking 用例的标准弯肘夹具。
最终两个节点构建通过，记录 `/tmp/ik_straight_final_build.log`；最终 binary 的
四阶段 reset 恢复用例再次通过，27.569 s，见 `/tmp/ik_straight_reset_after_final.log`。
MZ2501 V1.2 独立 URDF 通过；MZ2603 URDF 测试失败，已在临时目录将核心
kinematic.cpp 换成 HEAD 旧源码重编译并链接同一测试，两者退出码均为 1、输出逐字相同。
对照记录 `/tmp/ik_straight_urdf_baseline_comparison.log`，不是本次新增回归。
LF、git diff --check、现有 IDE JSON 和 compile_commands.json 链接检查通过。
未修改用户 YAML，未部署实机、提交或推送。

# 2026-09-28：统一连续求解入口并清理重复计算

- [x] 将连续性配置及整身 C++ 接口改为必需，删除旧准入和重复选解
- [x] 主动、被动及冻结腰部回退统一传入发布历史，迁移调用与测试
- [x] 四款 YAML 移除旧近似阈值，更新文档；保留本地初始化与腰部模式测试值
- [x] 构建并回归连续步长、距离选择、被动补偿及几何一致性，检查 IDE

用户已授权清理重复计算和判断。连续性步长必须显式提供有限的 (0, pi] 值，
公开整身求解接口必须传入引用；不保留关闭连续性后回到旧算法的入口。
保留真实控制点误差、加权距离优先、上一发布参考、seed 与 reset/掩码语义。
下方为各阶段历史记录，其中旧接口和旧近似准入描述由本阶段取代。

验证记录：两个 ROS 节点及测试目标构建通过；遗漏 continuity 的旧 C++ 调用
编译失败，缺省/0/非有限/越界步长由配置和公开入口测试覆盖。
13 项功能 CTest 全通过（含 reset、ROS 被动补偿、夹爪/掩码、四机型连续性、
距离偏好、独立 URDF），日志 `/tmp/continuity_cleanup_functional_final.log`。
构建日志 `/tmp/continuity_cleanup_build_final.log`；IDE 编译数据库链接、JSON、
四 YAML 参数、LF 及 diff 空白检查通过。此轮是本机和离线验证，未提交或推送。
2432 帧离线回放相对清理前 52a6bef 的关节指令、seed、成功/精确/保持/跟随状态
及误差逐帧一致（不比较耗时）；最大单关节差 0.099999905 rad，失败 0 帧、保持 3 帧。
回放文件 `/tmp/continuity_cleanup_replay/after.csv`，结果 `result.log`。
腰部策略测试在 `/tmp/waist_clean_fixture_gya5d5r_` 的生产配置副本下通过；
直接使用用户本地 MZ2603 `operator_passive` 配置时，只有生产默认应为 active
的既有断言冲突。本地初始化/模式值完整保留，没有为通过测试覆盖用户 YAML。

# 2026-09-28：恢复加权关节距离优先

- [x] 固化旧连续排序忽略 shoulder 权重/距离容差的失败回归
- [x] 最终选择恢复加权关节距离优先，以最小距离锚定容差带，再比较末端误差
- [x] 保留 YAML 逐关节步长硬限制及无进展回退，核对被动 held 联合精确
- [x] 回归各机型连续跟随、回零及记录轨迹，更新项目文档和 IDE

本轮已授权修改排序。普通跟随的运动候选需安全且改善原控制点误差，保持单独
作为无进展回退，避免零距离保持压制所有运动。J1/J2/J3 使用 YAML shoulder 权重，
容差使用 joint_distance_tie_break_epsilon；不修改 YAML、本地测试值或 seed 规则。
保留到达优先层级：安全候选有实际到达原目标者时，先在此集合内比较距离，
否则在有改善的近似候选中比较。第二个数值优化起点仍按末端误差选择。

新增完整求解器回归在旧 core 失败、新 core 通过，覆盖 shoulder 权重 1/8 的
选择差异、距离容差 0/0.03 的实际作用、0.1/0.025 rad 配置硬限制、次帧继续推进。
colcon 构建及 9 项相关回归通过；最终补充夹具后再次通过距离、主动连续、被动连续
三项。日志 `/tmp/distance_tests.log`、`/tmp/distance_final_tests.log`；IDE 已检查。
0928/b 的 2432 帧理想透传回放：失败均为 0，移动目标时保持均为 0，总保持 4→3
（末尾静止），最大步长均 0.099999905 rad。肩部累计运动量 104.417→90.437，
加权累计关节运动 356.906→323.621；平均位置误差 132.185→131.184 mm，姿态误差
0.167818→0.166797 rad。该轨迹误差略有改善不表示距离优先对任意轨迹都更快收敛。
PC 单臂回放 P99 0.580→0.593 ms；非板端实时性证明。
数据和复现脚本：`/tmp/ik_distance_replay_dhswlce5/`。用户已授权提交并推送本轮代码，
继续排除 YAML 本地初始化测试值。

# 2026-09-28：被动腰部连续跟随及酒店机型启用

- [x] 提交推送上一阶段：f23ae26；仅带入姿态权重及连续参数，保留本地初始化/模式
- [x] 建立被动路径缺少连续约束的失败回归
- [x] 腰部候选与正式解算接入只读发布历史，保留 held arm 联合锁定和状态回滚
- [x] 主循环在全部模式维护发布历史；冻结腰部回退同样使用连续跟随
- [x] MZ2501 V1.0/V1.1/V1.2 默认 step=0.1、左右 orientation_weight=0.2
- [x] 验证四款机型、held arm、reset、发布状态及计算预算，更新文档与 IDE

用户已授权以上多文件修改。被动试解不得污染真实 seed/指令/发布历史；候选
必须在同一历史快照下满足逐臂连续约束，不能把数值跟随的 success 直接当成
held arm 精确到达。腰部 gate、符号、反馈锚定和旧接口默认关闭的语义保留。

四机型旧被动接口均复现 0.4 rad 单帧变化；新测试为 0.0999998 rad 且真实控制点
误差下降。held 联合精确、无精确连续联合解时回滚、只读历史、三帧确认与回零通过。
PC 双臂大残差、预算耗尽场景（各 100 次，7 次试解含中心）：MZ2603 P99 11.672 ms，
最大 19.160 ms；MZ2501 V1.0/V1.1/V1.2 P99 为 8.691/8.346/8.656 ms。
这是测试场景耗时，不是任意轨迹最坏耗时或板端实时性验证。复现及计时日志分别为
`/tmp/passive_legacy_test.log`、`/tmp/passive_final_test.log`、
`/tmp/passive_budget_timing_results.txt`。

colcon 构建通过，compile_commands 链接和已有 IDE JSON 已检查。10 项相关回归中
9 项直接通过（含 reset、ROS 被动单手补偿、发布掩码、连续求解及两款 URDF）。
旧腰部回归的历史夹具显式固定旧 orientation_weight=0 后，仅剩用户本地
MZ2603 operator_passive 与生产默认 operator_active 断言的差异；隔离配置只恢复
该 mode，保留全部生产新权重和新参数，腰部回归全通过：
`/tmp/passive_final_config_dsdx9vtl/results.json`。真实 YAML 测试值未更改。
用户已追加授权提交并推送本阶段功能；提交排除 MZ2603 本地初始化方式和腰部模式
测试值，保留生产默认配置。

# 2026-09-28：连续约束下的末端误差优先跟随

- [x] 建立旧回退保持但邻域有改善方向的失败回归
- [x] 用全部解析分支和关节邻域优化替换 8 次中间目标回退
- [x] 保留 seed 规则，核对有限值、单步/耦合限位及最终双臂碰撞
- [x] 对照 0928/b 全段保持、link9 误差及耗时，运行相关回归
- [x] 更新项目文档与 IDE 配置，记录验证边界

用户已授权实施。仅主动/hold 的连续性路径采用真实 link9 FK 误差优先；
被动路径和默认关闭的调用保留原算法。复用配置中的位置/姿态权重，
新跟随目标是加权平方位置(m)/旋转(rad)残差，旧近似准入指标含义不变。
约束内局部搜索有预算，不承诺全局最优或不可达目标永不停顿。

最终 2432 帧理想透传离线回放：保持 206→4（剩余 4 帧目标已静止且达到数值
精度），移动目标时实际静止 206→0，有限解失败 0，最大步长 0.0999999 rad。
link9 位置平均误差 141.55→132.18 mm，姿态平均误差 0.46961→0.16782 rad，
加权平方误差均值降低 68.1%；PC P99 0.577 ms，不代表板端/双臂时限。
新局部算法初版曾绕过肩腕球壳裕度，已补 J4 弯曲范围投影/准入，最终肩腕距
保持在 [0.31,0.584] m（1 微米数值容差），保留历史越界的保持及恢复语义。
对照图、独立 link9 FK 重算与完整指标位于本次可视化目录 tracking_optimization/。
最终 colcon 构建通过；9 项相关功能 CTest 全通过，包括 reset/被动腰部集成、
FK/两机型 URDF、夹爪发布与新增连续性回归。IDE 编译数据库及 JSON 配置有效，
项目文档已同步。未重启用户仿真、未部署板端、未提交/推送。

# 2026-09-28：左腕近似分支跳变

- [x] 用 0928/b 的原始目标和发布参考建立失败回归
- [x] 在限位裁剪后评估各欧拉分支，保留通过准入的候选
- [x] 主动/hold 遥操按上一发布指令过滤不连续候选，验证安全保持与恢复
- [x] 全 bag 闭环离线重放，统计步长、保持时长和失败；运行相关功能回归
- [x] 更新 readme.md / AGENTS.md，核对构建及 IDE 配置

用户已授权继续。实现范围：kinematic.h/cpp、main.cpp、ROS 发布返回值、两项
回归测试及 CMake、MZ2603 单步连续性参数、项目文档。本地 orientation_weight=0.2
及其他用户测试值保留。连续性只在主动/hold 的正式遥操调用启用，不污染腰部试解。
无连续候选时允许有限安全保持，不能以保持次数多却步长为零声称跟随问题解决。

验证：旧库候选分支四个用例失败，原始跳变帧最大步长 1.51289 rad；修后该帧
0.00301433 rad，并改善原目标实际 FK 残差。仅硬保持的初版在 2432 帧中保持 2414 帧，
因此改为最多 8 次 SE(3) 中间目标回溯。最终理想透传闭环复演 2432 帧、0 失败、
1317 帧中间目标推进、206 帧保持，最长保持 0.770 s；最大步长 0.099985 rad。
相同输入旧实现 314 帧失败。旧复演部分分支与 bag 不同，不声称全段逐位恢复 ROS 调度。
link9 位置误差中位数 87.34→96.47 mm，P95 473.60→456.25 mm；连续性有跟随代价。
开发机求解 P99 4.226 ms，最大 5.474 ms，未做板端或双臂最坏耗时验证。

colcon 构建及 9 项相关功能回归通过（包括 reset、被动腰部节点集成）；LF、diff
空白、IDE JSON/compile_commands 链接已核对。原有 YAML 除新增 0.1 rad 参数外逐项
保持不变。报告与图在用户可见工作区 continuity_fix/report.md（本次可视化目录）。
未重启仿真、未部署板端、未提交或推送。

# 2026-09-23：MZ2603 复用酒店稳定被动腰部求解

- [x] 先复现 rotation 非对称 yaw/roll 限位映射问题
- [x] 统一采样核心的 Waist1/2/3 槽位，保留旧调用入口适配
- [x] 支持 rotation 独立吸引目标及稳定候选选择
- [x] 迁移物流 YAML 为统一参数，保留主动模式默认值和物流几何
- [x] 补齐 rotation 稳定策略回归，按 link9 核对独立 URDF 控制点
- [x] 更新 readme.md / AGENTS.md，完成构建、功能回归和 IDE 配置

用户已确认范围；物流 `target_pose_link8_T_ee` 的历史字段名实际接收 link9，
`-0.214 m` 正确，禁止改回 link8 的 `-0.064 m`。本轮不部署或改变自动节点控制模式。

先失败后修复：非对称限位用例的合法 yaw=0.25 被旧实现裁成0.05；统一槽位后保持0.25，
且合法 yaw 候选不会再按 roll 限位排除。新增24项 NaN/Inf 采样参数校验在修复前均失败，
补有限性检查后通过。旧策略夹具显式剥离新生产字段，继续覆盖旧 rotation 行为。
物流不可达用例单帧欠缺从0.1011692 m降到0.0860614 m；独立非零目标、确认帧、逐轴
gate/零权重、预算、历史生命周期及两款 URDF 回归通过。
物流夹具21个关节逐字段核对同源 robot_urdf，保留原19关节几何，仅补link9并更新SHA256。
原150 mm差异来自测试目标link8与实际link9不一致，生产TCP未变。

验证：完整包colcon构建成功，既有9项功能CTest全部通过（含两机型reset）；
新增实际节点被动集成左右两侧2/2通过，45.694 s，已加入CTest并声明测试依赖。
最终注册后被动集成CTest及腰部采样CTest再次2/2通过（46.61 s）；共10项功能测试通过。
compile_commands链接和既有VSCode配置已核对。未做RK3588编译/时延或机器人闭环验证；
上机需检查边界往返抖动、held末端误差及求解耗时，离线理想跟随不代表真实执行器响应。

# 2026-09-21：删除重复的 MZ2501 腰部采样开关

- [x] 先删除 YAML 中三个旧键，确认旧求解器的回归测试失败
- [x] 改用逐槽位采样窗口识别 lift 配置，采样轴只由 waist*_enabled 决定
- [x] 对仍带旧键的外部配置禁用求解器，避免静默改变关节运动
- [x] 更新三款配置、代码注释及文档，完成编译与 7 项功能回归

验证：去掉旧键后原求解器的腰部测试失败；修改后完整包编译、7 项功能 CTest 通过。
MZ2603 URDF 一致性测试仍有本分支已有的约 150 mm 夹具/末端配置偏差，未将其计为通过。
未做仿真或实机验证。

# 2026-09-21：MZ2501 操作员主动/被动腰部控制

- [x] 先补 MZ2501 lift 主动腰部 IK 的失败测试，覆盖两轴/三轴与 reset hold
- [x] 泛化腰部采样为 Waist1/Waist2/Waist3 槽位，同时保持 MZ2603 逐位行为
- [x] 实现 MZ2501 候选排序：可达性 → 最小必要运动 → pitch/yaw 零位偏好
- [x] 增加互斥控制模式与三个逐关节开关，关闭关节复用 reset home 值
- [x] 将 V1.0 配置验证后同步到 V1.1/V1.2
- [x] 更新 readme.md / AGENTS.md，运行功能测试、完整构建和回归测试
- [x] 构建后核对 compile_commands.json 与 VSCode 配置
- [x] 明确记录未完成的仿真/实机验证边界

验证记录：`colcon build --packages-select analytic_ik_service` 通过；reset 集成测试及
6 个相关 CTest 功能项通过。完整 CTest 的 MZ2603 URDF 用例因当前 HEAD 的 link8→末端
配置为 -0.214 m、夹具仍按 -0.064 m 而存在 150 mm 基线偏差；flake8/lint_cmake/
pep257/uncrustify 仍为历史基线。未做仿真或实机验证。

# 合并 main（酒店 MZ2501）与 hwb（物流 MZ2603）为单套代码

方案全文：`/home/hu/.claude/plans/composed-dancing-starfish.md`

核心前提：`hwb` 已是 `main` 的后代，真正要合的只有 `origin/main` 领先的 3 个提交
（`66156f0` / `54bfce3` / `0e16b1c`）。主要工作量是**等价性审计**——保证加载酒店
YAML 时行为与实机验证过的 main 一致。

## Phase 0 — 清掉历史红项
- [x] 删除 `CMakeLists.txt` 中 `analytic_ik_service_unified_config` 测试注册
      （引用的 `cmake/check_unified_config.cmake` 已被 `f79fe82` 删除，长期失败）

## Phase 1 — 合入 origin/main 的 3 个提交
- [x] `git merge origin/main`（预期 10 处冲突）
- [x] `CMakeLists.txt`：取 hwb 侧，**丢弃** general_config_switch_test 的 18 行
      （其源文件已被 `54bfce3` 删除，留着会让 CMake configure 直接失败）
- [x] `cfg*/general_config.yaml` ×4：取 hwb 侧（保持删除）
- [x] `src/common/robot_model/kinematic.cpp` / `src/common/robot_model/kinematic.h`：手工合并 `solveWithThetaSampling`
      签名（main 追加 `targetsInArmBaseLink`，hwb 追加 `detail`+`feasibilityProbeOnly`），
      **不得接受 git 自动结果**
- [x] 移植 `armBaseLinkToShoulderTransform` / `armBaseTargetToShoulderTarget`
- [x] `src/main.cpp`：合并 `target_pose_arms_in_arm_base_link` 日志与实参，保持默认 false
- [x] `src/kinematic_forward_consistency_test.cpp`：两侧用例并集
- [x] `config/MZ2501_V1.0/config.yaml` 加 `target_pose_arms_in_arm_base_link: false`
      （物流配置**不加**该键）

## Phase 2 — 修复 A 类行为差异
- [x] A1 腰部 Waist3 符号（D1，方案已修正）：**不是**改 `waist_joint_direction`
      （它还参与手臂 IK 腰部参考帧的换算，且够不到 reset 插值路径），改为在发布边界新增
      `waist_joint_output_sign`，酒店配 `[1, 1, -1]`、其余机型缺省 `[1, 1, 1]`，
      使四条发布路径的净值与 main 逐位一致
- [x] A2 `clampJoints`（D2，用户裁定推翻原方案）：**不做门控**，两款机型一律裁剪，
      与物流语义一致。这是本次合并相对 main 的唯一有意行为变更
- [x] A3 默认模型：改为运行时可选（`--cfg-dir` / `cfg_dir:=` / `MQ02_ROBOT_MODEL`），
      去掉硬编码默认值，未指定即报错退出
- [x] A4 删除 `sample_ik_service`（源文件 + CMake target/install）

## Phase 3 — 收敛配置布局
- [x] 确认 `config/` 为唯一配置来源，`cfg*/` 无残留引用
- [x] 核对 config 安装路径与 `MQ02_PACKAGE_NAME` 一致

## Phase 4 — 构建与静态校验
- [x] `colcon build --packages-select analytic_ik_service`
- [x] `compile_commands.json` 符号链接 + `.vscode` 配置
- [x] `colcon test`，无新增红项
- [x] `kinematic_forward_consistency_test` 全绿

## Phase 5 — 文档
- [x] `AGENTS.md`：目录结构、模型选择规则、`waist_joint_output_sign` 成因、D2 裁剪偏差
- [x] `readme.md`：双机型启动方式、腰部两个符号项、腰部裁剪语义
- [x] 交付：合并前后酒店净发布值逐项对照表（见下）

## 交付：酒店（MZ2501_V1.0）净发布值对照

`d = waist_joint_direction = [1, -1, 1]`，`s = waist_joint_output_sign = [1, 1, -1]`。

| 发布路径 | main 净值 | 合并后净值 | 结论 |
|---|---|---|---|
| 遥操作 `publish_target_joint_cmd` | `(h, -p, -y)` | `(h·1, p·d[1]·s[1], y·d[2]·s[2])` = `(h, -p, -y)` | 逐位一致 |
| `reset_to_home` 插值 | `(w0, w1, -w2)` | `(w0·s[0], w1·s[1], w2·s[2])` | 逐位一致 |
| yaml qpos 初始化 | `(w0, w1, -w2)` | 同上 | 逐位一致 |
| rosbag 初始化 | `(w0, w1, -w2)` | 同上 | 逐位一致 |
| 夹爪单发（腰部全 NaN） | `NaN` | `NaN · s = NaN` | 逐位一致 |
| 手臂 IK 腰部参考帧 | `current / d` | `current / d`（`d` 未动） | 逐位一致 |
| **腰部指令裁剪** | 不裁剪，超限值原样发布 | 按 `waist_shoulder` 限位裁剪 | **唯一有意变更（D2）** |

D2 的触发条件：上位机下发的 `/target_pose[2]` 腰部目标超出
`height [0.03, 0.27]` / `pitch [-1.57, 1.57]` / `yaw [-1.57, 1.57]`。
未超限时净发布值与 main 完全一致。

物流（MZ2603_V1.0）`s` 缺省 `[1, 1, 1]`，全部发布路径与合并前的 hwb 逐位一致。

## 变更说明

- `3ab5a17` D1：新增 `waist_joint_output_sign`，修复酒店 Waist3 净发布值反号
- `a06a90c` A4：删除 `sample_ik_service` 节点（源文件 + CMake target/install）
- `4f2d3c3` A3/D3：机型改为运行时显式选择，去掉编译期默认值

验证状态：`colcon build` 通过；`colcon test` 10 个测试用例功能项全绿，
`lint_cmake`（CMakeLists.txt:224-226）与 `uncrustify`（全仓 4 空格缩进）为历史红项，
`git blame` 确认与本次改动无关。实机验证由用户执行。

# 修复 reset 后 theta seed 边界跳变

## Phase 0 — 范围确认
- [x] 用户确认暂不处理 reset 期间 `/target_pose` pending，只修 theta wrap / clamp 问题

## Phase 1 — 实现
- [x] 新增 theta 等价角投影 helper
- [x] 在 `solveWithThetaSampling` 末尾替换 raw clamp
- [x] 在 reset 后 `syncThetaSeedFromJointState` 同步 seed 时使用同一投影逻辑

## Phase 2 — 回归测试
- [x] 覆盖 `2π` 附近 theta 投影到左臂推荐区间
- [x] 覆盖 reset home 目标连续两轮 IK 不跳分支

## Phase 3 — 文档与验证
- [x] 更新 `AGENTS.md` 与 `readme.md`
- [x] 编译并运行相关功能测试（完整 colcon test 仅余历史 lint_cmake / uncrustify 红项）

# 修复腰部 reset 第一帧跳变

## Phase 0 — 定位
- [x] 确认双臂 reset 插值正常，腰部跳变来自 reset 起点捕获
- [x] 定位 `waistJointCmd` 在正常遥操作腰部运动后不会同步，导致 reset 起点缓存滞后

## Phase 1 — 实现
- [x] reset accepted 时优先从最新 `/body_state` 捕获腰部和双臂当前反馈作为插值起点
- [x] `/body_state` 不可用时保留原内部命令缓存回退路径
- [x] 增加 reset 起点来源日志，便于仿真/实机确认

## Phase 2 — 验证
- [x] 编译验证
- [x] 相关功能测试通过：`ros_wrapper_gripper` 与 `kinematic_forward_consistency`
- [ ] 仿真中确认腰部 reset 从当前反馈平滑插值，不再第一帧跳回 home

## Phase 3 — 文档
- [x] 更新 `readme.md` 与 `AGENTS.md` 的 reset 起点约束

## reset 腰部发布空间修正
- [x] 确认 reset 腰部目标与 publish_joint_cmd 的符号空间
- [x] 修改 reset 插值目标：将 reset_home_waist_qpos 从最终 ik_joint_cmd 空间反补偿为发布前内部空间
- [x] 更新 readme.md / AGENTS.md 中 reset_home_waist_qpos 语义说明
- [x] 编译并运行相关回归测试

# 修复遥操使能后末端漂移（MZ2603 肩部非共点轴）

## Phase 0 — 数据与根因
- [x] 对齐 `/target_pose` 与 `/tf`、确认 remote_ctrl 使能首帧正确
- [x] 对比 `/body_state` 的解析 FK 与 MZ2603 URDF TF
- [x] 确认解析球肩遗漏 J1→J2 的 15 mm 随动平移

## Phase 1 — 回归测试
- [x] 增加 MZ2603 URDF oracle，覆盖 J1 零位、正负角和近远姿态
- [x] 覆盖零轴间偏置配置，锁定 MZ2501 既有行为
- [x] 覆盖 FK→IK 往返、可达裁剪和碰撞位置的一致性

## Phase 2 — 实现
- [x] 增加可选 `shoulder_inter_axis_translation` 配置
- [x] 在 FK、IK、theta 估计、近似解与碰撞位置中使用同一非共点肩部模型
- [x] 让腰部可达性预判与真实 solve 使用相同几何判据
- [x] 更新 MZ2603 配置并保留已有启动姿态改动

## Phase 3 — 验证与文档
- [x] 运行相关测试和完整 colcon 构建/测试
- [x] 重新离线核对 debug_ik_0916 bag 的近、中、远姿态误差
- [x] 更新 readme.md 与 AGENTS.md

# 2026-09-16：IK reset 最小到位判定修复

- [x] 先用集成测试复现未到位却成功
- [x] 2.7 秒插值，持续发布 home，4 秒总超时
- [x] 新鲜反馈连续到位判定，真实误差及目标清理
- [x] 四机型配置、功能测试、构建及项目文档

验证记录：
- 旧 binary 实测复现：反馈仍差 0.2 rad，插值结束却返回成功。
- Jazzy colcon build 通过；最终 8 项功能 CTest 全通过（61.18 s）。
- 新增真实节点/action 集成测试覆盖 lift/rotation、默认 2.7/4 秒时序、持续 home、
  停更/无效反馈、连续到位计数、实际超时误差、取消和位姿/夹爪事件隔离。
- 四机型 home 与用户既有启动配置保持原样；LF 和 git diff --check 通过，
  compile_commands.json 链接与现有 VSCode 配置已核对。
- 未部署真机。需验证缩短插值后的跟随速度、单次回位成功率及反馈阈值；下游失去
  控制权仍可能未到位，但 action 会在 4 秒总期限内返回失败而不是误报成功。

# 2026-09-16：修复 MZ2603 腰部/末端与完整 URDF 的偏差

- [x] 用独立逐关节 URDF 夹具复现零腰位与弯腰时的末端偏差（先红后绿）
- [x] 增加可选腰部基座 X 偏置和 pitch→roll 轴间距，锁定缺省/酒店兼容性
- [x] 校准 MZ2603 腕部到 link8 变换和小臂长度，不修改 URDF 或限位
- [x] 验证完整 URDF FK→IK→URDF FK 及重复使能，不只检查解析模型内部自洽
- [x] 用 debug_enable_after_fix_0916 离线验证，运行功能测试与构建
- [x] 更新 readme.md / AGENTS.md，保留用户启动配置并说明剩余风险

验证记录：
- 完整 Jazzy colcon build 成功；7 项功能 CTest 全通过。
- 新测试先在旧模型失败：弯腰单次约 3.17 mm，10 次累计约 31.73 mm；
  修正后该用例单次最大 0.014173 mm，10 次累计 0.140629 mm。
- 新 bag 的 1873 组有效唯一时间戳状态：FK 最大偏差 0.014861 mm；
  静止区间 1446 组完整 URDF→IK→URDF：单次最大偏移 0.014678 mm，全部精确且未裁剪。
- 19 关节夹具与当前 MQ03.urdf 原始 origin/axis 逐项一致，记录了原文件 SHA256。
- 全量 colcon test 的 lint_cmake/uncrustify 未通过；cppcheck 因本机 2.13.0
  版本策略跳过，不能当作静态分析通过。没有为此次修复进行全仓格式改写。
- 未改 remote_ctrl、URDF、reset home、限位或 length_upper；保留用户的
  initial_from_body_state=false / initial_at_qpos=true。IDE 编译数据库链接已核对。
- 仍有 URDF 截断角度/解析模型近似产生的微米级偏差；未启动机器人，用户端更新
  二进制和配套 MZ2603 配置后的实时遥操复测尚未完成，不能据离线结果宣称零漂移。

# 2026-09-21：修复 MZ2501 主动控腰后双手使能时的 yaw 正负跳变

- [x] 用独立编译目录复现：Waist1 hold 误解除 Waist2/3 掩码
- [x] 将发布边界的强制有效标志改为逐关节，保持主动模式无效姿态为 NaN
- [x] 扩充掩码组合测试并运行相关回归（隔离构建，7/7 项通过）
- [x] 更新 readme.md / AGENTS.md，核对未触碰运行中的节点

验证边界：未替换当前 install 二进制、未重启节点，也未做实机遥操闭环测试。

# 2026-09-21：MZ2501 V1.2 重使能 link8 跳变

- [x] 固化 V1.2 原始 URDF 逐关节链，先复现解析 FK 与 TF 锚点的 11–17 mm 偏差
- [x] 增加可选逐关节零位偏置，并校正 V1.2 腰高、前臂长度和 link8 末端变换
- [x] 验证多姿态 FK、重复使能、常规 IK、被动腰部 IK 和 reset 回归
- [x] 更新 readme.md / AGENTS.md，记录参数物理含义与实机验证边界

验证记录：
- 旧模型在录包姿态上左右手 FK 偏差为 12–16.5 mm；非零腰位重复锚定会继续累积。
- 修正后两组姿态最大 FK 偏差 0.008492 mm；非零腰位连续 5 次 URDF→IK→URDF 的
  单步最大 0.005703 mm、累计 0.028432 mm，均为精确未裁剪解。
- 隔离 Jazzy 构建成功；几何、常规 IK、被动腰部 IK、发布掩码与 reset 回归通过。
- 未替换当前 install、未重启节点、未做 Pico/真机闭环；V1.0/V1.1 未套用 V1.2 标定参数。

# 2026-09-21：被动腰部模式重使能手臂跳变

- [x] 用 MZ2501 非零 Waist3 固化「腰部命令不变、手臂参考腰位反号」的发布边界红测
- [x] 拆分被动模式的运动学腰位与发布输入，保持主动/hold 路径逐位不变
- [x] 验证 MZ2501 被动模式、主动模式、reset 及 MZ2603 缺省输出符号回归
- [x] 更新 readme.md / AGENTS.md，记录三种腰部变量空间和验证边界

验证记录：
- 新发布边界测试在旧直通逻辑下失败；修正后 MZ2501 非零 Waist3 的最终命令与双臂
  求解假设一致，腰部命令无需改变即可消除手臂参考系反号。
- 主动模式仍绕过被动转换；既有主动掩码测试通过。hold 的发布输入数值保持原样。
- MZ2603 V1.0 从实际配置加载到缺省 `[1,1,1]`，被动转换逐位恒等；正解和腰部采样
  回归通过。reset 插值的最终命令未改，只修正其结束后保存的被动采样中心空间。
- 隔离 Jazzy 构建成功，8 项相关功能 CTest 全通过（62.69 s）。未替换当前 install、
  未重启节点，也未进行仿真或真机实时遥操复测。

# 2026-09-21：MZ2501 被动腰部恢复零位吸引

- [x] 先复现当前腰位精确可达时被最小运动策略锁住的问题
- [x] 将 MZ2501 精确可达候选改为零位优先、同零位代价时最小运动
- [x] 保持升降柱不向固定高度吸引，并保留逐关节开关语义
- [x] 验证 MZ2603、operator_active、hold 和发布符号路径不受影响
- [x] 更新三份 MZ2501 配置及 readme.md / AGENTS.md

验证记录：新增用例在旧逻辑下复现“中心精确可达后保持偏置腰位”，修改后会继续选择
更靠近 pitch/yaw 零位的精确解；只开放 Waist1 时仍保持当前高度。隔离构建成功，腰部采样、
发布边界、MZ2501 URDF、运动学正解、reset 等 8 项相关测试通过。MZ2603 的独立腰部正解
回归通过；完整 URDF 测试仍复现本分支已有的约 150 mm link8 夹具/末端配置基线差异，
本次未修改 MZ2603 配置和该几何链。未替换 install、未启动节点、未做实时遥操复测。

# 2026-09-23：慢速目标下的腰部选解反复

- [x] 从仿真 bag 关键帧补失败回归，覆盖恢复反向、回零轴间补偿和近零网格
- [x] 恢复可达阶段取消零位等价带优先，探测与选择同时优先方向连续
- [x] 回零逐轴绝对值不增加、不跨零，窗口内加入零位候选，保留必要反向能力
- [x] 更新诊断、策略契约和 V1.2 参数说明，保留用户当前仿真配置
- [x] 运行长序列、现有功能回归与 bag 输入对比，核对精度、进展和姿态偏置
- [x] 核对 7 文件范围及 IDE 配置，记录遗留基线问题和闭环验证边界

范围：`src/common/robot_model/kinematic.cpp`、`src/common/robot_model/kinematic.h`、`src/waist_ik_sampling_test.cpp`、
V1.2 YAML、`readme.md`、`AGENTS.md`、本文件。分析/开发时使用用户的 passive、Waist1 disabled、
initial_at_qpos 配置；不修改 main.cpp、旧机型配置、速度/加速度限制或输出滤波。
开发阶段未提交、推送或重启运行节点。

提交边界（用户后续确认）：Waist1 已恢复启用，默认配置测试与文档同步保持三轴使能；
bag 回归仍显式禁用 Waist1。`initial_from_body_state`、`initial_at_qpos`、
`waist_control_mode` 三项测试改动只留工作区，其余功能、测试和文档改动提交推送。

验证：先在旧实现捕获 bag 6.206/8.081 恢复反向、11.932 回零补偿及 ±0.015 零点红测
（`/tmp/waist0923_phase_red.log`），修改后通过。生产预算下前两帧内部 pitch/yaw 分别
选 `.38/.16`、`.54/.28`（均零反向），第三帧保持 `.62/.38`。另通过 830 帧正/负 yaw、
0.5/1/1.5 mm 每帧外伸—停止—回收—停止—反向序列：逐帧双臂精确且无径向裁剪、
FK 位置误差 <50 µm、预算不超限、主动回零逐轴单调，覆盖必要反向与 disabled gate。
完整构建通过，功能回归 8/9 通过；唯一 MZ2603 独立 URDF 约 150 mm 偏差的输出与
e8dee62 独立基线逐字节相同，未在本轮修改。日志为 `/tmp/waist0923_functional.log`、
`/tmp/waist0923_final_functional.log`。compile_commands 链接已刷新，既有 IDE 配置保留。

新 bag 的 721 帧顺序理想命令反馈对比：旧输出三轴逐位复现原 bag；慢伸 6–10 s
Waist2/3 非零步换向从 12/12 降至 0/1、累计绝对位移从 .80/1.32 降至 .50/.10 rad。
剩余一次是 6.572 s 的主动回零，没有后续来回折返。全包精确帧仍为 704/721，17 个
非精确帧索引不变，右臂最大误差 .139978→.136435 m；没有以裁剪换平滑。代价是同帧
zeroCost 差值中位 +.00684、最大 +.05003。完整报告、逐帧数据和图位于
`/home/hu/Data/0923/sim_test_ik_waist_v12/analysis/policy_sequence_report.md`。
这不包含真实反馈、执行器或 ROS 调度，不是仿真/实机闭环验收；下一轮需录制 body_state
及诊断，验证跟踪、held-arm 冻结与端到端时延。主动回零可能保持非零姿态，不承诺任意目标
路径都无反向或最终归零；非中心预算仍为 6，不能宣称全窗口最优。

# 2026-09-22：被动腰部 IK 稳定选解（smooth_waist_ik_0922）

- [x] 拉取并核对最新 br_develop_hotel（e8dee62），创建指定开发分支
- [x] 先补稳定候选、回零迟滞、方向历史和必要换向的失败回归
- [x] 实现近优候选集合、方向偏好与预算内候选比较；不添加速度/加速度限制
- [x] 在最终发布后提交历史；保持 held-arm 联合精确与冻结回滚语义
- [x] V1.2 配置新策略；同步 readme.md / AGENTS.md
- [x] 构建并运行相关回归，检查 IDE 编译数据库
- [x] 用本地 bag 做离线输入验证，记录指标和闭环验证边界

验证记录：两个节点及测试全量构建通过；9 项功能 CTest 中 8 项通过（含新增稳定选解、
MZ2501 V1.2 独立 URDF、reset、发布掩码）。MZ2603 独立 URDF 测试报约 150 mm 偏差；
另在 `/tmp/smooth_waist_0922_baseline.KxRLhm` 从原始 e8dee62 独立编译旧 core/旧测试，
失败输出与当前版本 `cmp` 完全一致，确认不是本次新增。其原有末端变换/夹具差异不在本次
范围内，未更改。构建保留已有 `matrixHasNaN` 未使用警告；编译数据库链接与 IDE 配置已核对。

原始 bag 的 1953 帧目标按固定原反馈开环输入求解器，两策略均精确接纳 1953 帧、冻结 0；
相邻运动步反向 pitch 34→13、yaw 63→31。方法、统计窗口、CSV、对比图和哈希记录位于
`/home/hu/Data/waist_ik_debug_0922/analysis/solver_replay_report.md`。这不是实机闭环：
仍需上机验证固定目标噪声、工作空间边界往返、单手松开/恢复、reset/目标中断及板端耗时。
未提交、推送或部署。

# 2026-09-21：被动腰部单手遥操时保持另一只手末端

- [x] 先复现单侧 target 有效时另一侧不约束腰部、只发布 NaN 的现状
- [x] 用最新且新鲜的 body_state FK 锚定未使能侧末端目标
- [x] held arm 参与双臂腰部采样并发布补偿关节命令
- [x] held arm 无法精确保持时冻结腰部并退回主动侧单臂求解
- [x] 验证主动腰、hold、MZ2603、reset 与左右手切换不受影响
- [x] 更新 readme.md / AGENTS.md，并给出仿真动作测试清单

验证记录：`colcon build --packages-select analytic_ik_service --symlink-install` 通过，安装
overlay 已指向本工作区的新节点和配置；新增用例分别覆盖 held arm 发布掩码，以及 MZ2501 腰部
pitch/yaw 改变后关节补偿的 FK 末端保持，并对 MZ2603 rotation 跑同一保持用例。7 项快速
功能回归全绿；加载工作区 overlay 后 reset 集成测试也通过（60.48 s）。完整 CTest 剩余
MZ2603 URDF 的约 150 mm 既有夹具偏差及 4 项历史 lint 红项；未启动仿真或实机。

# 2026-09-23：V1.2 被动升降向 reset 高度吸引

- [x] 添加双侧高度趋近与稳定/可达性回归，先验证旧算法失败
- [x] 从运行节点的 reset 配置传递运动学高度，V1.2 启用高度权重 1600
- [x] 扩展回归评分、单调约束和窗口内目标采样，保留其他机型行为
- [x] 更新 readme.md / AGENTS.md，构建并运行针对性测试，核对 IDE 配置
- [x] 汇总离线结果与上机测试事项；不 commit、不 push

验证：旧算法仅启用高度权重后，新增测试从 0.157 m 开始最终降至 0.150 m，未趋近
reset；日志 `/tmp/waist_height_baseline_test.log`。修改后 0.16 / 0.19 m 两种 home，
上下两侧 3 mm 和 0.7 mm 初始误差均趋近配置目标并保持双臂 FK 控制点；另覆盖三帧
确认、禁用高度轴、0.1 mm 误差保持、缺失/非有限目标拒绝及远离 home 恢复可达。
V1.0/V1.1 零权重与既有稳定序列回归保持通过。

`colcon build --packages-select analytic_ik_service --symlink-install --cmake-args -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DCMAKE_BUILD_TYPE=Release` 构建两个节点通过；
保留已有 `matrixHasNaN` 未使用警告。编译数据库链接和已有 VS Code 配置已核对。
9 项功能 CTest 中 8 项通过，含 reset（60.45 s）、发布掩码、V1.2 独立 URDF 与腰部采样。
MZ2603 独立 URDF 的既有约 150 mm 偏差仍失败，重新运行已有独立旧基线
`/tmp/smooth_waist_0922_baseline.KxRLhm/mz2603_baseline_test`，与当前测试输出逐字节相同。
构建和功能测试日志分别在 `/tmp/waist_height_colcon_build.log`、`/tmp/waist_height_ctest.log`。

尚未实机验证。建议上机分别从 reset 高度上下两侧测试固定双手目标、升降到可达边界后
回撤，以及单手松开时另一手的空间保持；观察升降反向、双手漂移和板端耗时。
保留原有 YAML 本地测试值；未 commit、push 或部署板端。

# 2026-09-23：V1.2 三轴独立吸引目标

- [x] general_config / auto_general_config 在逐轴开关后新增三个目标及 reset 风险说明
- [x] 严格加载三目标；全部缺失兼容旧行为，部分缺失或非法值拒绝
- [x] 主循环传递所选目标，评分、单调回归与目标补点统一按三轴目标计算
- [x] 覆盖独立高度、非零角目标、reset 解耦、禁用/零权重与非法配置测试
- [x] 更新项目文档、构建两个节点并运行针对性回归；不 commit、不 push

验证：新行为测试先在原算法下失败（仅接口增加可传三目标，评分尚未使用），日志
`/tmp/waist_targets_baseline_test.log`。实现后 `[0.19,0.08,-0.08]` 独立目标从两侧
趋近并保持双臂 body 控制点，reset 高度切换 0.16/0.21 均不改变结果。
覆盖手动/auto 独立加载、三项全缺失兼容、部分缺失、null/非数值/非有限值、逐轴超限、
禁用轴和零权重、三帧确认、非网格目标补点。审查发现的缺槽位启动校验也先复现失败，
日志 `/tmp/waist_targets_validation_baseline.log`；现已由启动与求解共用 validator 拒绝。

两个节点 colcon 构建通过（31.2 s），只有既有 `matrixHasNaN` 未使用警告。
功能 CTest 8/9 通过，含 reset（60.49 s）、V1.2 独立 URDF、发布符号/掩码、腰部采样。
唯一 MZ2603 独立 URDF 的既有约 150 mm 偏差，与此前独立旧基线输出逐字节相同。
日志：`/tmp/waist_targets_colcon_build.log`、`/tmp/waist_targets_test.log`、
`/tmp/waist_targets_ctest.log`。LF、diff 空白检查、编译数据库链接及 IDE 配置均通过。
上机建议先用小幅非零 pitch/yaw 目标验证方向，再验证 reset 后恢复被动模式、单手保持及
工作空间边界。未做实机闭环或板端部署；保留用户本地配置，未 commit、push。

# 2026-09-23：V1.0/V1.1 同步独立吸引目标及稳定选解

- [x] 两款配置同步三轴吸引目标、权重和 stable_zero_then_motion 四项参数
- [x] 参数化三机型回归，显式保留旧配置行为的测试夹具
- [x] 更新 readme.md / AGENTS.md，验证未改变几何、标定、初始化与控制模式
- [x] 构建及针对性功能回归，报告上机验证边界

验证：解析修改前后的 YAML，比对确认 V1.0/V1.1 仅新增 general/auto 三目标及同步
waist_ik，所有其他值不变；三款目标与整段 waist_ik 完全一致。参数化测试在各自实际
几何下验证 `[0.19,0.08,-0.08]` 非零吸引点、两侧趋近、reset 解耦及双臂 FK 保持，
并覆盖三款的配置校验、disabled/零权重及生产默认。旧策略/无高度吸引测试保留显式夹具。

colcon 包构建通过（10.7 s）；针对性 CTest 4/4 通过：腰部采样、运动学正逆一致性、
发布符号与掩码、V1.2 独立 URDF。日志 `/tmp/waist_all_versions_build.log` 和
`/tmp/waist_all_versions_ctest.log`；LF、diff 空白与 IDE 配置/编译数据库链接已核对。
未重复全套测试，未做实机闭环或部署。上机仍需验证固定手目标回归、可达边界往返和
松开单手后的空间保持；默认仍为 operator_active，切换 operator_passive 才运行该策略。
本次同步尚未 commit 或 push。

# 2026-09-28：吸引目标与 reset 统一关节命令空间

- [x] 用非零 pitch 目标复现旧入口反向，保留用户 V1.2 本地配置
- [x] 启动时转换一次吸引目标，转换后校验并传入采样器
- [x] 覆盖三款机型、正负角度、发布结果和非对称限位
- [x] 同步参数注释及项目说明，构建并运行针对性回归

修复前的新语义回归退出码为 1，旧路径仍收敛到运动学 pitch=+0.08，而配置期望
最终关节 +0.08 所对应的运动学目标为 -0.08；日志 `/tmp/waist_attraction_baseline.log`。
修复后 colcon 构建成功，4/4 针对性 CTest 通过：吸引命令空间、ROS 发布、运动学
正逆一致性和 V1.2 独立 URDF。新用例覆盖三款机型的 pitch ±0.31 从两侧回归、
双臂 FK 保持、general/auto 两个入口及非对称限位；ROS 发布覆盖 pitch/yaw 正负组合。
日志 `/tmp/waist_attraction_fix_build.log`、`/tmp/waist_attraction_fix_ctest.log`。
未运行全套测试；原有生产默认值断言依赖未修改的 YAML，专用入口保留用户本地测试值。
三款 YAML 只更新注释，V1.2 已有六项本地数值改动完整保留。编译数据库符号链接与
已有 VS Code 配置已验证。未提交、推送或部署；实机固定手目标下的吸引方向由用户验证。

# 2026-09-29：双手释放后重新锚定 held arm

- [x] 结合 debug_a bag、日志和隔离节点复现，确认跨双手释放阶段复用了旧锚点
- [x] 在现有 Waist1 集成测试中覆盖左右对称、反复升降和连续单手保持，并证明旧节点失败
- [x] 最小修改 main.cpp 清理分支，同步 readme.md 与 AGENTS.md
- [x] 构建并运行控制来源、发布掩码、被动采样和运动学相关回归
- [x] 核对用户 V1.2 YAML 未被改动、IDE 配置、LF 与 diff

范围限定为上述代码、测试及三份项目文档，共 5 个文件；不部署、不修改用户 YAML。
旧节点运行新增用例：左右对称的 6 个子用例失败，最大偏差 0.0915494 rad（约 5.25°）；
基线日志 `/tmp/held_anchor_baseline.log`。独立反馈不跟随命令，有限输出检查排除 NaN 回退误通过。
修复后节点构建成功；6/6 相关 CTest 通过（50.46 s），包括 Waist1 ROS 集成、发布掩码、
正逆运动学、MZ2501 V1.2/MZ2603 独立 URDF 和被动腰部采样。新增左右各 4 次重新进入
的 held-arm 输出均与新锚定对照一致（打印精度 1e-9 rad），连续单手补偿检查也通过。
日志 `/tmp/held_anchor_build.log`、`/tmp/held_anchor_ctest.log`；构建仍有原有
`matrixHasNaN` 未使用函数警告。编译数据库链接、既有 IDE JSON、LF 和 diff 已核对。
只读审查未发现问题。用户 V1.2 YAML 的三个本地测试值保持原样；未提交、推送或部署。
离线合成反馈验证不代表实机闭环；上机需重复释放/升降/重新遥操，并同时记录
`/target_pose`、`/body_state`、`/ik_joint_cmd` 和日志核对首帧命令及实测响应。

# 2026-09-29：MZ2501 Waist1 独立控制模式

- [x] 核实三种全局模式及缺失高度的 NaN 发布语义，确认三款 MZ2501 范围
- [x] 替换 waist1_enabled，严格校验 waist1_mode，不兼容旧参数
- [x] 分离主动高度命令与实测 IK 参考，复用角轴采样并保留异常冻结
- [x] 更新三款 YAML、项目文档与配置/发布/节点集成测试
- [x] 构建、运行针对性回归并核对 IDE 配置与 LF

三款 YAML 仅替换 Waist1 字段（general=active、auto=disabled）及注释，其他数值不变。
旧节点运行新集成用例失败，缺失高度被强制有效、hold 未固定 reset；
日志 `/tmp/waist1_mode_baseline.log`。新实现构建通过，相关 8 项 CTest 全部通过：
真实节点 Waist1 模式/NaN/held-arm 冻结、reset、ROS 发布掩码、运动学正逆一致性、
V1.2 独立 URDF、腰部采样、吸引命令空间和腰部限位。日志
`/tmp/waist1_mode_build.log`、`/tmp/waist1_mode_ctest.log`。
追加的有效双臂集成用例也通过：上游高度变化只改变高度命令，反馈高度变化才改变
手臂参考并触发 pitch 采样；日志 `/tmp/waist1_mode_success_path_ctest.log`。
该夹具用于控制来源回归，不作为独立几何真值。

额外 MZ2603 独立 URDF 测试仍有约 150 mm 偏差。在未修改的 HEAD 临时源码中重新
构建同一测试，复现相同失败（`/tmp/waist1_head_baseline_test.log`）；本次不修改
其几何或夹具。IDE 编译数据库链接、已有 VS Code JSON、diff 空白和 LF 已核对。
未部署、未做实机闭环，未提交或推送。上机需验证混合升降时双臂跟踪及单手失败冻结。

# 2026-09-29：腰部非对称限位统一关节空间

- [x] 先用非对称 pitch/yaw 区间复现旧实现的限位反向
- [x] 加载时转换限位；主动/hold 在正确坐标中裁剪；启动拒绝超限 home
- [x] 验证三款 MZ2501、MZ2603 槽位、吸引目标及真实 ROS 发布
- [x] 同步配置注释和项目说明，构建并完成针对性回归

旧实现对新限位回归退出码为 1，日志 `/tmp/waist_limits_baseline.log`。
修复后 colcon 构建成功；7/7 针对性 CTest 通过（约 65 秒）：reset 集成、ROS 发布、
正逆运动学一致性、V1.2 独立 URDF、完整腰部采样、吸引命令空间、非对称限位。
reset 集成包含四款机型超限 home 的实际启动拒绝；ROS 发布覆盖三款 MZ2501 的主动、
被动、hold、逐轴禁用和默认对称区间兼容性。区间/方向非法配置及 home 错误信息另有单测。
日志 `/tmp/waist_limits_fix_build.log`、`/tmp/waist_limits_fix_ctest.log`。

按后续要求将三款 MZ2501 的默认 pitch 限位设为 `[-1.57, 0.0]` rad。
双向吸引符号及旧策略测试显式保留双向 pitch 夹具；配置加载和 reset 集成采用合法负 pitch。
收窄生产默认值后再次构建，reset/ROS 发布/FK/独立 URDF 四项通过，调整夹具后其余三项
回归全部通过；日志 `/tmp/waist_limits_release_ctest.log` 和
`/tmp/waist_limits_release_sampling.log`。IDE 编译数据库链接和既有 JSON 已核对，
diff 空白与 LF 检查通过。未做板端部署或实机闭环。
上机需核对 pitch 正负单边区间及 yaw 非对称区间在主动/被动模式下的最终位置；已有
非对称配置按新的最终关节空间语义核对。reset 终点合法性在启动检查，插值本身不新增
裁剪，允许从已超限反馈连续回到 home。

# 2026-09-30：hotel 基线 VLA EEF 迁移

- [x] 从 SMR217 提取独立模型路由，按 hotel 当前架构解冲突，不引入 platform merge。
- [x] 保留 hotel auto 被动采样、reset、腰部输出符号、机型几何与限位。
- [x] 模型输出以 NaN 表达无腰目标；IK/controller 均不新增腰部限制，沿用原运控策略。
- [x] 在独立 Orin V1.8 构建环境编译三个生产节点并跑定向回归。
- [x] 在 network-none ROS 图验证来源隔离、joint/EEF、退出重入；不要求最终 body_cmd 三腰 NaN。
- [x] 整理验证证据并结束 cherry-pick；不部署、不触发机器人。

远端 workspace：`mini@192.168.54.9:/tmp/eef-hotel-0930.AsV2Tu`。
三空间模型契约保留完整 state/action/RTC；EEF 输出独立 target pose/gripper，
auto 实例按 `auto_general_config.enable_model_input` 加入专用 model 订阅，
auto 的原 JointState 夹爪契约不变，model 为 Float64MultiArray 两维。
controller 沿用 hotel 的 WorkChainStateMachine 与 PD/force 后端，不修改力控策略。
验证范围是编译、单测和合成消息 ROS 图，不等同本次模型精度或真机闭环。

模型节点 ARM64 构建通过；8 项 CTest 全通过，模型打包测试 9 通过/1 个可选原始
metadata 用例跳过，module IO smoke 5 通过。IK 生产双实例构建通过；来源/夹爪、
配置开关、reset、Waist1、两款独立 URDF、腰部采样 7 项通过。
FK 一致性测试失败；在未修改的 hotel HEAD `0d66c3e` 临时源码中同环境重新构建
同一目标，复现失败（`test-ik-baseline.log`），本次不改原运动学策略。
上述证据位于同一远端 workspace；构建/回归分别记录在
`test-model.log`、`test-ik-original-policy.log`、`test-ik-baseline.log`。

controller 的 ARM64 `mpc` 构建及安装通过；8 项定向 CTest 全通过，包含来源门控、
模型 VISERVO、原发布后处理、Inbox/Coordinator、参数加载、状态机及力控接入。
隔离真实节点的 6 个合成消息场景全通过：auto 保留、MODEL EEF 接入、EEF 来源互斥、
退出重入 joint 恢复、joint 拒绝 model IK、退出后 auto 恢复。
日志为 `build-controller-scoped.log`、`test-controller-scoped.log`、
`test-controller-routing.log`；产物在 `install/mpc_controller/lib/mpc_controller/mpc`。
依赖库从匹配的 docker-img SDK commit `3a77552` 获取到任务目录，未改宿主 SDK。
没有运行无关的 controller 全量回归、GPU 模型精度对拍或实机闭环；本次未 upload。
# 2026-09-22：MZ2603 reset 超时后臂形角跳变

- [x] 在独立 hotel 工作树中添加 MZ2603 复位超时回归，先证明旧实现首帧关节跳变
- [x] reset 超时/取消后以新鲜反馈同步 theta seed；反推失败保留原 seed
- [x] 覆盖 timeout、cancel、success 和 MZ2501 路径，不改目标坐标变换或 YAML
- [x] 更新本工作树的 readme.md、AGENTS.md，构建并验证，记录实机验证边界

验证：旧实现的 MZ2603 回归首帧 Rarm3 误差为 0.972 rad；修复后 reset 集成测试
（物流和酒店）通过，功能 CTest 8 项中 7 项通过。`waist_ik_sampling` 的 3 条失败
断言要求 MZ2501 V1.0/V1.1 关闭 Waist1，但 hotel 基线 YAML 已将其设为 true；
测试和这些配置均未被本次修改。未做仿真、板端部署或实机复测。
另跑 MZ2603 URDF 一致性测试，仍为 hotel 基线已记录的约 150 mm
link8 控制点夹具偏差；本次未改该测试、解析几何或 MZ2603 YAML。

# 2026-09-24：MZ2603 超范围返回后被动腰部停滞

- [x] 用 not_reset_bug 的原始双手目标添加失败回归，覆盖恢复步骤与固定另一手返回
- [x] 复用 FK 计算恢复候选的原目标残差，修复几何预筛与回退评分之间的选择缺口
- [x] 验证正式提交的改善、酒店稳定策略、held arm 约束、逐轴 gate 与候选预算
- [x] 同步 readme.md / AGENTS.md，完成构建、功能测试及 IDE 配置核对

范围：不改用户本地 MZ2603 YAML、末端 link9 参数、关节限位或 reset 行为。
bag 无 body_state，离线回归不替代板端实时性和实机闭环验证。

旧 core 的两个 bag 回归均失败（`/tmp/not-reset-before-fix.log`）；修复后残差分别
27.1556→10.1027 mm、19.5653→14.4637 mm。固定双手目标回零以及左右单手分别沿 X
伸远 0.25 m 再返回、另一手始终固定的序列均通过。左侧序列暴露腕点位置近零但姿态
误差 0.2016 rad 的第二处平台：用位置为主、位置等价时姿态为次的实际 FK 评分解除，
不修改原 orientation_weight=0。正式候选退化边界验证回退关节和 seed 逐位一致。

完整 colcon 构建通过（仅 main.cpp 原有 matrixHasNaN 未使用警告），编译数据库链接和
既有 IDE JSON 已核对。9 项功能 CTest 全过；waist_ik_sampling 使用临时 HEAD 配置快照
单独编译运行通过，避免本地 operator_passive 与生产默认 operator_active 断言冲突。
日志：`/tmp/not-reset-final-build.log`、`/tmp/not-reset-functional-ctest.log`、
`/tmp/not-reset-production-test.log`。用户 YAML SHA256 保持
`6d19391457ea0225a2265b5c793d114d4447897e15a59ead7f9b670d18ba350b`。
LF 与 diff 空白检查通过。未部署、未做板端/实机闭环验证，未提交推送。

# 2026-10-27：清理三项基线测试失败

- [x] 复现并定位历史限位夹具、URDF 对比姿态和 executor 单次收集假设
- [x] 仅修改三个测试文件及项目文档，保留原安全断言和生产限位
- [x] 构建测试并验证原失败项与相关回归
- [x] commit / push 并核对远端提交

诊断证据：`/home/hu/Data/1027_smooth_ik/baseline_failure_diagnosis/`。
用户明确要求不修改业务代码或生产配置。
验证：三个测试目标构建成功，同组定向 CTest 10/10 通过（10.91 s）。
日志：`/home/hu/Data/1027_smooth_ik/baseline_failure_diagnosis/fix_ctest.log`。
原 FK/连续性/恢复断言及容差保留；新增生产三槽上下界裁剪和同姿态 URDF 对照。

# 2026-10-27：被动腰部唯一联合平滑策略

- [x] 保存 e255baa 测试、配置及 bag 回放基线
- [x] 删除历史策略及选择开关，保留联合平滑和公共安全恢复
- [x] 同步四款配置；MZ2603 默认继续 hold
- [x] 迁移测试并补充 rotation、旧键拒绝和模式一致性验证
- [x] 比较新策略清理前后的轨迹、状态、预算和耗时
- [x] 更新 readme.md / AGENTS.md / 回放工具并完成构建检查
- [x] 用最终代码输出重新生成交互 HTML，并刷新现有浏览器页面

验证证据：`/home/hu/Data/1027_smooth_ik/strategy_cleanup_validation/`。
两个节点和相关测试目标构建成功。定向 CTest 7/10 通过；waist sampling 的六条
断言、MZ2603 URDF 和 ROS wrapper 测试失败均在 e255baa 独立源码重建后复现，
不宣称全回归通过。前两项失败诊断与基线一致；wrapper 两版均失败且无 CTest 文本诊断。
`/target_pose` 回放 1627 帧（主区间 1446 帧）所有非耗时列与清理前联合平滑策略
逐字一致；MZ2501/MZ2603 的 hold/active 独立探针共 144 帧输出一致。
构建后已核对 compile_commands 符号链接及 VSCode 配置；未部署到机器人。

已获用户确认；不更改主动/hold 行为，不部署或提交推送。验证日志和固定提交源码
位于 `/home/hu/Data/1027_smooth_ik/strategy_cleanup_validation/`。

# 2026-10-29：单手 FK 锚定后统一普通双臂求解

- [x] 添加旧实现失败的单手/双手等价与不可达恢复回归，覆盖 rotation/lift
- [x] 保留新鲜反馈 FK 锚定，统一求解、历史及发布分支
- [x] 迁移严格 held 契约测试及离线回放入口
- [x] 更新项目文档，构建普通/auto 节点并运行相关回归
- [x] 核对本地配置未改变、LF、差异及 IDE 配置

用户已确认完整方案和跨机型范围；分支 bugfix_onearm_passive_1029，基线 e952aa9a。
MZ2603 YAML 的既有三项本地仿真改动保留。录包缺少 body_state，不能宣称完整闭环复现。

验证证据：`/home/hu/Data/1029_debug/onearm_passive_validation/`。
四机型左右 H 连续恢复、被动平滑 CTest 通过；真实节点左右单/双手等价及
锚点生命周期四项 ROS 测试通过（136.308 s）。旧节点对应等价测试失败。
Waist1 控制来源、已有 H 时主动高度推进及陈旧反馈冻结三项 ROS 测试通过（72.294 s）。
2230 帧受控理想反馈回放：右臂 NaN 727→0，左手最大误差 254.2→105.2 mm；
仍有 2.92/3.30 s 保持，不能宣称消除所有停顿。回放节拍约原录包 1.26 倍。
全量构建的 retarget_test 编译失败及三项 C++ 回归失败已在原始基线复现；
general_config_switch 使用提交配置通过，本地仿真模式会使默认值断言失败。
reset rotation 无右臂指令的失败在新旧节点、同一提交配置下均复现。
不宣称全回归通过；未部署。后续已获用户授权提交并推送当前修复分支，
排除既有 MZ2603 本地仿真 YAML，随后进行本地生产目标编译。

# 2026-09-30：MZ2603 初始与 reset home 右臂 J7 标定

- [x] 将 `general_config.right_joint_cmd` 的 J7 从 `0.13` 调整为 `-0.13`
- [x] 同步 `reset_home_right_qpos`，保持初始姿态与 reset home 一致
- [x] 更新 readme.md / AGENTS.md，并验证 YAML 数组、LF 与 diff 空白
- [x] 完成仅含 `mq02_kinematics` 的提交与 SuperMR 范围预检

验证：YAML 解析通过，四个初始/reset home 数组均为 7 项且与确认值逐项一致；
LF 与 `git diff --check` 通过。配置和文档修改不涉及 C++ 构建，尚未做板端或实机验证。

# 2026-11-11：回零许可 25 帧 / 100 mm 调参

- [x] 按用户要求仅调整 V1.2 YAML 的窗口 8→25 帧、累计距离 0.010→0.100 m；同步文档。
- [x] 复用已验证且 SHA256 一致的离线二进制，从包开始连续自由回放到 24 s，比较 23–24 s。

证据目录：`/home/hu/Data/1110/102夹爪末端抖动/return_gate_tuning_20261111/`。
本次未重编译或扩大回归；总开关生产配置仍 false，离线覆盖为 true。
噪声 0.5 mm、最长等待 50 帧和原评分均不变。25 帧在 50 Hz 下跨度约 0.48 s，
100 mm 是快速放行门槛，50 帧连续回收仍能绕过它。

窗口 49 帧内：关闭门控/旧 8帧10mm/新25帧100mm 的主动回零分别为 4/2/2 次；
右 J4 最大单帧变化分别为 0.047825/0.076719/0.084319 rad。
新参数约 23.639748 s 首次开放，连续回收计数达到 50，窗口收进仅约 24.804 mm，
B=false，确认由慢回收条件放行。随后连续两帧 J4 增量约 0.084319/0.070263 rad。
窗口内均无非精确结果或右臂 NaN；新参数下右手模型 FK 最大残差约 2.14e-7 m。
此次增大窗口/距离推迟了回零，但没有改善这个窗口的最大关节跳变；不据运动学
回放认定实机效果，不擅改 50 帧条件或原有评分。

## 2026-11-11：整条轨迹对比

- [x] 25 帧 / 100 mm 从包开始自由回放到 63.6 s 截止，复用已核验的关闭组和 8帧/10mm 整包结果。
- [x] 核对三组帧号/时间一致，前 24 s 与本轮前次窗口回放的非耗时字段逐字一致。
- [x] 比较回零动作段、快速反向、J4 大步/分位数、FK 残差和保持，保存整轨迹图与分窗 CSV。

证据：`/home/hu/Data/1110/102夹爪末端抖动/return_gate_tuning_20261111/full_trajectory/`。
有效配对轨迹 2959 帧、0.041169–60.630253 s；原包 target 最后 60.626404 s、
IK 最后 60.630254 s，控制器话题继续到约 63.594546 s，没有新目标的尾段不重发。
导数排除 >200 ms 中断；回零动作段将间隔 <=100 ms 的回零运动帧合并；快速反向指
相反方向非零腰步间隔 <=200 ms，pitch/yaw 分别统计后相加，不能等同实物振动频率。

关闭/8帧10mm/25帧100mm：回零运动帧 100/68/67，回零段 77/36/40；腰快速反向
20/10/9；右 J4 单帧 >0.02 rad 为 115/82/85 帧、按100ms合并为83/45/44段。
J4 绝对步长 P95 0.01571/0.01305/0.01334 rad，P99 0.04379/0.05553/0.05002 rad，
全程最大均约 0.1 rad。腰角总变化 5.24938/4.55813/4.51875 rad；原目标非精确均为
25 帧、右臂 NaN 均为 0，右手最大模型残差均 0.0217426 m，总试解上限均13。
25帧100mm 的 A 开放812帧，全部已达到50帧计数，没有在50帧前凭100mm提前放行；
B仅3帧。该包行为主要受50帧慢收手条件影响。整包支持反复补偿减少，但新参数不在
所有指标上优于8帧10mm，仍有更重尾部步长；三组末尾均未回零，不能证明完整抽手速度。
本次没有改代码或参数，没有新增编译/硬件操作；结果仍限于指定V1.2假设的运动学回放。

# 2026-11-10：被动腰回零许可

基于 `origin/pick_trash_params_1106/03266290` 的 `e4b36f9e725a120b1f2a37fd22aecae3df6d0db7`。
用户已确认跨文件实现；隔离工作区保留原工作区未提交修改，不部署、不提交推送。

- [x] 核对远端基线，创建隔离工作区。
- [x] 先补回收趋势、球壳许可及接收中断回归，再实现总开关与四项参数。
- [x] 接入任一操作手回收 OR 全部求解手臂零腰位球壳许可；恢复不受限制。
- [x] 按来源隔离目标窗口，锁存逐臂失效事件，按当前实测升降重算参考肩。
- [x] 构建普通/auto 节点，运行定向回归与离线录包验证，检查关闭时旧行为等价。
- [x] 更新项目说明、规则和 IDE 配置，复核差异与验证边界。

验证证据：`/home/hu/Data/1110/102夹爪末端抖动/return_gate_validation_20261110/`。
普通/auto 节点 Release 构建通过；7 项定向 CTest 全通过：被动平滑、腰采样、
ROS wrapper、目标流历史、独立 FK 一致性、底盘及夹爪碰撞。新增历史测试先在旧接口
下编译失败，随后通过；不把编译失败等同于实机复现。ROS 测试仅使用本机独立域 174。
首次构建命令误写 `waist_sampling_test` 目标，随后改为实际 `waist_ik_sampling_test`
并完成构建；最终构建日志为 `build-final.log` 和 `build-test-final.log`。

固定旧提交独立二进制与新版本关闭总开关进行整包自由回放：2959 帧、58 个非耗时
字段逐字一致。开启使用 8 帧/0.5 mm/10 mm/50 帧起始参数；整个包主动回零运动帧
100→68，非精确结果均为 25 帧，右臂无 NaN，最大总试解 13（中心 1+非中心 12）、
细化最多 3 不变。最长非零腰位保持 1.115→3.275 s，包末并未回到零位。
23–24 s 主动回零 4→2 次、腰角总变化 0.0800→0.0644 rad，但右 J4 最大单帧变化
0.0478→0.0767 rad，P95 0.0353→0.0112 rad。约 23.499 s 的 A 因窗口收进达到
10 mm 放行（连续计数 30<50，B=false），原评分选中较大的回零步长；不能宣称抖动
已解决，也没有擅改原评分/限幅。总开关保持默认 false。

自由回放使用 V1.2 假设模型和上一轮模拟命令，未模拟控制器/电机动态；录包部署型号
未独立证实，配对 CSV 不能恢复被覆盖的失效帧。快慢收手许可由合成测试验证，原包
不能证明完整抽手时的实机回零速度。未部署、未提交推送。原工作区四项未提交修改保留。

# 2026-11-08：main 回拉物流冲突整理

- [x] 从远端 main `b24aee7` 创建独立分支，保留原工作区本地改动。
- [x] 核对物流 `a91ee7a`，确认预算断言与文首任务记录两处冲突。
- [x] 将 main 独有的 120 行已完成记录原文归档，保留共同任务正文。
- [x] 将独立吸引目标的预算断言统一为配置非中心预算加一次中心探测。
- [x] 对照固定 main 验证预算、吸引目标、腰限位及联合平滑回归。
- [x] 验证 main→物流合并预览、普通/auto 构建及相关合并态回归，记录既有失败。
- [x] 检查五文件范围、LF 和项目文档，确认单一 commit 与目标 main，准备 SMR 描述。

验证结果（2026-11-08）：

- 固定 main 与修改后的四项预算/吸引/腰限位/联合平滑回归均通过；
  24 组独立吸引目标输出逐行一致，生产 core 与四款 YAML 的 SHA256 保持不变。
- main 与合并预览的普通/auto 节点均构建成功；五个变更路径的三方合并全部无冲突。
- 合并预览的 13 项定向回归为 12 通过、1 失败，失败项为 MZ2603 独立 URDF 一致性。
  固定 main 对照同样失败，15 个样本的 FK/重使能输出逐行一致，本次不修改几何。
- 原 main 顶部任务正文完整归档，仅去除归档末尾的分隔空行；共同正文保留。
  五文件 LF 与差异检查通过。
  本地日志位于独立 Git MM workspace 的 validation/；未运行全套测试或板端验证。

提交和 SMR 创建结果以远端 Git 与 Git MM 页面为准；本次不直接合入 main。

[main 已完成任务归档](archive/main-20261105.md)

# 2026-11-12：被动回零许可提审到 main

- [x] 固定远端源分支 `88cfb8a` 与目标 main `82ee3b7`，隔离原工作区。
- [x] 合并 main，仅手工解决本文件追加记录的冲突，完整保留双方记录。
- [x] 验证三款 YAML、LF 和差异；SMR 范围限定为 mq02_kinematics。

本次仅整理提审及任务文档，不重跑 C++ 构建、单元测试、离线回放或实机验证。
提交、合并关系和 SMR 创建结果以远端 Git 与 Git MM 页面为准。

# 2026-11-08：新目标唤醒正常 IK 主循环

- [x] 确认无新 pose 时不求解、不重发旧目标；保留 reset 和独立夹爪发布。
- [x] 从远端 main `b24aee76` 创建隔离开发分支 `codex/ik-target-wakeup`。
- [x] 用旧 main 节点复现 50/100 Hz 输入下的输出频率及停发行为。
- [x] 复用 pending 和缓存锁增加条件变量，只替换正常循环末尾等待。
- [x] 补充提前通知、等待中通知、最新值覆盖、无目标超时及门控回归。
- [x] 构建普通/auto 节点，运行相关单元和节点集成测试。
- [x] 对比修复前后 50/100 Hz 与停发，记录时间统计及能力边界。
- [x] 更新 readme.md、AGENTS.md，检查 IDE 配置、LF 和提交范围。
- [x] 提交并推送开发分支，核对远端 SHA。

范围：3 个生产文件、现有 `ros_wrapper_gripper_test.cpp` 和上述项目文档；
不修改 YAML、求解算法、限位或现有 reset/夹爪/model 路由。

本机验证：旧 main 在 100 Hz 输入下输出 49.826 Hz；修复后普通节点
100.002 Hz、auto 99.981 Hz，均收到 400 条输入并发布 400 条有限腰臂命令。
50 Hz 输入均约 49.994 Hz；每个停发后 0.8 s 检查窗内持续提供反馈，额外输出为 0。
输入由独立 URDF FK 生成静止可达目标，YAML 参考频率始终为 50 Hz；不是板端能力保证。

5 项定向 CTest、最终 wrapper 唤醒回归和 target_pose_resync 集成通过。
完整 reset 集成首轮为 2/4，通过保留原断言的采样对照复测后，升降用例在新旧节点均通过，
物流 timeout 后无右臂命令在旧 `b24aee76` 与新节点同样失败；不宣称全 reset 回归通过。
首轮升降断言的具体原因未证实；其按 action result 接收边界切命令存在跨话题异步配对歧义。
原始未改的升降 reset 用例单独复测通过（30.507 s）。
本轮不为通过断言修改 reset 门控或新增发布延时，未部署到机器人。

# 2026-11-12：物流分支合入 main，保留 main 恢复与回零许可

- [x] 固定 main c889f2d 与物流 585f38e，隔离原工作区。
- [x] 按用户选择移除物流加权恢复策略，保留 main 恢复与回零许可。
- [x] 合并双方文档记录，保留物流头控、EVT2、目标唤醒与源时间戳。
- [x] 构建普通/auto 节点，修复自动合并遗漏的 received_at 重复声明与赋值。
- [x] 在原 main 配置复现历史回零夹具失败；仅隔离内存许可开关，保留生产值与断言。
- [x] 修正头控集成测试的源时间戳配对，零/重复时间戳仍由 wrapper 覆盖。
- [x] 14 项定向 CTest 最终通过：11 项核心/配置/碰撞回归、wrapper、头控节点集成与目标重同步。
- [x] 检查差异、LF、远端 SHA 与双亲关系，准备仅此仓库、目标 main 的新 SMR。

验证日志在隔离 Git MM workspace 根目录；原 main 两项回零测试失败有 baseline-tests.log
对照。未运行全套 CTest、CI 或板端验证。SMR 创建结果以远端页面为准。

# 2026-11-02 UT 覆盖率

- [x] 从 dagger_1030 创建隔离分支 ut_1102，保留原工作区。
- [x] 构建并运行现有 C++ 测试，统计完整生产代码覆盖率基线。
- [x] 根据未覆盖行为补充并复测实时参考、环境地图、点云、底盘重定向、
  真实节点事件、WBC 配置/输入门控、reset 超时及被动 held。
- [x] 清零后 37 项 C++ 测试通过；按要求未重跑 3 项已知失败。物理行覆盖
  5027/6214（80.90%），gcovr 上下文统计 5066/6930（73.1%）。
- [x] 第一批测试提交并推送至 ut_1102。

## 既有测试失败处理

- [x] 吸引目标测试按各机型配置校验非中心预算，中心点另计。
- [x] 按用户要求将 MZ2603 URDF 位置容差调整为 0.4 mm；姿态容差不变。
- [x] 三项原失败测试及 MZ2501 V1.2 URDF 回归定向复测 4/4 通过。

# 2026-11-09：main 回拉 platform 冲突整理

- [x] 从远端 main 创建独立 Git MM 工作空间和解冲突分支，保留原工作区。
- [x] 合并 platform 历史，解决测试、测试 CMake 和文档冲突。
- [x] 保留 V1.2 retarget 正常成功判据及 main 的生产标定回归。
- [x] MZ2603 几何位置容差保留 0.4 mm，姿态容差不变。
- [x] 核对改动仅涉及文档、测试及测试构建配置，生产源码与 YAML 不变。
- [x] 编译普通/auto 节点并运行 C++ 与 retarget 集成回归。
- [x] 复现并修正主节点契约夹具的启动/复位事件等待、受限目标及跨话题回调竞态。
- [x] reset 超时后的新目标在原 0.25 s 期限内重发，MZ2603 定向回归通过。
- [x] 验证 main 回拉 platform 无冲突，并完成仅含 IK 仓、目标为 main 的 SMR 提交预检。

验证结果：普通/auto 及全部测试目标 Release 构建通过。C++ 首轮 48/49，
主节点契约修正后定向通过并连续复测 3 次通过。Python 首轮 7/10；reset 的
MZ2603 失败用例修正后定向通过，其余 Waist1 与被动 held 失败在固定 main
同树基线程序上复现相同断言。六项 retarget 与目标中断同步集成检查通过。
生产源码、头文件、YAML、包依赖及 CMake 生产构建段与 main 保持一致，
差异仅 26 个文档/测试/测试构建文件；LF、差异及测试筛选标签检查通过。
SMR 创建和 CI 状态以远端页面为准；本轮不直接合入 main，不做板端或实机验证。

覆盖率工具及账本沿用 platform；历史账本的头文件摘要和固定行号已过期，
本轮未重新审计覆盖率，不沿用历史覆盖率百分比或完整性结论。


## Preprocess 生产接入（2026-11-25）

- [x] 三条 ROS 输入缓存与快照组装迁入 Preprocess adapters；正常 runner 直接调用 step(prepared.frame)。
- [x] 保留来源隔离、夹爪单发、物理 reset、独立底盘及 WBC 周期/断流规则。
- [x] 增加生产快照边界回归，更新目录图、输入契约与覆盖范围清单。
- [x] 完成全量构建及现有 C++/Python 回归并登记结果：C++ 52/54；Python 初跑 8/11，reset 整组复测通过，保留初跑异常和两个既有 held 失败。
