# remote-merge/1859：mq02_kinematics 冲突解决

## 输入与目标

- 原任务：<https://git-mm.morphic.cn/remote-merge/1859>，main → br_feature_demo_express。
- 原子 MR：mq02_kinematics !236。
- 目标分支基线：`db58fd554e5a6343b50ee88fbf15e32221aaa81c`。
- main 基线：`c80ee2c9c34079c34ed31233573544f4982b3863`。
- 已确认的统一实现：`codex/ik-hotel-express-isolation@ce289453df2c94f66953e251575a373445ed2f47`。
- 冲突解决分支：`codex/rm1859-ik-isolation`，SMR 目标为 `br_feature_demo_express`。

采用实际 merge commit 保留目标分支和当前隔离实现两条历史。隔离分支已经包含
上述 main，因此提交同时包含原 main 与 express 的祖先；不以只复制补丁的方式丢失
合并关系。仅提交 mq02_kinematics，不修改 Manifest 内容或 1859 的其他子仓。

## 冲突取舍

这次冲突解决采用用户已经确认并验证的完整模块迁移，不能按同名文件逐行同时保留
两套入口。实际合并时出现 83 个未合并路径，均按以下边界解决：

| 冲突范围 | 最终实现 |
| --- | --- |
| main、旧 ros_wrapper、物流 coordinator/worker | 当前 runtime / transport / preprocess / postprocess 分层入口 |
| 酒店与物流同名运动学/碰撞文件 | 分别位于 solver/analytic_ik/hotel/core 与 express/core；工厂按 YAML 选择 |
| general/auto 主配置 | 酒店沿用 main 数值段，物流沿用 db58fd5 数值段；统一 pipelines 与 FIFO 配置 |
| 反馈、目标、合帧缓存 | Preprocess 唯一 FIFO；外层只通过 init/step/reset 求解 |
| 轨迹与发布历史 | 酒店源时间、物流源时间 +20 ms；必要发布成功后才提交历史 |
| 旧测试与目录重命名 | 保留当前 test/ 目录与原分支独立差分，不放宽限位或断言 |
| 旧工程指导与工具 | 以当前 AGENTS.md/readme.md 为准；本地交互使用统一 Solver 的 tools/rviz_interact |

旧 express 的独立 Runtime、TF/EMA/跳变拒绝、求解后代次取消及旧工具入口不复活。
这些取舍来自已确认的隔离方案，不宣称旧 ROS 到达序列在任意时序下完全等价。
数值核心、物理 reset、夹爪旁路、独立底盘、Skeleton 跟随与 WBC 联合求解保持当前
已确认语义。详见 [隔离方案及验证边界](hotel_express_isolation.md)。

相对 ce28945 的生产 src/config/package.xml/bag 保持原内容；另纳入本轮已完成的
MZ2501 V1.2 main 节点差分测试、结果记录与 MZ2501/MZ2603 RViz 交互工具。
初始化 bag 的两个文件与目标分支完全相同，CMake 保留其安装规则。
未引入模型标定、生产限位、代价函数或候选排序变化。

## 提交与验收

提交前对合并工作区重新执行 Release 构建、hotel/express 原分支独立数值差分、
Solver 接口和安装/配置相关定向回归；MZ2501 V1.2 再对独立 main 生产节点验证
general/auto 输入输出。具体执行结果随同提交说明记录。

`git diff --check ce28945` 检查本轮新增部分；相对 express 的整体差分包含 main
原有 vendored robot_model.hpp 的 4 行尾部空格，保留上游快照和 SOURCE.json 哈希，
不为此改第三方代码。此说明不将整体 whitespace 检查写成零告警。

本 SMR 是冲突解决申请。创建/关联不等于已合入；1859 的原 MR 及其他子仓仍需
相应评审与门禁。不得直接合入共享目标分支，也不据本地测试宣称实机验证。

## 2026-11-26 本次执行结果

- 合并工作区重新执行 Release 全量构建通过，包含普通/auto 与 RViz bridge。
- hotel/express 原分支独立差分 22 组、1056 帧全部比较字段一致。
- Preprocess、双后端、流水线配置、发布、reset 反馈、几何及碰撞定向 CTest 10/10 通过。
- 独立 IK_PREPROCESS_ONLY 构建与 CTest 1/1 通过。
- 安装检查通过：普通/auto 程序存在，初始化 bag 与源码逐字节相同。
- 用此次重新构建的节点对照独立 main：general/auto 各 37 个目标事件，共 222 对
  出口消息逐字段一致，含 20 帧双臂成功且反馈随命令更新。
- 报告及二进制/日志哈希：test/analytic_isolation/rm1859_validation.json。
  本轮未重跑全量测试，原有全量失败记录继续保留；没有实机部署或运动验证。

## 静态检查修复（2026-11-26）

Jenkins `static-code-check` #2268 检查 !237 的 `5f7b735`，四个测试文件共 8 条阻塞：
`core_replay.cpp` 两条入口异常；`approximate_branch_selection_test.cpp` 两条未初始化
成员；`arm_distance_preference_test.cpp` 两条未初始化成员；
`kinematic_forward_consistency_test.cpp` 一条入口异常和一条名称指针未初始化。

回放与几何一致性测试的 main 统一捕获标准/未知异常，直接向 stderr 报告并返回 1；
回放参数数目错误输出用法并保留返回 2。原抛异常的失败条件和所有数值断言保留。
`reference`、`theta`、`error_before/error_after`、`name` 增加成员默认值；录制样本的
显式聚合初值及实际误差赋值不变。不修改生产求解、配置或 performance 建议涉及的接口。

验证使用 robot-build@5c2078246ad417ee679f77ff301b47b45a0b47a1 的
`ci/static-check/static_check.py::check_file`，以及 `cppcheck==1.5.3` wheel 中的
Cppcheck 2.22.0。原样复现全部 8 条，修复后四文件均无 error/warning；未增加抑制项。
参数为 `--xml --xml-version=2 --enable=warning,performance,portability --error-exitcode=1
--quiet --suppress=missingIncludeSystem --library=googletest --max-configs=12
--language=c++ --std=c++17`，保留 CI 对包含文件诊断的归属过滤。

- 三个 C++ 测试重新编译并通过：approximate_branch_selection、arm_distance_preference、
  kinematic_forward_consistency（CTest 排除 pytest/lint）。
- 四种 original/current × hotel/express 回放程序重新编译；22 组 1056 帧逐字段一致。
- 四种程序各验证参数不足（退出 2）及配置文件不存在（退出 1），8/8 通过，stderr
  包含明确用法或异常原因；不修改仓内配置来制造失败。
- 未运行全量套件，无实机验证；历史基线失败记录继续保留。

本地证据位于 `/tmp/ik-ci-2268-before/`、`/tmp/ik-ci-2268-after/`、
`/tmp/ik-ci-2268-ctest.log`、`/tmp/ik-ci-2268-parity.log`、
`/tmp/ik-ci-2268-exception-checks.json`。远端 CI 状态以新快照对应构建为准。
