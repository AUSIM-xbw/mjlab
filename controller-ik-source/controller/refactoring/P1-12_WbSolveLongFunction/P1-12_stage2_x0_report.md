# P1-12 Stage 2：x0 与参考数据准备提取

## 范围

本阶段继续拆解 `WbChain::solveWholeBodyMpc`，提取当前状态 `x0` 的构造逻辑为
`WbChain::buildWholeBodyInitialState`。该 helper 仍属于 `WbChain`，因为它需要保留
ROS 日志、时钟、参数和 solve-thread 状态；没有把副作用注入纯 builder。

同时保留 Stage 1 已提取的 `WbMpcProblemBuilder::reshapeReferences` 与
`fillFirstControl`，因此 solve 函数只负责流程编排：采样、建权重、建初始状态、矩阵
整形、调用 solver 和回填输出。

## 语义保持

- base_x/base_y/base_yaw 仍从 `solve_input_state_` 初始化；
- 有 body-state 测量时仍使用测量值；Waist1/Waist2 越界仍 clamp；其他关节越界仍拒绝本拍；
- 缺少测量时仍从执行轨迹点按 canonical 关节索引回退；索引缺失/OOB 的 fail reason 不变；
- 日志级别、节流时钟、失败原因和 solver 调用顺序不变；
- 不新增锁、虚调用、深拷贝或额外热路径分配。

## 验证

环境：复用 `9e8356f9265b6cb3a2aecbe0b4a70ceb4246ade34c4eab4858624b339ecfe7a`，镜像
`rk3588_compile:V1.6`，workspace `/workspace/p1_12_stage1_clean_ws`，Release Makefiles。

- 增量构建：`mpc test_wb_chain_characterization` 通过；
- 定向 CTest：`test_wb_chain_characterization` 通过，约 0.31 s；
- 完整 CTest：13/13 通过，0 failure，约 1.61 s；
- 本阶段未改变参数、topic、节点接口或测试 fixture。

完整离线业务差分、真实 bag 和五轮性能门禁在 Stage 2/3 收口时执行，固定累计基线仍为
P1-7 `dae668d`。

## 单 helper 固定基线归因（2026-09-02）

为定位 Stage 2 后出现的 `/body_cmd` 与 `/mpc/Ref_path` 差异，使用同一固定
`real_wb.mpcbin`、MZ2501 V1.0 参数和 P1-7 重建输出，分别构造了只保留一个抽取
helper 的测试变体。变体只存在于远端临时 workspace，不进入生产分支。

| 变体 | 固定离线结果 | 结论 | 证据 |
|---|---|---|---|
| `reshapeReferences` | `failures: []`，所有关键 topic 帧数一致 | 参考矩阵整形抽取不是差异来源 | `stage2_reshape_vs_p1_7_report.json` |
| `fillFirstControl` | 复现 `/body_cmd` 语义差异和 `/mpc/Ref_path` 12014→12013 | 单独变体可复现，但不能归因于该 helper | `stage2_fill_vs_p1_7_report.json` |
| `buildWholeBodyInitialState` | 复现同一组差异 | 单独变体可复现，但不能归因于该 helper | `stage2_x0_vs_p1_7_report.json` |

`fill` 与 `x0` 变体 candidate-vs-candidate 自差分均为 `failures: []`，且二者互相
比较为 `failures: []`；`fill` 与完整 Stage 2 候选比较也为 `failures: []`。因此当前
证据表明：差异并非某个 helper 的可观察业务语义改变，而是求解器对编译布局/浮点
舍入的敏感性（该输入下会改变少量求解轨迹和事件对齐）。不得据此放宽比较阈值，也
不应回滚已经通过 UT 的机械抽取。固定 P1-7 离线门禁仍保持“未通过/需审批”，直到
项目明确接受该数值敏感性或增加确定性求解配置。

归因报告和哈希清单：

- `stage2_reshape_vs_p1_7_report.json` / `stage2_reshape_sha256.txt`
- `stage2_fill_vs_p1_7_report.json` / `stage2_fill_sha256.txt`
- `stage2_x0_vs_p1_7_report.json` / `stage2_x0_sha256.txt`
- `stage2_fill_vs_x0_report.json`
- `stage2_fill_vs_full_report.json`
