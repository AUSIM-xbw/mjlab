# 被动腰臂联合平滑回放

这是 MZ2501 V1.2、body 系目标、仅采样 pitch/yaw 的专用运动学回放工具，不是任意 ROS bag 播放器。
它不连接机器人，支持 Waist1 active（使用反馈高度）或 hold/disabled（使用 reset home 高度）；
录包中的目标与 IK 配对存在接收时序歧义，沿用前次诊断中已经核对的配对，不重新寻找更有利的匹配。

回零许可验证可在覆盖 YAML 中提供 `return_gate`（五项配置同生产）。输出末尾附加
`return_gate_enabled/allowed/retracting/geometry` 和左右 `retract_*_frames`，不改原有
列语义。每行按原始操作掩码更新历史，held 不投收手票；目标接收时刻由 IK 录制时刻
减配对年龄重建，无法还原 CSV 中未保留的失效帧覆盖事件，后者由 ROS wrapper 测试
覆盖。关闭对照必须来自固定旧提交独立二进制，比较时只排除耗时及新增诊断列。
自由回放使用上一轮模拟命令作为后续参考，属于运动学反事实，不模拟控制器/电机动态，
不能据此把关节命令改善认定为实机晃动已经消除。

## 构建和执行

依赖齐全的 ROS 工作区中，用项目 CMake 构建 `passive_waist_smoothing_replay` 与
`passive_joint_smoothing_test`（BUILD_TESTING）。2026-10-27 的历史 macOS 独立构建入口和日志位于
`/Users/huwenbin/Data/1027_shunfeng/waist_check_smooth_1027/`，该入口链接真实 ROS 依赖、
项目 IK 核心及 logger；当时完整节点 CMake 缺少 pinocchio。这是历史环境记录，
不能据此断言当前依赖缺失或测试通过，也不能把核心通过当作整节点通过。

以下为 zsh 示例。`replay_input.csv` 来自先前 bag 解码分析；原始 bag、解码脚本与配对说明
保留在 `waist_check_newik` / `waist_check_newik_analysis`，没有改写原始记录。

```zsh
analysis_dir=/Users/huwenbin/Data/1027_shunfeng/waist_check_smooth_1027
input_csv=/Users/huwenbin/Data/1027_shunfeng/waist_check_newik_analysis/replay_input.csv
model_config=$PWD/config/MZ2501_V1.2/analytic_ik_service_node.yaml
# 参数依次是配置、输入、输出、角轴步长、窗口半径、确认帧数、自由回放起点、可选覆盖 YAML、可选截止秒数。
# 无覆盖文件时传 -；默认截止 34 秒。
# 当前程序只有联合平滑策略，默认读取生产配置，无需策略选择键。
"$analysis_dir/build/replay" "$model_config" "$input_csv" "$analysis_dir/smooth.csv" .02 .04 3 5
"$analysis_dir/build/replay" "$model_config" "$input_csv" "$analysis_dir/score.csv" .02 .04 3 5 "$analysis_dir/score.yaml"
# 先按下文记录每个输出的来源，再分析已有 CSV；此脚本不生成旧策略结果。
python3 test/analyze_passive_waist_smoothing.py "$analysis_dir" --input-csv "$input_csv" \
  --provenance-json "$analysis_dir/replay_provenance.json"
```

当前两组：score=联合评分、300 ms、smooth_refine_samples=0；
smooth=联合评分、300 ms、细化上限 3。`smooth.csv` 必须提供，其他组可选。
覆盖文件仅修改联合策略的有效参数，其余值取对应生产配置：

```yaml
# score.yaml
smooth_refine_samples: 0
```

```yaml
# 如需显式记录当前 smooth 参数，可使用以下覆盖文件。
zero_return_confirm_sec: 0.30
smooth_mean_weight: 0.25
smooth_delta_weight: 0.5
smooth_return_reward: 0.5
smooth_return_hysteresis: 0.05
smooth_refine_samples: 3
```

历史 baseline（旧策略 3 帧）和 delay（旧策略 15 帧）必须先从固定历史源码、
对应旧配置和独立二进制生成，不能通过当前程序恢复旧分支。15 帧不是 300 ms
的严格单变量消融。推荐在隔离 worktree 中固定历史提交：

```zsh
historical_tree=/tmp/mq02_replay_e255baa
git worktree add --detach "$historical_tree" e255baa49cc0f40fb2fcf9c017f9daad0a84c24f
# 在该目录使用其原有 CMake/真实依赖独立构建 passive_waist_smoothing_replay。
# 使用历史目录中的配置；该版本工具在不传覆盖 YAML 时强制旧策略。
historical_bin="$historical_tree/build/passive_waist_smoothing_replay"
historical_config="$historical_tree/config/MZ2501_V1.2/analytic_ik_service_node.yaml"
"$historical_bin" "$historical_config" "$input_csv" "$analysis_dir/baseline.csv" .02 .04 3 5
"$historical_bin" "$historical_config" "$input_csv" "$analysis_dir/delay.csv" .02 .04 15 5
sha256sum "$historical_bin" "$historical_config" "$input_csv" "$analysis_dir/baseline.csv"
```

历史 Express 提交 `002611ec71818d32ae9f37571d2aef7bc91f338f` 也可以作为独立核心基线，
但该提交没有此专用回放入口，必须另行保存、审查适配驱动及其哈希；不可把当前驱动
直接混入旧核心后声称未修改原版本。优先使用上述已有入口的 `e255baa` 固定版本。
已经保存的旧二进制也可使用，但必须同时保存旧配置、完整源码 SHA、构建记录及哈希。

`replay_provenance.json` 为各个已有 CSV 的来源映射，键为 `smooth`、`score`、
`baseline`、`delay`；每组包含以下字段，填写实际值而非占位文本：

```json
{
  "smooth": {
    "source_commit": "完整40位源码提交SHA",
    "binary_sha256": "实际回放二进制的64位SHA256",
    "config_sha256": "该二进制使用的配置文件SHA256",
    "input_csv_sha256": "输入CSV的SHA256",
    "csv_sha256": "smooth.csv的SHA256",
    "command": "实际运行命令，包含全部覆盖参数",
    "tuning_sha256": "如使用覆盖文件则保存其SHA256"
  }
}
```

未提交修改应另存源码补丁和哈希，不能仅用 HEAD 代表实际构建源码。
分析器校验输入/输出 CSV 哈希和必填身份字段，旧策略组只接受上述固定历史提交。
它记录分析时工作区哈希与各组生成来源为两个独立字段，不把当前 checkout 误记为旧 CSV
的生成版本；二进制、配置和补丁本体仍须与运行日志一起保留备查。

## 输入/输出与历史

输入无标题，固定 75 列，索引从 0 开始：

| 列 | 内容 |
|---|---|
| 0,1,2 | 帧索引、从 bag 起点计的秒、匹配 target 的接收年龄 ms |
| 3–9,10–16,17–23 | 左臂、右臂、腰部 pose：xyz、四元数 xyzw，缺失为 NaN |
| 24–40 | 最新反馈：腰部三个最终关节值、左 7、右 7 |
| 41–57 | 上一条录制 IK 指令，同样顺序 |
| 58–74 | 本帧录制 IK 指令，同样顺序 |

5 秒前校准指令参考，seed 和 held 锚点跨帧保留；从 5 秒开始用各版本自身前一输出
及历史推进，不再用录制的下一步双臂指令修正轨迹。高度仍用录制反馈，held 首次锚定也用
录制反馈，因此这只是固定外部输入的运动学比较，不是新策略控制下的执行器反馈仿真。
当前包在被分析区间始终至少一侧手有效；此专用工具不模拟双手无效帧、reset action、
夹爪事件或真实 ROS 发布时序。34 秒以后疑似 reset 插值的 200 帧排除。

输出保留所有配对/精确/裁剪/冻结/FK 诊断，并新增 smooth_cost、center_smooth_cost、
refinements、solve_us 及 q0…q13（左 7、右 7）。冻结回退中的 held 侧命令记 NaN，
不能把内部反馈缓存算成已发布关节。solve_us 是桌面纯求解计时，不含真实下游链路。

统计主区间 5～34 秒；关节步长只用有限且接收间隔小于 30 ms 的相邻对，速度变化还要求
两个相邻区间都有效。反向统计先去除绝对值 <=1e-4 rad 的静止增量；最长保持报告帧跨度，
不把保持视为冻结。FK 是同一模型约束检查；独立几何真值仍由原 URDF-chain 测试负责。

## 验收和已知限制

不得新增 held 精确性/未裁剪/连续性违例，不得通过长期冻结获得低反向次数。同步报告
操作侧误差、最长保持、回零剩余量、探测预算和耗时。2026-10-27 的历史配对输入回放中，
`e255baa` 联合策略全部 1437 帧精确、
零冻结，但回零晚于旧策略，末尾 pitch/yaw 约为 -0.175/0.3075 rad；不保证有限预算下回零。
原录制反馈不能证明新输出的真实空间保持；主动升降运动与板端时延仍需后续实机验证。

这些数字仅对应历史二进制与配对输入，不能替代当前代码重跑结果。
旧三帧策略只保留为隔离历史基线，不在生产实现或当前测试夹具中保留切换入口。
当前 300 ms 行为、左右 held、
主动高度排除/被动高度参与、候选预算、粗点均失败时细化、失败回滚和参数拒绝由
passive_joint_smoothing_test 覆盖；验证结论以本次执行日志为准。

## 回零停滞回归（2026-10-27）

`passive_return_plateaus_1027.csv` 保存新回零包的 20 个停滞时刻，94 列：前 75 列为上文
输入，后接前一/前前 IK 帧接收秒数和前前帧 17 关节指令。该测试按先前命令重建局部
连续性与增量历史、确认历史设为已满足；held 锚点用先前命令 FK 重建。它检查漏掉的
细化搜索，不能代表自由回放或实机到位；原目标、解析精确、未裁剪、步长及 FK 均须通过。
同一新增测试链接 `b7b5a855847ce86c86ec3b7acd204765badc0eb1` 核心时应失败。

两包对照使用相同当前驱动分别链接上述旧核心和修改核心，起点前校准、5 秒起自由推进。
新回零包使用随包 YAML（Waist1 hold、home/吸引高度 0.26 m），截止 reset 接受前的
122.056 秒；旧抖动包沿用已核对输入、Waist1 active，截止 34 秒。不要将新包改成主动升降。
无新消息的录包空档不补帧，不跨空档求导；显式双手无效帧清 held 锚点，不作为双臂 IK 输入。
此工具不重放 reset/夹爪及发布调度；反馈仍是原录制数据，不能证明新策略在机器人上的动态保持。
新包使用最新 recorder-seen target 的候选配对，缺少求解输入序号，存在边界歧义，须与逐帧案例
和在线日志交叉核对，不能称为完整 ROS 节点逐帧复现。

```zsh
regression_dir=/Users/huwenbin/Data/1027_waist/return_search_regression_1027
return_cfg=/Users/huwenbin/Data/1027_waist/passive_waist_return_zero_problem_1027/analytic_ik_service_node.yaml
return_input=/Users/huwenbin/Data/1027_waist/passive_waist_return_zero_problem_1027_analysis/replay_input.csv
"$regression_dir/build/replay_after" "$return_cfg" "$return_input" \
  "$regression_dir/return_after.csv" .02 .04 3 5 - 122.056
```

对照报告、逐包 CSV、构建日志、源码补丁/哈希及复现命令保存在上述独立目录。
统计同时报告回零余量、最长非零保持、两臂步长和速度变化、冻结、held FK 与求解次数，
不能仅凭回零更快宣称所有平滑指标改善。整节点构建与板端实时性须单独验证。
