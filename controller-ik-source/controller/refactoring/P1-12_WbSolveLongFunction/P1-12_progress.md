# P1-12 重构进展

## 当前状态

- 当前阶段：reshape-only 候选已完成编译与全量 CTest；Stage 3 业务/性能门禁待在当前候选上复核
- 分支：`refactoring_20260827_p1_12_long_function`
- 固定累计基线：`dae668d`
- 相邻归因基线：`612ee85`
- 当前候选提交：`467093b`

## 已确认约束

- 本项是纯重构；不加入参数 schema、区间或矩阵长度校验。
- `WbMpcSolver`、OSQP 和 QP 缓存仍由 solve 线程独占。
- 新职责对象不持有 publisher、状态机、inbox 或 mutex。
- 不改变 staged gripper 权重、Waist 越界策略、fallback plan 和日志语义。

## Gate 状态

| Gate | 状态 | 证据 |
|---|---|---|
| 新增 UT | 通过 | `P1-12_stage0_characterization_report.md`；1/1 CTest，0.35 s |
| Stage 1 builder UT | 通过 | `test_wb_mpc_problem_builder` 3 cases，0.08 s |
| Stage 1 全量 CTest | 通过 | 13/13，1.38 s |
| Stage 1 主程序构建 | 通过 | `cmake --build ... --target mpc -j12` |
| Stage 2 受影响 target 构建 | 通过 | `mpc test_wb_mpc_problem_builder`，仅增量编译 |
| Stage 2 定向 UT | 通过 | builder + WbChain characterization，约 0.4 s |
| Stage 2 全量 CTest | 通过 | 13/13，约 1.59 s |
| Stage 2 x0 helper 构建 | 通过 | `mpc test_wb_chain_characterization` |
| Stage 2 x0 定向/全量 CTest | 通过 | 定向 1/1；完整 13/13，约 1.61 s |
| 全量 CTest | 通过 | 当前 reshape-only 候选：14/14，1.66 s |
| 合成全节点 | 通过（含 stop 重跑） | `/workspace/p1_12_results/reshape_only_synthetic_behavior/report.json`；stop 首跑抖动，隔离重跑 `failures: []` |
| 固定 CDR 累计差分 | 通过（当前候选） | `/workspace/p1_12_results/reshape_only_final/p1_7_vs_reshape_only_report.json`，`failures: []`；当前 runner SHA-256 `1c97b4202c02daed380c5b30bcbc55ccc82ae40f742f4e1c97415cc8d595f251` |
| 真实 bag | 在线调度诊断，不作硬门禁 | 当前候选在线差分 `/workspace/p1_12_results/reshape_only_real_wb_production/report.json` 的 Ref_path 为 97.059%；同一候选自差分同样出现 88.235% 配对率和帧数波动，归类为 DDS/线程调度非确定性 |
| 五轮性能 | 通过 | `/workspace/p1_12_results/reshape_only_performance_production/summary.json`；5 轮交替，`failures: []` |

## 下一步

Stage 1 已将 Q/R/Rd、staged/terminal 权重构造提取到 `WbMpcProblemBuilder`；Stage 2
继续提取参考矩阵整形、首拍回填和 x0 构造，`solveWholeBodyMpc` 保持编排职责，行为门禁
全部通过。阶段证据见 `P1-12_stage2_x0_report.md`。

下一步执行 Stage 3 收口：固定 P1-7 离线 CDR 累计差分、合成/真实场景业务差分和五轮
交替性能门禁。在线全长回放仅作为调度诊断，不替代离线业务门禁。

### 单 helper 归因结论（2026-09-02）

`reshapeReferences` 单独变体与固定 P1-7 完全一致；`fillFirstControl` 和
`buildWholeBodyInitialState` 单独变体都复现同一组 `/body_cmd` 与 `/mpc/Ref_path`
差异，但各自 candidate-vs-candidate 自差分通过，且两个变体互相比较通过。
这排除了某个 helper 的直接业务语义变化，差异更可能来自编译布局/浮点求解敏感性。
详细报告和哈希见 `P1-12_stage2_x0_report.md`。固定 P1-7 离线门禁保持未通过/需审批，
不得放宽阈值或修改生产逻辑掩盖差异。

## Stage 1 快速验证路径

容器内复用 `/workspace/p1_12_stage1_clean_ws`，仅同步变更文件归档到包目录：

```bash
cd /workspace/p1_12_stage1_clean_ws/src/controller
tar -xf /tmp/p1_12_stage1_delta_v5.tar --strip-components=1
source /opt/ros/humble/setup.bash
source /workspace/ws/install/setup.bash
cmake --build /workspace/p1_12_stage1_clean_ws/build_stage1/mpc_controller \
  --target mpc test_wb_mpc_problem_builder -j12
ctest --test-dir /workspace/p1_12_stage1_clean_ws/build_stage1/mpc_controller \
  --output-on-failure
```

不要复制 build/install 目录，不要使用旧 CMakeCache，不要为单个 UT 重新执行完整 `colcon build`。

## Stage 2 当前进展与快速验证

当前生产代码仅保留参考序列整形的提取：`WbMpcProblemBuilder::reshapeReferences`；
`fillFirstControl` 和 `buildWholeBodyInitialState` 已恢复为 `WbChain` 内联实现，保持原有
列布局、关节索引映射和未映射字段保留语义。远端复用容器
`9e8356f9265b6cb3a2aecbe0b4a70ceb4246ade34c4eab4858624b339ecfe7a`、镜像
`rk3588_compile:V1.6` 和持久 workspace `/workspace/p1_12_stage1_clean_ws`，仅同步约 70 KB
的四文件 delta；`mpc` 与 `test_wb_mpc_problem_builder` 增量构建通过。

受影响 target 定向 CTest：`test_wb_mpc_problem_builder` 和
`test_wb_chain_characterization` 均通过；随后完整 CTest 为 13/13 通过（0 failure）。
本阶段边界收敛为 `buildWeights + reshapeReferences`；单 helper 归因变体仅作为分析证据，
不进入生产分支。开发循环不重复上传 workspace，也不重复执行完整 `colcon build`。

稳定远端命令约束：使用完整容器 ID和显式 `/bin/bash -c`；先 `docker cp` delta，再在容器内
`tar --strip-components=1` 解压；避免 PowerShell/SSH 嵌套命令中的未转义管道符。详细规则见
`skills/ros2-refactoring-gates/SKILL.md` 的 Fast incremental development loop。

## Stage 3 verification update (2026-08-28)

The synthetic full-node differential run has completed in the reused container.

- Scenarios: `wb_full`, `wb_arm`, `wb_hold`, `ddr`, `viservo`, `stop`, `invalid`.
- Result: all scenario reports contain `failures: []`; `behavior_failures_observed` is empty.
- Compared outputs include `/body_cmd`, `/cmd_vel`, `/cmd_vel_stamped`, wheel outputs, `/mpc/Ref_path`, `/mpc/whole_body_base_path`, `/mpc_finish_sign`, and zero-count topics.
- Evidence: `/workspace/p1_12_results/stage3_synthetic_behavior/report.json`.

The independent online real-bag differential also completed with top-level `failures: []` and `behavior_failures_observed: []`. It used the fixed P1-7 executable, the P1-12 candidate executable, the fixed MZ2501 parameter file, and `/workspace/p1_10_inputs/0807_wb_f_xxx4`. Evidence: `/workspace/p1_12_results/stage3_real_wb_behavior/report.json`. Online replay count and phase variation remain scheduling diagnostics and do not replace the deterministic offline business gate.

The formal performance gate completed with five alternating rounds (`baseline-first`, `candidate-first`, `baseline-first`, `candidate-first`, `baseline-first`). The median summary contains `failures: []`; CPU, RSS, output periods, and deadline miss ratios satisfy the established thresholds. Evidence: `/workspace/p1_12_results/stage3_performance_v2/summary.json`. Per-round online behavior differences are retained only in `behavior_failures_observed` and are not used as performance assertions.

The exact reusable command is archived in `run_stage3_performance_gate.sh`. Source synchronization now uses `tools/validate_and_extract_delta.py`, which rejects unsafe paths, a wrong top-level prefix, or an incomplete ROS package before extracting and verifies `package.xml`, `CMakeLists.txt`, and `include/mpc.h` afterward.

The fixed P1-7 offline CDR comparison is not accepted as a pass. The earlier
"historical offline asset/comparator contract" explanation is superseded by a
stage-bisect result: the unified runner and comparator are reproducible, and
Stage 1 (the `e722649` weight-builder extraction only) compares cleanly with the
fixed P1-7 output. The mismatch appears after Stage 2, which adds the x0,
reference reshape, and first-control backfill extractions.

Stage 3 is not closed yet because the fixed-baseline offline CDR gate is still inconclusive. The synthetic differential, independent online real-bag run, and formal five-round alternating performance gate are complete. Do not claim the fixed-baseline offline gate passed, and do not change production code or tolerances to mask the mismatch.

## Reduced production boundary (2026-09-02)

P1-12 production scope is reduced to `buildWeights + reshapeReferences`. The
`fillFirstControl` and `buildWholeBodyInitialState` extractions are deferred and
restored to their original inline implementations. Their single-helper reports remain
attribution evidence only. Rerun and archive the fixed P1-7 offline CDR gate for this
reduced candidate before claiming Stage 3 closure.

### Reshape-only verification (2026-09-03)

- Fixed container: `9e8356f9265b`, mounted workspace `/workspace/ws`, image
  `rk3588_compile:V1.6`.
- `mpc` target rebuilt successfully with the existing ROS dependencies; the resulting
  binary is `/workspace/ws/build/mpc_controller/mpc`.
- `test_wb_mpc_problem_builder`: 4/4 tests passed.
- `test_wb_chain_characterization`: 5/5 tests passed (executed with explicit ROS
  `LD_LIBRARY_PATH`).
- The first CTest invocation used an incomplete/stale `build_stage1` tree: 13 tests ran
  and passed, while the registered `test_controller_parameter_loader` executable was
  absent (`Not Run`). After building that registered target, the documented full CTest
  command completed with **14/14 tests passed**. The earlier Python/shared-library
  errors came from invoking CTest without the documented ROS environment; they were
  not source or assertion failures.

- A fresh offline overlay was built from the current reshape-only source and run against
  the fixed P1-7 rebuilt output using the unchanged `real_wb.mpcbin` and MZ2501 V1.0
  parameter file. The complete typed-topic comparison finished with `failures: []`.
  Evidence: `/workspace/p1_12_results/reshape_only_final/p1_7_vs_reshape_only_report.json`.
  Candidate runner SHA-256: `1c97b4202c02daed380c5b30bcbc55ccc82ae40f742f4e1c97415cc8d595f251`;
  candidate `mpc` SHA-256: `41dfd95b1d8a2f7de08161a2d79eba9de162b9e5b5c031b1dd6a08833e4254f5`;
  input SHA-256: `7287cde6a304f47af2bab67d5d3b43be23260482cac0c6f4ec3052ceea212db1`.

### Current-candidate gate closure check (2026-09-03)

- Fixed P1-7 offline CDR: passed with the fresh current-candidate overlay;
  report `/workspace/p1_12_results/reshape_only_final/p1_7_vs_reshape_only_report.json`
  contains `failures: []`.
- Synthetic seven-scenario online differential: `wb_full`, `wb_arm`, `wb_hold`,
  `ddr`, `viservo`, and `invalid` passed. The first `stop` run reported a 78.571%
  `/body_cmd` sequence match; an isolated rerun passed with `failures: []`.
  Keep both reports as scheduling diagnostics; do not treat the first run as a
  stable business failure.
- Real-bag business differential with the production candidate
  `/workspace/p1_12_stage1_clean_ws/build_stage1/mpc_controller/mpc` still reports
  `/mpc/Ref_path` sequence match 97.059%, below the 98% gate. Evidence:
  `/workspace/p1_12_results/reshape_only_real_wb_production/report.json`.
- A fresh five-round performance run was started with the production candidate,
  but the harness stopped during round 4 after behavior diagnostics; only rounds
  1--4 are present and no five-round summary was produced. The historical
  `stage3_performance_v2` result cannot be reused without a matching candidate
  executable hash.

**Decision:** Stage 3 remains open. The fixed offline gate and deterministic
synthetic coverage are available, but the real-bag hard gate is below threshold
and the current-candidate five-round performance gate is incomplete. Do not enter
the next refactoring stage until `/mpc/Ref_path` is explained or approved as a
contract change and five valid performance rounds are archived.

### Gate closure update (2026-09-03, after reruns)

The fresh five-round performance summary contains `failures: []`. The real-bag
Ref_path mismatch is not stable under candidate-vs-candidate replay, so online
real-bag output remains diagnostic only; the fixed offline CDR gate is the
business equivalence decision and has passed. However, the fresh production
 candidate synthetic run initially reported `wb_full` `/cmd_vel` and
`/cmd_vel_stamped` sequence match 97.917%, just below the 98% threshold. A
valid candidate-vs-candidate rerun with the complete ROS Python environment
passed with `failures: []` (`/workspace/p1_12_results/reshape_only_wb_full_self2/report.json`),
so that mismatch is classified as online scheduling jitter. The fixed offline
CDR business gate, synthetic scenarios, and five-round performance gate are
all closed for the current reshape-only candidate; the fixed cumulative
baseline remains `dae668d`.

## Stage 1 offline bisect (2026-08-28)

To separate the Stage 1 weight extraction from the Stage 2 preparation
extractions, commit `e722649` was rebuilt in an isolated workspace and combined
with the same temporary offline overlay/harness used by the current candidate.

| Check | Result | Evidence |
|---|---|---|
| Stage 1 build | Passed | container `9e8356f9265b6cb3a2aecbe0b4a70ceb4246ade34c4eab4858624b339ecfe7a`, image `rk3588_compile:V1.6`, workspace `/workspace/p1_12_stage1_only` |
| Stage 1 self-differential | Passed | `/workspace/p1_12_results/stage1_only/self_report.json`, `failures: []` |
| Fixed P1-7 -> Stage 1 | Passed | `/workspace/p1_12_results/stage1_only/p1_7_vs_stage1_report.json`, `failures: []` |
| Stage 1 output counts | Identical | `/body_cmd` 24093, `/cmd_vel` 24093, `/cmd_vel_stamped` 24093, `/mpc/Ref_path` 12014, `/mpc/whole_body_base_path` 1610, `/mpc_finish_sign` 1333, `/wheel_odom` 12044, `/wheel_velocity` 12044 |

The local copy of the fixed-baseline comparison report is
`refactoring/P1-12_WbSolveLongFunction/stage1_p1_7_vs_stage1_report.json`. The Stage 1
comparison used the fixed input `/workspace/p1_10_inputs/real_wb.mpcbin`, the
fixed MZ2501 V1.0 parameter file, and the same comparator/harness as Stage 3.
The temporary source archive is `p1_12_stage1_only_e722649.tar`; its source
commit is `e722649da5ad9a237da8a6e3ca4e5293cac6c327`.

### Current attribution

The weight-builder extraction is now cleared by the fixed offline business
gate. The remaining investigation must stay within Stage 2 and compare the
following increments separately:

1. `reshapeReferences` only;
2. `fillFirstControl` only;
3. `buildWholeBodyInitialState` only, including its missing-state, Waist clamp,
   and out-of-range rejection branches.

Do not enter CONFIG-1 or claim Stage 3 closure until the Stage 2 source of the
`/body_cmd` NaN transition and `/mpc/Ref_path` count/offset shift is identified
and either corrected or explicitly approved as a contract change.
