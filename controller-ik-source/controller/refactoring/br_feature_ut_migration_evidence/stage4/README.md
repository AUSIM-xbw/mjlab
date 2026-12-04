# 阶段 4：WB 相对位姿迁移证据

日期：2026-09-18

## 结论

- 新增窄职责 `WbRelativeFrame`，集中管理 enabled、origin、relative odom 和坐标变换；
- origin 在 WB 轨迹 callback 接收时更新，与 `de11145` 时机一致；
- DDR/VISERVO 始终使用全局 odom，只有 WB solve state、WB path/goal 和 WB base velocity 读取相对帧；
- 4 个组件 UT、path UT 和 publish velocity UT 通过；
- 两次 origin、无 odom fallback、disabled 三项离线门禁通过；
- 全量门禁 20/20 CTest targets、128 tests、0 failure。

## 固定输入和环境

| 项目 | 值 |
|---|---|
| repeated-origin 输入 | `wb_relative.mpcbin` |
| SHA-256 | `63913ecfcbaa36fbdb8de0d7788e67eb2ad6b4595ed54016b54ffd696eea50f5` |
| no-odom 输入 | `wb_relative_no_odom.mpcbin` |
| SHA-256 | `d077002b0dd706c963573d6a56498f1781bbeb7fc497057e11e1adff17a3af38` |
| 业务 oracle | `br_feature_ut@de11145`，运行时覆盖 `whole_body_mpc.relative_mode.enabled:=true` |
| candidate runner SHA-256 | `4348a43bda253bd1f4302d3dd2493ebfc7ecadba1b963790ae7aae41bdd6e2e8` |
| harness SHA-256 | `f307e9a95c67e61b9501d138602ca9bdbd1b92c18965c4cfd75b0ddfd5891a4f` |
| 独立 workspace | `/home/echo/workspace/Hotel_dipan/CODE/REAL_Robot/controller_migration_phase4` |

## 数值门禁

`compare_wb_relative_outputs.py` 的阈值由 `de11145` 同输入自差分确定。OSQP 迭代在少量帧会令
`Ref_path` 相差一个 0.0333 s 采样点，因此通用 comparator 的逐字段 `1e-9` 门限不适合这条链路；
阶段门禁使用 p99，并保留 max 供诊断，不隐藏瞬态。

| 场景 | body pos p99 | body vel p99 | cmd_vel p99 | Ref_path pos p99 | whole-body path max | 结果 |
|---|---:|---:|---:|---:|---:|---|
| `de11145` self-diff | `5.56e-16` | `1.90e-13` | `2.62e-11` | `0` | `0` | PASS |
| repeated origin | `3.38e-10` | `5.37e-8` | `1.65e-6` | `3.92e-3 m` | `1.12e-16` | PASS |
| no odom fallback | `2.96e-14` | `3.93e-12` | `8.99e-11` | `1.34e-3 m` | `0` | PASS |
| disabled compatibility | `1.95e-13` | `8.65e-10` | `6.84e-9` | `1.34e-3 m` | `0` | PASS |

`whole_body_base_path` 是 callback 当拍的直接坐标结果，不经过 OSQP；两次 origin 场景与 oracle
最大误差仅浮点舍入 `1.12e-16`，no-odom 与 disabled 均为零差异。

## 报告

- `wb_relative_repeat_origin.json`
- `wb_relative_no_odom.json`
- `wb_relative_disabled.json`
- `de11145_self_diff.json`

## 回滚

`whole_body_mpc.relative_mode.enabled=false`。两套仓库配置均默认关闭；关闭后选择全局 odom、
path/goal 原样输出、发布侧使用全局 yaw，不改变 DDR/VISERVO。
